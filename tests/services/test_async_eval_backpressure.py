"""AsyncEval backpressure: ``latest`` and ``skip`` keep the newest snapshot, ``queue`` really queues, ``block``
waits.

Evals resolve when the test releases them, and the time is a fake clock: the tests check the order of events,
never wall-clock thresholds.
"""
from __future__ import annotations

import threading
from typing import Any, Optional

import pytest

from sakura.dispatch import ThreadDispatcher
from sakura.dispatch.base import Dispatcher, Future, Result
from sakura.events import OnEpochEnd, OnTrainBegin, OnTrainEnd, OnTrainStepEnd
from sakura.runtime import SakuraRuntime
from sakura.services.async_eval import AsyncEval


class _HeldFuture(Future):
    """Resolves when released. ``result()`` before that fails the test: the trainer must not wait on it."""

    def __init__(self, value: Any, log: list[str], name: str) -> None:
        self._value = value
        self._log = log
        self._name = name
        self._event = threading.Event()
        self.waited = False

    def release(self) -> None:
        self._event.set()

    def result(self, timeout: Optional[float] = None) -> Result:
        if not self._event.is_set():
            self.waited = True
            self._log.append(f"wait:{self._name}")
        if not self._event.wait(timeout if timeout is not None else 10.0):
            raise TimeoutError("held future not released")
        return Result(value=self._value)

    def done(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> bool:
        return False


class _HoldingDispatcher(Dispatcher):
    def __init__(self) -> None:
        self.log: list[str] = []
        self.futures: list[_HeldFuture] = []

    def submit(self, callable, *args, timeout_ms=None, **kwargs):  # noqa: A002
        epoch = args[0]
        self.log.append(f"submit:{epoch}")
        fut = _HeldFuture(callable(*args, **kwargs), self.log, str(epoch))
        self.futures.append(fut)
        return fut

    def release(self, i: int) -> None:
        self.futures[i].release()

    def release_all(self) -> None:
        for f in self.futures:
            f.release()


def _score(epoch: int, payload: Any) -> dict[str, Any]:
    return {"val_loss": 1.0 / (epoch + 1)}


def _epoch_end(epoch: int) -> OnEpochEnd:
    return OnEpochEnd(epoch=epoch, model={"w": epoch}, optimizer="o", rank=0, world_size=1)


def _train_end() -> OnTrainEnd:
    return OnTrainEnd(model="m", history=[], rank=0, world_size=1)


def _svc(disp: Dispatcher, **kw: Any) -> AsyncEval:
    kw.setdefault("max_pending", 1)
    kw.setdefault("on_backpressure", "latest")
    return AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=disp, adaptive=False, **kw)


def _scored(svc: AsyncEval) -> list[int]:
    return [r["epoch"] for r in svc.history if not r.get("skipped")]


def _skipped(svc: AsyncEval) -> list[tuple[int, str]]:
    return [(r["epoch"], r["reason"]) for r in svc.history if r.get("skipped")]


def test_latest_replaces_the_waiting_request_with_the_newest():
    disp = _HoldingDispatcher()
    svc = _svc(disp, on_backpressure="latest")
    for e in range(5):  # epoch 0 runs; 1..4 arrive while it does
        svc.on_epoch_end(_epoch_end(e))
    assert disp.log == ["submit:0"], "a request was submitted past the eval slot, or the trainer waited"
    assert _skipped(svc) == [(1, "superseded"), (2, "superseded"), (3, "superseded")]
    disp.release(0)
    svc.on_epoch_end(_epoch_end(5))  # a poll point: the slot is free, but 5 is newer than the waiting 4
    assert disp.log == ["submit:0", "submit:5"]
    assert (4, "superseded") in _skipped(svc)
    disp.release_all()
    svc.on_train_end(_train_end())
    assert _scored(svc) == [0, 5]


def test_waiting_request_starts_at_the_next_poll_point_once_a_slot_frees():
    disp = _HoldingDispatcher()
    svc = _svc(disp)
    svc.on_epoch_end(_epoch_end(0))
    svc.on_epoch_end(_epoch_end(1))
    assert disp.log == ["submit:0"]
    disp.release(0)
    svc.on_train_step_end(OnTrainStepEnd(step=0, global_step=1, rank=0, world_size=1))
    assert disp.log == ["submit:0", "submit:1"]
    assert _scored(svc) == [0]
    disp.release_all()
    svc.on_train_end(_train_end())
    assert _scored(svc) == [0, 1]
    assert _skipped(svc) == []


def test_skip_gives_up_the_stale_running_eval_and_keeps_the_newest():
    disp = _HoldingDispatcher()
    svc = _svc(disp, on_backpressure="skip")
    for e in range(4):
        svc.on_epoch_end(_epoch_end(e))
    # Epoch 0's result is no longer wanted once 1 waits; 2 and 3 each supersede the waiting one. Nobody waited.
    assert disp.log == ["submit:0"]
    assert _skipped(svc) == [(0, "backpressure"), (1, "superseded"), (2, "superseded")]
    assert svc.in_flight_snapshots() == []  # 0 was given up, 3 has not started
    disp.release_all()
    svc.on_train_end(_train_end())
    assert _scored(svc) == [3]


def test_skip_a_given_up_eval_holds_its_slot_until_it_finishes():
    disp = _HoldingDispatcher()
    svc = _svc(disp, on_backpressure="skip")
    svc.on_epoch_end(_epoch_end(0))
    svc.on_epoch_end(_epoch_end(1))  # gives up 0, 1 waits
    svc.on_train_step_end(OnTrainStepEnd(step=0, global_step=1, rank=0, world_size=1))
    assert disp.log == ["submit:0"], "a request started while the given-up eval still ran"
    disp.release(0)
    svc.on_train_step_end(OnTrainStepEnd(step=1, global_step=2, rank=0, world_size=1))
    assert disp.log == ["submit:0", "submit:1"]
    disp.release_all()
    svc.on_train_end(_train_end())
    assert _scored(svc) == [1]
    assert _skipped(svc) == [(0, "backpressure")]


def test_latest_is_the_default_and_skip_differs_from_it():
    decisions = {}
    for policy in (None, "latest", "skip"):
        disp = _HoldingDispatcher()
        svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=disp, adaptive=False, max_pending=1,
                        **({"on_backpressure": policy} if policy else {}))
        for e in range(3):
            svc.on_epoch_end(_epoch_end(e))
        disp.release_all()
        svc.on_train_end(_train_end())
        decisions[policy] = svc.decisions
        assert _scored(svc)[-1] == 2  # every policy keeps the newest
    assert decisions[None] == decisions["latest"]
    assert decisions["skip"] != decisions["latest"]


def test_latest_is_the_default_in_step_mode():
    disp = _HoldingDispatcher()
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=disp, every_steps=1, max_pending=1)
    svc.on_train_begin(OnTrainBegin(model={"w": 0}, optimizer="o", train_loader=None, rank=0, world_size=1))
    for s in range(1, 5):
        svc.on_train_step_end(OnTrainStepEnd(step=s, global_step=s, rank=0, world_size=1))
    disp.release_all()
    svc.on_train_end(_train_end())
    assert [r["global_step"] for r in svc.history if not r.get("skipped")] == [1, 4]
    assert [(r["global_step"], r["reason"]) for r in svc.history if r.get("skipped")] == \
        [(2, "superseded"), (3, "superseded")]


def test_queue_scores_every_request_in_order_without_blocking_the_trainer():
    disp = _HoldingDispatcher()
    svc = _svc(disp, on_backpressure="queue", max_queued=8)
    for e in range(4):
        svc.on_epoch_end(_epoch_end(e))
    assert not any(f.waited for f in disp.futures), "the trainer waited on a running eval"
    assert disp.log == ["submit:0"]
    disp.release(0)
    svc.on_epoch_end(_epoch_end(4))  # slot free: the oldest waiting (1) starts, 2..4 still queue
    assert disp.log == ["submit:0", "submit:1"]
    disp.release_all()
    svc.on_train_end(_train_end())
    assert _scored(svc) == [0, 1, 2, 3, 4]
    assert _skipped(svc) == []


def test_queue_bound_supersedes_the_oldest_waiting_request():
    disp = _HoldingDispatcher()
    svc = _svc(disp, on_backpressure="queue", max_queued=2)
    for e in range(5):  # 0 runs; 1, 2 queue; 3 and 4 each push out the oldest waiting
        svc.on_epoch_end(_epoch_end(e))
    assert _skipped(svc) == [(1, "superseded"), (2, "superseded")]
    disp.release_all()
    svc.on_train_end(_train_end())
    assert _scored(svc) == [0, 3, 4]


def test_block_waits_for_the_oldest_running_eval():
    disp = _HoldingDispatcher()
    svc = _svc(disp, on_backpressure="block")
    svc.on_epoch_end(_epoch_end(0))
    disp.release(0)  # released before it is waited on, so the block below returns
    svc.on_epoch_end(_epoch_end(1))
    assert disp.log == ["submit:0", "submit:1"]
    disp.release_all()
    svc.on_train_end(_train_end())
    assert _scored(svc) == [0, 1]
    assert _skipped(svc) == []


def test_block_waits_before_submitting_the_next():
    disp = _HoldingDispatcher()
    svc = _svc(disp, on_backpressure="block")
    svc.on_epoch_end(_epoch_end(0))
    t = threading.Thread(target=svc.on_epoch_end, args=(_epoch_end(1),), daemon=True)
    t.start()
    # The order is the assertion: epoch 1's submit comes only after the wait on epoch 0's eval ends.
    while "wait:0" not in disp.log and t.is_alive():
        t.join(timeout=0.01)
    disp.release(0)
    t.join(timeout=10.0)
    assert not t.is_alive()
    assert disp.log == ["submit:0", "wait:0", "submit:1"]
    disp.release_all()
    svc.on_train_end(_train_end())


class _Model:
    def __init__(self) -> None:
        self.w = 0

    def state_dict(self) -> dict[str, Any]:
        return {"w": self.w}


def _score_weights(epoch: int, payload: Any, snapshot: Any = None) -> dict[str, Any]:
    return {"w": snapshot["state_dict"]["w"], "version": snapshot["version"]}


def test_a_waiting_request_scores_the_weights_it_was_made_for():
    """Training changes the model while the request waits: it still scores the weights of its own epoch, and it
    takes a snapshot version only when it starts."""
    disp = _HoldingDispatcher()
    svc = AsyncEval(eval_fn=_score_weights, eval_payload=None, dispatcher=disp, adaptive=False, max_pending=1)
    rt = SakuraRuntime()
    rt.install(svc)
    model = _Model()
    for e in range(3):  # 0 runs; 1 waits, then 2 supersedes it
        model.w = e
        rt.dispatch(OnEpochEnd(epoch=e, model=model, optimizer="o", global_step=e, rank=0, world_size=1))
    model.w = 99  # training goes on
    assert [s["epoch"] for s in svc.in_flight_snapshots()] == [0]  # a waiting request is not pinned yet
    disp.release(0)
    rt.dispatch(OnTrainStepEnd(step=0, global_step=3, rank=0, world_size=1))  # a slot frees: 2 starts
    assert [s["epoch"] for s in svc.in_flight_snapshots()] == [2]
    disp.release_all()
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    scored = [(r["epoch"], r["w"], r["version"]) for r in svc.history if not r.get("skipped")]
    assert scored == [(0, 0, 1), (2, 2, 2)]  # superseded epoch 1 used no version


def test_unpinned_until_started_and_released_at_train_end():
    disp = _HoldingDispatcher()
    svc = _svc(disp)
    svc.on_epoch_end(_epoch_end(0))
    svc.on_epoch_end(_epoch_end(1))
    assert [s["epoch"] for s in svc.in_flight_snapshots()] == [0]
    disp.release_all()
    svc.on_train_end(_train_end())
    assert svc.in_flight_snapshots() == []
    assert _scored(svc) == [0, 1]


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError):
        _svc(_HoldingDispatcher(), on_backpressure="drop")  # type: ignore[arg-type]


def test_latest_with_a_thread_dispatcher_scores_the_newest_step():
    """A real worker thread, a slow eval: steps keep coming while it runs, and the next eval to start scores the
    newest step, not the oldest waiting one. The eval waits for the test, so the order is fixed: no timing."""
    gate = threading.Event()
    started: list[int] = []

    def slow(epoch: int, payload: Any, snapshot: Any = None) -> dict[str, Any]:
        started.append(snapshot["step"])
        if snapshot["step"] == 1:
            assert gate.wait(timeout=10.0)
        return {"val_loss": float(snapshot["step"])}

    dispatcher = ThreadDispatcher(max_workers=1)
    svc = AsyncEval(eval_fn=slow, eval_payload=None, dispatcher=dispatcher, every_steps=1, max_pending=1)
    rt = SakuraRuntime()
    rt.install(svc)
    rt.dispatch(OnTrainBegin(model={"w": 0}, optimizer="o", train_loader=None, rank=0, world_size=1))
    for s in range(1, 6):  # step 1's eval holds the worker through step 5
        rt.dispatch(OnTrainStepEnd(step=s, global_step=s, rank=0, world_size=1))
    assert [r["global_step"] for r in svc.history] == [2, 3, 4]  # all superseded, none scored yet
    gate.set()
    rt.dispatch(OnTrainEnd(model={"w": 5}, history=[], rank=0, world_size=1))
    dispatcher.shutdown()
    assert started == [1, 5]
    assert [r["global_step"] for r in svc.history if not r.get("skipped")] == [1, 5]
