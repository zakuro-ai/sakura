"""AsyncEval step and time triggers: ``every_steps`` / ``every_seconds`` submit an eval at a step end.

Every test drives time with a fake clock and resolves evals in the test's own order: no sleeps, no wall-clock
thresholds.
"""
from __future__ import annotations

import threading
from typing import Any, Optional

import pytest

from sakura.dispatch import ThreadDispatcher
from sakura.dispatch.base import Dispatcher, Future, Result
from sakura.dispatch.in_thread import InThreadDispatcher
from sakura.events import (
    OnEpochBegin,
    OnEpochEnd,
    OnTrainBegin,
    OnTrainEnd,
    OnTrainStepBegin,
    OnTrainStepEnd,
)
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService
from sakura.services.async_eval import AsyncEval


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _Model:
    """A model whose weight is the number of steps it has trained: a snapshot shows which step it was taken at."""

    def __init__(self) -> None:
        self.w = 0

    def state_dict(self) -> dict[str, Any]:
        return {"w": self.w}


class _HeldFuture(Future):
    def __init__(self, value: Any) -> None:
        self._value = value
        self._event = threading.Event()

    def release(self) -> None:
        self._event.set()

    def result(self, timeout: Optional[float] = None) -> Result:
        if not self._event.wait(timeout):
            raise TimeoutError("held future not released")
        return Result(value=self._value)

    def done(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> bool:
        return False


class _HoldingDispatcher(Dispatcher):
    """Runs the callable eagerly, holds its future until the test releases it."""

    def __init__(self) -> None:
        self.submitted: list[tuple[Any, ...]] = []
        self.futures: list[_HeldFuture] = []

    def submit(self, callable, *args, timeout_ms=None, **kwargs):  # noqa: A002
        self.submitted.append(args)
        fut = _HeldFuture(callable(*args, **kwargs))
        self.futures.append(fut)
        return fut


def _score(epoch: int, payload: Any, snapshot: Any = None) -> dict[str, Any]:
    return {"w": snapshot["state_dict"]["w"] if snapshot is not None else None}


def _sync_score(model: Any, loader: Any) -> dict[str, Any]:
    return {"w": model.w}


class _Recorder(BaseService):
    name = "recorder"
    priority = 10

    def __init__(self) -> None:
        super().__init__()
        self.log: list[tuple[str, Any]] = []

    def on_train_step_end(self, event: OnTrainStepEnd) -> None:
        self.log.append(("step_end", event.global_step))

    def on_eval_result(self, event: Any) -> None:
        self.log.append(("eval_result", event.step))


def _train(rt: SakuraRuntime, model: _Model, *, epochs: int, steps_per_epoch: int,
           clock: Optional[_Clock] = None, dt: float = 0.0) -> None:
    rt.dispatch(OnTrainBegin(model=model, optimizer="o", train_loader=None, rank=0, world_size=1))
    for e in range(epochs):
        rt.dispatch(OnEpochBegin(epoch=e, rank=0, world_size=1))
        for b in range(steps_per_epoch):
            rt.dispatch(OnTrainStepBegin(model=model, batch=None, step=b, rank=0, world_size=1))
            model.w += 1
            if clock is not None:
                clock.t += dt
            rt.dispatch(OnTrainStepEnd(step=b, global_step=model.w, rank=0, world_size=1))
        rt.dispatch(OnEpochEnd(epoch=e, model=model, optimizer="o", global_step=model.w, rank=0, world_size=1))
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))


def _scored(svc: AsyncEval) -> list[tuple[int, Any, Any]]:
    return [(r["epoch"], r["global_step"], r.get("w")) for r in svc.history if not r.get("skipped")]


def test_every_steps_scores_the_snapshot_of_the_triggering_step():
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=InThreadDispatcher(), every_steps=3)
    rec = _Recorder()
    rt = SakuraRuntime()
    rt.install(svc)
    rt.install(rec)
    _train(rt, _Model(), epochs=2, steps_per_epoch=5)
    # Steps 3, 6, 9 (6 is in epoch 1); epoch ends submit nothing; each eval scored the weights of its step.
    assert _scored(svc) == [(0, 3, 3), (1, 6, 6), (1, 9, 9)]
    assert [s for kind, s in rec.log if kind == "eval_result"] == [3, 6, 9]


def test_every_steps_counts_optimizer_steps_not_step_ends():
    """With gradient accumulation several step ends carry one global_step: it triggers once."""
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=InThreadDispatcher(), every_steps=2)
    model = _Model()
    svc.on_train_begin(OnTrainBegin(model=model, optimizer="o", train_loader=None, rank=0, world_size=1))
    for micro in range(8):
        if micro % 2 == 1:
            model.w += 1
        svc.on_train_step_end(OnTrainStepEnd(step=micro, global_step=model.w, rank=0, world_size=1))
    svc.on_train_end(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    assert [r["global_step"] for r in svc.history] == [2, 4]


def test_every_seconds_uses_the_injected_clock():
    clock = _Clock()
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=InThreadDispatcher(),
                    every_seconds=10.0, clock=clock)
    rt = SakuraRuntime()
    rt.install(svc)
    _train(rt, _Model(), epochs=1, steps_per_epoch=12, clock=clock, dt=4.0)
    # 4 s per step: 12 s at step 3 (>= 10 s since train begin), then 12 s later at step 6, 9, 12.
    assert [r["global_step"] for r in svc.history] == [3, 6, 9, 12]


def test_steps_and_seconds_whichever_comes_first_and_both_reset():
    clock = _Clock()
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=InThreadDispatcher(),
                    every_steps=5, every_seconds=10.0, clock=clock)
    model = _Model()
    svc.on_train_begin(OnTrainBegin(model=model, optimizer="o", train_loader=None, rank=0, world_size=1))
    # Fast steps (1 s) until step 6, then slow ones (6 s).
    for dt in [1.0] * 6 + [6.0] * 4:
        model.w += 1
        clock.t += dt
        svc.on_train_step_end(OnTrainStepEnd(step=0, global_step=model.w, rank=0, world_size=1))
    svc.on_train_end(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    # Step 5 by the step count (5 s elapsed). Then 1 s (step 6) + 6 s (step 7) = 7 s, + 6 s at step 8 = 13 s:
    # the clock fires at step 8 (3 steps), and again at step 10 (12 s, 2 steps).
    assert [r["global_step"] for r in svc.history] == [5, 8, 10]


def test_without_step_or_time_trigger_step_ends_submit_nothing():
    disp = _HoldingDispatcher()
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=disp, adaptive=False, max_pending=8)
    rt = SakuraRuntime()
    rt.install(svc)
    model = _Model()
    rt.dispatch(OnTrainBegin(model=model, optimizer="o", train_loader=None, rank=0, world_size=1))
    for _ in range(20):
        model.w += 1
        rt.dispatch(OnTrainStepEnd(step=0, global_step=model.w, rank=0, world_size=1))
    assert disp.submitted == []
    assert svc.wants_snapshot()
    rt.dispatch(OnEpochEnd(epoch=0, model=model, optimizer="o", global_step=model.w, rank=0, world_size=1))
    assert len(disp.submitted) == 1


def test_step_mode_turns_the_gate_off_and_wants_no_epoch_snapshot():
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=InThreadDispatcher(),
                    sync_eval_fn=_sync_score, device_eval_fn=_sync_score, adaptive=True, every_steps=2)
    assert svc.mode == "async"
    assert not svc.wants_snapshot()
    rt = SakuraRuntime()
    rt.install(svc)
    _train(rt, _Model(), epochs=2, steps_per_epoch=2)
    # No sync eval of the live model at an epoch end: only the step-triggered async ones.
    assert [r["global_step"] for r in svc.history] == [2, 4]
    assert svc.mode == "async"


def test_epoch_mode_gate_is_unchanged_by_the_new_arguments():
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=InThreadDispatcher(),
                    sync_eval_fn=_sync_score, adaptive=True)
    assert svc.mode == "sync"


def test_step_triggered_snapshot_is_shared_through_the_runtime():
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=InThreadDispatcher(), every_steps=4)
    rt = SakuraRuntime()
    rt.install(svc)
    _train(rt, _Model(), epochs=1, steps_per_epoch=4)
    latest = rt.latest_snapshot
    assert latest is not None and latest.step == 4 and latest.epoch == 0


def test_nonzero_rank_never_triggers():
    disp = _HoldingDispatcher()
    svc = AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=disp, every_steps=1)
    for s in range(1, 5):
        svc.on_train_step_end(OnTrainStepEnd(step=s, global_step=s, rank=1, world_size=2))
    assert disp.submitted == []


@pytest.mark.parametrize("kw", [{"every_steps": 0}, {"every_steps": -1}, {"every_seconds": 0.0}])
def test_trigger_must_be_positive(kw):
    with pytest.raises(ValueError):
        AsyncEval(eval_fn=_score, eval_payload=None, dispatcher=InThreadDispatcher(), **kw)


def test_step_triggered_eval_overlaps_the_following_steps():
    """A step-triggered eval runs on the dispatcher while training goes on: its result arrives at a later poll
    point, after the step that triggered it. Checked by the order of events, not by time: the eval waits until
    the test has run two more steps, so a step end that ran the eval inline would wait in vain."""
    trained_on = threading.Event()
    overlapped: list[bool] = []

    def slow_score(epoch: int, payload: Any, snapshot: Any = None) -> dict[str, Any]:
        overlapped.append(trained_on.wait(timeout=10.0))
        return {"w": snapshot["state_dict"]["w"]}

    dispatcher = ThreadDispatcher(max_workers=1)
    svc = AsyncEval(eval_fn=slow_score, eval_payload=None, dispatcher=dispatcher, every_steps=2)
    rec = _Recorder()
    rt = SakuraRuntime()
    rt.install(svc)
    rt.install(rec)
    model = _Model()
    rt.dispatch(OnTrainBegin(model=model, optimizer="o", train_loader=None, rank=0, world_size=1))
    for _ in range(2):
        model.w += 1
        rt.dispatch(OnTrainStepEnd(step=0, global_step=model.w, rank=0, world_size=1))
    model.w += 1  # step 3 trains while step 2's eval is in flight
    rt.dispatch(OnTrainStepEnd(step=0, global_step=model.w, rank=0, world_size=1))
    assert svc.history == [], "the step-2 eval finished before training went on"
    trained_on.set()
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    dispatcher.shutdown()

    assert overlapped == [True]
    assert _scored(svc) == [(0, 2, 2)]  # the weights of step 2, not the step-3 weights the model held after
    first_result = rec.log.index(("eval_result", 2))
    assert rec.log.index(("step_end", 3)) < first_result
