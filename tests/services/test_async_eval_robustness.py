"""AsyncEval when its eval worker dies or stops answering (#248): resend, coverage gaps, bounded drain."""
from __future__ import annotations

import threading
import time
from typing import Any, Optional

import pytest

from sakura.controllers import Controller
from sakura.dispatch.base import Dispatcher, Future, Result, WorkerLostError
from sakura.events import OnEpochEnd, OnTrainEnd
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService
from sakura.services.async_eval import AsyncEval


class _Fut(Future):
    """Resolves when the test says so: with the eval's value, or lost (the worker died)."""

    def __init__(self, value: Any) -> None:
        self._value = value
        self._lost = False
        self._event = threading.Event()

    def resolve(self) -> None:
        self._event.set()

    def lose(self) -> None:
        self._lost = True
        self._event.set()

    def result(self, timeout: Optional[float] = None) -> Result:
        if not self._event.wait(timeout):
            raise TimeoutError("not resolved")
        if self._lost:
            raise WorkerLostError("worker died")
        return Result(value=self._value)

    def done(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> bool:
        return False


class _Disp(Dispatcher):
    """Each submit takes the next scripted outcome: ``"lost"`` or ``"ok"`` at once, else held for the test."""

    def __init__(self, *script: str) -> None:
        self.script = list(script)
        self.futures: list[_Fut] = []
        self.scored: list[Any] = []  # the snapshot version each submit scores

    def submit(self, callable, *args, timeout_ms=None, **kwargs):  # noqa: A002
        self.scored.append(args[1]["version"])
        fut = _Fut(callable(*args, **kwargs))
        outcome = self.script.pop(0) if self.script else "held"
        if outcome == "lost":
            fut.lose()
        elif outcome == "ok":
            fut.resolve()
        self.futures.append(fut)
        return fut


def _eval_fn(epoch: int, payload: Any) -> dict[str, Any]:
    return {"val_loss": 1.0 / (epoch + 1)}


def _epoch_end(epoch: int) -> OnEpochEnd:
    return OnEpochEnd(epoch=epoch, model={"w": epoch}, optimizer="o", metrics={}, rank=0, world_size=1,
                      global_step=10 * (epoch + 1))


def _train_end() -> OnTrainEnd:
    return OnTrainEnd(model="m", history=[], rank=0, world_size=1)


def _svc(disp: _Disp, **kw: Any) -> AsyncEval:
    return AsyncEval(eval_fn=_eval_fn, eval_payload=None, dispatcher=disp, adaptive=False, **kw)


def test_a_lost_eval_is_resent_once_and_scored():
    disp = _Disp()
    svc = _svc(disp)
    svc.on_epoch_end(_epoch_end(0))
    disp.futures[0].lose()
    svc.on_epoch_end(_epoch_end(1))  # the poll point notices the loss before submitting epoch 1
    assert disp.scored[:2] == [1, 1], "the lost snapshot was not resent"
    for f in disp.futures:
        f.resolve()
    svc.on_train_end(_train_end())
    assert svc.coverage_gaps == []
    assert sorted(r["epoch"] for r in svc.history if not r.get("skipped")) == [0, 1]
    assert (0, "resend") in svc.decisions


def test_an_eval_lost_again_after_its_resend_is_a_gap():
    disp = _Disp("lost", "lost")
    svc = _svc(disp, max_resends=1)
    svc.on_epoch_end(_epoch_end(0))
    svc.on_train_end(_train_end())  # drains: the eval is lost, resent once, and lost again
    assert disp.scored == [1, 1]
    assert [(g["epoch"], g["snapshot_version"], g["reason"]) for g in svc.coverage_gaps] == \
        [(0, 1, "WorkerLostError")]


def test_a_lost_eval_with_a_newer_one_in_flight_is_a_gap_not_a_resend():
    disp = _Disp()
    svc = _svc(disp, max_pending=4)
    svc.on_epoch_end(_epoch_end(0))
    svc.on_epoch_end(_epoch_end(1))  # epoch 1's eval is in flight
    disp.futures[0].lose()
    disp.futures[1].resolve()
    svc.on_train_end(_train_end())
    assert disp.scored == [1, 2], "the stale snapshot was resent although newer weights were being scored"
    assert [(g["epoch"], g["step"]) for g in svc.coverage_gaps] == [(0, 10)]


def test_a_lost_eval_resends_the_latest_published_snapshot():
    disp = _Disp("lost", "ok")
    svc = _svc(disp)
    rt = SakuraRuntime()
    rt.install(svc)
    rt.dispatch(_epoch_end(0))
    rt.snapshot({"w": 99}, step=15, epoch=0)  # newer weights published, not submitted yet
    rt.dispatch(_train_end())
    assert disp.scored == [1, 2], "the resend did not carry the latest snapshot"
    assert [g["snapshot_version"] for g in svc.coverage_gaps] == [1]


def test_the_train_end_drain_is_bounded_and_records_the_unanswered_evals():
    disp = _Disp()
    svc = _svc(disp, max_pending=2, drain_timeout_s=0.3)
    svc.on_epoch_end(_epoch_end(0))
    svc.on_epoch_end(_epoch_end(1))
    disp.futures[1].resolve()  # only the newest answers
    t0 = time.monotonic()
    svc.on_train_end(_train_end())
    assert time.monotonic() - t0 < 2.0
    assert [(g["epoch"], g["reason"]) for g in svc.coverage_gaps] == [(0, "drain_timeout")]
    assert [r["epoch"] for r in svc.history if not r.get("skipped")] == [1]


def test_drain_timeout_must_not_be_negative():
    with pytest.raises(ValueError, match="drain_timeout_s"):
        _svc(_Disp(), drain_timeout_s=-1)


# ------------------------------------------------- heartbeat and degraded modes


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _Seen(BaseService):
    name = "seen"
    priority = 95

    def __init__(self) -> None:
        super().__init__()
        self.events: list[Any] = []

    def on_eval_degraded(self, event):
        self.events.append(("degraded", event.degraded, event.reason))

    def on_eval_result(self, event):
        self.events.append(("result", event.step))


class _Never(Controller):
    """Records every result it would act on."""
    name = "never"

    def __init__(self) -> None:
        super().__init__(metric="val_loss")
        self.acted_on: list[Any] = []

    def decide(self, event, value):
        self.acted_on.append(event.step)
        return None


def test_an_eval_past_eval_timeout_is_a_gap_and_keeps_its_slot():
    clock = _Clock()
    disp = _Disp()
    svc = _svc(disp, max_pending=1, eval_timeout_s=5.0, clock=clock)
    svc.on_epoch_end(_epoch_end(0))
    clock.t = 6.0
    svc.on_epoch_end(_epoch_end(1))  # the poll point finds epoch 0's eval unanswered for 6 s
    assert [(g["epoch"], g["reason"]) for g in svc.coverage_gaps] == [(0, "eval_timeout")]
    assert svc.degraded == "eval_timeout"
    assert disp.scored == [1], "nothing may be sent behind the hung eval while it holds the only slot"
    assert (1, "waiting") in svc.decisions


def test_sync_mode_scores_every_later_eval_on_the_training_thread():
    disp = _Disp("lost")
    svc = _svc(disp, on_eval_lost="sync")
    svc.on_epoch_end(_epoch_end(0))
    svc.on_epoch_end(_epoch_end(1))  # loss noticed: the resend and epoch 1 are scored inline
    svc.on_epoch_end(_epoch_end(2))
    svc.on_train_end(_train_end())
    assert disp.scored == [1], "the dispatcher was used after the evaluator was lost"
    assert [d for d in svc.decisions if d[1] == "degraded-sync"] == [(0, "degraded-sync"), (1, "degraded-sync"),
                                                                      (2, "degraded-sync")]
    assert svc.coverage_gaps == [] and svc.degraded == "WorkerLostError"


def test_pause_controllers_ignores_results_until_fresh_weights_are_scored():
    disp = _Disp("lost", "held", "held")
    svc = _svc(disp, max_pending=4, on_eval_lost="pause_controllers")
    seen, ctl = _Seen(), _Never()
    rt = SakuraRuntime()
    for s in (svc, seen, ctl):
        rt.install(s)
    rt.dispatch(_epoch_end(0))   # step 10, lost
    rt.dispatch(_epoch_end(1))   # step 20: loss noticed, step-10 weights resent, step-20 weights submitted
    assert ctl.paused
    disp.futures[1].resolve()
    disp.futures[2].resolve()
    rt.dispatch(_train_end())
    assert seen.events == [("degraded", True, "WorkerLostError"), ("result", 10),
                           ("degraded", False, "recovered"), ("result", 20)]
    assert ctl.paused_results == 1 and ctl.acted_on == [20] and not ctl.paused


def test_continue_mode_does_not_pause_controllers():
    disp = _Disp("lost", "ok")
    svc = _svc(disp)
    ctl = _Never()
    rt = SakuraRuntime()
    rt.install(svc)
    rt.install(ctl)
    rt.dispatch(_epoch_end(0))
    rt.dispatch(_train_end())
    assert ctl.acted_on == [10] and ctl.paused_results == 0


@pytest.mark.parametrize("kw, match", [
    ({"eval_timeout_s": 0}, "eval_timeout_s"),
    ({"eval_timeout_s": float("nan")}, "eval_timeout_s"),
    ({"eval_timeout_s": float("inf")}, "eval_timeout_s"),
    ({"drain_timeout_s": float("nan")}, "drain_timeout_s"),
    ({"drain_timeout_s": float("inf")}, "drain_timeout_s"),
    ({"every_seconds": float("nan")}, "every_seconds"),
    ({"every_seconds": float("inf")}, "every_seconds"),
    ({"on_eval_lost": "retry"}, "on_eval_lost"),
])
def test_bad_robustness_arguments_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        _svc(_Disp(), **kw)


def test_eval_lost_past_drain_deadline_does_not_resend_newer_snapshot():
    """Even when a newer snapshot exists in the runtime, an eval lost after the
    train-end drain deadline has expired must NOT trigger another resend."""
    disp = _Disp("lost", "ok")
    svc = _svc(disp, drain_timeout_s=0.0)
    rt = SakuraRuntime()
    rt.install(svc)
    rt.dispatch(_epoch_end(0))
    rt.snapshot({"w": 99}, step=15, epoch=0)  # newer snapshot exists
    # Force an already-expired drain deadline before draining.
    svc._drain_deadline = time.monotonic() - 1.0
    svc._eval_lost(0, 10, rt.snapshot_state(1) or {"version": 1, "step": 10, "epoch": 0, "state_dict": {}})
    assert disp.scored == [1], "must not resend newer snapshot past drain deadline"
    assert [(g["epoch"], g["reason"]) for g in svc.coverage_gaps] == [(0, "WorkerLostError")]
