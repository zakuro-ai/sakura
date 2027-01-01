"""Eval lag in steps and the eval duty cycle: on ``OnEvalResult``, in ``AsyncEval.eval_stats`` and in Telemetry.

Time is a fake clock the training steps and the eval advance; evals resolve when the test releases them.
"""
from __future__ import annotations

from typing import Any

import pytest

from sakura.dispatch import InThreadDispatcher
from sakura.events import OnEvalResult, OnTrainBegin, OnTrainEnd, OnTrainStepEnd
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService
from sakura.services.async_eval import AsyncEval
from sakura.services.telemetry import Telemetry, percentile, summarize_eval
from tests.services.test_async_eval_backpressure import _HoldingDispatcher


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _Results(BaseService):
    name = "results"
    priority = 10

    def __init__(self) -> None:
        super().__init__()
        self.events: list[OnEvalResult] = []

    def on_eval_result(self, event: OnEvalResult) -> None:
        self.events.append(event)


def _begin(rt: SakuraRuntime) -> None:
    rt.dispatch(OnTrainBegin(model={"w": 0}, optimizer="o", train_loader=None, rank=0, world_size=1))


def _step(rt: SakuraRuntime, s: int) -> None:
    rt.dispatch(OnTrainStepEnd(step=s, global_step=s, rank=0, world_size=1))


def _end(rt: SakuraRuntime) -> None:
    rt.dispatch(OnTrainEnd(model={"w": 0}, history=[], rank=0, world_size=1))


def test_lag_steps_is_the_training_step_at_dispatch_minus_the_scored_step():
    rt = SakuraRuntime()
    disp = _HoldingDispatcher()
    svc = AsyncEval(eval_fn=lambda e, p: {"m": 1.0}, eval_payload=None, dispatcher=disp, every_steps=10,
                    max_pending=1)
    seen = _Results()
    rt.install(svc)
    rt.install(seen)
    _begin(rt)
    for s in range(1, 14):  # the eval of step 10 runs through steps 11..13
        _step(rt, s)
    assert seen.events == []
    disp.release(0)
    _step(rt, 14)  # the poll point that dispatches it
    assert [(e.step, e.lag_steps) for e in seen.events] == [(10, 4)]
    disp.release_all()
    _end(rt)
    assert svc.eval_stats["lag_steps_median"] == 4.0


def test_eval_stats_duty_cycle_and_lag_on_a_fake_clock():
    clock = _Clock()

    def score(epoch: int, payload: Any) -> dict[str, Any]:
        clock.t += 2.0  # each eval keeps the evaluator busy 2 s
        return {"m": 1.0}

    rt = SakuraRuntime()
    svc = AsyncEval(eval_fn=score, eval_payload=None, dispatcher=InThreadDispatcher(), every_steps=5,
                    clock=clock)
    seen = _Results()
    rt.install(svc)
    rt.install(seen)
    _begin(rt)
    for s in range(1, 21):
        clock.t += 1.0  # one training step: 1 s
        _step(rt, s)
    _end(rt)
    # evals of steps 5, 10, 15 are dispatched at the next step end (lag 1); the one of step 20 at train end (lag 0)
    assert [(e.step, e.lag_steps) for e in seen.events] == [(5, 1), (10, 1), (15, 1), (20, 0)]
    assert [e.eval_busy_s for e in seen.events] == [2.0, 2.0, 2.0, 2.0]
    stats = svc.eval_stats
    assert stats["busy_s"] == 8.0 and stats["wall_s"] == 28.0
    assert stats["duty_cycle"] == pytest.approx(8.0 / 28.0)
    assert stats["lag_steps_median"] == 1.0 and stats["lag_steps_p95"] == 1.0


def test_refused_and_given_up_evals_count_as_busy():
    clock = _Clock()
    disp = _HoldingDispatcher()

    def score(epoch: int, payload: Any) -> dict[str, Any]:
        clock.t += 1.0
        return {"m": 1.0}

    svc = AsyncEval(eval_fn=score, eval_payload=None, dispatcher=disp, every_steps=1, max_pending=1,
                    on_backpressure="skip", clock=clock)
    svc.on_train_begin(OnTrainBegin(model={"w": 0}, optimizer="o", train_loader=None, rank=0, world_size=1))
    svc.on_train_step_end(OnTrainStepEnd(step=1, global_step=1, rank=0, world_size=1))
    svc.on_train_step_end(OnTrainStepEnd(step=2, global_step=2, rank=0, world_size=1))  # gives up step 1
    disp.release_all()
    svc.on_train_end(OnTrainEnd(model={"w": 0}, history=[], rank=0, world_size=1))
    assert [(r["global_step"], r.get("reason")) for r in svc.history] == [(1, "backpressure"), (2, None)]
    assert svc.eval_stats["busy_s"] == 2.0  # the given-up eval of step 1 ran too


def test_telemetry_exports_lag_and_duty_cycle():
    clock = _Clock()
    sink: list[dict[str, Any]] = []
    rt = SakuraRuntime()
    rt.install(Telemetry(output=sink.append, clock=clock))
    _begin(rt)
    clock.t = 4.0
    rt.dispatch(OnEvalResult(snapshot_version=1, step=10, epoch=0, lag_steps=2, eval_busy_s=1.0,
                             rank=0, world_size=1))
    clock.t = 10.0
    rt.dispatch(OnEvalResult(snapshot_version=2, step=20, epoch=0, lag_steps=6, eval_busy_s=1.0,
                             rank=0, world_size=1))
    _end(rt)
    clock.t = 99.0  # after train end the wall time no longer grows
    first, last = sink[1]["eval"], sink[-1]["eval"]
    assert first["lag_steps_median"] == 2.0 and first["duty_cycle"] == pytest.approx(1.0 / 4.0)
    assert sink[-1]["event"] == "OnTrainEnd"
    assert last["lag_steps_median"] == 4.0 and last["lag_steps_p95"] == 6.0
    assert last["duty_cycle"] == pytest.approx(2.0 / 10.0)
    assert rt.find("telemetry").eval_stats == last  # type: ignore[union-attr]
    assert sink[1]["payload"]["lag_steps"] == 2


def test_telemetry_and_async_eval_agree_on_the_lag():
    clock = _Clock()
    rt = SakuraRuntime()
    svc = AsyncEval(eval_fn=lambda e, p: {"m": 1.0}, eval_payload=None, dispatcher=InThreadDispatcher(),
                    every_steps=3, clock=clock)
    tel = Telemetry(output=lambda r: None, clock=clock)
    rt.install(svc)
    rt.install(tel)
    _begin(rt)
    for s in range(1, 13):
        clock.t += 1.0
        _step(rt, s)
    _end(rt)
    a, t = svc.eval_stats, tel.eval_stats
    assert a["evals"] == t["evals"] == 4
    assert (a["lag_steps_median"], a["lag_steps_p95"]) == (t["lag_steps_median"], t["lag_steps_p95"])


def test_percentile_and_summary():
    assert percentile([], 95) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile(list(range(1, 101)), 95) == 95.0
    assert percentile([1, 2, 3, 4], 50) == 2.0
    s = summarize_eval([1.0, 3.0], busy_s=1.0, wall_s=0.0)
    assert s["duty_cycle"] is None and s["lag_steps_median"] == 2.0
