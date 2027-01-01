"""AsyncEval(target_duty_cycle=D): the eval interval follows the measured eval and step times.

Time is a fake clock. The fake dispatcher runs each eval at submit and then puts the clock back, so the eval takes
evaluator time but no training time, as an eval running beside the trainer does.
"""
from __future__ import annotations

from typing import Any, Optional

import pytest

from sakura.dispatch.base import Dispatcher, Future, Result
from sakura.events import OnTrainBegin, OnTrainEnd, OnTrainStepEnd
from sakura.services.async_eval import AsyncEval


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _Done(Future):
    def __init__(self, value: Any, wait_s: float = 0.0, clock: Optional[_Clock] = None) -> None:
        self._value, self._wait_s, self._clock = value, wait_s, clock

    def result(self, timeout: Optional[float] = None) -> Result:
        if self._wait_s and self._clock is not None:  # a wait the caller pays once
            self._clock.t += self._wait_s
            self._wait_s = 0.0
        return Result(value=self._value)

    def done(self) -> bool:
        return self._wait_s == 0.0

    def cancel(self) -> bool:
        return False


class _BesideDispatcher(Dispatcher):
    """Runs the eval at submit, then rewinds the clock: evaluator time, not training time."""

    def __init__(self, clock: _Clock, wait_s: float = 0.0) -> None:
        self.clock, self.wait_s = clock, wait_s
        self.steps: list[Optional[int]] = []

    def submit(self, callable, *args, timeout_ms=None, **kwargs):  # noqa: A002
        t0 = self.clock.t
        value = callable(*args, **kwargs)
        self.clock.t = t0
        self.steps.append(args[1]["step"] if args[1] is not None else None)
        return _Done(value, self.wait_s, self.clock)


class _Run:
    def __init__(self, *, eval_s: float, step_s: float = 0.1, wait_s: float = 0.0, **kw: Any) -> None:
        self.clock = _Clock()
        self.eval_s, self.step_s = eval_s, step_s
        self.disp = _BesideDispatcher(self.clock, wait_s)
        kw.setdefault("every_steps", 1)
        kw.setdefault("target_duty_cycle", 0.2)
        self.svc = AsyncEval(eval_fn=self._score, eval_payload=None, dispatcher=self.disp, clock=self.clock,
                             max_pending=1, **kw)
        self.svc.on_train_begin(OnTrainBegin(model={"w": 0}, optimizer="o", train_loader=None, rank=0,
                                             world_size=1))
        self.step = 0

    def _score(self, epoch: int, payload: Any) -> dict[str, Any]:
        self.clock.t += self.eval_s
        return {"m": 1.0}

    def steps(self, n: int) -> None:
        for _ in range(n):
            self.step += 1
            self.clock.t += self.step_s
            self.svc.on_train_step_end(OnTrainStepEnd(step=self.step, global_step=self.step, rank=0, world_size=1))

    def end(self) -> None:
        self.svc.on_train_end(OnTrainEnd(model={"w": 0}, history=[], rank=0, world_size=1))


def _interval_decisions(svc: AsyncEval) -> list[str]:
    return [d for _e, d in svc.decisions if d.startswith("every_steps=")]


def test_interval_grows_until_the_duty_cycle_meets_the_target():
    run = _Run(eval_s=1.0, step_s=0.1, target_duty_cycle=0.2)
    run.steps(200)
    run.end()
    # 1 s of eval per 0.1 s step at 20% duty: one eval every 50 steps
    assert _interval_decisions(run.svc) == ["every_steps=50"]
    assert run.disp.steps == [1, 51, 101, 151]
    stats = run.svc.eval_stats
    assert stats["every_steps"] == 50
    assert stats["duty_cycle"] == pytest.approx(4 * 1.0 / 20.0)
    assert stats["duty_cycle"] <= 0.2 + 1e-9
    change = run.svc.interval_changes[0]
    assert (change["from"], change["to"]) == (1, 50)
    assert change["eval_s"] == 1.0 and change["step_s"] == pytest.approx(0.1)
    assert change["predicted_duty"] == pytest.approx(0.2)


def test_interval_follows_a_change_in_eval_cost():
    run = _Run(eval_s=1.0, step_s=0.1, target_duty_cycle=0.2, window=1)
    run.steps(60)          # settles at 50
    run.eval_s = 2.0
    run.steps(150)         # the eval doubles in cost: the interval doubles
    run.eval_s = 0.5
    run.steps(200)
    assert _interval_decisions(run.svc) == ["every_steps=50", "every_steps=100", "every_steps=25"]
    assert [(c["from"], c["to"]) for c in run.svc.interval_changes] == [(1, 50), (50, 100), (100, 25)]


def test_interval_stays_within_bounds():
    run = _Run(eval_s=1.0, step_s=0.1, target_duty_cycle=0.2, max_every_steps=10)
    run.steps(30)
    assert run.svc.eval_stats["every_steps"] == 10
    cheap = _Run(eval_s=0.001, step_s=0.1, every_steps=50, target_duty_cycle=0.2, min_every_steps=5)
    cheap.steps(60)
    assert cheap.svc.eval_stats["every_steps"] == 5
    assert _interval_decisions(cheap.svc) == ["every_steps=5"]


def test_no_target_keeps_the_interval():
    run = _Run(eval_s=1.0, step_s=0.1, target_duty_cycle=None, every_steps=4)
    run.steps(20)
    assert run.disp.steps == [4, 8, 12, 16, 20]
    assert _interval_decisions(run.svc) == [] and run.svc.interval_changes == []


def test_trainer_is_not_blocked_by_streaming_eval_and_a_wait_is_counted():
    run = _Run(eval_s=1.0, step_s=0.1, target_duty_cycle=0.2)
    run.steps(200)
    run.end()
    assert run.svc.eval_stats["trainer_blocked_s"] == 0.0
    # `block`: the trainer waits on the running eval, and that wait is counted
    blocked = _Run(eval_s=1.0, step_s=0.1, wait_s=3.0, target_duty_cycle=None, every_steps=1,
                   on_backpressure="block")
    blocked.steps(2)
    assert blocked.svc.eval_stats["trainer_blocked_s"] == pytest.approx(3.0)


@pytest.mark.parametrize("kw, match", [
    ({"target_duty_cycle": 0.0, "every_steps": 5}, "target_duty_cycle"),
    ({"target_duty_cycle": 1.5, "every_steps": 5}, "target_duty_cycle"),
    ({"target_duty_cycle": 0.2}, "every_steps"),
    ({"target_duty_cycle": 0.2, "every_steps": 5, "min_every_steps": 0}, "min_every_steps"),
    ({"target_duty_cycle": 0.2, "every_steps": 5, "min_every_steps": 8, "max_every_steps": 4}, "max_every_steps"),
])
def test_bad_arguments_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        AsyncEval(eval_fn=lambda e, p: {}, eval_payload=None, dispatcher=_BesideDispatcher(_Clock()), **kw)


def test_steer_interval_guards_non_finite_busy_and_step_times():
    """Non-finite busy_s or step_s must never crash math.ceil() or poison _busy_s."""
    run = _Run(eval_s=1.0, step_s=0.1, target_duty_cycle=0.2)
    run.steps(2)
    before = run.svc._every_steps
    # Inject non-finite busy_s directly into _record_metrics / _steer_interval.
    run.svc._record_metrics(0, {"m": 1.0}, busy_s=float("nan"))
    run.svc._record_metrics(0, {"m": 1.0}, busy_s=float("inf"))
    run.svc._steer_interval(0, float("nan"))
    run.svc._steer_interval(0, float("inf"))
    assert run.svc._every_steps == before
    assert run.svc._busy_s >= 0.0 and run.svc._busy_s == run.svc._busy_s
    # Inject a non-finite step time into the deque to ensure median guard protects ceil().
    run.svc._recent_step_s.clear()
    run.svc._recent_step_s.append(float("nan"))
    run.svc._steer_interval(0, 1.0)
    run.svc._recent_step_s.clear()
    run.svc._recent_step_s.append(float("inf"))
    run.svc._steer_interval(0, 1.0)
    assert run.svc._every_steps == before
