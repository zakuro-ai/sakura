"""Chaos suite for reactive training (#248): the eval loop on a real ProcessDispatcher while its worker is
killed mid-eval, and while the evaluator runs 10x slower. Every wait is bounded, so a regression fails the test
instead of hanging the run."""
from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest
import torch

from sakura.controllers import Controller
from sakura.dispatch import ProcessDispatcher
from sakura.events import OnEpochEnd, OnTrainEnd
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService
from sakura.services.async_eval import AsyncEval

EPOCH_S = 0.3   # one "training epoch" on the training thread
EVAL_S = 0.25   # one eval at normal speed


def _eval(epoch: int, payload: dict[str, Any], snapshot: Any = None) -> dict[str, Any]:
    """Sleeps EVAL_S times the factor in the flag file (read per eval, so the test can slow the evaluator)."""
    marker = payload.get("entered")
    if marker and epoch == payload.get("entered_epoch") and not Path(marker).exists():
        Path(marker).write_text(str(os.getpid()))
    factor = float(Path(payload["flag"]).read_text() or "1")
    time.sleep(EVAL_S * factor)
    return {"val_loss": 1.0 / (1 + float(snapshot["state_dict"]["w"].sum()))}


def _bounded(fn: Callable[[], Any], timeout: float) -> None:
    """Run ``fn`` on a daemon thread; fail (not hang) when it is still running after ``timeout`` seconds."""
    err: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the test thread
            err.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), f"still running after {timeout} s"
    if err:
        raise err[0]


def _epoch_end(epoch: int) -> OnEpochEnd:
    return OnEpochEnd(epoch=epoch, model={"w": torch.full((4,), float(epoch))}, optimizer="o", metrics={},
                      rank=0, world_size=1, global_step=10 * (epoch + 1))


def _train_end() -> OnTrainEnd:
    return OnTrainEnd(model="m", history=[], rank=0, world_size=1)


class _Events(BaseService):
    name = "chaos_events"
    priority = 95

    def __init__(self) -> None:
        super().__init__()
        self.degraded: list[tuple[bool, str]] = []

    def on_eval_degraded(self, event):
        self.degraded.append((event.degraded, event.reason))


class _Recorder(Controller):
    name = "chaos_controller"

    def __init__(self) -> None:
        super().__init__(metric="val_loss")
        self.acted_on: list[Any] = []

    def decide(self, event, value):
        self.acted_on.append(event.step)
        return None


@pytest.fixture
def flag(tmp_path):
    f = tmp_path / "factor"
    f.write_text("1")
    return f


@pytest.fixture
def disp():
    d = ProcessDispatcher(restart_backoff_s=0.1)
    d.wait_ready(120)
    yield d
    d.shutdown(timeout_s=5)


def _accounted(svc: AsyncEval, epochs: int) -> None:
    """Every epoch's eval was scored, superseded by a newer one, or recorded as a coverage gap."""
    seen = {r["epoch"] for r in svc.history}
    assert seen == set(range(epochs)), f"epochs with no record: {set(range(epochs)) - seen}"


def test_killing_the_eval_worker_mid_eval_loses_nothing_silently(disp, flag, tmp_path):
    entered = tmp_path / "entered"
    flag.write_text("4")  # hold epoch 0 in the worker (~1 s) until SIGKILL lands
    svc = AsyncEval(eval_fn=_eval, eval_payload={"flag": str(flag), "entered": str(entered), "entered_epoch": 0},
                    dispatcher=disp, adaptive=False, max_pending=1, drain_timeout_s=60)
    rt = SakuraRuntime()
    rt.install(svc)
    epochs = 6

    def train() -> None:
        for e in range(epochs):
            time.sleep(EPOCH_S)
            rt.dispatch(_epoch_end(e))
            if e == 0:
                deadline = time.monotonic() + 10.0
                while not entered.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert entered.exists(), "epoch 0 eval never entered the worker"
                flag.write_text("1")
                os.kill(int(entered.read_text()), signal.SIGKILL)
        rt.dispatch(_train_end())

    _bounded(train, 120)
    assert disp.stats()["restarts"] >= 1
    assert svc.degraded is None, "the evaluator never recovered after the respawn"
    _accounted(svc, epochs)
    lost = [d for d in svc.decisions if d[1] == "resend"] + svc.coverage_gaps
    assert lost, "the killed eval was neither resent nor recorded as a gap"
    scored = [r for r in svc.history if not r.get("skipped")]
    assert scored and scored[-1]["epoch"] == epochs - 1, "the last epoch was not scored after the respawn"


def test_a_10x_slower_evaluator_pauses_the_controllers_and_never_blocks_training(disp, flag):
    svc = AsyncEval(eval_fn=_eval, eval_payload={"flag": str(flag)}, dispatcher=disp, adaptive=False,
                    max_pending=1, eval_timeout_s=1.0, on_eval_lost="pause_controllers", drain_timeout_s=60)
    events, ctl = _Events(), _Recorder()
    rt = SakuraRuntime()
    for s in (svc, events, ctl):
        rt.install(s)
    epochs = 12
    blocked_before_end: list[float] = []

    def train() -> None:
        for e in range(epochs):
            if e == 2:
                flag.write_text("10")  # evals now take 2.5 s: past eval_timeout_s
            if e == 5:
                flag.write_text("1")
            time.sleep(EPOCH_S)
            rt.dispatch(_epoch_end(e))
        blocked_before_end.append(svc.eval_stats["trainer_blocked_s"])
        rt.dispatch(_train_end())

    _bounded(train, 120)
    assert blocked_before_end[0] < 0.5, "the slow evaluator blocked the training thread"
    assert any(g["reason"] == "eval_timeout" for g in svc.coverage_gaps)
    assert events.degraded[0] == (True, "eval_timeout") and (False, "recovered") in events.degraded
    assert svc.degraded is None
    assert not ctl.paused
    recovered_at = max(r["global_step"] for r in svc.history
                       if not r.get("skipped") and r["global_step"] is not None)
    assert recovered_at in ctl.acted_on, "the controller did not act again after the recovery"
    _accounted(svc, epochs)
