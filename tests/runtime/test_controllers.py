"""Controllers: a lag-aware cooldown, EarlyStopping on the best checkpoint, and every action in the command log."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from sakura.commands import Command, load_command_log
from sakura.controllers import Controller, Decision, EarlyStopping, OutboxSink
from sakura.events import OnEvalResult, OnTrainStepEnd
from sakura.remote_commands import CommandLimits, CommandOutbox, RemoteCommands
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService

KEY = bytes(range(32))


def _step_end(global_step: int) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=0, world_size=1)


def _result(step: int, value: float, lag: Optional[int] = 0, metric: str = "val_loss") -> OnEvalResult:
    return OnEvalResult(snapshot_version=step, step=step, epoch=0, metrics={metric: value}, lag_steps=lag,
                        rank=0, world_size=1)


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _deliver(rt: SakuraRuntime, ev: OnEvalResult) -> list[Command]:
    """An async eval result dispatched at the step end it arrived on (``step + lag``), then that step end."""
    rt.dispatch(ev)
    return rt.end_step(_step_end(ev.step + (ev.lag_steps or 0)))


class _SaveWhenHigh(Controller):
    """Asks for a save every time the metric is above 1.0: without a cooldown it would act on every result."""
    name = "save_when_high"

    def decide(self, event: OnEvalResult, value: float) -> Optional[Decision]:
        return Decision("save") if value > 1.0 else None


# ------------------------------------------------------------------ cooldown


def test_the_cooldown_prevents_a_second_action_on_results_scored_before_the_first_took_effect():
    rt = SakuraRuntime()
    ctl = _SaveWhenHigh(metric="val_loss")
    rt.install(ctl)
    # The eval runs 5 steps behind: the result for step 10 arrives at step 15, the save is applied at 15.
    applied = _deliver(rt, _result(10, 2.0, lag=5))
    assert [(c.kind, c.applied_at_step) for c in applied] == [("save", 15)]
    assert ctl.blocked_until == 15
    # Results for weights at steps 12 and 14 predate the save: still high, but not acted on.
    for step in (12, 14):
        assert _deliver(rt, _result(step, 2.0, lag=5)) == []
    assert ctl.suppressed == 2
    # Step 16 scores weights after the save took effect: a new action is allowed.
    assert [c.kind for c in _deliver(rt, _result(16, 2.0, lag=5))] == ["save"]
    assert [c.kind for c in rt.applied_commands] == ["save", "save"]


def test_cooldown_steps_extend_the_wait_past_the_effect_and_the_measured_lag_is_kept():
    rt = SakuraRuntime()
    ctl = _SaveWhenHigh(metric="val_loss", cooldown_steps=4)
    rt.install(ctl)
    _deliver(rt, _result(10, 2.0, lag=3))
    assert ctl.blocked_until == 13 + 4 and ctl.max_lag_steps == 3
    assert _deliver(rt, _result(16, 2.0, lag=3)) == []
    assert [c.kind for c in _deliver(rt, _result(17, 2.0, lag=3))] == ["save"]


def test_a_result_without_a_step_does_not_end_a_cooldown_and_stale_results_are_ignored():
    rt = SakuraRuntime()
    ctl = _SaveWhenHigh(metric="val_loss")
    rt.install(ctl)
    _deliver(rt, _result(10, 2.0, lag=2))
    rt.dispatch(OnEvalResult(snapshot_version=None, step=None, epoch=0, metrics={"val_loss": 2.0},
                             rank=0, world_size=1))
    assert rt.end_step(_step_end(13)) == []
    rt.dispatch(_result(9, 2.0, lag=0))  # older than the last result seen
    assert rt.end_step(_step_end(14)) == [] and ctl.suppressed == 1


# ------------------------------------------------------------- early stopping


class _Best(BaseService):
    """Stands in for AsyncCheckpoint(every="best"): the same name, metric, mode and ``best`` record."""
    name = "async_checkpoint"
    priority = 85

    def __init__(self, metric: str = "val_loss", mode: str = "min") -> None:
        super().__init__()
        self._metric, self._mode = metric, mode
        self.best: Optional[dict[str, Any]] = None

    def on_eval_result(self, event: OnEvalResult) -> None:
        v = event.metrics[self._metric]
        if self.best is None or v < self.best["metric"]:
            self.best = {"epoch": event.epoch, "metric": v, "path": f"ckpt/step_{event.step}.pt", "step": event.step}


def test_early_stopping_stops_after_patience_evals_without_improvement_and_names_the_best_checkpoint(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.install(_Best())
    es = EarlyStopping(metric="val_loss", patience=3, min_delta=0.01)
    rt.install(es)
    # Best at step 20; 0.495 is not better by more than min_delta, so it does not reset the count.
    losses = {10: 0.9, 20: 0.5, 30: 0.6, 40: 0.495}
    for step, loss in losses.items():
        assert _deliver(rt, _result(step, loss, lag=2)) == []
    assert es.wait == 2 and not es.done
    (stop,) = _deliver(rt, _result(50, 0.7, lag=2))
    assert stop.kind == "stop" and stop.applied_at_step == 52 and es.done
    assert stop.args["best"] == 0.5 and stop.args["best_step"] == 20
    # The checkpoint to keep is the checkpoint service's best (the 0.495 eval beat it there, without min_delta).
    assert stop.args["best_checkpoint"] == {"path": "ckpt/step_40.pt", "step": 40}
    # Terminal: later results (still in flight when the stop was issued) issue nothing.
    assert _deliver(rt, _result(60, 0.8, lag=2)) == []
    (line,) = _lines(log)
    assert (line["kind"], line["status"], line["source"], line["based_on_step"], line["applied_at_step"]) == \
        ("stop", "applied", "controller:early_stopping", 50, 52)
    assert line["args"]["best_checkpoint"]["path"] == "ckpt/step_40.pt"
    # The decision replays: the log loads back with its source.
    (replayed,) = load_command_log(log)
    assert replayed.source == "controller:early_stopping" and replayed.applied_at_step == 52


def test_an_improvement_resets_patience_and_the_window_smooths_the_metric():
    rt = SakuraRuntime()
    es = EarlyStopping(metric="val_loss", patience=2, window=2, checkpoint=None)
    rt.install(es)
    # Windowed means: (1.0+0.8)/2=0.9 best, (0.8+1.0)/2=0.9 no, (1.0+0.6)/2=0.8 best, then two without.
    for step, loss in ((1, 1.0), (2, 0.8), (3, 1.0), (4, 0.6), (5, 1.2)):
        assert _deliver(rt, _result(step, loss)) == []
    assert es.best == pytest.approx(0.8) and es.best_step == 4 and es.wait == 1
    (stop,) = _deliver(rt, _result(6, 1.2))
    assert stop.kind == "stop" and "best_checkpoint" not in stop.args


def test_early_stopping_refuses_a_checkpoint_that_ranks_another_metric():
    rt = SakuraRuntime()
    rt.install(_Best(metric="accuracy", mode="max"))
    with pytest.raises(ValueError, match="checkpoint"):
        rt.install(EarlyStopping(metric="val_loss", patience=2))


# ----------------------------------------------------- allowlist and command log


def test_a_kind_outside_the_allowlist_is_refused_and_logged_without_starting_a_cooldown(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    es = EarlyStopping(metric="val_loss", patience=1, checkpoint=None, limits=CommandLimits(kinds=("save",)))
    rt.install(es)
    _deliver(rt, _result(1, 1.0))
    assert _deliver(rt, _result(2, 1.0)) == []
    (line,) = _lines(log)
    assert (line["kind"], line["status"], line["source"]) == ("stop", "refused", "controller:early_stopping")
    assert line["reason"].startswith("allowlist:")
    assert es.blocked_until is None and not es.done


def test_a_controller_steers_another_run_through_the_outbox_and_the_remote_checks(tmp_path):
    """The controller's side queues on a CommandOutbox; the training run polls it with RemoteCommands."""
    outbox = CommandOutbox(key=KEY)
    ctl_rt = SakuraRuntime()  # where the eval results arrive, e.g. an eval watcher
    es = EarlyStopping(metric="val_loss", patience=1, checkpoint=None,
                       sink=OutboxSink(outbox, "run-a", apply_delay_steps=4))
    ctl_rt.install(es)
    log = tmp_path / "commands.jsonl"
    train = SakuraRuntime(command_log=log)
    train.install(RemoteCommands(lambda poll: outbox.handle([], poll)[1], run_id="run-a", key=KEY, every_steps=4))

    ctl_rt.dispatch(_result(8, 0.5, lag=2))
    ctl_rt.dispatch(_result(12, 0.9, lag=2))
    assert es.done and outbox.pending("run-a") == 1
    assert es.blocked_until == 12 + 2 + 4  # the poll interval is part of the wait
    (stop,) = train.end_step(_step_end(16))
    assert stop.kind == "stop" and stop.based_on_step == 12 and stop.args == {}
    (line,) = _lines(log)
    assert (line["kind"], line["status"], line["applied_at_step"]) == ("stop", "applied", 16)
    # The decision's detail stays on the controller's side.
    assert es.decisions[-1]["args"]["best"] == 0.5 and es.decisions[-1]["status"] == "issued"


def test_bad_parameters_are_refused():
    with pytest.raises(ValueError):
        EarlyStopping(metric="val_loss", patience=0)
    with pytest.raises(ValueError):
        _SaveWhenHigh(metric="val_loss", window=0)
    with pytest.raises(ValueError):
        _SaveWhenHigh(metric="val_loss", mode="up")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _SaveWhenHigh(metric="val_loss", cooldown_steps=-1)


def test_unrelated_or_nan_same_step_result_does_not_drop_valid_metric():
    """An event at step N lacking self.metric (or carrying NaN) must not advance
    _last_step and cause a valid same-step event from another emitter to be dropped."""
    rt = SakuraRuntime()
    ctl = _SaveWhenHigh(metric="val_loss")
    rt.install(ctl)

    # Unrelated metric emitted first at step 10.
    assert _deliver(rt, _result(10, 99.0, lag=0, metric="throughput")) == []
    # NaN for the target metric at step 10.
    assert _deliver(rt, _result(10, float("nan"), lag=0, metric="val_loss")) == []
    # Real valid val_loss at step 10 must STILL be processed and trigger a save.
    applied = _deliver(rt, _result(10, 2.5, lag=0, metric="val_loss"))
    assert [c.kind for c in applied] == ["save"]
    # A duplicate valid result at the same step 10 is now properly ignored.
    assert _deliver(rt, _result(10, 2.5, lag=0, metric="val_loss")) == []
