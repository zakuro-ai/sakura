"""BestCheckpoint: a save each time the scored metric improves, through the command path, and EarlyStopping
naming it."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from sakura.commands import Command, load_command_log
from sakura.controllers import BestCheckpoint, EarlyStopping, OutboxSink
from sakura.events import OnEvalResult, OnTrainStepEnd
from sakura.remote_commands import CommandLimits, CommandOutbox, RemoteCommands
from sakura.runtime import SakuraRuntime

KEY = bytes(range(32))


def _step_end(global_step: int) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=0, world_size=1)


def _result(step: int, value: float, lag: Optional[int] = 0, metric: str = "val_loss") -> OnEvalResult:
    return OnEvalResult(snapshot_version=step, step=step, epoch=0, metrics={metric: value}, lag_steps=lag,
                        rank=0, world_size=1)


def _deliver(rt: SakuraRuntime, ev: OnEvalResult) -> list[Command]:
    rt.dispatch(ev)
    return rt.end_step(_step_end(ev.step + (ev.lag_steps or 0)))


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_save_is_issued_on_each_improvement_beyond_min_delta_and_logged_with_the_scored_step(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    bc = BestCheckpoint(metric="val_loss", min_delta=0.01, path="best.pt")
    rt.install(bc)
    (save,) = _deliver(rt, _result(10, 0.9, lag=2))
    assert (save.kind, save.applied_at_step, save.args["path"]) == ("save", 12, "best.pt")
    assert save.args["scored_step"] == 10 and save.args["value"] == 0.9
    # 0.895 is not better by more than min_delta; 1.0 is worse.
    assert _deliver(rt, _result(20, 0.895, lag=2)) == []
    assert _deliver(rt, _result(30, 1.0, lag=2)) == []
    (save2,) = _deliver(rt, _result(40, 0.5, lag=2))
    assert save2.applied_at_step == 42
    assert bc.best == {"path": "best.pt", "step": 42, "scored_step": 40, "metric": 0.5}
    assert [(ln["kind"], ln["status"], ln["source"], ln["applied_at_step"]) for ln in _lines(log)] == \
        [("save", "applied", "controller:best_checkpoint", 12), ("save", "applied", "controller:best_checkpoint", 42)]
    assert [c.args["scored_step"] for c in load_command_log(log)] == [10, 40]


def test_results_on_weights_older_than_the_last_save_do_not_save_again():
    rt = SakuraRuntime()
    bc = BestCheckpoint(metric="val_loss")
    rt.install(bc)
    _deliver(rt, _result(10, 0.9, lag=5))  # saved at 15
    # Step 12 is better, but scores weights from before the save: the saved file already holds later weights.
    assert _deliver(rt, _result(12, 0.1, lag=5)) == [] and bc.suppressed == 1
    assert bc.best is not None and bc.best["metric"] == 0.9
    (save,) = _deliver(rt, _result(16, 0.5, lag=5))
    assert save.applied_at_step == 21


def test_max_mode_and_no_path_leaves_the_location_to_the_adapter():
    rt = SakuraRuntime()
    bc = BestCheckpoint(metric="accuracy", mode="max")
    rt.install(bc)
    (save,) = _deliver(rt, _result(1, 0.6, metric="accuracy"))
    assert "path" not in save.args
    assert _deliver(rt, _result(2, 0.5, metric="accuracy")) == []
    assert [c.args["value"] for c in _deliver(rt, _result(3, 0.7, metric="accuracy"))] == [0.7]
    assert bc.best is not None and bc.best["path"] is None and bc.best["step"] == 3


def test_early_stopping_names_the_checkpoint_best_checkpoint_saved():
    rt = SakuraRuntime()
    rt.install(BestCheckpoint(metric="val_loss", path="best.pt"))
    es = EarlyStopping(metric="val_loss", patience=2, checkpoint="best_checkpoint")
    rt.install(es)
    _deliver(rt, _result(10, 0.5, lag=1))
    _deliver(rt, _result(20, 0.7, lag=1))
    (stop,) = _deliver(rt, _result(30, 0.8, lag=1))
    assert stop.kind == "stop" and stop.args["best_checkpoint"] == {"path": "best.pt", "step": 11}


def test_early_stopping_refuses_a_best_checkpoint_on_another_metric():
    rt = SakuraRuntime()
    rt.install(BestCheckpoint(metric="accuracy", mode="max"))
    with pytest.raises(ValueError, match="checkpoint"):
        rt.install(EarlyStopping(metric="val_loss", patience=2, checkpoint="best_checkpoint"))


def test_a_remote_save_carries_no_path_and_the_detail_stays_with_the_controller(tmp_path):
    outbox = CommandOutbox(key=KEY)
    ctl_rt = SakuraRuntime()
    bc = BestCheckpoint(metric="val_loss", path="/anywhere/best.pt",
                        sink=OutboxSink(outbox, "run-a", apply_delay_steps=4))
    ctl_rt.install(bc)
    train = SakuraRuntime(command_log=tmp_path / "commands.jsonl")
    train.install(RemoteCommands(lambda poll: outbox.handle([], poll)[1], run_id="run-a", key=KEY, every_steps=4,
                                 limits=CommandLimits(kinds=("save",))))
    ctl_rt.dispatch(_result(8, 0.5, lag=0))
    (save,) = train.end_step(_step_end(12))
    assert save.kind == "save" and save.args == {}
    assert bc.decisions[-1]["args"]["path"] == "/anywhere/best.pt"


def test_bad_parameters_are_refused():
    with pytest.raises(ValueError):
        BestCheckpoint(metric="val_loss", path="")
    with pytest.raises(ValueError):
        BestCheckpoint(metric="")
