"""PlateauLR and set_lr: a cut after a plateau, applied with the scheduler rescaled, logged and replayed."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from sakura.commands import Command, CommandRefused, apply_set_lr, load_command_log
from sakura.controllers import OutboxSink, PlateauLR
from sakura.events import OnEvalResult, OnOptimizerStep, OnTrainStepEnd
from sakura.remote_commands import CommandLimits, CommandOutbox, RemoteCommands
from sakura.runtime import SakuraRuntime

KEY = bytes(range(32))
SET_LR = CommandLimits(kinds=("stop", "save", "set_lr"))


def _step_end(global_step: int) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=0, world_size=1)


def _result(step: int, value: float, lag: Optional[int] = 0) -> OnEvalResult:
    return OnEvalResult(snapshot_version=step, step=step, epoch=0, metrics={"val_loss": value}, lag_steps=lag,
                        rank=0, world_size=1)


def _deliver(rt: SakuraRuntime, ev: OnEvalResult) -> list[Command]:
    rt.dispatch(ev)
    return rt.end_step(_step_end(ev.step + (ev.lag_steps or 0)))


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _opt(*lrs: float) -> Any:
    return SimpleNamespace(param_groups=[{"lr": lr} for lr in lrs])


# -------------------------------------------------------------------- set_lr


def test_set_lr_is_a_command_kind_and_needs_a_positive_lr():
    assert Command(kind="set_lr", args={"lr": 0.01}).args["lr"] == 0.01
    for bad in ({}, {"lr": 0}, {"lr": -1.0}, {"lr": "0.1"}, {"lr": True}):
        with pytest.raises(CommandRefused, match="positive finite lr"):
            Command(kind="set_lr", args=bad)


def test_apply_set_lr_keeps_the_ratio_between_param_groups():
    opt = _opt(0.1, 0.01)
    assert apply_set_lr(opt, 0.05) == pytest.approx(0.5)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([0.05, 0.005])


def test_apply_set_lr_rescales_a_lambda_schedule_so_it_goes_on_from_the_cut():
    torch = pytest.importorskip("torch")
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0 / (step + 1))
    sched.step()  # lr 0.5
    apply_set_lr(opt, 0.1, sched)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1) and sched.get_last_lr() == pytest.approx([0.1])
    opt.step()
    sched.step()  # the schedule's next value (1/3 of base) at the new level: 0.2 * 1/3
    assert opt.param_groups[0]["lr"] == pytest.approx(0.2 / 3)


# ----------------------------------------------------------------- PlateauLR


def test_plateau_lr_cuts_after_patience_reading_the_rate_from_the_optimizer(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    ctl = PlateauLR(metric="val_loss", patience=2, factor=0.5, limits=SET_LR)
    rt.install(ctl)
    opt = _opt(0.1)
    rt.dispatch(OnOptimizerStep(optimizer=opt, global_step=0, rank=0, world_size=1))
    assert _deliver(rt, _result(10, 1.0, lag=2)) == []
    assert _deliver(rt, _result(20, 1.1, lag=2)) == []
    (cut,) = _deliver(rt, _result(30, 1.2, lag=2))
    assert (cut.kind, cut.applied_at_step, cut.args["lr"], cut.args["previous_lr"]) == ("set_lr", 32, 0.05, 0.1)
    apply_set_lr(opt, cut.args["lr"])
    rt.dispatch(OnOptimizerStep(optimizer=opt, global_step=32, rank=0, world_size=1))
    # Evals of weights from before the cut (step < 32) are not judged; patience counts again after it.
    assert _deliver(rt, _result(31, 1.3, lag=2)) == [] and ctl.suppressed == 1
    assert _deliver(rt, _result(40, 1.3, lag=2)) == []
    (cut2,) = _deliver(rt, _result(50, 1.3, lag=2))
    assert cut2.args["lr"] == pytest.approx(0.025)
    lines = _lines(log)
    assert [(ln["kind"], ln["status"], ln["source"]) for ln in lines] == [("set_lr", "applied", "controller:plateau_lr")] * 2
    assert [c.args["lr"] for c in load_command_log(log)] == pytest.approx([0.05, 0.025])


def test_plateau_lr_stops_at_min_lr():
    rt = SakuraRuntime()
    lr = [0.1]
    ctl = PlateauLR(metric="val_loss", patience=1, factor=0.1, min_lr=0.02, current_lr=lambda: lr[0], limits=SET_LR)
    rt.install(ctl)
    _deliver(rt, _result(1, 1.0))
    (cut,) = _deliver(rt, _result(2, 1.0))
    assert cut.args["lr"] == pytest.approx(0.02)
    lr[0] = 0.02
    assert _deliver(rt, _result(3, 1.0)) == [] and _deliver(rt, _result(4, 1.0)) == []


def test_plateau_lr_without_a_rate_refuses_and_logs(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.install(PlateauLR(metric="val_loss", patience=1, limits=SET_LR))
    _deliver(rt, _result(1, 1.0))
    assert _deliver(rt, _result(2, 1.0)) == []
    (line,) = _lines(log)
    assert (line["kind"], line["status"]) == ("set_lr", "refused") and line["reason"].startswith("bounds:")


def test_set_lr_is_refused_unless_allowlisted(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.install(PlateauLR(metric="val_loss", patience=1, current_lr=lambda: 0.1))
    _deliver(rt, _result(1, 1.0))
    assert _deliver(rt, _result(2, 1.0)) == []
    (line,) = _lines(log)
    assert line["status"] == "refused" and line["reason"].startswith("allowlist:")


def test_plateau_lr_through_the_outbox_sends_only_lr_within_the_remote_bounds(tmp_path):
    outbox = CommandOutbox(key=KEY)
    ctl_rt = SakuraRuntime()
    ctl = PlateauLR(metric="val_loss", patience=1, factor=0.5, current_lr=lambda: 0.1, limits=SET_LR,
                    sink=OutboxSink(outbox, "run-a", apply_delay_steps=4))
    ctl_rt.install(ctl)
    log = tmp_path / "commands.jsonl"
    train = SakuraRuntime(command_log=log)
    train.install(RemoteCommands(lambda poll: outbox.handle([], poll)[1], run_id="run-a", key=KEY, every_steps=4,
                                 limits=CommandLimits(kinds=("set_lr",)), current_lr=lambda: 0.1))
    ctl_rt.dispatch(_result(4, 1.0))
    ctl_rt.dispatch(_result(8, 1.0))
    (cut,) = train.end_step(_step_end(12))
    assert cut.kind == "set_lr" and cut.args == {"lr": 0.05}
    assert ctl.decisions[-1]["args"]["previous_lr"] == 0.1


def test_bad_parameters_are_refused():
    for kw in ({"patience": 0}, {"patience": 1, "factor": 1.0}, {"patience": 1, "factor": 0.0},
               {"patience": 1, "min_lr": -1.0}):
        with pytest.raises(ValueError):
            PlateauLR(metric="val_loss", **kw)  # type: ignore[arg-type]
