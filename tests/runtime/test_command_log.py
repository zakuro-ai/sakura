"""The command log (append-only JSONL) and SakuraRuntime(replay=...)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from sakura.commands import Command, CommandLog, CommandLogError, CommandRefused, load_command_log
from sakura.events import OnTrainStepEnd
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService


def _step_end(global_step: int, world_size: int = 1) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=0, world_size=world_size)


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# -------------------------------------------------------------------- log


def test_each_applied_command_is_a_line_flushed_as_it_is_applied(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.end_step(_step_end(1))
    assert not log.exists(), "nothing applied, nothing written"
    save = rt.issue(Command(kind="save", args={"path": "a.pt"}))
    rt.end_step(_step_end(2))
    # Readable mid-run, before any shutdown or close.
    (line,) = _lines(log)
    assert line == {"id": save.id, "kind": "save", "args": {"path": "a.pt"}, "based_on_step": 1,
                    "applied_at_step": 2, "issued_at": save.issued_at, "status": "applied"}
    rt.issue(Command(kind="stop"))
    rt.end_step(_step_end(3))
    assert [(r["kind"], r["applied_at_step"]) for r in _lines(log)] == [("save", 2), ("stop", 3)]


def test_the_log_is_append_only(tmp_path):
    log = tmp_path / "commands.jsonl"
    log.write_text('{"earlier": "run"}\n')
    rt = SakuraRuntime(command_log=log)
    rt.issue(Command(kind="stop"))
    rt.end_step(_step_end(1))
    assert log.read_text().splitlines()[0] == '{"earlier": "run"}'
    assert len(log.read_text().splitlines()) == 2


def test_a_refused_command_is_logged_with_its_reason(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.issue(Command(kind="stop"))
    rt.end_step(_step_end(1, world_size=2))  # queued before the world size was known
    with pytest.raises(CommandRefused):
        rt.issue(Command(kind="save"))
    lines = _lines(log)
    assert [(r["kind"], r["status"]) for r in lines] == [("stop", "refused"), ("save", "refused")]
    assert all("multi-rank" in r["reason"] and r["applied_at_step"] is None for r in lines)


def test_args_must_survive_the_log():
    with pytest.raises(CommandRefused, match="JSON-serializable"):
        Command(kind="save", args={"path": object()})


def test_command_log_rejects_an_unknown_status(tmp_path):
    with pytest.raises(ValueError, match="status"):
        CommandLog(tmp_path / "x.jsonl").append(Command(kind="stop"), status="maybe")


# ---------------------------------------------------------------- replay


def _record(tmp_path: Path, *cmds: tuple[str, int]) -> Path:
    """Log a run that applies each (kind, step): the command is issued during that step, drained at its end."""
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    for step in range(1, max(at for _, at in cmds) + 1):
        for kind, at in cmds:
            if at == step:
                rt.issue(Command(kind=kind))
        rt.end_step(_step_end(step))
    return log


def test_replay_issues_each_command_at_its_applied_step(tmp_path):
    log = _record(tmp_path, ("save", 2), ("save", 4), ("stop", 4))
    rt = SakuraRuntime(replay=log)
    assert rt.replaying and rt.pending_commands == 3
    out = {s: [(c.kind, c.applied_at_step) for c in rt.end_step(_step_end(s))] for s in range(1, 6)}
    assert out == {1: [], 2: [("save", 2)], 3: [], 4: [("save", 4), ("stop", 4)], 5: []}
    assert [c.id for c in rt.applied_commands] == [c.id for c in load_command_log(log)]
    assert rt.pending_commands == 0


def test_replay_ignores_live_commands_and_logs_them_as_refused(tmp_path):
    log = _record(tmp_path, ("stop", 3))
    out_log = tmp_path / "replayed.jsonl"
    rt = SakuraRuntime(replay=log, command_log=out_log)
    live = rt.issue(Command(kind="save"))  # does not raise: the issuer's code runs unchanged
    drained = [c for s in range(1, 5) for c in rt.end_step(_step_end(s))]
    assert [(c.kind, c.applied_at_step) for c in drained] == [("stop", 3)]
    assert rt.refused_commands[0][0].id == live.id
    lines = _lines(out_log)
    assert [(r["kind"], r["status"]) for r in lines] == [("save", "refused"), ("stop", "applied")]
    assert "replaying" in lines[0]["reason"]


def test_replay_skips_refused_lines(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.issue(Command(kind="stop"))
    rt.end_step(_step_end(1, world_size=2))
    assert load_command_log(log) == []


def test_replay_and_log_cannot_be_the_same_file(tmp_path):
    log = _record(tmp_path, ("stop", 1))
    with pytest.raises(CommandLogError, match="same file"):
        SakuraRuntime(replay=log, command_log=str(log))


def _valid() -> dict[str, Any]:
    return {"id": "a", "kind": "stop", "args": {}, "based_on_step": 1, "applied_at_step": 2,
            "issued_at": 1.0, "status": "applied"}


@pytest.mark.parametrize("lines, match", [
    (["{not json"], "not JSON"),
    (["[1, 2]"], "JSON object"),
    ([{k: v for k, v in _valid().items() if k != "applied_at_step"}], "missing field"),
    ([{**_valid(), "kind": "explode"}], "unknown command kind"),
    ([{**_valid(), "kind": "custom"}], "reserved"),
    ([{**_valid(), "kind": "set_lr"}], "positive finite lr"),
    ([{**_valid(), "applied_at_step": None}], "needs applied_at_step"),
    ([{**_valid(), "applied_at_step": -1}], "non-negative"),
    ([{**_valid(), "applied_at_step": True}], "non-negative"),
    ([{**_valid(), "issued_at": "noon"}], "issued_at"),
    ([{**_valid(), "status": "maybe"}], "status"),
    ([{**_valid(), "args": [1]}], "args must be a dict"),
    ([_valid(), {**_valid(), "applied_at_step": 5}], "is not a new string id"),
    ([{**_valid(), "applied_at_step": 5}, {**_valid(), "id": "b", "applied_at_step": 4}], "out of order"),
])
def test_a_malformed_or_out_of_order_log_is_refused_before_training(tmp_path, lines, match):
    log = tmp_path / "bad.jsonl"
    log.write_text("".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines))
    with pytest.raises(CommandLogError, match=match) as exc:
        SakuraRuntime(replay=log)
    assert "bad.jsonl:" in str(exc.value), "the error names the line"


def test_an_empty_log_replays_nothing(tmp_path):
    log = tmp_path / "empty.jsonl"
    log.write_text("")
    rt = SakuraRuntime(replay=log)
    assert rt.end_step(_step_end(1)) == []


def test_a_command_whose_step_never_comes_is_applied_at_the_next_step_end(tmp_path, caplog):
    log = tmp_path / "commands.jsonl"
    log.write_text(json.dumps({**_valid(), "applied_at_step": 3}) + "\n")
    rt = SakuraRuntime(replay=log)
    assert rt.end_step(_step_end(2)) == []
    (cmd,) = rt.end_step(_step_end(4))
    assert cmd.applied_at_step == 4 and "applying it at step 4" in caplog.text


# ------------------------------------------- the gate: replay reproduces the run

torch = pytest.importorskip("torch")


class _IssueAt(BaseService):
    """Issues ``kind`` through its runtime at the step end of global_step ``at``."""
    name = "issue_at"
    priority = 50

    def __init__(self, at: int, kind: str) -> None:
        super().__init__()
        self.at, self.kind = at, kind
        self._runtime: Any = None

    def on_install(self, runtime: Any) -> None:
        self._runtime = runtime

    def on_train_step_end(self, event: OnTrainStepEnd) -> None:
        if event.global_step == self.at:
            self._runtime.issue(Command(kind=self.kind))


class _StopAt(_IssueAt):
    name = "stop_at"


def _train(run_dir: Path, *, services: tuple[BaseService, ...] = (), command_log: Optional[Path] = None,
           replay: Optional[Path] = None, epochs: int = 4) -> tuple[dict[str, Any], int, list[Path]]:
    """A seeded, deterministic CPU loop that follows the step contract and applies stop and save.

    Returns the final state dict, the global step it stopped at, and the checkpoints it saved."""
    from sakura.adapters.ddp import DDPAdapter

    run_dir.mkdir()
    torch.manual_seed(1234)
    x, y = torch.randn(64, 8), torch.randn(64, 1)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    gen = torch.Generator().manual_seed(99)
    rt = SakuraRuntime(command_log=command_log, replay=replay)
    for svc in services:
        rt.install(svc)
    adapter = DDPAdapter(rt, rank=0, world_size=1)
    saved: list[Path] = []
    with rt:
        adapter.on_train_begin(model, opt, None)
        stop = False
        for epoch in range(epochs):
            adapter.on_epoch_begin(epoch)
            for step, idx in enumerate(torch.randperm(64, generator=gen).split(8)):
                adapter.on_train_step_begin(model, idx, step)
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(model(x[idx]), y[idx])
                rt.scale_loss(loss).backward()
                adapter.on_optimizer_step(opt)
                if not rt.optimizer_step(opt):
                    opt.step()
                adapter.on_train_step_end(step, loss=loss.detach(), batch_size=len(idx))
                for cmd in adapter.poll():
                    if cmd.kind == "save":
                        path = run_dir / f"step-{cmd.applied_at_step}.pt"
                        torch.save(model.state_dict(), path)
                        saved.append(path)
                    elif cmd.kind == "stop":
                        stop = True
                if stop:
                    break
            adapter.on_epoch_end(epoch, model, opt, metrics={})
            if stop:
                break
        adapter.on_train_end(model)
    return {k: v.clone() for k, v in model.state_dict().items()}, adapter.global_step, saved


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture
def deterministic():
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(was)


def test_replaying_the_log_reproduces_the_run(tmp_path, deterministic):
    log = tmp_path / "commands.jsonl"
    live, live_stop, live_saved = _train(tmp_path / "live", command_log=log,
                                         services=(_IssueAt(at=5, kind="save"), _StopAt(at=13, kind="stop")))
    assert live_stop == 13 and [p.name for p in live_saved] == ["step-5.pt"]
    assert [(r["kind"], r["applied_at_step"], r["status"]) for r in _lines(log)] == \
        [("save", 5, "applied"), ("stop", 13, "applied")]

    # The log alone takes the decisions: no service issues anything.
    replayed, replayed_stop, replayed_saved = _train(tmp_path / "replay", replay=log)
    assert replayed_stop == live_stop
    assert _same(replayed, live), "replay ended on different weights"
    assert [p.name for p in replayed_saved] == ["step-5.pt"]
    assert _same(torch.load(replayed_saved[0]), torch.load(live_saved[0]))

    # The same services installed again: their live commands are refused, the run is unchanged.
    again, again_stop, _ = _train(tmp_path / "again", replay=log,
                                  services=(_IssueAt(at=3, kind="save"), _StopAt(at=7, kind="stop")))
    assert again_stop == live_stop and _same(again, live)

    # The check has teeth: without the log the run goes on and ends elsewhere.
    free, free_stop, _ = _train(tmp_path / "free")
    assert free_stop == 32 and not _same(free, live)
