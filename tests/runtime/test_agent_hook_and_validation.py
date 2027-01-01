"""L'Atelier agent hook (allowlist, per-build budget, command log) and validation safeguards (rotating shards +
holdout exclusion) (#247)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from sakura.commands import load_command_log
from sakura.controllers import (
    AtelierAgentHook,
    BestCheckpoint,
    DataMixController,
    Decision,
    EarlyStopping,
    OutboxSink,
    PlateauLR,
)
from sakura.dispatch.in_thread import InThreadDispatcher
from sakura.events import (
    HOLDOUT_SPLIT,
    OnEpochEnd,
    OnEvalResult,
    OnTrainEnd,
    OnTrainStepEnd,
)
from sakura.remote_commands import CommandLimits, CommandOutbox, RemoteCommands
from sakura.runtime import SakuraRuntime
from sakura.services.async_eval import AsyncEval
from sakura.validation import RotatingValShards

KEY = bytes(range(32))


def _step_end(global_step: int) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=0, world_size=1)


def _result(step: int, value: float, *, lag: int = 0, split: str = "val",
            extra: Optional[dict[str, float]] = None) -> OnEvalResult:
    metrics = {"val_loss": value, **(extra or {})}
    return OnEvalResult(snapshot_version=step, step=step, epoch=0, metrics=metrics,
                        lag_steps=lag, split=split, rank=0, world_size=1)


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_agent_hook_enforces_allowlist_and_per_build_budget_in_command_log(tmp_path: Path) -> None:
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    # Explicit allowlist permits only save + set_lr; budget is 2 commands for this build.
    actions = [
        Decision("stop"),                         # refused: not on allowlist (must not spend budget)
        Decision("set_lr", {"lr": 5e-4}),         # issued (budget 1/2)
        Decision("save", {"path": "ckpt.pt"}),    # issued (budget 2/2)
        Decision("save", {"path": "ckpt2.pt"}),   # refused: budget exhausted
    ]
    hook = AtelierAgentHook(
        lambda _ev: actions.pop(0) if actions else None,
        allowed_kinds=("save", "set_lr"),
        budget=2,
        build_id="build-42",
        agent_id="planner",
    )
    rt.install(hook)

    for step in (10, 20, 30, 40):
        rt.dispatch(_result(step, 1.0))
        rt.end_step(_step_end(step))

    assert hook.budget_used == 2 and hook.budget_remaining == 0
    assert [(c.kind, c.applied_at_step, c.source) for c in rt.applied_commands] == [
        ("set_lr", 20, "agent:planner"),
        ("save", 30, "agent:planner"),
    ]
    records = _lines(log)
    assert [(r["kind"], r["status"], r["source"]) for r in records] == [
        ("stop", "refused", "agent:planner"),
        ("set_lr", "applied", "agent:planner"),
        ("save", "applied", "agent:planner"),
        ("save", "refused", "agent:planner"),
    ]
    assert records[0]["reason"].startswith("allowlist:")
    assert records[3]["reason"].startswith("budget:")
    assert records[1]["args"]["build_id"] == "build-42"
    assert [c.kind for c in load_command_log(log)] == ["set_lr", "save"]


def test_agent_hook_propose_over_outbox_and_bad_params() -> None:
    outbox = CommandOutbox(key=KEY)
    hook = AtelierAgentHook(
        allowed_kinds=("save", "stop"),
        budget=1,
        sink=OutboxSink(outbox, "run-agent", apply_delay_steps=2),
    )
    assert hook.propose(Decision("set_lr", {"lr": 1e-3}), based_on_step=5) is None
    assert hook.budget_used == 0
    assert hook.propose(Decision("save"), based_on_step=6) is not None
    assert hook.propose(Decision("stop"), based_on_step=8) is None
    assert hook.budget_used == 1 and outbox.pending("run-agent") == 1

    train = SakuraRuntime()
    train.install(RemoteCommands(lambda poll: outbox.handle([], poll)[1], run_id="run-agent", key=KEY,
                                 every_steps=2, limits=CommandLimits(kinds=("save", "stop"))))
    (cmd,) = train.end_step(_step_end(10))
    assert cmd.kind == "save" and cmd.based_on_step == 6

    with pytest.raises(ValueError):
        AtelierAgentHook(allowed_kinds=("save",), limits=CommandLimits())
    with pytest.raises(ValueError):
        AtelierAgentHook(budget=-1)


def test_rotating_val_shards_and_holdout_exclusion_across_controllers() -> None:
    shards = RotatingValShards(20, num_shards=3, holdout_fraction=0.2, seed=7)
    assert shards.holdout is not None and shards.holdout.split == HOLDOUT_SPLIT
    holdout_set = set(shards.holdout.items)
    assert len(holdout_set) == 4
    seen_rot = [shards.next_shard() for _ in range(6)]
    assert [s.index for s in seen_rot] == [0, 1, 2, 0, 1, 2]
    assert all(s.split == f"val/shard_{s.index}" for s in seen_rot)
    rot_items = {x for s in shards.shards for x in s.items}
    assert rot_items.isdisjoint(holdout_set) and len(rot_items | holdout_set) == 20

    # Controllers + AtelierAgentHook never see or act on holdout results.
    rt = SakuraRuntime()
    es = EarlyStopping(metric="val_loss", patience=1, checkpoint=None)
    bc = BestCheckpoint(metric="val_loss")
    plr = PlateauLR(metric="val_loss", patience=1, current_lr=lambda: 1e-3, limits=CommandLimits(kinds=("set_lr",)))
    dm = DataMixController(metrics={"a": "loss/a", "b": "loss/b"}, limits=CommandLimits(kinds=("set_data_weights",)))
    agent_called: list[str] = []
    hook = AtelierAgentHook(lambda ev: (agent_called.append(ev.split), Decision("save"))[1], budget=5)
    for svc in (es, bc, plr, dm, hook):
        rt.install(svc)

    # Holdout results (both exact "holdout" and nested "holdout/final") are completely ignored.
    for step, sp in ((1, "holdout"), (2, "holdout/final")):
        rt.dispatch(_result(step, 9.9, split=sp, extra={"loss/a": 9.0, "loss/b": 0.1}))
        assert rt.end_step(_step_end(step)) == []
    assert all(svc.holdout_ignored == 2 for svc in (es, bc, plr, dm, hook))
    assert agent_called == [] and bc.best is None and es.best is None

    # AsyncEval wired with RotatingValShards rotates payloads and tags OnEvalResult splits.
    seen_payloads: list[Any] = []
    ev_rt = SakuraRuntime()
    ev_svc = AsyncEval(
        eval_fn=lambda ep, payload: (seen_payloads.append(payload), {"val_loss": 0.5 / (ep + 1)})[1],
        eval_payload=None,
        val_shards=shards,
        dispatcher=InThreadDispatcher(),
        adaptive=False,
    )
    seen_events: list[OnEvalResult] = []
    ev_hook = AtelierAgentHook(lambda ev: (seen_events.append(ev), None)[1])
    ev_rt.install(ev_svc)
    ev_rt.install(ev_hook)
    for ep in range(3):
        ev_rt.dispatch(OnEpochEnd(epoch=ep, model={"w": ep}, optimizer="o", metrics={}, rank=0, world_size=1,
                                  global_step=ep + 1))
    ev_rt.dispatch(OnTrainEnd(model={"w": 2}, history=[], rank=0, world_size=1))
    assert [e.shard for e in seen_events] == [0, 1, 2]
    assert [e.split for e in seen_events] == ["val/shard_0", "val/shard_1", "val/shard_2"]
    assert all(set(p).isdisjoint(holdout_set) for p in seen_payloads)
