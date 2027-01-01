"""Commands back to the training loop: SakuraRuntime.issue() and the drain at the step end."""
from __future__ import annotations

import dataclasses
import threading
from typing import Any

import pytest

from sakura.commands import COMMAND_KINDS, RESERVED_KINDS, Command, CommandRefused
from sakura.events import OnOptimizerStep, OnTrainStepBegin, OnTrainStepEnd
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService


def _step_end(global_step: int, step: int = 0) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=step, global_step=global_step, rank=0, world_size=1)


# ---------------------------------------------------------------- Command


def test_command_is_frozen_and_records_its_fields():
    cmd = Command(kind="save", args={"path": "x.pt"}, based_on_step=3)
    assert cmd.kind == "save" and cmd.args == {"path": "x.pt"} and cmd.based_on_step == 3
    assert cmd.id and isinstance(cmd.issued_at, float)
    assert cmd.applied_at_step is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        cmd.kind = "stop"  # type: ignore[misc]


def test_command_ids_are_unique():
    assert Command(kind="stop").id != Command(kind="stop").id


def test_supported_kinds():
    assert COMMAND_KINDS == ("stop", "save", "set_lr", "set_data_weights")


@pytest.mark.parametrize("kind", RESERVED_KINDS)
def test_reserved_kinds_are_refused_with_a_clear_error(kind):
    with pytest.raises(CommandRefused, match="reserved and not implemented yet"):
        Command(kind=kind)


def test_unknown_kind_is_refused():
    with pytest.raises(CommandRefused, match="unknown command kind 'explode'"):
        Command(kind="explode")


def test_args_must_be_a_dict():
    with pytest.raises(CommandRefused, match="args must be a dict"):
        Command(kind="save", args=["x.pt"])  # type: ignore[arg-type]


def test_issue_takes_only_a_command():
    with pytest.raises(CommandRefused, match="takes a Command"):
        SakuraRuntime().issue("stop")  # type: ignore[arg-type]


def test_an_applied_command_cannot_be_issued_again():
    rt = SakuraRuntime()
    rt.issue(Command(kind="stop"))
    (applied,) = rt.end_step(_step_end(1))
    with pytest.raises(CommandRefused, match="already applied"):
        rt.issue(applied)


# ------------------------------------------------------------------ drain


def test_drain_is_fifo_and_tags_the_step():
    rt = SakuraRuntime()
    cmds = [rt.issue(Command(kind=k)) for k in ("save", "stop", "save")]
    drained = rt.end_step(_step_end(7))
    assert [c.id for c in drained] == [c.id for c in cmds]
    assert [c.applied_at_step for c in drained] == [7, 7, 7]
    assert rt.applied_commands == tuple(drained)


def test_a_command_is_drained_once():
    rt = SakuraRuntime()
    rt.issue(Command(kind="stop"))
    assert len(rt.end_step(_step_end(1))) == 1
    assert rt.end_step(_step_end(2)) == []
    assert rt.pending_commands == 0
    assert len(rt.applied_commands) == 1


def test_based_on_step_defaults_to_the_last_step_seen():
    rt = SakuraRuntime()
    assert rt.issue(Command(kind="stop")).based_on_step is None  # nothing seen yet
    rt.end_step(_step_end(4))
    assert rt.issue(Command(kind="stop")).based_on_step == 4
    assert rt.issue(Command(kind="stop", based_on_step=2)).based_on_step == 2


def test_a_command_issued_during_a_step_is_drained_at_that_step_end_and_not_before():
    rt = SakuraRuntime()
    rt.end_step(_step_end(0))
    rt.dispatch(OnTrainStepBegin(model=None, batch=None, step=1, rank=0, world_size=1))
    cmd = rt.issue(Command(kind="save"))
    # Other events of the step do not drain the queue.
    rt.dispatch(OnOptimizerStep(optimizer=None, global_step=0, rank=0, world_size=1))
    assert rt.pending_commands == 1 and rt.applied_commands == ()
    (drained,) = rt.end_step(_step_end(1, step=1))
    assert drained.id == cmd.id and drained.applied_at_step == 1
    assert drained.based_on_step == 0


def test_concurrent_issue_from_several_threads_loses_nothing():
    rt = SakuraRuntime()
    n_threads, per_thread = 8, 200
    start = threading.Barrier(n_threads)
    issued: list[list[str]] = [[] for _ in range(n_threads)]

    def worker(i: int) -> None:
        start.wait()
        for _ in range(per_thread):
            issued[i].append(rt.issue(Command(kind="save")).id)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    drained: list[Command] = []
    for t in threads:
        t.start()
    step = 0
    while any(t.is_alive() for t in threads):
        step += 1
        drained += rt.end_step(_step_end(step))
    for t in threads:
        t.join()
    drained += rt.end_step(_step_end(step + 1))
    ids = [c.id for c in drained]
    assert len(ids) == len(set(ids)) == n_threads * per_thread
    # Each thread's commands come out in the order that thread issued them.
    pos = {cid: i for i, cid in enumerate(ids)}
    for mine in issued:
        assert [pos[c] for c in mine] == sorted(pos[c] for c in mine)


# ---------------------------------------------------------------- services


class _StopAt(BaseService):
    """Issues a stop through the runtime it is installed on once training reaches ``at``."""
    name = "stop_at"
    priority = 50

    def __init__(self, at: int) -> None:
        super().__init__()
        self.at = at
        self._runtime: Any = None

    def on_install(self, runtime: Any) -> None:
        self._runtime = runtime

    def on_train_step_end(self, event: OnTrainStepEnd) -> None:
        if event.global_step == self.at:
            self._runtime.issue(Command(kind="stop"))


def test_a_service_issues_through_its_runtime_and_the_same_step_end_drains_it():
    rt = SakuraRuntime()
    rt.install(_StopAt(at=3))
    out = {s: rt.end_step(_step_end(s)) for s in range(1, 6)}
    assert [s for s, cmds in out.items() if cmds] == [3]
    (stop,) = out[3]
    assert stop.kind == "stop" and stop.based_on_step == 3 and stop.applied_at_step == 3


def test_end_step_dispatches_the_event_to_services():
    seen: list[int] = []

    class Rec(BaseService):
        name = "rec"
        priority = 10

        def on_train_step_end(self, event):
            seen.append(event.global_step)

    rt = SakuraRuntime()
    rt.install(Rec())
    rt.end_step(_step_end(5))
    assert seen == [5] and rt.global_step == 5
