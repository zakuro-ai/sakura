"""Rank 0 decides, every rank applies at the same global_step (#248): ``SakuraRuntime(broadcast_commands=True)``.

Two ranks over gloo on CPU (tier 2), and the same run over NCCL on two GPUs (``gpu`` marker). Rank 1 runs its
steps slower than rank 0 and also tries to issue a command of its own: the ``stop`` and ``save`` rank 0 issues are
applied on both ranks at the step end they were drained at, and rank 1's own command is refused. The spawned
ranks are joined with a deadline, so a missed collective fails the test instead of hanging it.
"""
from __future__ import annotations

import datetime
import json
import os
import tempfile
import time

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
mp = pytest.importorskip("torch.multiprocessing")

WORLD_SIZE = 2
SAVE_AT, STOP_AT = 3, 6  # the steps rank 0 issues at (applied at that step's end)


def _worker(rank: int, world_size: int, init_file: str, result_dir: str, backend: str) -> None:
    from sakura.commands import Command, CommandRefused
    from sakura.events import OnTrainStepEnd
    from sakura.runtime import SakuraRuntime

    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend=backend, init_method=f"file://{init_file}", rank=rank,
                            world_size=world_size, timeout=datetime.timedelta(seconds=60))
    out: dict = {"applied": [], "refused_own": None, "stopped_at": None}
    try:
        rt = SakuraRuntime(broadcast_commands=True)
        for step in range(1, 20):
            if rank == 1:
                time.sleep(0.02)  # a slower rank still applies at the same step
            if rank == 0 and step == SAVE_AT:
                rt.issue(Command(kind="save", args={"path": "ckpt"}))
            if rank == 0 and step == STOP_AT:
                rt.issue(Command(kind="stop"))
            if rank == 1 and step == 2:  # the runtime knows the world size from step 1's end
                try:
                    rt.issue(Command(kind="stop"))
                except CommandRefused as exc:
                    out["refused_own"] = str(exc)
            applied = rt.end_step(OnTrainStepEnd(step=step, global_step=step, rank=rank, world_size=world_size))
            out["applied"] += [[c.kind, c.applied_at_step, c.id] for c in applied]
            if any(c.kind == "stop" for c in applied):
                out["stopped_at"] = step
                break
    finally:
        with open(os.path.join(result_dir, f"rank_{rank}.json"), "w") as f:
            json.dump(out, f)
        dist.destroy_process_group()


def _run(backend: str, timeout: float = 120.0) -> dict:
    with tempfile.TemporaryDirectory(prefix="sak-bcast-") as result_dir:
        init_file = os.path.join(result_dir, "pg.init")
        ctx = mp.spawn(_worker, args=(WORLD_SIZE, init_file, result_dir, backend), nprocs=WORLD_SIZE, join=False)
        deadline = time.monotonic() + timeout
        while not ctx.join(timeout=1.0):
            if time.monotonic() > deadline:
                for p in ctx.processes:
                    p.kill()
                pytest.fail(f"the ranks did not finish in {timeout} s (a missed collective?)")
        results = {}
        for rank in range(WORLD_SIZE):
            with open(os.path.join(result_dir, f"rank_{rank}.json")) as f:
                results[rank] = json.load(f)
        return results


def _check(results: dict) -> None:
    r0, r1 = results[0], results[1]
    assert r0["stopped_at"] == r1["stopped_at"] == STOP_AT, results
    assert r0["applied"] == r1["applied"], "the ranks applied different commands"
    assert [(k, s) for k, s, _id in r0["applied"]] == [("save", SAVE_AT), ("stop", STOP_AT)]
    assert r1["refused_own"] and "only rank 0" in r1["refused_own"]


def test_two_gloo_ranks_apply_rank_0s_commands_at_the_same_step():
    _check(_run("gloo"))


@pytest.mark.gpu
@pytest.mark.skipif(
    not (dist.is_available() and dist.is_nccl_available()
         and torch.cuda.is_available() and torch.cuda.device_count() >= WORLD_SIZE),
    reason=f"NCCL test requires {WORLD_SIZE}+ CUDA devices",
)
def test_two_nccl_ranks_stop_at_the_same_step():
    _check(_run("nccl"))


def test_without_broadcast_a_multi_rank_command_is_still_refused():
    from sakura.commands import Command, CommandRefused
    from sakura.events import OnTrainStepEnd
    from sakura.runtime import SakuraRuntime

    rt = SakuraRuntime(broadcast_commands=True)  # but no process group: nothing to broadcast over
    rt.dispatch(OnTrainStepEnd(step=1, global_step=1, rank=0, world_size=2))
    with pytest.raises(CommandRefused, match="broadcast_commands=True"):
        rt.issue(Command(kind="stop"))
