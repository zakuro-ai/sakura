"""Sharded (ZeRO / FSDP) snapshot helper and non-distributed broadcast interface (#248)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sakura.commands import Command, CommandRefused
from sakura.events import OnTrainStepEnd
from sakura.runtime import SakuraRuntime
from sakura.snapshot import (
    estimate_model_bytes,
    make_sharded_snapshot,
    select_sharded_strategy,
)


class _FakeTensor:
    def __init__(self, numel: int, elem_size: int = 4, value: float = 1.0) -> None:
        self._numel = numel
        self._elem_size = elem_size
        self.value = value

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._elem_size

    def detach(self) -> _FakeTensor:
        return self

    def to(self, _device: str, copy: bool = False) -> _FakeTensor:
        return _FakeTensor(self._numel, self._elem_size, self.value)


class _FakeDTensor(_FakeTensor):
    def __init__(self, numel: int, value: float = 2.0) -> None:
        super().__init__(numel, 4, value)
        self.gathered = False

    def full_tensor(self) -> _FakeTensor:
        self.gathered = True
        return _FakeTensor(self._numel, self._elem_size, self.value)


class _FakeModel:
    def __init__(self, weights: dict[str, _FakeTensor]) -> None:
        self._weights = weights

    def parameters(self) -> list[_FakeTensor]:
        return list(self._weights.values())

    def buffers(self) -> list[_FakeTensor]:
        return []

    def state_dict(self) -> dict[str, _FakeTensor]:
        return dict(self._weights)


class _FakeZero:
    def __init__(self) -> None:
        self.calls = 0

    def gather_state_dict(self, model: Any) -> dict[str, Any]:
        self.calls += 1
        return model.state_dict()


def test_sharded_snapshot_selects_gather_vs_distributed_checkpoint_by_size(tmp_path: Path) -> None:
    small = _FakeModel({"w": _FakeTensor(100, 4)})      # 400 bytes
    large = _FakeModel({"w": _FakeTensor(10_000, 4)})   # 40_000 bytes
    assert estimate_model_bytes(small) == 400
    assert select_sharded_strategy(small, gather_max_bytes=1024) == "gather_rank0"
    assert select_sharded_strategy(large, gather_max_bytes=1024) == "distributed_checkpoint"

    # Small model -> gather_rank0: rank 0 gets CPU copy, non-zero ranks get state_dict=None.
    zero = _FakeZero()
    snap_r0 = make_sharded_snapshot(small, version=1, step=10, epoch=0, gather_max_bytes=1024,
                                    rank=0, world_size=2, zero_service=zero)
    snap_r1 = make_sharded_snapshot(small, version=1, step=10, epoch=0, gather_max_bytes=1024,
                                    rank=1, world_size=2, zero_service=zero)
    assert snap_r0["strategy"] == "gather_rank0" and snap_r0["state_dict"] is not None
    assert snap_r1["strategy"] == "gather_rank0" and snap_r1["state_dict"] is None
    assert zero.calls == 2

    # FSDP2 / DTensor full_tensor() path gathers across ranks onto rank 0.
    dt = _FakeDTensor(50)
    dt_snap = make_sharded_snapshot(_FakeModel({"w": dt}), version=2, step=20, epoch=0,
                                    gather_max_bytes=1024, rank=0, world_size=2)
    assert dt.gathered and dt_snap["state_dict"]["w"].value == 2.0

    # Large model -> distributed_checkpoint: writes versioned dir and keeps state_dict=None.
    saved: list[tuple[Any, str]] = []
    rt = SakuraRuntime()
    ref = rt.sharded_snapshot(large, step=30, epoch=1, gather_max_bytes=1024,
                              checkpoint_dir=tmp_path,
                              dcp_save_fn=lambda st, d: saved.append((st, d)))
    snap_dcp = rt.snapshot_state(ref)
    assert snap_dcp is not None and snap_dcp["strategy"] == "distributed_checkpoint"
    assert snap_dcp["state_dict"] is None and snap_dcp["checkpoint_dir"] == str(tmp_path / f"v{ref.version}")
    assert len(saved) == 1 and Path(saved[0][1]).is_dir()

    # Default non-distributed fallback writes a local rank manifest without requiring NCCL.
    fb = make_sharded_snapshot(large, version=5, step=40, epoch=1, gather_max_bytes=1024,
                               checkpoint_dir=tmp_path / "fallback", rank=0, world_size=1)
    assert (Path(fb["checkpoint_dir"]) / "rank_0.json").exists()

    with pytest.raises(ValueError, match="checkpoint_dir"):
        make_sharded_snapshot(large, version=6, step=50, epoch=1, gather_max_bytes=1024)


def test_broadcast_commands_works_cleanly_in_single_process_without_dist() -> None:
    rt = SakuraRuntime(broadcast_commands=True)
    rt.issue(Command(kind="save", args={"path": "ckpt.pt"}))
    (applied,) = rt.end_step(OnTrainStepEnd(step=1, global_step=1, rank=0, world_size=1))
    assert applied.kind == "save" and applied.applied_at_step == 1

    # Without an initialized process group, multi-rank still cleanly refuses instead of crashing.
    rt_multi = SakuraRuntime(broadcast_commands=True)
    rt_multi.dispatch(OnTrainStepEnd(step=1, global_step=1, rank=0, world_size=2))
    with pytest.raises(CommandRefused, match="broadcast_commands=True"):
        rt_multi.issue(Command(kind="stop"))


def test_runtime_sharded_snapshot_defers_rank_and_world_size_before_first_event(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    # Fresh runtime has _world_size=None: sharded_snapshot must let _dist_rank_world resolve rank 1 / world 2
    rt = SakuraRuntime()
    large = _FakeModel({"w": _FakeTensor(10_000, 4)})
    saved_dirs: list[str] = []
    ref = rt.sharded_snapshot(
        large,
        step=5,
        epoch=0,
        gather_max_bytes=1024,
        checkpoint_dir=tmp_path,
        dcp_save_fn=lambda _st, d: saved_dirs.append(d),
    )
    snap = rt.snapshot_state(ref)
    assert snap is not None
    assert snap["rank"] == 1 and snap["world_size"] == 2
    assert len(saved_dirs) == 1


def test_snapshot_unwraps_torch_compile_orig_mod() -> None:
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from sakura.snapshot import _unwrap, copy_state

    base = torch.nn.Linear(4, 2)
    compiled = torch.compile(base, backend="aot_eager")
    assert _unwrap(compiled) is base
    sd = copy_state(compiled)
    assert set(sd.keys()) == {"weight", "bias"}

    # Nested DDP + OptimizedModule wrappers both unwrap cleanly to the inner module
    class DistributedDataParallel:
        def __init__(self, module: Any) -> None:
            self.module = module

    nested_a = DistributedDataParallel(compiled)
    nested_b = SimpleNamespace(_orig_mod=DistributedDataParallel(base))
    assert _unwrap(nested_a) is base
    assert _unwrap(nested_b) is base


def test_refused_commands_guarded_by_commands_lock() -> None:
    import threading

    rt = SakuraRuntime()
    rt.dispatch(OnTrainStepEnd(step=1, global_step=1, rank=0, world_size=2))
    errors: list[BaseException] = []

    def issuer(tid: int) -> None:
        try:
            for i in range(40):
                with pytest.raises(CommandRefused):
                    rt.issue(Command(kind="save", args={"tid": tid, "i": i}))
                _ = rt.refused_commands
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=issuer, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(rt.refused_commands) == 160
