"""Weight snapshots: a copy of the model taken at a step boundary, that later training steps cannot change.

``SakuraRuntime.snapshot(model)`` publishes one and returns a :class:`SnapshotRef`; services that score or save
weights off the training thread (AsyncEval, AsyncCheckpoint) hand the snapshot to their dispatcher, so the work
reads the weights of the step it was submitted for, not whatever the model holds when the work starts.

A snapshot is a plain dict, so a ``ProcessDispatcher`` carries its tensors through its shared flat buffer::

    {"version": int, "step": int | None, "epoch": int | None,
     "state_dict": {name: CPU tensor, ...}, "ema": {name: CPU tensor, ...} | None}

``state_dict`` holds the parameters and the buffers (BatchNorm running statistics) of ``model.state_dict()``, each
copied to the CPU. An object without ``state_dict()`` is deep-copied as it is.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Union

Snapshot = dict[str, Any]
ShardedSnapshotStrategy = Literal["gather_rank0", "distributed_checkpoint"]
PathLike = Union[str, "os.PathLike[str]"]

#: Default size cutoff (2 GiB) between gathering a full CPU copy onto rank 0 and writing a distributed checkpoint.
DEFAULT_GATHER_MAX_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class SnapshotRef:
    """Names a published snapshot. ``version`` goes up by one per publish; ``step`` is the ``global_step`` and
    ``epoch`` the epoch the weights were taken at (None when unknown)."""

    version: int
    step: Optional[int]
    epoch: Optional[int]


def _unwrap(model: Any) -> Any:
    """The module inside ``DistributedDataParallel``, ``DataParallel``, or ``torch.compile``
    (``OptimizedModule`` / ``_orig_mod``) wrappers, so the copied keys load into a plain model
    (wrappers prefix them with ``module.`` or ``_orig_mod.``)."""
    seen: set[int] = set()
    while id(model) not in seen:
        seen.add(id(model))
        tname = type(model).__name__
        if tname in ("DistributedDataParallel", "DataParallel") and hasattr(model, "module"):
            model = model.module
            continue
        modules = getattr(model, "_modules", None)
        model_dict = getattr(model, "__dict__", None)
        has_orig = (
            tname == "OptimizedModule"
            or (isinstance(modules, dict) and "_orig_mod" in modules)
            or (isinstance(model_dict, dict) and "_orig_mod" in model_dict)
        )
        if has_orig:
            orig = getattr(model, "_orig_mod", None)
            if orig is not None:
                model = orig
                continue
        break
    return model


def _is_fsdp_v1(model: Any) -> bool:
    return type(model).__name__ == "FullyShardedDataParallel"


def _dist_rank_world(rank: Optional[int], world_size: Optional[int]) -> tuple[int, int]:
    if rank is not None and world_size is not None:
        return int(rank), int(world_size)
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return (
                int(dist.get_rank()) if rank is None else int(rank),
                int(dist.get_world_size()) if world_size is None else int(world_size),
            )
    except ImportError:
        pass
    return (0 if rank is None else int(rank), 1 if world_size is None else int(world_size))


def _copy_value(v: Any) -> Any:
    if hasattr(v, "detach") and hasattr(v, "to"):
        return v.detach().to("cpu", copy=True)
    if isinstance(v, dict):
        return {k: _copy_value(x) for k, x in v.items()}
    return copy.deepcopy(v)


def _tensor_nbytes(v: Any) -> int:
    if hasattr(v, "numel") and hasattr(v, "element_size"):
        return int(v.numel()) * int(v.element_size())
    if isinstance(v, (bytes, bytearray, memoryview)):
        return len(v)
    nbytes = getattr(v, "nbytes", None)
    if isinstance(nbytes, int) and not isinstance(nbytes, bool):
        return nbytes
    if isinstance(v, dict):
        return sum(_tensor_nbytes(x) for x in v.values())
    return 0


def estimate_model_bytes(model: Any, *, world_size: Optional[int] = None) -> int:
    """Estimate the total unsharded parameter + buffer size of ``model`` in bytes.

    Inspects ``parameters()`` and ``buffers()`` without triggering a state-dict gather; for FSDP v1
    (``FullyShardedDataParallel``) scales local flat-parameter bytes by ``world_size``. Falls back to
    ``state_dict()`` or a plain dict when ``parameters()`` is absent.
    """
    explicit = getattr(model, "model_bytes", None)
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit >= 0:
        return explicit
    unwrapped = _unwrap(model)
    if isinstance(unwrapped, dict):
        return _tensor_nbytes(unwrapped)
    total = 0
    params_fn = getattr(unwrapped, "parameters", None)
    if callable(params_fn):
        total += sum(_tensor_nbytes(p) for p in params_fn())
    buffers_fn = getattr(unwrapped, "buffers", None)
    if callable(buffers_fn):
        total += sum(_tensor_nbytes(b) for b in buffers_fn())
    if total > 0:
        if _is_fsdp_v1(unwrapped):
            _, eff_world = _dist_rank_world(None, world_size)
            ws = getattr(unwrapped, "world_size", eff_world)
            if isinstance(ws, int) and ws > 1:
                total *= ws
        return total
    sd_fn = getattr(unwrapped, "state_dict", None)
    if callable(sd_fn):
        return _tensor_nbytes(sd_fn())
    return _tensor_nbytes(unwrapped)


def select_sharded_strategy(
    model: Any,
    *,
    gather_max_bytes: int = DEFAULT_GATHER_MAX_BYTES,
    model_bytes: Optional[int] = None,
    world_size: Optional[int] = None,
) -> ShardedSnapshotStrategy:
    """Choose how to snapshot a sharded (ZeRO / FSDP) model based on its estimated size.

    Models at or below ``gather_max_bytes`` (default 2 GiB) gather a full CPU state dict onto rank 0
    (``"gather_rank0"``); larger models write per-rank shards via distributed checkpointing
    (``"distributed_checkpoint"``) so rank 0 does not exhaust host memory.
    """
    if isinstance(gather_max_bytes, bool) or not isinstance(gather_max_bytes, int) or gather_max_bytes < 0:
        raise ValueError(f"gather_max_bytes must be an integer >= 0, got {gather_max_bytes!r}")
    if model_bytes is not None and (isinstance(model_bytes, bool) or not isinstance(model_bytes, int)
                                    or model_bytes < 0):
        raise ValueError(f"model_bytes must be an integer >= 0, got {model_bytes!r}")
    size = model_bytes if model_bytes is not None else estimate_model_bytes(model, world_size=world_size)
    return "gather_rank0" if size <= gather_max_bytes else "distributed_checkpoint"


def copy_state(obj: Any) -> Any:
    """A copy of ``obj``'s weights that shares no storage with it: ``state_dict()`` (parameters and buffers) with
    every tensor copied to the CPU, or a deep copy of an object without ``state_dict()``."""
    obj = _unwrap(obj)
    state_dict = getattr(obj, "state_dict", None)
    if callable(state_dict):
        return {k: _copy_value(v) for k, v in state_dict().items()}
    return _copy_value(obj)


def _gather_rank0_state(model: Any, *, rank: int, zero_service: Any = None) -> Any:
    if zero_service is not None:
        gather = getattr(zero_service, "gather_state_dict", None)
        if callable(gather):
            gathered = gather(model)
            return _copy_value(gathered) if rank == 0 else None
    if _is_fsdp_v1(model):
        try:
            from torch.distributed.fsdp import (
                FullStateDictConfig,
                FullyShardedDataParallel,
                StateDictType,
            )

            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FullyShardedDataParallel.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
                sd = model.state_dict()
            return {k: _copy_value(v) for k, v in sd.items()} if rank == 0 else None
        except Exception:  # noqa: BLE001 - fall through to generic path for fakes or older torch
            pass
    unwrapped = _unwrap(model)
    sd_fn = getattr(unwrapped, "state_dict", None)
    if callable(sd_fn):
        sd = sd_fn()
        if any(callable(getattr(v, "full_tensor", None)) for v in sd.values()):
            gathered_dt: dict[str, Any] = {}
            for k, v in sd.items():
                full_fn = getattr(v, "full_tensor", None)
                tensor = full_fn() if callable(full_fn) else v
                if rank == 0:
                    gathered_dt[k] = _copy_value(tensor)
            return gathered_dt if rank == 0 else None
        return {k: _copy_value(v) for k, v in sd.items()} if rank == 0 else None
    return _copy_value(unwrapped) if rank == 0 else None


def _sharded_local_state(model: Any) -> Any:
    if _is_fsdp_v1(model):
        try:
            from torch.distributed.fsdp import FullyShardedDataParallel, StateDictType

            with FullyShardedDataParallel.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
                return model.state_dict()
        except Exception:  # noqa: BLE001
            pass
    unwrapped = _unwrap(model)
    sd_fn = getattr(unwrapped, "state_dict", None)
    return sd_fn() if callable(sd_fn) else unwrapped


def _write_distributed_checkpoint(
    model: Any,
    target_dir: str,
    *,
    rank: int,
    dcp_save_fn: Optional[Callable[[Any, str], Any]] = None,
) -> None:
    os.makedirs(target_dir, exist_ok=True)
    state = _sharded_local_state(model)
    if dcp_save_fn is not None:
        dcp_save_fn(state, target_dir)
        return
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            import torch.distributed.checkpoint as dcp

            save_fn = getattr(dcp, "save", None)
            if callable(save_fn):
                save_fn(state, checkpoint_id=target_dir)
                return
    except ImportError:
        pass
    try:
        import torch

        if isinstance(state, dict) and any(isinstance(v, torch.Tensor) for v in state.values()):
            torch.save(state, os.path.join(target_dir, f"rank_{rank}.pt"))
            return
    except ImportError:
        pass
    manifest = {"rank": rank, "keys": sorted(state.keys()) if isinstance(state, dict) else []}
    with open(os.path.join(target_dir, f"rank_{rank}.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, sort_keys=True)


def make_snapshot(model: Any, *, version: int, step: Optional[int], epoch: Optional[int],
                  ema: Any = None) -> Snapshot:
    return {"version": int(version), "step": step, "epoch": epoch, "state_dict": copy_state(model),
            "ema": copy_state(ema) if ema is not None else None}


def make_sharded_snapshot(
    model: Any,
    *,
    version: int,
    step: Optional[int],
    epoch: Optional[int],
    ema: Any = None,
    gather_max_bytes: int = DEFAULT_GATHER_MAX_BYTES,
    model_bytes: Optional[int] = None,
    strategy: Literal["auto", "gather_rank0", "distributed_checkpoint"] = "auto",
    checkpoint_dir: Optional[PathLike] = None,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    zero_service: Any = None,
    dcp_save_fn: Optional[Callable[[Any, str], Any]] = None,
) -> Snapshot:
    """Capture a snapshot of a ZeRO- or FSDP-sharded model, choosing ``gather_rank0`` vs ``distributed_checkpoint``
    by estimated model size (``gather_max_bytes``).

    - ``gather_rank0``: gathers the full CPU state dict onto rank 0 (``state_dict=None`` on non-zero ranks to avoid
      duplicating host memory). Supports FSDP v1, FSDP2 / DTensor (``full_tensor()``), and Sakura's ``ZeRO1``.
    - ``distributed_checkpoint``: writes per-rank shards into ``<checkpoint_dir>/v<version>`` via
      ``torch.distributed.checkpoint.save`` (or ``dcp_save_fn`` / local rank fallback) and returns ``state_dict=None``
      with ``checkpoint_dir`` pointing to the written snapshot directory.
    """
    eff_rank, eff_world = _dist_rank_world(rank, world_size)
    size = model_bytes if model_bytes is not None else estimate_model_bytes(model, world_size=eff_world)
    if strategy == "auto":
        chosen: ShardedSnapshotStrategy = select_sharded_strategy(
            model, gather_max_bytes=gather_max_bytes, model_bytes=size, world_size=eff_world,
        )
    elif strategy == "gather_rank0" or strategy == "distributed_checkpoint":
        chosen = strategy
    else:
        raise ValueError(f"strategy must be 'auto', 'gather_rank0' or 'distributed_checkpoint', got {strategy!r}")

    if chosen == "gather_rank0":
        state = _gather_rank0_state(model, rank=eff_rank, zero_service=zero_service)
        ema_copy = copy_state(ema) if (ema is not None and eff_rank == 0) else None
        return {
            "version": int(version),
            "step": step,
            "epoch": epoch,
            "state_dict": state,
            "ema": ema_copy,
            "strategy": chosen,
            "model_bytes": size,
            "checkpoint_dir": None,
            "rank": eff_rank,
            "world_size": eff_world,
        }

    if checkpoint_dir is None:
        raise ValueError("distributed_checkpoint strategy requires checkpoint_dir")
    target_dir = os.path.join(os.fspath(checkpoint_dir), f"v{int(version)}")
    _write_distributed_checkpoint(model, target_dir, rank=eff_rank, dcp_save_fn=dcp_save_fn)
    return {
        "version": int(version),
        "step": step,
        "epoch": epoch,
        "state_dict": None,
        "ema": None,
        "strategy": chosen,
        "model_bytes": size,
        "checkpoint_dir": target_dir,
        "rank": eff_rank,
        "world_size": eff_world,
    }


def ref_of(snapshot: Snapshot) -> SnapshotRef:
    return SnapshotRef(version=snapshot["version"], step=snapshot["step"], epoch=snapshot["epoch"])


__all__ = [
    "DEFAULT_GATHER_MAX_BYTES",
    "ShardedSnapshotStrategy",
    "Snapshot",
    "SnapshotRef",
    "copy_state",
    "estimate_model_bytes",
    "make_sharded_snapshot",
    "make_snapshot",
    "ref_of",
    "select_sharded_strategy",
]
