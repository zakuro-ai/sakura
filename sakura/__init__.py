"""Sakura — SOTA training services for PyTorch DDP / Lightning / HuggingFace Trainer.

Plan 1: Rust sakura-wire transport (codec + QUIC + worker subprocess).
Plan 2: Python orchestration surface (SakuraRuntime, Service ABC, Dispatcher).
Plan 3: seven v1 services (Telemetry, MixedPrecision, Compile, ZeRO1, ...).
Plan 4: framework adapters (Lightning/HF/DDP) + v0.1.x removal.
Plan 5: benchmark harness, multi-rank ZeRO1, maturin packaging, codec
        zero-copy producer path, README/migration docs.

Users on v0.1.x should pin `sakura-ml<1.0` if they're not migrating to the
new SakuraRuntime + Adapter + Service surface.

The names below load on first use (PEP 562). Importing any submodule runs
this file first, and importing the adapters here pulled lightning and torch
(some 3,600 modules) into every process, the worker included: `python -m
sakura.worker` only listens once its imports are done.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "1.3.0"
__build__ = "2026-05-09T00:00:00Z"

if TYPE_CHECKING:
    from sakura.adapters import Adapter, DDPAdapter, HFAdapter, LightningAdapter
    from sakura.commands import Command, CommandLog, CommandLogError, CommandRefused
    from sakura.dispatch import Compute, Dispatcher, Future, Result
    from sakura.dispatch.zakuro import ZakuroDispatcher
    from sakura.events import (
        Event,
        OnEpochBegin,
        OnEpochEnd,
        OnError,
        OnEvalResult,
        OnOptimizerStep,
        OnSave,
        OnTrainBegin,
        OnTrainEnd,
        OnTrainStepBegin,
        OnTrainStepEnd,
    )
    from sakura.runtime import SakuraRuntime
    from sakura.service import BaseService, Service
    from sakura.services import (
        ActivationCheckpoint,
        AsyncCheckpoint,
        AsyncEval,
        Compile,
        MixedPrecision,
        Telemetry,
        ZeRO1,
    )
    from sakura.snapshot import SnapshotRef
    from sakura.zero import ShardedOptimizer

# public name -> the module it is read from
_LAZY = {
    **dict.fromkeys(("Adapter", "DDPAdapter", "HFAdapter", "LightningAdapter"), "sakura.adapters"),
    **dict.fromkeys(("Command", "CommandLog", "CommandLogError", "CommandRefused"), "sakura.commands"),
    **dict.fromkeys(("Compute", "Dispatcher", "Future", "Result"), "sakura.dispatch"),
    "ZakuroDispatcher": "sakura.dispatch.zakuro",
    **dict.fromkeys(
        (
            "Event",
            "OnEpochBegin",
            "OnEpochEnd",
            "OnError",
            "OnEvalResult",
            "OnOptimizerStep",
            "OnSave",
            "OnTrainBegin",
            "OnTrainEnd",
            "OnTrainStepBegin",
            "OnTrainStepEnd",
        ),
        "sakura.events",
    ),
    "SakuraRuntime": "sakura.runtime",
    "SnapshotRef": "sakura.snapshot",
    **dict.fromkeys(("BaseService", "Service"), "sakura.service"),
    **dict.fromkeys(
        (
            "ActivationCheckpoint",
            "AsyncCheckpoint",
            "AsyncEval",
            "Compile",
            "MixedPrecision",
            "Telemetry",
            "ZeRO1",
        ),
        "sakura.services",
    ),
    "ShardedOptimizer": "sakura.zero",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # later lookups skip this hook
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ActivationCheckpoint",
    "Adapter",
    "ShardedOptimizer",
    "AsyncCheckpoint",
    "AsyncEval",
    "BaseService",
    "Command",
    "CommandLog",
    "CommandLogError",
    "CommandRefused",
    "Compile",
    "Compute",
    "DDPAdapter",
    "Dispatcher",
    "Event",
    "Future",
    "HFAdapter",
    "LightningAdapter",
    "MixedPrecision",
    "OnEpochBegin",
    "OnEpochEnd",
    "OnError",
    "OnEvalResult",
    "OnOptimizerStep",
    "OnSave",
    "OnTrainBegin",
    "OnTrainEnd",
    "OnTrainStepBegin",
    "OnTrainStepEnd",
    "Result",
    "SakuraRuntime",
    "SnapshotRef",
    "Service",
    "Telemetry",
    "ZakuroDispatcher",
    "ZeRO1",
    "__build__",
    "__version__",
]
