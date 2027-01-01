"""Typed event payloads emitted by adapters and consumed by services.

Every event carries (rank, world_size) so DDP-aware services can branch on
event.rank without each adapter doing the bookkeeping. Single-process runs
get rank=0, world_size=1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class Event:
    """Base type for all event payloads. Every event carries rank/world_size."""
    rank: int
    world_size: int

    @classmethod
    def name(cls) -> str:
        """Convert ClassName like OnEpochEnd -> on_epoch_end."""
        out = []
        for i, c in enumerate(cls.__name__):
            if c.isupper() and i > 0:
                out.append("_")
            out.append(c.lower())
        return "".join(out)


@dataclass(frozen=True)
class OnTrainBegin(Event):
    model: Any
    optimizer: Any
    train_loader: Any
    val_loader: Optional[Any] = None


@dataclass(frozen=True)
class OnEpochBegin(Event):
    epoch: int


@dataclass(frozen=True)
class OnTrainStepBegin(Event):
    model: Any
    batch: Any
    step: int


@dataclass(frozen=True)
class OnOptimizerStep(Event):
    """Before the optimizer steps. ``global_step``: optimizer steps completed before this one (None when the
    adapter does not know it)."""
    optimizer: Any
    global_step: Optional[int] = None


@dataclass(frozen=True)
class OnTrainStepEnd(Event):
    """After a training step (one batch: forward, backward and, unless the step accumulates, the optimizer step).

    ``step``: the batch index in the epoch. ``global_step``: optimizer steps completed so far, this one included.
    ``loss``: the step's loss as the framework hands it over (a detached tensor or a float; call ``float()`` only
    when needed, it waits for the device), None when the framework hook does not expose it. ``samples_seen``:
    samples this rank has trained on so far, None when the adapter cannot count them.
    """
    step: int
    global_step: int
    loss: Any = None
    samples_seen: Optional[int] = None


@dataclass(frozen=True)
class OnEpochEnd(Event):
    """``global_step``: optimizer steps completed at the end of the epoch (None when the adapter does not know it)."""
    epoch: int
    model: Any
    optimizer: Any
    metrics: dict[str, Any] = field(default_factory=dict)
    global_step: Optional[int] = None


HOLDOUT_SPLIT = "holdout"


def is_holdout_split(split: Optional[str]) -> bool:
    """True when ``split`` names the held-out split (``"holdout"`` or ``"holdout/..."``), never exposed to
    controllers."""
    if not isinstance(split, str):
        return False
    norm = split.strip().lower()
    return norm == HOLDOUT_SPLIT or norm.startswith(f"{HOLDOUT_SPLIT}/") or norm.startswith(f"{HOLDOUT_SPLIT}:")


@dataclass(frozen=True)
class OnEvalResult(Event):
    """An evaluation result, dispatched by AsyncEval on the training thread at the next poll point after it is
    ready (a step end, an epoch end, or the drain at train end).

    ``snapshot_version``: the version of the weights snapshot that was scored (None for a synchronous eval of the
    live model). ``step``: the ``global_step`` of the weights that were scored. ``epoch``: the epoch they were
    taken at. ``eval_latency_s``: seconds from submit to the result being collected (async), or the eval's own
    duration (sync). ``lag_steps``: how far training had gone past the scored weights when the result was
    dispatched, the training ``global_step`` then minus ``step`` (None when either is unknown). ``eval_busy_s``:
    seconds the evaluator spent on this eval (None when the dispatcher does not say). ``split``: which validation
    split was scored (default ``"val"``; rotating shards use ``"val/shard_<i>"``; ``"holdout"`` is never exposed
    to controllers). ``shard``: index of the rotating validation shard when applicable.
    """
    snapshot_version: Optional[int]
    step: Optional[int]
    epoch: int
    metrics: dict[str, Any] = field(default_factory=dict)
    eval_latency_s: float = 0.0
    lag_steps: Optional[int] = None
    eval_busy_s: Optional[float] = None
    split: str = "val"
    shard: Optional[int] = None


@dataclass(frozen=True)
class OnEvalDegraded(Event):
    """AsyncEval's evaluator stopped answering, or answers again. Dispatched on the training thread.

    ``degraded``: True when an eval was lost (its worker died, or it ran past ``eval_timeout_s``), False on the
    first result scored after that. ``mode``: AsyncEval's ``on_eval_lost`` policy (``continue``, ``sync``,
    ``pause_controllers``); under ``pause_controllers`` controllers act on no result until the recovery.
    ``reason``: why (``WorkerLostError``, ``eval_timeout``; ``recovered`` when ``degraded`` is False).
    ``gaps``: the coverage gaps recorded so far.
    """
    degraded: bool
    mode: str
    reason: str
    gaps: int = 0


@dataclass(frozen=True)
class OnSave(Event):
    path: str
    state_dict: Any


@dataclass(frozen=True)
class OnTrainEnd(Event):
    model: Any
    history: list[Any]


@dataclass(frozen=True)
class OnError(Event):
    exc: BaseException
    context: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "Event",
    "HOLDOUT_SPLIT",
    "is_holdout_split",
    "OnTrainBegin",
    "OnEpochBegin",
    "OnTrainStepBegin",
    "OnOptimizerStep",
    "OnTrainStepEnd",
    "OnEpochEnd",
    "OnEvalResult",
    "OnEvalDegraded",
    "OnSave",
    "OnTrainEnd",
    "OnError",
]
