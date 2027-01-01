"""Validation safeguards: rotating validation shards and a held-out split never exposed to controllers.

Controllers that steer training on one fixed validation set can overfit their decisions (LR cuts, data reweights,
early stops) to that subset. :class:`RotatingValShards` partitions a validation pool into ``num_shards`` disjoint
rotating shards plus an optional strictly disjoint ``holdout`` split:

- :meth:`RotatingValShards.next_shard` cycles across the validation shards (``split="val/shard_<i>"``) and never
  returns the holdout split;
- :attr:`RotatingValShards.holdout` exposes the untouched holdout split tagged ``split="holdout"``
  (:data:`~sakura.events.HOLDOUT_SPLIT`), which every :class:`~sakura.controllers.Controller` and
  :class:`~sakura.controllers.AtelierAgentHook` ignores.
"""
from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

from sakura.events import HOLDOUT_SPLIT, is_holdout_split


@dataclass(frozen=True)
class ValShard:
    """One validation slice handed to an evaluator.

    ``index`` is the shard number (``None`` for the holdout split), ``split`` tags the resulting
    :class:`~sakura.events.OnEvalResult` (``"val/shard_<i>"`` or ``"holdout"``), and ``items`` holds the slice
    (indices, rows, or a pre-built shard loader).
    """

    index: Optional[int]
    split: str
    items: Any


class RotatingValShards:
    """Cycles through disjoint validation shards while keeping an optional ``holdout`` split strictly separate.

    ``items``: either a non-negative ``int`` (sharded over ``0 .. items - 1``) or a sequence of items.
    ``num_shards``: number of rotating shards (``>= 2``).
    ``holdout_fraction`` / ``holdout_size``: share or exact count carved out into the untouched ``holdout`` split
    before sharding (mutually exclusive).
    ``seed``: deterministic shuffle seed for the partition and (when ``shuffle_cycles=True``) shard order per cycle.
    """

    def __init__(
        self,
        items: Union[int, Sequence[Any]],
        *,
        num_shards: int = 4,
        holdout_fraction: float = 0.0,
        holdout_size: Optional[int] = None,
        seed: int = 0,
        shuffle_cycles: bool = False,
    ) -> None:
        if isinstance(num_shards, bool) or not isinstance(num_shards, int) or num_shards < 2:
            raise ValueError(f"num_shards must be an integer >= 2, got {num_shards!r}")
        if holdout_size is not None and holdout_fraction != 0.0:
            raise ValueError("pass either holdout_fraction or holdout_size, not both")
        if not (math.isfinite(holdout_fraction) and 0.0 <= holdout_fraction < 1.0):
            raise ValueError(f"holdout_fraction must be in [0, 1), got {holdout_fraction!r}")
        if holdout_size is not None and (isinstance(holdout_size, bool) or not isinstance(holdout_size, int)
                                         or holdout_size < 0):
            raise ValueError(f"holdout_size must be an integer >= 0, got {holdout_size!r}")

        if isinstance(items, bool):
            raise ValueError("items must be a positive int or a sequence")
        pool: list[Any] = list(range(items)) if isinstance(items, int) else list(items)
        if not pool:
            raise ValueError("items must not be empty")

        rng = random.Random(int(seed))
        rng.shuffle(pool)

        n_holdout = holdout_size if holdout_size is not None else int(round(len(pool) * holdout_fraction))
        if n_holdout >= len(pool):
            raise ValueError(f"holdout ({n_holdout}) leaves no items for rotating shards (total={len(pool)})")
        remaining = len(pool) - n_holdout
        if remaining < num_shards:
            raise ValueError(f"need at least {num_shards} non-holdout items for {num_shards} shards, got {remaining}")

        holdout_items: Optional[tuple[Any, ...]] = tuple(pool[:n_holdout]) if n_holdout > 0 else None
        rot_pool = pool[n_holdout:]
        buckets: list[list[Any]] = [[] for _ in range(num_shards)]
        for i, item in enumerate(rot_pool):
            buckets[i % num_shards].append(item)
        shards = tuple(ValShard(index=idx, split=f"val/shard_{idx}", items=tuple(b)) for idx, b in enumerate(buckets))
        holdout_shard = ValShard(index=None, split=HOLDOUT_SPLIT, items=holdout_items) \
            if holdout_items is not None else None
        self._init_state(shards, holdout_shard, seed=int(seed), shuffle_cycles=bool(shuffle_cycles))

    @classmethod
    def from_shards(
        cls,
        shards: Sequence[Any],
        *,
        holdout: Any = None,
        seed: int = 0,
        shuffle_cycles: bool = False,
    ) -> RotatingValShards:
        """Build from pre-constructed validation shards (e.g. DataLoaders or index lists) and an optional
        separate ``holdout`` object."""
        if len(shards) < 2:
            raise ValueError(f"from_shards requires at least 2 shards, got {len(shards)}")
        obj = cls.__new__(cls)
        val_shards = tuple(ValShard(index=idx, split=f"val/shard_{idx}", items=s) for idx, s in enumerate(shards))
        holdout_shard = ValShard(index=None, split=HOLDOUT_SPLIT, items=holdout) if holdout is not None else None
        obj._init_state(val_shards, holdout_shard, seed=int(seed), shuffle_cycles=bool(shuffle_cycles))
        return obj

    def _init_state(
        self,
        shards: tuple[ValShard, ...],
        holdout: Optional[ValShard],
        *,
        seed: int,
        shuffle_cycles: bool,
    ) -> None:
        self._shards = shards
        self._holdout = holdout
        self.seed = seed
        self.shuffle_cycles = shuffle_cycles
        self._lock = threading.Lock()
        self._cursor = 0
        self._cycle = 0
        self._order = list(range(len(shards)))
        if self.shuffle_cycles:
            random.Random(f"{self.seed}:0").shuffle(self._order)

    @property
    def num_shards(self) -> int:
        return len(self._shards)

    @property
    def shards(self) -> tuple[ValShard, ...]:
        """All rotating validation shards (never includes the holdout split)."""
        return self._shards

    @property
    def holdout(self) -> Optional[ValShard]:
        """The held-out split (``split="holdout"``), or None when none was reserved."""
        return self._holdout

    def next_shard(self) -> ValShard:
        """Return the next rotating validation shard. Thread-safe; never returns the holdout split."""
        with self._lock:
            idx = self._order[self._cursor]
            self._cursor += 1
            if self._cursor >= len(self._order):
                self._cursor = 0
                self._cycle += 1
                self._order = list(range(len(self._shards)))
                if self.shuffle_cycles:
                    random.Random(f"{self.seed}:{self._cycle}").shuffle(self._order)
            return self._shards[idx]


__all__ = ["HOLDOUT_SPLIT", "RotatingValShards", "ValShard", "is_holdout_split"]
