"""ZeRO1 — optimizer-state sharding stage 1.

Plan 3 shipped single-rank passthrough. Plan 5 adds the multi-rank path
via sakura.zero.ShardedOptimizer (cyclic param dealing + broadcast).

ZeRO1 drives the step through the runtime step contract: the loop emits
``OnOptimizerStep``, then calls ``SakuraRuntime.optimizer_step(opt)`` and
steps the optimizer itself only when no service claimed it. ZeRO1 claims it
in ``optimizer_step`` (the sharded step plus the broadcast on several ranks,
a plain ``opt.step()`` on one). The event is bookkeeping only: stepping there
as well made every contract-following loop step twice per iteration, and on
several ranks the second, unsharded step ran after the broadcast with
per-rank momentum state, so the ranks drifted apart.
"""
from __future__ import annotations

import warnings
from typing import Any, Optional

from sakura.events import OnOptimizerStep, OnTrainBegin, OnTrainEnd
from sakura.service import BaseService


class ZeRO1(BaseService):
    name = "zero1"
    priority = 30

    def __init__(
        self,
        *,
        process_group: Optional[Any] = None,
        bucket_size_mb: float = 16,
        cpu_offload: bool = False,
    ):
        super().__init__()
        if isinstance(bucket_size_mb, bool) or bucket_size_mb <= 0:
            raise ValueError(f"bucket_size_mb must be > 0, got {bucket_size_mb!r}")
        self._process_group = process_group
        self._bucket_size_mb = float(bucket_size_mb)
        self._cpu_offload = cpu_offload
        self._original_optimizer: Optional[Any] = None
        self._sharded: Optional[Any] = None
        #: OnOptimizerStep events seen, and steps this service claimed, since OnTrainBegin.
        self.events_seen = 0
        self.steps_claimed = 0
        self._bypass_warned = False

    def on_train_begin(self, event: OnTrainBegin) -> None:
        self._original_optimizer = event.optimizer
        self._sharded = None
        self.events_seen = 0
        self.steps_claimed = 0
        self._bypass_warned = False
        if event.world_size > 1 and event.optimizer is not None:
            from sakura.zero.sharded_optimizer import ShardedOptimizer
            self._sharded = ShardedOptimizer(
                event.optimizer,
                process_group=self._process_group,
                bucket_size_mb=self._bucket_size_mb,
            )

    def on_optimizer_step(self, event: OnOptimizerStep) -> None:
        """Bookkeeping only: the step itself is claimed in ``optimizer_step``.

        On several ranks, an event that arrives while the previous one was not
        followed by a claimed step means something else stepped the optimizer:
        a loop that calls ``opt.step()`` itself (Lightning, the HF Trainer) or a
        service that claims the step first (``MixedPrecision`` in fp16, priority
        10, steps through its GradScaler). Training stays correct, since every
        rank applies the same averaged gradients, but the optimizer state is not
        sharded. Say so once.
        """
        if (self._sharded is not None and not self._bypass_warned
                and self.events_seen > self.steps_claimed):
            warnings.warn(
                "ZeRO1: the optimizer was stepped without ZeRO1 (the loop stepped it itself, or another service "
                "claimed SakuraRuntime.optimizer_step first, e.g. MixedPrecision in fp16), so its state is not "
                "sharded on this rank. Call `if not rt.optimizer_step(opt): opt.step()` after the "
                "OnOptimizerStep event for ZeRO1 to step it.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._bypass_warned = True
        self.events_seen += 1

    def optimizer_step(self, optimizer: Any) -> bool:
        """Step the optimizer seen at ``OnTrainBegin`` and claim the step.

        Several ranks: this rank steps its shard, then every parameter is
        broadcast from the rank that owns it. One rank: ``optimizer.step()``.
        Any other optimizer, or none seen yet: not claimed (False), the loop
        steps it.
        """
        if self._original_optimizer is None or optimizer is not self._original_optimizer:
            return False
        if self._sharded is not None:
            self._sharded.step()
        else:
            optimizer.step()
        self.steps_claimed += 1
        return True

    def on_train_end(self, event: OnTrainEnd) -> None:
        # Nothing to restore — underlying optimizer was never replaced; we
        # just kept a wrapper alongside.
        self._sharded = None
        self._original_optimizer = None

    def gather_state_dict(self, model: Any) -> dict[str, Any]:
        return dict(model.state_dict())


__all__ = ["ZeRO1"]
