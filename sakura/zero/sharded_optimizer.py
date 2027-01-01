"""ShardedOptimizer — wraps a torch.optim.Optimizer for ZeRO stage-1 sharding.

Each rank holds optimizer state for 1/world_size of the parameters.
Cyclic dealing: param i goes to rank (i % world_size). At step time, each
rank does local optimizer.step on its shard, then broadcasts the updated
weights so every rank has the full updated parameter set.

Plan 3 shipped a single-rank passthrough; this Plan 5 implementation
adds the cyclic dealing + per-shard step + all-rank broadcast.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import torch
import torch.distributed as dist


class ShardedOptimizer:
    """ZeRO stage-1 sharded optimizer wrapper.

    Wraps an arbitrary torch.optim.Optimizer; each rank owns a 1/world_size
    cyclic shard of the parameters and performs optimizer.step only on its
    shard. After each step, updated parameters are broadcast across all
    ranks so every rank has the full updated parameter set.

    For world_size==1, this is a passthrough — opt.step() runs as usual,
    no broadcasting. Same for runs where torch.distributed isn't initialized.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        process_group: Optional[Any] = None,
        bucket_size_mb: float = 16.0,
    ):
        if isinstance(bucket_size_mb, bool) or bucket_size_mb <= 0:
            raise ValueError(f"bucket_size_mb must be > 0, got {bucket_size_mb!r}")
        self._opt = optimizer
        self._pg = process_group
        self._bucket_bytes = max(1, int(float(bucket_size_mb) * 1024 * 1024))
        if dist.is_available() and dist.is_initialized():
            self._world_size = dist.get_world_size(group=process_group)
            self._rank = dist.get_rank(group=process_group)
        else:
            self._world_size = 1
            self._rank = 0
        self._param_owner = self._partition_params()
        self._params_sig = self._params_signature(self._all_params())
        self._buckets_cache: Optional[list[tuple[int, list[torch.nn.Parameter]]]] = None

    def _params_signature(
        self, params: list[torch.nn.Parameter]
    ) -> tuple[tuple[int, torch.device, torch.dtype, torch.layout, int], ...]:
        return tuple((id(p), p.device, p.dtype, p.layout, p.numel()) for p in params)

    def _global_src(self, owner: int) -> int:
        if self._pg is not None:
            return int(dist.get_global_rank(self._pg, owner))
        return owner

    def _partition_params(self) -> dict[int, int]:
        """Cyclic dealing: param i -> rank (i % world_size).

        Returns a dict mapping id(param) -> owning rank.
        """
        owners: dict[int, int] = {}
        idx = 0
        for group in self._opt.param_groups:
            for p in group["params"]:
                owners[id(p)] = idx % self._world_size
                idx += 1
        return owners

    def _all_params(self) -> list[torch.nn.Parameter]:
        out = []
        for group in self._opt.param_groups:
            out.extend(group["params"])
        return out

    def _build_buckets(
        self, params: list[torch.nn.Parameter]
    ) -> list[tuple[int, list[torch.nn.Parameter]]]:
        """Group parameters per owner and (device, dtype) into contiguous buckets up to ``_bucket_bytes``."""
        by_owner: dict[int, dict[tuple[torch.device, torch.dtype], list[torch.nn.Parameter]]] = {}
        solo: list[tuple[int, list[torch.nn.Parameter]]] = []
        for p in params:
            owner = self._param_owner[id(p)]
            if p.layout != torch.strided:
                solo.append((owner, [p]))
                continue
            by_owner.setdefault(owner, {}).setdefault((p.device, p.dtype), []).append(p)

        buckets: list[tuple[int, list[torch.nn.Parameter]]] = []
        for owner in sorted(by_owner):
            for group_params in by_owner[owner].values():
                cur: list[torch.nn.Parameter] = []
                cur_bytes = 0
                for p in group_params:
                    p_bytes = p.numel() * p.element_size()
                    if cur and cur_bytes + p_bytes > self._bucket_bytes:
                        buckets.append((owner, cur))
                        cur = []
                        cur_bytes = 0
                    cur.append(p)
                    cur_bytes += p_bytes
                if cur:
                    buckets.append((owner, cur))
        buckets.extend(solo)
        return buckets

    def _broadcast_params(self, params: list[torch.nn.Parameter]) -> None:
        if self._buckets_cache is None:
            self._buckets_cache = self._build_buckets(params)
        flatten: Any = torch._utils._flatten_dense_tensors
        unflatten: Any = torch._utils._unflatten_dense_tensors
        for owner, bucket in self._buckets_cache:
            src = self._global_src(owner)
            if len(bucket) == 1:
                dist.broadcast(bucket[0].data, src=src, group=self._pg)
                continue
            tensors = [p.data for p in bucket]
            flat = flatten(tensors)
            dist.broadcast(flat, src=src, group=self._pg)
            if self._rank != owner:
                for p_tensor, synced in zip(tensors, unflatten(flat, tensors)):
                    p_tensor.copy_(synced)

    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:
        """Local step on this rank's shard, then broadcast updated weights."""
        if self._world_size <= 1:
            # Single-rank passthrough.
            return self._opt.step(closure)

        has_closure = closure is not None
        closure_result: Any = None
        if has_closure:
            if isinstance(self._opt, torch.optim.LBFGS):
                raise NotImplementedError(
                    "ShardedOptimizer does not support multi-evaluation closures (e.g. LBFGS)"
                )
            assert closure is not None
            with torch.enable_grad():
                closure_result = closure()

        params = self._all_params()
        sig = self._params_signature(params)
        if sig != self._params_sig or any(id(p) not in self._param_owner for p in params):
            self._param_owner = self._partition_params()
            self._params_sig = sig
            self._buckets_cache = None

        # Save grads of params NOT owned by this rank, zero them so the local
        # optimizer doesn't update those params, then restore after step.
        saved_grads: dict[int, Optional[torch.Tensor]] = {}
        for p in params:
            if self._param_owner[id(p)] != self._rank:
                saved_grads[id(p)] = p.grad
                p.grad = None  # Tell the optimizer to skip this param.

        try:
            step_result = self._opt.step()
        finally:
            # Restore the grads we hid (other ranks need them for their step too if
            # the user calls step multiple times before zero_grad).
            for p in params:
                if id(p) in saved_grads:
                    p.grad = saved_grads[id(p)]

        # Broadcast each owner's updated parameters in coalesced buckets.
        self._broadcast_params(params)

        return closure_result if has_closure else step_result

    def zero_grad(self, set_to_none: bool = True) -> None:
        return self._opt.zero_grad(set_to_none=set_to_none)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self._opt.param_groups

    def state_dict(self) -> dict[str, Any]:
        return self._opt.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return self._opt.load_state_dict(state)


__all__ = ["ShardedOptimizer"]
