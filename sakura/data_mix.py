"""Data mixing: a sampler whose per-source weights a ``set_data_weights`` command changes while training runs.

:class:`ReweightableSampler` draws indices into the concatenation of several named sources (a
``torch.utils.data.ConcatDataset`` of the sources in the order of ``sizes``): each draw picks a source with
probability proportional to its weight, then an index in it uniformly, with replacement. ``set_weights`` changes
the mix for the draws that follow. Pass it as a ``DataLoader``'s ``sampler``; the loader draws indices in the
training process (in its workers only the batches are loaded), so a change takes effect after the batches the
loader has already prefetched (``num_workers * prefetch_factor`` with workers, none without).

Draws are deterministic for a ``seed`` and an epoch (:meth:`ReweightableSampler.set_epoch`), so replaying a run's
command log, which applies the same weights at the same steps, draws the same indices (with the same
prefetching).

:func:`apply_data_weights` is what the adapters call for a drained ``set_data_weights`` command.
"""
from __future__ import annotations

import bisect
import itertools
import logging
import math
import random
import threading
from typing import Any, Iterator, Mapping, Optional

_log = logging.getLogger(__name__)

#: Most sources a ``set_data_weights`` command may name.
MAX_SOURCES = 256


def check_weights(weights: Any, *, partial: bool = False) -> dict[str, float]:
    """``weights`` as a ``{source: weight}`` dict of finite numbers >= 0, else ValueError. A whole mix must have a
    positive sum; a ``partial`` one (a ``set_data_weights`` update, merged into the sampler's mix) may be all 0."""
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f"weights must be a non-empty mapping of source name to weight, got {weights!r}")
    if len(weights) > MAX_SOURCES:
        raise ValueError(f"weights name {len(weights)} sources; at most {MAX_SOURCES}")
    out: dict[str, float] = {}
    for name, w in weights.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"a source name must be a non-empty string, got {name!r}")
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
            raise ValueError(f"the weight of {name!r} must be a finite number >= 0, got {w!r}")
        out[name] = float(w)
    if not partial and sum(out.values()) <= 0:
        raise ValueError("weights must not all be 0")
    return out


class ReweightableSampler:
    """Indices into the concatenated ``sizes`` sources, drawn by weight (module doc).

    ``sizes``: ``{source: number of items}``, in the order the sources are concatenated. ``weights``: the
    starting mix (default: every source 1, so a draw is uniform over sources, not over items). ``num_samples``:
    indices per epoch (``len()``). ``seed``: with the epoch, fixes the draws.
    """

    def __init__(self, sizes: Mapping[str, int], weights: Optional[Mapping[str, float]] = None, *,
                 num_samples: int, seed: int = 0) -> None:
        if not sizes:
            raise ValueError("sizes must name at least one source")
        for name, n in sizes.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"a source name must be a non-empty string, got {name!r}")
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise ValueError(f"source {name!r} must have at least one item, got {n!r}")
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        self.sizes: dict[str, int] = dict(sizes)
        self.sources: tuple[str, ...] = tuple(self.sizes)
        self._offsets = [0, *itertools.accumulate(self.sizes.values())][:-1]
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = 0
        self._lock = threading.Lock()
        self._weights: dict[str, float] = {s: 1.0 for s in self.sources}
        self._cum: list[float] = []
        self._rebuild()
        if weights is not None:
            self.set_weights(weights)

    @property
    def weights(self) -> dict[str, float]:
        """The current mix, normalized to sum to 1."""
        with self._lock:
            total = sum(self._weights.values())
            return {s: w / total for s, w in self._weights.items()}

    def set_weights(self, weights: Mapping[str, float]) -> None:
        """Change the mix for the draws that follow. Sources left out keep their weight; an unknown source, a
        negative or non-finite weight, or a mix that sums to 0 raises ValueError and changes nothing."""
        new = check_weights(weights, partial=True)
        unknown = sorted(set(new) - set(self.sources))
        if unknown:
            raise ValueError(f"unknown data source(s) {', '.join(map(repr, unknown))}; known: "
                             f"{', '.join(self.sources)}")
        with self._lock:
            merged = {**self._weights, **new}
            if sum(merged.values()) <= 0:
                raise ValueError("weights must not all be 0")
            self._weights = merged
            self._rebuild()

    def set_epoch(self, epoch: int) -> None:
        """Draw the next epoch's indices from another stream (as ``DistributedSampler.set_epoch``)."""
        self.epoch = int(epoch)

    def _rebuild(self) -> None:
        self._cum = list(itertools.accumulate(self._weights[s] for s in self.sources))

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(f"{self.seed}:{self.epoch}")
        sizes = [self.sizes[s] for s in self.sources]
        for _ in range(self.num_samples):
            with self._lock:
                cum = self._cum
            # bisect_right lands on the first source whose cumulative weight is above the draw, so a source of
            # weight 0 (no width) is never picked.
            k = min(bisect.bisect_right(cum, rng.random() * cum[-1]), len(cum) - 1)
            yield self._offsets[k] + rng.randrange(sizes[k])


def apply_data_weights(sampler: Optional[ReweightableSampler], cmd: Any) -> bool:
    """Apply a drained ``set_data_weights`` command to ``sampler``. False, with an error logged, when there is no
    sampler or it refuses the weights (an unknown source): the mix is then unchanged."""
    if sampler is None:
        _log.error("set_data_weights command %s: the adapter has no data_sampler; not applied", cmd.id)
        return False
    try:
        sampler.set_weights(cmd.args["weights"])
    except ValueError as exc:
        _log.error("set_data_weights command %s not applied: %s", cmd.id, exc)
        return False
    return True


__all__ = ["MAX_SOURCES", "ReweightableSampler", "apply_data_weights", "check_weights"]
