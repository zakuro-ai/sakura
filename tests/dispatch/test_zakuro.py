"""ZakuroDispatcher: wraps zakuro.Compute. Skipped when zakuro-ai is not installed."""
from __future__ import annotations

import threading
import time

import pytest

zakuro = pytest.importorskip("zakuro")

from sakura.dispatch.zakuro import ZakuroDispatcher


def _square(x):
    return int(x.sum()) ** 2


class _InProcessCompute:
    """Deterministic compute stub that runs the wrapped fn in-process via dispatch()."""

    def __init__(self):
        self.fns: list[object] = []

    def dispatch(self, fn, args, kwargs):
        self.fns.append(fn)
        return fn._func(*args, **kwargs)


def test_zakuro_dispatcher_passes_through_to_zk_compute(monkeypatch):
    """End-to-end: real ZakuroDispatcher uses zk.Compute() (standalone fallback)."""
    import numpy as np

    monkeypatch.setenv("ZAKURO_STANDALONE", "force")
    zk_compute = zakuro.Compute()  # standalone in-process fallback
    d = ZakuroDispatcher(zk_compute)
    fut = d.submit(_square, np.array([1, 2, 3], dtype=np.int64))
    result = fut.result(timeout=5.0)
    assert result.value == (1 + 2 + 3) ** 2


def test_zakuro_dispatcher_caches_fn_wrapper_for_fn_cache(monkeypatch):
    """Repeated submits of the same callable reuse the same @zk.fn wrapper
    instead of building a fresh closure every call."""
    import numpy as np

    wrap_calls = 0
    orig_fn = zakuro.fn

    def _spy_fn(func=None):
        nonlocal wrap_calls
        wrap_calls += 1
        return orig_fn(func)

    monkeypatch.setattr(zakuro, "fn", _spy_fn)
    compute = _InProcessCompute()
    d = ZakuroDispatcher(compute)

    r1 = d.submit(_square, np.array([1, 2], dtype=np.int64)).result()
    r2 = d.submit(_square, np.array([3, 4], dtype=np.int64)).result()
    assert r1.value == 9 and r2.value == 49
    assert wrap_calls == 1, f"expected @zk.fn called once, got {wrap_calls}"
    assert len(compute.fns) == 2 and compute.fns[0] is compute.fns[1]
    assert compute.fns[0].serialize() == compute.fns[1].serialize()  # type: ignore[attr-defined]


def test_zakuro_dispatcher_enforces_timeout_ms():
    compute = _InProcessCompute()
    d = ZakuroDispatcher(compute)
    for bad in (0, -5, True):
        with pytest.raises(ValueError, match="timeout_ms"):
            d.submit(lambda: 1, timeout_ms=bad)  # type: ignore[arg-type]

    release = threading.Event()
    try:
        t0 = time.perf_counter()
        fut = d.submit(lambda: release.wait(timeout=5.0), timeout_ms=40)
        assert time.perf_counter() - t0 < 0.5
        with pytest.raises(TimeoutError, match="timeout_ms"):
            fut.result()
    finally:
        release.set()
