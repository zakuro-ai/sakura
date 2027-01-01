"""ZakuroDispatcher — wraps zakuro.Compute for users with existing Zakuro infra.

Loses the sakura-wire codec wins (Zakuro's wire format is its own); kept for
backward compatibility and for users who want to leverage Zakuro's worker
allocation features.
"""
from __future__ import annotations

import collections
import math
import threading
import time
from typing import Any, Callable, Optional

from sakura.dispatch.base import Dispatcher, Future, Result

_FN_CACHE_CAP = 64


class _ZkFuture(Future):
    def __init__(self, value: Any, exc: Optional[BaseException], elapsed_us: int) -> None:
        self._value = value
        self._exc = exc
        self._elapsed_us = elapsed_us

    def result(self, timeout: Optional[float] = None) -> Result:
        if self._exc is not None:
            raise self._exc
        return Result(value=self._value, elapsed_us=self._elapsed_us)

    def done(self) -> bool:
        return True

    def cancel(self) -> bool:
        return False


class ZakuroDispatcher(Dispatcher):
    """Wraps zakuro.Compute and dispatches via @zk.fn."""

    def __init__(self, zk_compute: Any):
        self._zk_compute = zk_compute
        self._lock = threading.Lock()
        # Bounded LRU mapping id(callable) -> (callable, zk.Fn) so repeated calls
        # reuse the same @zk.fn wrapper and preserve deterministic pickled bytes
        # for worker-side ZAKURO_FN_CACHE hits.
        self._fn_cache: collections.OrderedDict[int, tuple[Callable[..., Any], Any]] = (
            collections.OrderedDict()
        )

    def _get_wrapped(self, fn: Callable[..., Any]) -> Any:
        import zakuro as zk

        key = id(fn)
        with self._lock:
            hit = self._fn_cache.get(key)
            if hit is not None and hit[0] is fn:
                self._fn_cache.move_to_end(key)
                return hit[1]
        wrapped = fn if (hasattr(fn, "to") and hasattr(fn, "_func")) else zk.fn(fn)
        with self._lock:
            self._fn_cache[key] = (fn, wrapped)
            self._fn_cache.move_to_end(key)
            while len(self._fn_cache) > _FN_CACHE_CAP:
                self._fn_cache.popitem(last=False)
        return wrapped

    def submit(
        self,
        callable: Callable[..., Any],
        *args: Any,
        timeout_ms: Optional[int] = None,
        **kwargs: Any,
    ) -> Future:
        timeout_s: Optional[float] = None
        if timeout_ms is not None:
            if isinstance(timeout_ms, bool) or not (math.isfinite(timeout_ms) and timeout_ms > 0):
                raise ValueError(f"timeout_ms must be a finite number > 0, got {timeout_ms!r}")
            timeout_s = float(timeout_ms) / 1000.0

        wrapped = self._get_wrapped(callable)
        target = wrapped.to(self._zk_compute)

        t0 = time.perf_counter_ns()
        if timeout_s is None:
            try:
                value = target(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                return _ZkFuture(value=None, exc=exc,
                                  elapsed_us=(time.perf_counter_ns() - t0) // 1000)
            return _ZkFuture(value=value, exc=None,
                              elapsed_us=(time.perf_counter_ns() - t0) // 1000)

        done = threading.Event()
        outcome: list[Any] = [None, None]  # [value, exc]

        def _invoke() -> None:
            try:
                outcome[0] = target(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001
                outcome[1] = exc
            finally:
                done.set()

        th = threading.Thread(target=_invoke, daemon=True)
        th.start()
        if not done.wait(timeout=timeout_s):
            return _ZkFuture(
                value=None,
                exc=TimeoutError(f"ZakuroDispatcher submit exceeded timeout_ms={timeout_ms}"),
                elapsed_us=(time.perf_counter_ns() - t0) // 1000,
            )
        return _ZkFuture(
            value=outcome[0],
            exc=outcome[1],
            elapsed_us=(time.perf_counter_ns() - t0) // 1000,
        )

    def stats(self) -> dict[str, Any]:
        return {"kind": "zakuro"}


__all__ = ["ZakuroDispatcher"]
