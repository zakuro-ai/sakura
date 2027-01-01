"""ThreadDispatcher — run callables on a Python thread for in-process parallelism.

Trades subprocess+QUIC overhead (LocalDispatcher) for the GIL: works because
torch's C++ kernels release the GIL during compute, so a thread-side eval
runs in true parallel with the main training thread for tensor ops. Pure
Python work between kernels still serializes through the GIL.

When to use:
- AsyncEval / AsyncCheckpoint where the overlap target is a tensor-heavy
  function (forward, backward, save). Thread overlap captures the win
  without a 50ms+ subprocess round-trip per epoch.
- In-process testing where InThreadDispatcher is too synchronous to
  exercise concurrency code paths.

When NOT to use:
- Pure-Python overlap targets (string munging, etc.) — GIL serializes
  these; LocalDispatcher's subprocess is the only true parallelism path.
- Hard isolation (eval crashes shouldn't take down training) —
  LocalDispatcher's subprocess is what isolates.

`max_workers` controls in-flight concurrency; submissions beyond that
queue. Backpressure semantics match the other dispatchers: oldest
in-flight blocks at submit-time when the pool is saturated.
"""
from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from concurrent.futures import Future as _StdFuture, ThreadPoolExecutor
from typing import Any, Callable, Optional

from sakura.dispatch.base import Dispatcher, Future, Result


class _ThreadFuture(Future):
    """Sakura Future wrapping a stdlib concurrent.futures.Future."""

    def __init__(
        self,
        std_future: _StdFuture[tuple[Any, int]],
        t_submit: int,
        deadline: Optional[float] = None,
    ):
        self._fut = std_future
        self._t_submit = t_submit
        self._deadline = deadline

    def result(self, timeout: Optional[float] = None) -> Result:
        eff_timeout = timeout
        if self._deadline is not None:
            remaining = max(0.0, self._deadline - time.perf_counter())
            eff_timeout = remaining if eff_timeout is None else min(eff_timeout, remaining)
        try:
            value, t_done = self._fut.result(timeout=eff_timeout)
        except concurrent.futures.TimeoutError as exc:
            # Python 3.10's concurrent.futures.TimeoutError does not subclass builtin TimeoutError.
            raise TimeoutError("ThreadDispatcher future timed out") from exc
        elapsed_us = max(0, (t_done - self._t_submit) // 1000)
        return Result(value=value, elapsed_us=elapsed_us)

    def done(self) -> bool:
        return self._fut.done()

    def cancel(self) -> bool:
        return self._fut.cancel()


class ThreadDispatcher(Dispatcher):
    """Dispatch to a Python thread pool.

    Real parallelism for tensor-heavy callables (torch releases the GIL in
    C++ kernels). The default pool has `max_workers=1` because the typical
    use case (AsyncEval) has at most one in-flight eval per epoch — bigger
    pools just hold extra state without speeding anything up.
    """

    def __init__(self, *, max_workers: int = 1):
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)),
                                         thread_name_prefix="sakura-thread")
        self._closed = False
        self._lock = threading.Lock()
        self._futures: set[_StdFuture[Any]] = set()

    def _discard_future(self, fut: _StdFuture[Any]) -> None:
        with self._lock:
            self._futures.discard(fut)

    def submit(
        self,
        callable: Callable[..., Any],
        *args: Any,
        timeout_ms: Optional[int] = None,
        **kwargs: Any,
    ) -> Future:
        deadline: Optional[float] = None
        if timeout_ms is not None:
            if isinstance(timeout_ms, bool) or not (math.isfinite(timeout_ms) and timeout_ms > 0):
                raise ValueError(f"timeout_ms must be a finite number > 0, got {timeout_ms!r}")
            deadline = time.perf_counter() + float(timeout_ms) / 1000.0
        with self._lock:
            if self._closed:
                raise RuntimeError("ThreadDispatcher is shutdown; cannot submit")
            t0 = time.perf_counter_ns()

            def _run() -> tuple[Any, int]:
                val = callable(*args, **kwargs)
                return val, time.perf_counter_ns()

            std_fut = self._pool.submit(_run)
            self._futures.add(std_fut)
        std_fut.add_done_callback(self._discard_future)
        return _ThreadFuture(std_fut, t0, deadline=deadline)

    def shutdown(self, *, timeout_s: float = 30.0) -> None:
        if isinstance(timeout_s, bool) or not (math.isfinite(timeout_s) and timeout_s >= 0):
            raise ValueError(f"timeout_s must be a finite number >= 0, got {timeout_s!r}")
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._futures)
        for fut in pending:
            fut.cancel()
        still_running = [fut for fut in pending if not fut.done()]
        not_done: set[_StdFuture[Any]] = set()
        if still_running:
            _, not_done = concurrent.futures.wait(still_running, timeout=float(timeout_s))
        self._pool.shutdown(wait=not not_done, cancel_futures=True)

    def stats(self) -> dict[str, Any]:
        return {"kind": "thread"}


__all__ = ["ThreadDispatcher"]
