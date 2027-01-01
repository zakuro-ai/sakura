"""ProcessDispatcher — run callables in a persistent spawned worker process.

Why not ``ThreadDispatcher``? Threads share the training loop's GIL. A training loop
that is launch-bound (many small kernels, eager Python) is slowed down by *any* Python
work running beside it: measured, a thread writing a 146 MB checkpoint made the
concurrent training epochs 2.4x slower, cancelling the overlap win. A separate process
has its own GIL, so the work really runs in parallel.

Why not ``LocalDispatcher``? That one cloudpickles every argument and ships it over QUIC;
for multi-hundred-MB state dicts the serialisation cost lands on the caller. Here tensors
travel through ``torch.multiprocessing`` shared memory: the caller pays one memcpy (done
by the queue's feeder thread, not the training thread) and the worker maps the same pages.

Usage::

    disp = ProcessDispatcher(initializer=build_eval_state, initargs=(cfg,), nice=5)
    fut = disp.submit(write_checkpoint, cpu_state_dict, "ckpt/epoch_3.pt")
    fut.result().value

Trust model: the worker is a child process of this process (same user, local OS pipes, no
network), so cloudpickle here crosses no trust boundary. This dispatcher must not be pointed at
an untrusted peer; the network dispatchers (``RemoteDispatcher``/``LocalDispatcher``) are where
SAK-0016 applies.

Callables are cloudpickled (lambdas / closures are fine). Heavy, reusable objects (a model
replica, a data loader) should be built once by ``initializer`` and read inside callables via
:func:`worker_state`. Entry points that launch a ``ProcessDispatcher`` must be importable
under the ``spawn`` start method (guard scripts with ``if __name__ == "__main__":``).
"""
from __future__ import annotations

import itertools
import os
import threading
import time
import traceback
from typing import Any, Callable, Optional

import cloudpickle  # type: ignore[import-untyped]
import torch.multiprocessing as tmp

from sakura.dispatch.base import Dispatcher, Future, Result, WorkerLostError

_STATE: dict[str, Any] = {}

# --- tensor packing -------------------------------------------------------------------
# Sending N tensors through torch.multiprocessing's default (file_descriptor) strategy
# costs N open file descriptors per message; a state dict has hundreds of tensors and a
# few epochs exhaust the default ulimit ("Too many open files"). Instead every message
# carries its tensors in ONE flat shared uint8 buffer plus a small spec of views.
_ALIGN = 64


class _TensorRef:
    __slots__ = ("shape", "dtype", "offset", "nbytes")

    def __init__(self, shape: tuple[int, ...], dtype: Any, offset: int, nbytes: int) -> None:
        self.shape, self.dtype, self.offset, self.nbytes = shape, dtype, offset, nbytes


def _pack(obj: Any) -> tuple[Any, Any]:
    """Replace every tensor in ``obj`` by a ref into one shared flat buffer.

    Returns ``(skeleton, flat)``; ``flat`` is None when ``obj`` holds no tensors."""
    import torch

    tensors: list[Any] = []
    refs: list[_TensorRef] = []
    cursor = 0

    def walk(x: Any) -> Any:
        nonlocal cursor
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu().contiguous()
            nbytes = t.numel() * t.element_size()
            ref = _TensorRef(tuple(t.shape), t.dtype, cursor, nbytes)
            cursor += (nbytes + _ALIGN - 1) // _ALIGN * _ALIGN
            tensors.append(t)
            refs.append(ref)
            return ref
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)) and not hasattr(x, "_fields"):
            return type(x)(walk(v) for v in x)
        return x

    skeleton = walk(obj)
    if not tensors:
        return skeleton, None
    flat = torch.empty(max(cursor, 1), dtype=torch.uint8)
    flat.share_memory_()  # type: ignore[no-untyped-call]
    for t, ref in zip(tensors, refs):
        if ref.nbytes:
            flat[ref.offset : ref.offset + ref.nbytes].copy_(t.reshape(-1).view(torch.uint8))
    return skeleton, flat


def _unpack(skeleton: Any, flat: Any) -> Any:
    """Inverse of :func:`_pack`. Tensors are independent copies (one memcpy, done in the
    receiving process): views into the flat uint8 buffer would alias each other's storage,
    which e.g. ``torch.save`` rejects, and would let a callable scribble on shared memory."""
    import torch

    def walk(x: Any) -> Any:
        if isinstance(x, _TensorRef):
            if x.nbytes == 0:
                return torch.empty(x.shape, dtype=x.dtype)
            return flat[x.offset : x.offset + x.nbytes].view(x.dtype).reshape(x.shape).clone()
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)) and not hasattr(x, "_fields"):
            return type(x)(walk(v) for v in x)
        return x

    return walk(skeleton)


def worker_state() -> dict[str, Any]:
    """Inside a ProcessDispatcher worker: the dict holding the ``initializer`` result
    under the ``"init"`` key (empty in the parent process)."""
    return _STATE


def _pack_exception(exc: BaseException) -> tuple[Optional[bytes], str]:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        return cloudpickle.dumps(exc), tb
    except Exception:  # noqa: BLE001 — unpicklable exception: fall back to text
        return None, tb


def _worker_main(req_q: Any, res_q: Any, nice: int, torch_threads: Optional[int]) -> None:
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass
    if torch_threads is not None:
        import torch

        torch.set_num_threads(torch_threads)
    try:
        # The initializer arrives as the first queue message (not as a spawn argument):
        # ``Process.start()`` blocks the parent until the child has re-imported ``__main__``
        # whenever the spawn payload exceeds the pipe buffer, which would stall the
        # training loop for seconds; the queue is fed by a background thread.
        init_blob = req_q.get()
        if init_blob is not None:
            # Local child-process pipe, not the wire (module docstring, SAK-0016).
            fn, args, kwargs = cloudpickle.loads(init_blob)  # nosemgrep: sakura.deserialization.cloudpickle-loads-untrusted
            _STATE["init"] = fn(*args, **kwargs)
        res_q.put((-1, True, None))
    except BaseException as exc:  # noqa: BLE001
        res_q.put((-1, False, _pack_exception(exc)))
        return
    while True:
        msg = req_q.get()
        if msg is None:
            return
        rid, fn_blob, skeleton, flat = msg
        t0 = time.perf_counter_ns()
        try:
            args, kwargs = _unpack(skeleton, flat)
            # Local child-process pipe, not the wire (module docstring, SAK-0016).
            value = cloudpickle.loads(fn_blob)(*args, **kwargs)  # nosemgrep: sakura.deserialization.cloudpickle-loads-untrusted
            del args, kwargs, flat, msg
            res_q.put((rid, True, (_pack(value), (time.perf_counter_ns() - t0) // 1000)))
        except BaseException as exc:  # noqa: BLE001
            res_q.put((rid, False, _pack_exception(exc)))


class _ProcessFuture(Future):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._ok = True
        self._lost = False
        self._payload: Any = None
        self._result: Optional[Result] = None
        self._cancelled = False

    def _set(self, ok: bool, payload: Any, *, lost: bool = False) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._ok, self._payload, self._lost = ok, payload, lost
            self._event.set()

    def result(self, timeout: Optional[float] = None) -> Result:
        if not self._event.wait(timeout):
            raise TimeoutError("ProcessDispatcher future not ready")
        with self._lock:
            if self._cancelled:
                raise RuntimeError("future was cancelled")
            if self._ok:
                if self._result is None:
                    (skeleton, flat), elapsed_us = self._payload
                    # Release the shared-memory buffer as soon as tensors are unpacked.
                    self._payload = None
                    try:
                        value = _unpack(skeleton, flat)
                    finally:
                        del flat
                    self._result = Result(value=value, elapsed_us=elapsed_us)
                return self._result
            blob, tb = self._payload
            lost = self._lost
        if lost:
            raise WorkerLostError(f"ProcessDispatcher: {tb}")
        if blob is not None:
            try:
                # Local child-process pipe, not the wire (module docstring, SAK-0016).
                exc = cloudpickle.loads(blob)  # nosemgrep: sakura.deserialization.cloudpickle-loads-untrusted
            except Exception:  # noqa: BLE001
                exc = None
            if isinstance(exc, BaseException):
                raise exc
        raise RuntimeError(f"ProcessDispatcher task failed in worker:\n{tb}")

    def done(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> bool:
        with self._lock:
            if self._event.is_set():
                return False
            self._cancelled = True
            self._payload = None
            self._event.set()
            return True


class ProcessDispatcher(Dispatcher):
    """Persistent worker process fed through shared-memory queues.

    Args:
        initializer, initargs: run once in the worker before the first task; its return
            value is available through :func:`worker_state` (``["init"]``). A respawned
            worker runs it again.
        nice: ``os.nice`` increment applied in the worker so background work yields to
            the training process (POSIX).
        torch_threads: ``torch.set_num_threads`` in the worker (default: torch's choice).
        startup_timeout_s: how long to wait for the worker (spawn + imports + initializer)
            before the first ``result()`` raises. Submissions made earlier are queued.
        max_restarts: how many times a worker that died after it was ready is respawned
            (``None``: always). The calls it was running or had queued fail with
            :class:`~sakura.dispatch.base.WorkerLostError`; calls submitted after the death
            was noticed go to the new worker. Once the restarts are spent, every call fails
            with ``WorkerLostError``. A worker that dies before it is ready the first time,
            or whose initializer raises, is not respawned (``wait_ready`` raises).
        restart_backoff_s, max_backoff_s: the wait before a respawn doubles with every
            death since the last call that succeeded, from ``restart_backoff_s`` up to
            ``max_backoff_s``, so a worker that dies on every call does not spin.
    """

    def __init__(
        self,
        *,
        initializer: Optional[Callable[..., Any]] = None,
        initargs: tuple[Any, ...] = (),
        initkwargs: Optional[dict[str, Any]] = None,
        nice: int = 0,
        torch_threads: Optional[int] = None,
        startup_timeout_s: float = 120.0,
        max_restarts: Optional[int] = 5,
        restart_backoff_s: float = 0.5,
        max_backoff_s: float = 30.0,
    ) -> None:
        if max_restarts is not None and max_restarts < 0:
            raise ValueError("max_restarts must be >= 0 or None")
        self._ctx = tmp.get_context("spawn")
        self._nice, self._torch_threads = nice, torch_threads
        self._init_blob = (
            cloudpickle.dumps((initializer, initargs, initkwargs or {})) if initializer is not None else None
        )
        self._max_restarts = max_restarts
        self._backoff_s = max(0.0, float(restart_backoff_s))
        self._max_backoff_s = max(self._backoff_s, float(max_backoff_s))
        self._restarts = 0
        self._deaths_in_a_row = 0
        self._ever_ready = False
        self._gave_up: Optional[str] = None
        self._backlog: Optional[list[Any]] = None  # messages held while the worker is respawned
        self._closing = threading.Event()
        self._start_worker()
        self._ids = itertools.count()
        self._pending: dict[int, _ProcessFuture] = {}
        self._lock = threading.Lock()
        self._closed = False
        self._ready = threading.Event()
        self._init_error: Optional[tuple[Optional[bytes], str]] = None
        self._startup_timeout_s = startup_timeout_s
        self._n_done = 0
        self._collector = threading.Thread(target=self._collect, name="sakura-process-collector", daemon=True)
        self._collector.start()

    def _start_worker(self) -> None:
        self._req = self._ctx.Queue()
        self._res = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_worker_main,
            args=(self._req, self._res, self._nice, self._torch_threads),
            daemon=True,
            name="sakura-process-worker",
        )
        self._proc.start()
        self._req.put(self._init_blob)

    # ------------------------------------------------------------------ public

    def submit(
        self,
        callable: Callable[..., Any],
        *args: Any,
        timeout_ms: Optional[int] = None,
        **kwargs: Any,
    ) -> Future:
        with self._lock:
            if self._closed:
                raise RuntimeError("ProcessDispatcher is shutdown; cannot submit")
            if self._gave_up is not None:
                fut = _ProcessFuture()
                fut._set(False, (None, self._gave_up), lost=True)
                return fut
        fut = _ProcessFuture()
        skeleton, flat = _pack((args, kwargs))
        blob = cloudpickle.dumps(callable)
        with self._lock:
            if self._closed:
                del flat
                raise RuntimeError("ProcessDispatcher is shutdown; cannot submit")
            if self._gave_up is not None:
                del flat
                fut._set(False, (None, self._gave_up), lost=True)
                return fut
            rid = next(self._ids)
            self._pending[rid] = fut
            msg = (rid, blob, skeleton, flat)
            if self._backlog is not None:
                self._backlog.append(msg)  # the worker is being respawned: sent to the new one
            else:
                self._req.put(msg)
        return fut

    def wait_ready(self, timeout: Optional[float] = None) -> None:
        """Block until the worker finished spawning and running the initializer."""
        if not self._ready.wait(timeout if timeout is not None else self._startup_timeout_s):
            raise TimeoutError("ProcessDispatcher worker did not start in time")
        if self._init_error is not None:
            blob, tb = self._init_error
            raise RuntimeError(f"ProcessDispatcher initializer failed:\n{tb}")

    def shutdown(self, *, timeout_s: float = 30.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._backlog = None
            proc, req, res = self._proc, self._req, self._res
        self._closing.set()
        try:
            try:
                req.put(None)
            except (OSError, ValueError):  # queue or pipe already closed
                pass
            proc.join(timeout_s)
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(5.0)
            if proc.is_alive():
                proc.kill()
                proc.join(5.0)
            self._fail_pending("dispatcher shut down")
            self._collector.join(2.0)
            for q in (req, res):
                try:
                    q.cancel_join_thread()
                    q.close()
                except (OSError, ValueError):  # queue already closed during respawn
                    pass

    def stats(self) -> dict[str, Any]:
        proc = self._proc
        return {"kind": "process", "pid": proc.pid, "alive": proc.is_alive(),
                "completed": self._n_done, "restarts": self._restarts, "gave_up": self._gave_up is not None}

    # ---------------------------------------------------------------- internal

    def _collect(self) -> None:
        while True:
            why = self._collect_from(self._proc, self._res)
            if why is None:
                return
            self._fail_pending(why, lost=True)
            if not self._respawn():
                with self._lock:
                    self._backlog = None
                    if self._gave_up is None:
                        self._gave_up = why
                self._fail_pending(self._gave_up or why, lost=True)
                self._ready.set()
                return

    def _collect_from(self, proc: Any, res: Any) -> Optional[str]:
        """Route one worker's results until it dies (returns why) or the dispatcher closes (returns None)."""
        import queue

        while True:
            try:
                rid, ok, payload = res.get(timeout=0.25)
            except queue.Empty:
                if not proc.is_alive():
                    with self._lock:
                        self._backlog = []  # later submits wait for the respawned worker
                    if not self._ever_ready and self._init_error is None:
                        self._init_error = (None, "worker process died before it was ready")
                    return f"worker process {proc.pid} died (exit code {proc.exitcode})"
                if self._closed and not self._pending:
                    return None
                continue
            except (EOFError, OSError, ValueError):
                self._fail_pending("result channel closed")
                return None
            if rid == -1:
                if not ok:
                    self._init_error = payload
                    self._fail_pending("worker initializer failed")
                self._ever_ready = True
                self._ready.set()
                continue
            with self._lock:
                fut = self._pending.pop(rid, None)
            self._n_done += 1
            if ok:
                self._deaths_in_a_row = 0
            if fut is not None:
                fut._set(ok, payload)

    def _respawn(self) -> bool:
        """Start a new worker after a backoff; False when the dispatcher closed or must not respawn."""
        if self._closed or self._init_error is not None:
            return False
        if self._max_restarts is not None and self._restarts >= self._max_restarts:
            self._gave_up = f"worker died {self._restarts + 1} times; not respawned (max_restarts={self._max_restarts})"
            self._proc.join(timeout=1.0)
            return False
        delay = min(self._max_backoff_s, self._backoff_s * (2 ** min(self._deaths_in_a_row, 30)))
        self._deaths_in_a_row += 1
        if self._closing.wait(delay):
            return False
        old_proc, old_req, old_res = self._proc, self._req, self._res
        with self._lock:
            if self._closed:
                return False
            self._start_worker()
            self._restarts += 1
            backlog, self._backlog = self._backlog or [], None
            for msg in backlog:
                self._req.put(msg)
        old_proc.join(timeout=5.0)
        for q in (old_req, old_res):  # nobody reads them any more: never wait on their feeder threads
            q.cancel_join_thread()
            q.close()
        return True

    def _fail_pending(self, why: str, *, lost: bool = False) -> None:
        with self._lock:
            pending, self._pending = self._pending, {}
            if self._backlog:  # messages for the next worker keep their futures
                held = {m[0] for m in self._backlog}
                self._pending = {rid: f for rid, f in pending.items() if rid in held}
                pending = {rid: f for rid, f in pending.items() if rid not in held}
        for fut in pending.values():
            fut._set(False, (None, why), lost=lost)


__all__ = ["ProcessDispatcher", "worker_state"]
