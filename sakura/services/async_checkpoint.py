"""AsyncCheckpoint — dispatch state-dict writes off the training thread.

Trigger modes:
- every="epoch" — write every epoch
- every=N (int) — write every N epochs
- every="best" — write when `metric` improves (requires `metric` and `mode`), read from
  ``OnEpochEnd.metrics``; with ``source="async_eval"``, read from AsyncEval's ``OnEvalResult``
  instead, and the file is the snapshot that was scored (see below)
- every_seconds=T — write at the first epoch end at least T seconds after the previous
  write. Checkpoint cost is per *write*, not per epoch, so on fast epochs a time budget
  bounds the overhead (and the work lost on a crash) independently of epoch length.

`keep=N` retains the N most recent successfully saved epochs (or the N best
successfully saved checkpoints when ``every="best"``). Older files are deleted
only after their replacements finish writing; failed writes appear in
``history`` with ``failed=True`` (and ``skipped=True``), the epoch, path, and
exception type (``reason``).

Files are published atomically by the default writers (written into a temporary
staging directory beside the destination, then renamed via ``os.replace``, and
cleaned up automatically on failure), and ``on_train_end`` writes ``TRAIN_END_MARKER``
into ``dir`` once the last write has finished, so a reader that follows the directory
(``sakura.eval_watch.CheckpointWatcher``) never loads a partial file and knows when
the run is over.

`max_pending=K` (default 1) bounds in-flight writes: when K writes have not finished, a new
trigger is *skipped* (recorded in ``history`` as ``reason="backpressure"``) instead of
queueing another multi-hundred-MB state behind a slow disk. Periodic checkpoints are
redundant by construction, so dropping one is safe; an unbounded queue is not (memory grows
with every skipped-but-queued state). ``every="best"`` writes are never skipped.

The actual write logic is the user-supplied `writer(state, path) -> dict`
callable, dispatched via the configured Dispatcher so disk I/O doesn't
block training. Default writer (when not supplied) uses torch.save.

`state_provider=None` writes the weights of the epoch being checkpointed: the
``state_dict`` of the snapshot published for it through the runtime
(``SakuraRuntime.snapshot``, shared with AsyncEval at the same epoch end), or a
CPU copy of ``OnEpochEnd.model`` when there is none.

``every="best", source="async_eval"``: an async eval's result arrives epochs after the weights
it scored, so the service keeps (pins) the snapshot of every eval in flight, at each epoch end,
and on each ``OnEvalResult`` that improves ``metric`` writes the pinned snapshot that was scored,
named after its epoch. At most ``max_pending`` snapshots stay pinned: the oldest one over the cap
is released and recorded in ``history`` (``reason="pin_cap"``); if its result then improves,
nothing is written and the best is unchanged (``reason="snapshot_released"``). A result of a
synchronous eval (no snapshot) writes the live weights (``state_provider()`` when given, else a
copy of the model seen at ``OnTrainBegin``). All pins are released at train end. ``best``
names the checkpoint written last. Keep ``max_pending`` at least AsyncEval's own
``max_pending``, or a result can arrive for a snapshot already released.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Union

from sakura.dispatch.base import Dispatcher, Future
from sakura.events import OnEpochEnd, OnEvalResult, OnTrainBegin, OnTrainEnd
from sakura.service import BaseService
from sakura.snapshot import Snapshot, copy_state


#: Written into ``dir`` by rank 0 at the end of training, after the last checkpoint is on disk.
TRAIN_END_MARKER = ".sakura-train-end.json"


def _torch_save_writer(state: Any, path: str) -> dict[str, Any]:
    import torch

    parent = os.path.dirname(path) or "."
    # Stage in a unique temporary dir beside `path` so failures never leave partial
    # files or clobber an existing archive at `path`.
    with tempfile.TemporaryDirectory(dir=parent, prefix=".sakura-ckpt-") as staging:
        tmp = os.path.join(staging, os.path.basename(path))
        torch.save(state, tmp)
        os.replace(tmp, path)  # readers never see a half-written checkpoint
    return {"path": str(path)}


def _safetensors_save_writer(state: Any, path: str) -> dict[str, Any]:
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise ImportError(
            "AsyncCheckpoint(format='safetensors') requires the `safetensors` package"
        ) from exc
    import torch

    if not isinstance(state, Mapping):
        raise ValueError(
            f"safetensors writer requires a mapping of tensor names to tensors, "
            f"got {type(state).__name__}"
        )
    tensors: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError(
                f"safetensors writer requires string keys and torch.Tensor values "
                f"(got key={key!r}, value_type={type(value).__name__})"
            )
        tensors[key] = value.contiguous() if not value.is_contiguous() else value
    parent = os.path.dirname(path) or "."
    with tempfile.TemporaryDirectory(dir=parent, prefix=".sakura-ckpt-") as staging:
        tmp = os.path.join(staging, os.path.basename(path))
        save_file(tensors, tmp)
        os.replace(tmp, path)  # readers never see a half-written checkpoint
    return {"path": str(path)}


def _valid_metric(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    val = float(v)
    return val if math.isfinite(val) else None


@dataclass
class _PendingWrite:
    future: Future
    path: str
    epoch: int
    seq: int
    best_candidate: Optional[tuple[float, dict[str, Any]]] = None


class AsyncCheckpoint(BaseService):
    name = "async_checkpoint"
    priority = 85

    def __init__(
        self,
        *,
        dir: str,
        dispatcher: Dispatcher,
        state_provider: Optional[Callable[[], Any]] = None,
        every: Union[Literal["epoch", "best"], int] = "epoch",
        metric: Optional[str] = None,
        mode: Literal["min", "max"] = "min",
        format: Literal["torch", "safetensors"] = "torch",
        writer: Optional[Callable[[Any, str], dict[str, Any]]] = None,
        keep: Optional[int] = 3,
        every_seconds: Optional[float] = None,
        max_pending: int = 1,
        source: Optional[Literal["async_eval"]] = None,
    ):
        super().__init__()
        self._dir = dir
        self._dispatcher = dispatcher
        self._state_provider = state_provider
        self._runtime: Any = None
        self._every = every
        self._metric = metric
        self._mode = mode
        if format not in ("torch", "safetensors"):
            raise ValueError(f"format must be 'torch' or 'safetensors', got {format!r}")
        self._format = format
        if writer is not None:
            self._writer = writer
        elif format == "safetensors":
            self._writer = _safetensors_save_writer
        else:
            self._writer = _torch_save_writer
        if keep is not None and (isinstance(keep, bool) or keep < 1):
            raise ValueError("keep must be >= 1 or None")
        self._keep = keep
        if every_seconds is not None and every_seconds <= 0:
            raise ValueError("every_seconds must be > 0")
        self._every_seconds = every_seconds
        if max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        self._max_pending = int(max_pending)
        self._last_write_t: Optional[float] = None
        self._write_seq = 0
        self._written: dict[str, tuple[float, float]] = {}
        self._history: list[dict[str, Any]] = []
        self._pending: list[_PendingWrite] = []
        self._best_metric: Optional[float] = None
        os.makedirs(self._dir, exist_ok=True)
        try:  # a marker left by an earlier run in the same dir would stop a watcher too early
            os.remove(os.path.join(self._dir, TRAIN_END_MARKER))
        except OSError:
            pass
        if every == "best" and metric is None:
            raise ValueError("every='best' requires a `metric` name")
        if source not in (None, "async_eval"):
            raise ValueError(f"source must be None or 'async_eval', got {source!r}")
        if source is not None and every != "best":
            raise ValueError("source='async_eval' goes with every='best'")
        self._source = source
        self._pins: "OrderedDict[int, Snapshot]" = OrderedDict()
        self._pinned_upto = 0  # the highest snapshot version pinned so far
        self._live_model: Any = None
        self._best: Optional[dict[str, Any]] = None
        self.requires = ()  # explicit (already default; left here for clarity)

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def on_install(self, runtime: Any) -> None:
        self._runtime = runtime

    @property
    def best(self) -> Optional[dict[str, Any]]:
        """``every="best"``: the checkpoint written last (``epoch``, ``metric``, ``path``, and with
        ``source="async_eval"`` the ``snapshot_version`` and ``step`` that were scored); None before the first."""
        return dict(self._best) if self._best is not None else None

    def wants_snapshot(self) -> bool:
        """True when the checkpoint is taken from a per-epoch snapshot (no ``state_provider``, no ``source``): a loop
        that publishes one per epoch end (``SakuraRuntime.snapshot``) lets this service and AsyncEval share it."""
        return self._state_provider is None and self._source is None

    def on_train_begin(self, event: OnTrainBegin) -> None:
        self._live_model = event.model
        self._pins.clear()
        self._pinned_upto = 0

    def _state(self, event: OnEpochEnd) -> Any:
        if self._state_provider is not None:
            return self._state_provider()
        snapshot_for = getattr(self._runtime, "snapshot_for", None)
        if callable(snapshot_for):
            return snapshot_for(
                event.model, epoch=event.epoch, step=getattr(event, "global_step", None)
            )["state_dict"]
        return copy_state(event.model)

    def on_epoch_end(self, event: OnEpochEnd) -> None:
        if event.rank != 0:
            return
        if self._source == "async_eval":
            self._pin_in_flight()  # the evals AsyncEval submitted, up to this one
            return
        self._reap_done()
        if not self._should_write(event):
            return
        if self._every != "best" and len(self._pending) >= self._max_pending:
            self._history.append(
                {"epoch": event.epoch, "skipped": True, "reason": "backpressure"}
            )
            return
        path = os.path.join(self._dir, f"epoch_{event.epoch:04d}.{self._ext()}")
        best_candidate: Optional[tuple[float, dict[str, Any]]] = None
        if self._every == "best":
            v = _valid_metric(event.metrics.get(self._metric) if self._metric else None)
            if v is None or not self._improves(v):
                return
            best_candidate = (v, {"epoch": event.epoch, "metric": v, "path": path})
        state = self._state(event)
        self._submit_write(event.epoch, state, best_candidate=best_candidate, path=path)

    # ......................................................... best from async eval

    def _pin_in_flight(self) -> None:
        find = getattr(self._runtime, "find", None)
        evaluator = find("async_eval") if callable(find) else None
        in_flight = getattr(evaluator, "in_flight_snapshots", None)
        for snap in in_flight() if callable(in_flight) else []:
            version = int(snap["version"])
            if (
                version > self._pinned_upto
            ):  # each snapshot is pinned once: a released one stays released
                self._pins[version] = snap
                self._pinned_upto = version
        while len(self._pins) > self._max_pending:
            version, snap = self._pins.popitem(last=False)
            self._history.append(
                {
                    "epoch": snap["epoch"],
                    "snapshot_version": version,
                    "skipped": True,
                    "reason": "pin_cap",
                }
            )

    def on_eval_result(self, event: OnEvalResult) -> None:
        if self._source != "async_eval" or event.rank != 0:
            return
        snap = (
            self._pins.pop(event.snapshot_version, None)
            if event.snapshot_version is not None
            else None
        )
        self._reap_done()
        v = _valid_metric(event.metrics.get(self._metric) if self._metric else None)
        if v is None or not self._improves(v):
            return
        if event.snapshot_version is None:  # a synchronous eval scored the live weights
            if self._state_provider is not None:
                state = self._state_provider()
            elif self._live_model is not None:
                state = copy_state(self._live_model)
            else:
                self._history.append(
                    {"epoch": event.epoch, "skipped": True, "reason": "no_weights"}
                )
                return
        else:
            held = (
                snap
                if snap is not None
                else getattr(self._runtime, "snapshot_state", lambda _v: None)(
                    event.snapshot_version
                )
            )
            if held is None:
                self._history.append(
                    {
                        "epoch": event.epoch,
                        "snapshot_version": event.snapshot_version,
                        "skipped": True,
                        "reason": "snapshot_released",
                    }
                )
                return
            state = held["state_dict"]
        path = os.path.join(self._dir, f"epoch_{event.epoch:04d}.{self._ext()}")
        best_candidate = (
            v,
            {
                "epoch": event.epoch,
                "metric": v,
                "path": path,
                "snapshot_version": event.snapshot_version,
                "step": event.step,
            },
        )
        self._submit_write(event.epoch, state, best_candidate=best_candidate, path=path)

    def _is_better(self, v: float, current: float) -> bool:
        return v < current if self._mode == "min" else v > current

    def _best_threshold(self) -> Optional[float]:
        best = self._best_metric
        for entry in self._pending:
            if entry.best_candidate is None:
                continue
            val = entry.best_candidate[0]
            if best is None or self._is_better(val, best):
                best = val
        return best

    def _improves(self, v: float) -> bool:
        val = _valid_metric(v)
        if val is None:
            return False
        threshold = self._best_threshold()
        if threshold is None:
            return True
        return self._is_better(val, threshold)

    def _submit_write(
        self,
        epoch: int,
        state: Any,
        *,
        best_candidate: Optional[tuple[float, dict[str, Any]]] = None,
        path: Optional[str] = None,
    ) -> Optional[str]:
        """Dispatch one write (``every="best"`` writes are never skipped for backpressure). The path, or None when
        the dispatcher refused it (recorded in ``history``)."""
        self._reap_done()
        target = path or os.path.join(self._dir, f"epoch_{epoch:04d}.{self._ext()}")
        try:
            fut = self._dispatcher.submit(self._writer, state, target)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001
            self._history.append(
                {
                    "epoch": epoch,
                    "path": target,
                    "skipped": True,
                    "failed": True,
                    "reason": type(exc).__name__,
                }
            )
            return None
        self._last_write_t = time.monotonic()
        self._write_seq += 1
        self._pending.append(
            _PendingWrite(
                future=fut,
                path=target,
                epoch=epoch,
                seq=self._write_seq,
                best_candidate=best_candidate,
            )
        )
        self._reap_done()
        return target

    def on_train_end(self, event: OnTrainEnd) -> None:
        self._pins.clear()  # every pin is released at train end
        # Drain every pending write before rotating and writing the end marker.
        pending = self._pending
        self._pending = []
        for entry in pending:
            self._resolve_entry(entry)
        self._rotate()
        if getattr(event, "rank", 0) == 0:
            self._write_train_end_marker()

    def _write_train_end_marker(self) -> None:
        marker = os.path.join(self._dir, TRAIN_END_MARKER)
        ordered = [
            os.path.basename(p)
            for p, _ in sorted(self._written.items(), key=lambda kv: kv[1])
        ]
        payload = {"checkpoints": ordered, "ended_at": time.time()}
        try:
            with tempfile.TemporaryDirectory(
                dir=self._dir, prefix=".sakura-marker-"
            ) as staging:
                tmp = os.path.join(staging, TRAIN_END_MARKER)
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh)
                os.replace(tmp, marker)
        except OSError:
            pass  # the marker only helps readers; never fail training over it

    def _ext(self) -> str:
        return "pt" if self._format == "torch" else "safetensors"

    def _should_write(self, event: OnEpochEnd) -> bool:
        if self._every == "best":
            v = _valid_metric(event.metrics.get(self._metric) if self._metric else None)
            return v is not None and self._improves(v)
        if self._every_seconds is not None:
            return (
                self._last_write_t is None
                or time.monotonic() - self._last_write_t >= self._every_seconds
            )
        if self._every == "epoch":
            return True
        if isinstance(self._every, int) and not isinstance(self._every, bool):
            return (event.epoch % self._every) == 0
        return False

    def _retention_key(self, entry: _PendingWrite) -> tuple[float, float]:
        if entry.best_candidate is not None:
            val = entry.best_candidate[0]
            score = -val if self._mode == "min" else val
            return (score, float(entry.seq))
        return (float(entry.epoch), float(entry.seq))

    def _resolve_entry(self, entry: _PendingWrite) -> None:
        fut = entry.future
        exc: Optional[BaseException] = None
        exc_fn = getattr(fut, "exception", None)
        if callable(exc_fn):
            try:
                exc = exc_fn()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as e:  # noqa: BLE001
                exc = e
        result_val: Any = None
        if exc is None:
            try:
                r = fut.result()
                result_val = r.value if hasattr(r, "value") else r
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as e:  # noqa: BLE001
                exc = e
        if exc is not None:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise exc
            self._history.append(
                {
                    "epoch": entry.epoch,
                    "path": entry.path,
                    "skipped": True,
                    "failed": True,
                    "reason": type(exc).__name__,
                }
            )
            return
        if isinstance(result_val, dict):
            self._history.append(result_val)
        self._written[entry.path] = self._retention_key(entry)
        if entry.best_candidate is not None:
            val, info = entry.best_candidate
            if self._best_metric is None or self._is_better(val, self._best_metric):
                self._best_metric = val
                self._best = dict(info)

    def _reap_done(self) -> None:
        still: list[_PendingWrite] = []
        for entry in self._pending:
            if entry.future.done():
                self._resolve_entry(entry)
            else:
                still.append(entry)
        self._pending = still
        self._rotate()

    def _rotate(self) -> None:
        """Delete the oldest (or worst, for ``every='best'``) completed files beyond ``keep``."""
        if self._keep is None:
            return
        while len(self._written) > self._keep:
            old = min(self._written, key=self._written.__getitem__)
            self._written.pop(old)
            try:
                os.remove(old)
            except OSError:
                pass


__all__ = ["AsyncCheckpoint", "TRAIN_END_MARKER"]
