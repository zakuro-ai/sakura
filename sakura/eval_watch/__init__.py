"""CheckpointWatcher: evaluate checkpoints from disk, during a run or after it.

``AsyncEval`` scores the model while the training process is alive: it evaluates an
in-memory snapshot at epoch end. Nothing scores a run from its checkpoint files, so a
finished run cannot be re-scored with a new metric or validation set, a crashed evaluator
cannot be restarted on its own, and evaluation cannot run as a separate job that shares
only storage with the trainer.

``CheckpointWatcher`` is that reader side. It is a plain loop, not a runtime service:

- it polls a checkpoint directory (``AsyncCheckpoint``'s ``dir``, or any directory of
  ``.pt`` / ``.pth`` / ``.safetensors`` files);
- it scores a file only once the file is complete: ``AsyncCheckpoint``'s default writer
  publishes with an atomic rename, and for any other writer a file counts as complete once
  its size and mtime are unchanged between two scans, once it is ``settle_seconds`` old, or
  once the end-of-training marker lists it;
- ``mode="latest"`` scores the newest complete checkpoint and records the ones it jumped
  over as ``skipped`` (``reason="superseded"``). That is the sidecar-evaluator semantics,
  except the skipped files are recorded, not silently lost. ``mode="all"`` scores every file
  in order, which is the mode for scoring a finished run;
- every result is one JSON line in ``results``; a watcher started again on the same
  ``results`` skips the files that already have metrics there;
- with ``metric`` set, ``best.json`` (next to ``results``) points at the best checkpoint so far;
- it stops when ``AsyncCheckpoint`` has written its end-of-training marker and every complete
  file has been dealt with, or at ``max_evaluations`` / ``timeout``; ``run_once()`` scores
  what is there now and returns.

The model is built once by ``model_factory`` and each checkpoint is loaded into it
(:class:`ModelSlot`, which ``AsyncEval(model_factory=...)`` uses too). The default loader reads ``.safetensors`` with ``safetensors`` and anything else with
``torch.load(..., weights_only=True)``, so a checkpoint file cannot run code; pass
``loader`` for any other format.

Feeding results back into a live trainer is out of scope here.
"""
from __future__ import annotations

import contextlib
import fnmatch
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from sakura.services.async_checkpoint import TRAIN_END_MARKER

DEFAULT_PATTERNS: tuple[str, ...] = ("*.pt", "*.pth", "*.safetensors")

_EPOCH_RE = re.compile(r"epoch[_-]?(\d+)", re.IGNORECASE)
_STEP_RE = re.compile(r"(?:step|ckpt|checkpoint)[_-]?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class CheckpointInfo:
    """One checkpoint file as the watcher saw it."""

    path: str
    name: str
    epoch: Optional[int]
    step: Optional[int]
    size: int
    mtime: float

    def order_key(self) -> tuple[int, int, float, str]:
        return (
            self.epoch if self.epoch is not None else -1,
            self.step if self.step is not None else -1,
            self.mtime,
            self.name,
        )


def parse_checkpoint_name(name: str) -> tuple[Optional[int], Optional[int]]:
    """``(epoch, step)`` read from a file name such as ``epoch_0003.pt`` or ``step-1200.pt``."""
    m = _EPOCH_RE.search(name)
    epoch = int(m.group(1)) if m else None
    m = _STEP_RE.search(name)
    step = int(m.group(1)) if m else None
    return epoch, step


def default_loader(path: str) -> Any:
    """Load a checkpoint on the CPU without running code from the file."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def default_restore(model: Any, state: Any) -> None:
    """Load ``state`` into ``model``: a bare state dict, or a dict holding one under ``"model"``."""
    if isinstance(state, Mapping) and isinstance(state.get("model"), Mapping):
        state = state["model"]
    model.load_state_dict(state)


class ModelSlot:
    """A model built by ``model_factory`` on first use, and kept: each state is loaded into it with ``restore``,
    so scoring many checkpoints or snapshots builds the model once. ``builds`` counts the factory calls."""

    def __init__(self, model_factory: Callable[[], Any], restore: Callable[[Any, Any], None] = default_restore) -> None:
        self._factory = model_factory
        self._restore = restore
        self._model: Any = None
        self.builds = 0

    def model(self) -> Any:
        """The built model (built now if it was not yet)."""
        if self._model is None:
            self._model = self._factory()
            self.builds += 1
        return self._model

    def load(self, state: Any) -> Any:
        """Load ``state`` into the model and return the model."""
        model = self.model()
        self._restore(model, state)
        return model


def _shape(v: Any) -> Optional[tuple[int, ...]]:
    shape = getattr(v, "shape", None)
    try:
        return tuple(int(d) for d in shape) if shape is not None else None
    except TypeError:
        return None


def _names(keys: Sequence[str], limit: int = 5) -> str:
    shown = ", ".join(keys[:limit])
    return shown + (f" (+{len(keys) - limit} more)" if len(keys) > limit else "")


def state_mismatch(model: Any, state: Any) -> Optional[str]:
    """Why ``state`` (a state dict) does not fit ``model``: the keys it lacks, the keys the model does not have,
    and the tensors whose shapes differ. None when it fits, or when either side has no state dict to compare."""
    own = getattr(model, "state_dict", None)
    if not callable(own) or not isinstance(state, Mapping):
        return None
    expected = own()
    if not isinstance(expected, Mapping):
        return None
    missing = [str(k) for k in expected if k not in state]
    unexpected = [str(k) for k in state if k not in expected]
    shapes = []
    for k, v in expected.items():
        if k not in state:
            continue
        want, got = _shape(v), _shape(state[k])
        if want is not None and got is not None and want != got:
            shapes.append(f"{k} {got} vs {want}")
    parts = []
    if missing:
        parts.append(f"missing keys: {_names(missing)}")
    if unexpected:
        parts.append(f"unexpected keys: {_names(unexpected)}")
    if shapes:
        parts.append(f"shape mismatch (snapshot vs model): {_names(shapes)}")
    return "; ".join(parts) or None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:  # noqa: BLE001 - a non-scalar tensor falls through to str()
            pass
    return str(value)


def _write_json_atomic(path: str, payload: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=f".{os.path.basename(path)}.", suffix=".partial")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


class CheckpointWatcher:
    """Score the checkpoints a run writes to ``checkpoint_dir``. See the module docstring."""

    def __init__(
        self,
        checkpoint_dir: str,
        eval_fn: Callable[[Any, CheckpointInfo], Mapping[str, Any]],
        *,
        model_factory: Optional[Callable[[], Any]] = None,
        loader: Callable[[str], Any] = default_loader,
        restore: Callable[[Any, Any], None] = default_restore,
        mode: Literal["latest", "all"] = "latest",
        patterns: Sequence[str] = DEFAULT_PATTERNS,
        results: Optional[str] = None,
        metric: Optional[str] = None,
        metric_mode: Literal["min", "max"] = "min",
        best_path: Optional[str] = None,
        poll_seconds: float = 10.0,
        settle_seconds: float = 2.0,
        stop_on_train_end: bool = True,
        max_evaluations: Optional[int] = None,
        timeout: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if mode not in ("latest", "all"):
            raise ValueError(f"mode must be 'latest' or 'all', not {mode!r}")
        if metric_mode not in ("min", "max"):
            raise ValueError(f"metric_mode must be 'min' or 'max', not {metric_mode!r}")
        if isinstance(poll_seconds, bool) or not (math.isfinite(poll_seconds) and poll_seconds > 0):
            raise ValueError("poll_seconds must be a finite number > 0")
        if isinstance(settle_seconds, bool) or not (math.isfinite(settle_seconds) and settle_seconds >= 0):
            raise ValueError("settle_seconds must be a finite number >= 0")
        if max_evaluations is not None and (isinstance(max_evaluations, bool) or max_evaluations < 1):
            raise ValueError("max_evaluations must be >= 1")
        if timeout is not None and (isinstance(timeout, bool) or not (math.isfinite(timeout) and timeout >= 0)):
            raise ValueError("timeout must be a finite number >= 0 or None")
        self._dir = checkpoint_dir
        self._eval_fn = eval_fn
        self._loader = loader
        self._mode = mode
        self._patterns = tuple(patterns)
        self._results = results
        self._metric = metric
        self._metric_mode = metric_mode
        if best_path is None and metric is not None and results is not None:
            best_path = os.path.join(os.path.dirname(os.path.abspath(results)), "best.json")
        self._best_path = best_path
        self._poll_seconds = float(poll_seconds)
        self._settle_seconds = float(settle_seconds)
        self._stop_on_train_end = stop_on_train_end
        self._max_evaluations = max_evaluations
        self._timeout = timeout
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleep = sleep

        self._slot = ModelSlot(model_factory, restore) if model_factory is not None else None
        self._records: list[dict[str, Any]] = []
        self._scored: set[str] = set()     # names with metrics
        self._handled: set[str] = set()    # names scored or recorded as skipped
        self._last_key: Optional[tuple[int, int, float, str]] = None
        self._best: Optional[dict[str, Any]] = None
        self._evaluations = 0
        self._seen: dict[str, tuple[int, int]] = {}  # name -> (size, mtime_ns) at the last scan
        self._unsettled = 0
        self._resume()

    # ----- introspection -----
    @property
    def records(self) -> list[dict[str, Any]]:
        """Every result so far, resumed ones first."""
        return list(self._records)

    @property
    def best(self) -> Optional[dict[str, Any]]:
        """The record with the best ``metric`` (None without ``metric`` or before any result)."""
        return dict(self._best) if self._best is not None else None

    @property
    def evaluations(self) -> int:
        """Checkpoints scored by this watcher (resumed results not counted)."""
        return self._evaluations

    @property
    def unsettled(self) -> int:
        """Matching files the last scan left alone because they may still be being written."""
        return self._unsettled

    def train_ended(self) -> bool:
        return os.path.exists(os.path.join(self._dir, TRAIN_END_MARKER))

    def _marker_checkpoints(self) -> set[str]:
        """Files the end-of-training marker lists: written before it, so complete."""
        try:
            with open(os.path.join(self._dir, TRAIN_END_MARKER), encoding="utf-8") as fh:
                names = json.load(fh).get("checkpoints", [])
        except (OSError, ValueError, AttributeError):
            return set()
        return {str(n) for n in names} if isinstance(names, list) else set()

    # ----- scanning -----
    def _matches(self, name: str) -> bool:
        return any(fnmatch.fnmatch(name, p) for p in self._patterns)

    def scan(self) -> list[CheckpointInfo]:
        """Complete checkpoint files not yet scored or skipped, oldest first.

        A file is complete when its size and mtime match the previous scan, or when it is at
        least ``settle_seconds`` old. Files still being written are counted, not returned."""
        try:
            names = os.listdir(self._dir)
        except FileNotFoundError:
            names = []
        now = self._wall_clock()
        final = self._marker_checkpoints()
        ready: list[CheckpointInfo] = []
        seen: dict[str, tuple[int, int]] = {}
        unsettled = 0
        for name in names:
            if not self._matches(name):
                continue
            path = os.path.join(self._dir, name)
            try:
                st = os.stat(path)
            except FileNotFoundError:
                continue
            if not os.path.isfile(path):
                continue
            sig = (st.st_size, st.st_mtime_ns)
            seen[name] = sig
            if name in self._handled:
                continue
            settled = (name in final or self._seen.get(name) == sig
                       or now - st.st_mtime >= self._settle_seconds)
            if not settled:
                unsettled += 1
                continue
            epoch, step = parse_checkpoint_name(name)
            ready.append(CheckpointInfo(path=path, name=name, epoch=epoch, step=step,
                                        size=st.st_size, mtime=st.st_mtime))
        self._seen = seen
        self._unsettled = unsettled
        ready.sort(key=CheckpointInfo.order_key)
        return ready

    # ----- scoring -----
    def run_once(self) -> list[dict[str, Any]]:
        """Score what is complete now (``all``: every new file; ``latest``: the newest) and return the new records."""
        if self._max_evaluations is not None and self._evaluations >= self._max_evaluations:
            return []
        ready = self.scan()
        new: list[dict[str, Any]] = []
        todo: list[CheckpointInfo] = ready
        if self._mode == "latest" and ready:
            # Score only the newest file, and only if it is newer than the last one scored;
            # record every other file as superseded rather than dropping it silently.
            newest = ready[-1]
            fresh = self._last_key is None or newest.order_key() > self._last_key
            for c in ready if not fresh else ready[:-1]:
                new.append(self._record(self._skip_record(c, "superseded")))
            todo = [newest] if fresh else []
        for c in todo:
            if self._max_evaluations is not None and self._evaluations >= self._max_evaluations:
                break
            new.append(self._record(self._evaluate(c)))
        return new

    def run(self) -> list[dict[str, Any]]:
        """Poll until training has ended and every checkpoint is dealt with, or a limit is hit.

        Returns the records added by this call."""
        start = self._clock()
        added: list[dict[str, Any]] = []
        while True:
            # Read the marker before scanning: a file that lands after the marker is still seen
            # by this scan, so the loop never stops with an unscored checkpoint.
            ended = self._stop_on_train_end and self.train_ended()
            added.extend(self.run_once())
            if self._max_evaluations is not None and self._evaluations >= self._max_evaluations:
                return added
            if ended and self._unsettled == 0 and not self._pending():
                return added
            if self._timeout is not None and self._clock() - start >= self._timeout:
                return added
            self._sleep(self._poll_seconds)

    def _pending(self) -> bool:
        """True when a complete file is still waiting (only possible after ``max_evaluations``)."""
        return any(name not in self._handled for name in self._seen)

    def _evaluate(self, c: CheckpointInfo) -> dict[str, Any]:
        t0 = self._clock()
        try:
            state = self._loader(c.path)
        except FileNotFoundError:
            # Rotated away (AsyncCheckpoint keep=N) between the scan and the load.
            return self._skip_record(c, "vanished")
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the watcher
            return self._skip_record(c, "load_failed", error=f"{type(exc).__name__}: {exc}")
        try:
            if self._slot is not None:
                target = self._slot.load(state)
            else:
                target = state
            metrics = self._eval_fn(target, c)
        except Exception as exc:  # noqa: BLE001
            return self._skip_record(c, "eval_failed", error=f"{type(exc).__name__}: {exc}")
        if not isinstance(metrics, Mapping):
            return self._skip_record(c, "eval_failed",
                                     error=f"eval_fn returned {type(metrics).__name__}, not a dict")
        self._evaluations += 1
        rec = self._base_record(c)
        rec["metrics"] = _jsonable(dict(metrics))
        rec["eval_seconds"] = round(self._clock() - t0, 6)
        return rec

    def _base_record(self, c: CheckpointInfo) -> dict[str, Any]:
        return {
            "checkpoint": c.name,
            "path": c.path,
            "epoch": c.epoch,
            "step": c.step,
            "size": c.size,
            "mtime": c.mtime,
            "evaluated_at": self._wall_clock(),
        }

    def _skip_record(self, c: CheckpointInfo, reason: str, *, error: Optional[str] = None) -> dict[str, Any]:
        rec = self._base_record(c)
        rec["skipped"] = True
        rec["reason"] = reason
        if error is not None:
            rec["error"] = error
        return rec

    def _record(self, rec: dict[str, Any]) -> dict[str, Any]:
        self._absorb(rec)
        if self._results is not None:
            parent = os.path.dirname(os.path.abspath(self._results))
            os.makedirs(parent, exist_ok=True)
            with open(self._results, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
        if self._best is rec and self._best_path is not None:
            _write_json_atomic(self._best_path, {
                "checkpoint": rec["checkpoint"], "path": rec["path"], "epoch": rec["epoch"],
                "step": rec["step"], "metric": self._metric, "mode": self._metric_mode,
                "value": rec["metrics"][self._metric],
            })
        return rec

    def _absorb(self, rec: dict[str, Any]) -> None:
        """Fold one record (new or resumed) into the in-memory state."""
        self._records.append(rec)
        name = str(rec.get("checkpoint"))
        self._handled.add(name)
        if rec.get("skipped"):
            return
        self._scored.add(name)
        epoch, step = rec.get("epoch"), rec.get("step")
        key = (
            epoch if isinstance(epoch, int) else -1,
            step if isinstance(step, int) else -1,
            float(rec.get("mtime", 0.0) or 0.0),
            name,
        )
        if self._last_key is None or key > self._last_key:
            self._last_key = key
        if self._metric is None:
            return
        v = (rec.get("metrics") or {}).get(self._metric)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            return
        if self._best is None:
            self._best = rec
            return
        b = self._best["metrics"][self._metric]
        if (v < b) if self._metric_mode == "min" else (v > b):
            self._best = rec

    def _resume(self) -> None:
        """Read an existing ``results`` file. Scored files are not scored again; skipped ones may be."""
        if self._results is None or not os.path.exists(self._results):
            return
        with open(self._results, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut by a crash mid-write
                if not isinstance(rec, dict) or "checkpoint" not in rec:
                    continue
                if rec.get("skipped"):
                    # Keep it in the history, but let a new run (say mode="all") score the file.
                    self._records.append(rec)
                    continue
                self._absorb(rec)


__all__ = [
    "DEFAULT_PATTERNS",
    "CheckpointInfo",
    "CheckpointWatcher",
    "ModelSlot",
    "default_loader",
    "default_restore",
    "parse_checkpoint_name",
    "state_mismatch",
]
