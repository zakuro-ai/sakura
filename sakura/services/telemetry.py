"""Telemetry — JSON-line event sink (one record per dispatched event).

Output sink:
- callable[[dict], None]: invoked with each record (e.g., list.append for tests)
- str: a filesystem path; opened on first write, flushed on shutdown
- IO[str]: any text-mode file-like object
- None: stderr (default)

Eval lag and duty cycle: from the ``OnEvalResult`` events it sees, Telemetry keeps the eval lag in steps
(``lag_steps``) and the evaluator's busy time (``eval_busy_s``). ``eval_stats`` is the summary: the lag median and
p95 in steps, and the duty cycle, the evaluator's busy seconds per second of wall time since train begin (on
``clock``; with several eval workers it can pass 1). Every ``OnEvalResult`` and ``OnTrainEnd`` record carries it
under ``"eval"``.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import math
import statistics
import time
from typing import Any, Callable, IO, Optional, Sequence, Union

from sakura.events import Event, OnEvalResult, OnTrainBegin, OnTrainEnd
from sakura.service import BaseService


_PRIMITIVE = (str, int, float, bool, type(None))


def _safe_payload(event: Event) -> dict[str, Any]:
    """Extract serializable fields from an event payload, skipping non-JSON values."""
    out: dict[str, Any] = {}
    for f in dataclasses.fields(event):
        if f.name in ("rank", "world_size"):
            continue
        v = getattr(event, f.name)
        out[f.name] = _safe_value(v)
    return out


def _safe_value(v: Any) -> Any:
    if isinstance(v, _PRIMITIVE):
        return v
    if isinstance(v, dict):
        return {k: _safe_value(val) for k, val in v.items() if isinstance(k, str)}
    if isinstance(v, (list, tuple)):
        return [_safe_value(i) for i in v]
    if isinstance(v, BaseException):
        return {"exc_type": type(v).__name__, "msg": str(v)}
    # Skip arbitrary objects (model, optimizer, dataloader): not JSON-serializable.
    return None


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """The nearest-rank ``q`` percentile (0 <= q <= 100) of finite ``values``, None when there are none."""
    if isinstance(q, bool) or not (math.isfinite(q) and 0.0 <= q <= 100.0):
        raise ValueError(f"percentile q must be finite and in [0, 100], got {q!r}")
    finite = [float(v) for v in values if not isinstance(v, bool) and math.isfinite(v)]
    if not finite:
        return None
    ordered = sorted(finite)
    idx = min(len(ordered) - 1, max(0, math.ceil(q / 100.0 * len(ordered)) - 1))
    return float(ordered[idx])


def summarize_eval(lags: Sequence[float], busy_s: float, wall_s: Optional[float]) -> dict[str, Any]:
    """Eval lag (median, p95, in steps) and duty cycle (busy seconds per wall second; None without wall time)."""
    finite_lags = [float(v) for v in lags if not isinstance(v, bool) and math.isfinite(v)]
    wall_f: Optional[float] = (
        float(wall_s) if wall_s is not None and not isinstance(wall_s, bool) else None
    )
    duty_cycle: Optional[float] = (
        float(busy_s) / wall_f
        if wall_f is not None
        and math.isfinite(wall_f)
        and wall_f > 0
        and not isinstance(busy_s, bool)
        and math.isfinite(busy_s)
        else None
    )
    return {
        "evals": len(finite_lags),
        "lag_steps_median": float(statistics.median(finite_lags)) if finite_lags else None,
        "lag_steps_p95": percentile(finite_lags, 95),
        "busy_s": float(busy_s),
        "wall_s": wall_f,
        "duty_cycle": duty_cycle,
    }


class Telemetry(BaseService):
    name = "telemetry"
    priority = 0

    def __init__(
        self,
        *,
        output: Union[Callable[[dict[str, Any]], None], IO[str], str, None] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__()
        self._output = output if output is not None else sys.stderr
        self._opened: Optional[IO[str]] = None
        self._clock = clock
        self._t_begin: Optional[float] = None  # train begin (else the first event seen)
        self._t_end: Optional[float] = None    # train end: the duty cycle's wall time stops there
        self._lags: list[float] = []
        self._busy_s = 0.0

    @property
    def eval_stats(self) -> dict[str, Any]:
        """Eval lag in steps (median, p95) and the eval duty cycle, from the ``OnEvalResult`` events so far."""
        wall = None
        if self._t_begin is not None:
            wall = (self._t_end if self._t_end is not None else self._clock()) - self._t_begin
        return summarize_eval(self._lags, self._busy_s, wall)

    def _track_eval(self, event: Event) -> None:
        if isinstance(event, OnTrainBegin):
            self._t_begin, self._t_end = self._clock(), None
            self._lags, self._busy_s = [], 0.0
        elif self._t_begin is None:
            self._t_begin = self._clock()
        if isinstance(event, OnEvalResult):
            if event.lag_steps is not None:
                self._lags.append(float(event.lag_steps))
            if event.eval_busy_s is not None:
                self._busy_s += float(event.eval_busy_s)
        elif isinstance(event, OnTrainEnd):
            self._t_end = self._clock()

    def _emit(self, record: dict[str, Any]) -> None:
        out = self._output
        if callable(out):
            try:
                out(record)
            except Exception:
                pass
            return
        if isinstance(out, str):
            if self._opened is None:
                self._opened = open(out, "a", encoding="utf-8")
            f = self._opened
        else:
            f = out
        try:
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()
        except Exception:
            pass

    def on_runtime_shutdown(self, runtime: Any) -> None:
        if self._opened is not None:
            try:
                self._opened.close()
            except Exception:
                pass
            self._opened = None

    def on_event(self, event: Event) -> None:
        self._track_eval(event)
        record: dict[str, Any] = {
            "ts": time.time(),
            "event": type(event).__name__,
            "service": self.name,
            "rank": event.rank,
            "world_size": event.world_size,
            "payload": _safe_payload(event),
        }
        if isinstance(event, (OnEvalResult, OnTrainEnd)):
            record["eval"] = self.eval_stats
        self._emit(record)


__all__ = ["Telemetry", "percentile", "summarize_eval"]
