"""Shared worker-spawn helper: one place for the readiness deadline.

`python -m sakura.worker` binds its socket and prints the
`SAKURA_WORKER_LISTENING` handshake line once its imports are done: numpy,
cloudpickle and the native wire, not torch (`sakura` loads its public names
lazily; tests/worker/test_cold_start.py keeps it that way). The deadline is
still generous by default, since a loaded host can stall any process start,
and overridable with `SAKURA_WORKER_STARTUP_TIMEOUT_S`.

A worker that dies early is not waited out: the supervisor reports
`worker exited before reporting URI` as soon as its stdout closes, and the
worker's stderr is inherited, so the traceback is visible.
"""
from __future__ import annotations

import math
import os
from typing import Any, Mapping, Optional, Sequence

STARTUP_TIMEOUT_ENV_VAR = "SAKURA_WORKER_STARTUP_TIMEOUT_S"
DEFAULT_STARTUP_TIMEOUT_S = 60.0
#: Upper bound well below Rust Duration::from_secs_f64's u64::MAX panic ceiling.
_MAX_STARTUP_TIMEOUT_S = 1e9


def _validate_timeout_s(value: float, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite positive number, got {value!r}")
    timeout = float(value)
    if not (math.isfinite(timeout) and 0.0 < timeout <= _MAX_STARTUP_TIMEOUT_S):
        raise ValueError(
            f"{label} must be a finite positive number (<= {_MAX_STARTUP_TIMEOUT_S:g}s), got {value!r}"
        )
    return timeout


def resolve_startup_timeout_s(explicit: Optional[float] = None) -> float:
    """Explicit value > `SAKURA_WORKER_STARTUP_TIMEOUT_S` > 60 s default."""
    if explicit is not None:
        return _validate_timeout_s(explicit, "startup_timeout_s")
    raw = os.environ.get(STARTUP_TIMEOUT_ENV_VAR)
    if raw is not None and raw.strip() != "":
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{STARTUP_TIMEOUT_ENV_VAR} must be a number, got {raw!r}") from None
        return _validate_timeout_s(value, STARTUP_TIMEOUT_ENV_VAR)
    return DEFAULT_STARTUP_TIMEOUT_S


def spawn_worker(
    supervisor: Any,
    cmd: Sequence[str],
    env: Optional[Mapping[str, str]] = None,
    *,
    startup_timeout_s: Optional[float] = None,
) -> tuple[str, bytes]:
    """`supervisor.spawn(...)` with the shared startup deadline.

    Returns `(uri, cert_der)`. Raises `RuntimeError` on timeout or early exit.
    """
    timeout = resolve_startup_timeout_s(startup_timeout_s)
    try:
        uri, cert = supervisor.spawn(cmd=list(cmd), env=dict(env or {}), startup_timeout_s=timeout)
        return str(uri), bytes(cert)
    except RuntimeError as e:
        if "listen URI" in str(e):
            raise RuntimeError(
                f"{e} (raise {STARTUP_TIMEOUT_ENV_VAR} on slow or loaded hosts)"
            ) from e
        raise
