"""Thin Python wrapper around the compiled ``sakura_wire`` extension.

The native QUIC tensor codec and worker supervisor live in ``zak_core_rs.sakura_wire``
(with fallback to a standalone ``sakura_wire`` extension when present).

Exposes:
    - sakura.wire.Dispatcher, Future, Result, TlsConfig (lazy re-exports)
    - sakura.wire.FlowControl (lazy re-export): QUIC flow-control windows (SAK-0010)
    - sakura.wire.WorkerSupervisor (lazy re-export)
    - sakura.wire.load_native() — resolve the compiled extension module
    - sakura.wire.serve_echo() — used by sakura-worker daemon
"""
from __future__ import annotations

from typing import Any

from sakura.wire._native import load_native

_EXPORTS = (
    "Dispatcher",
    "Future",
    "Result",
    "TlsConfig",
    "FlowControl",
    "WorkerSupervisor",
    "__version__",
)

__all__ = [
    "Dispatcher",
    "FlowControl",
    "Future",
    "Result",
    "TlsConfig",
    "WorkerSupervisor",
    "__version__",
    "load_native",
    "serve_echo",
]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(load_native(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def serve_echo(
    *, listen: str, print_handshake: bool = True, flow_control: Any = None
) -> None:
    """Run a blocking QUIC server with the echo handler registered.

    Prints a single line to stdout when ready (so the supervisor can pick up the
    URI + cert), then serves forever. Plan 1 only — Plan 2 replaces this with
    a real handler-registry server.

    `flow_control` is an optional `FlowControl` (SAK-0010); None keeps quinn's
    default windows.
    """
    if not listen.startswith("quic://"):
        raise ValueError(f"--listen must be a quic:// URI, got: {listen}")
    addr = listen[len("quic://"):]
    load_native().run_echo_server(
        addr=addr, print_handshake=print_handshake, flow_control=flow_control
    )
