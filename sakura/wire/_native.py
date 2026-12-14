"""Resolve the compiled sakura_wire native module.

Loads ``zak_core_rs.sakura_wire`` (from the compiled ``zak-core-rs`` wheel)
first, falling back to a standalone ``sakura_wire`` extension if installed.
"""

from __future__ import annotations

import importlib
from typing import Any


def load_native() -> Any:
    """Return the compiled sakura_wire module or raise ImportError."""
    try:
        mod = importlib.import_module("zak_core_rs")
    except ImportError:
        mod = None
    if mod is not None:
        wire = getattr(mod, "sakura_wire", None)
        if wire is not None:
            return wire
    try:
        return importlib.import_module("sakura_wire")
    except ImportError as exc:
        raise ImportError(
            "sakura native QUIC wire transport requires 'zak-core-rs>=0.5.0' "
            "(or a standalone 'sakura_wire' extension). Pure-Python dispatchers "
            "(InThreadDispatcher, ThreadDispatcher, ProcessDispatcher, ZakuroDispatcher) "
            "remain available without it."
        ) from exc
