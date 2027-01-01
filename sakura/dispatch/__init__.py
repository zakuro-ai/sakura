"""sakura.dispatch — Compute URI tag + Dispatcher abstractions.

The dispatchers load on first use (PEP 562): the worker imports
`sakura.dispatch.signing` and `.result_codec`, which run this file first, and
it must not pay for `ProcessDispatcher`'s torch.multiprocessing.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sakura.dispatch.base import Dispatcher, Future, Result, WorkerLostError
    from sakura.dispatch.compute import Compute
    from sakura.dispatch.in_thread import InThreadDispatcher
    from sakura.dispatch.local import LocalDispatcher
    from sakura.dispatch.process import ProcessDispatcher, worker_state
    from sakura.dispatch.remote import RemoteDispatcher
    from sakura.dispatch.thread import ThreadDispatcher
    from sakura.dispatch.zakuro import ZakuroDispatcher

# public name -> the submodule it is read from
_LAZY = {
    "Compute": "compute",
    "Dispatcher": "base",
    "Future": "base",
    "InThreadDispatcher": "in_thread",
    "LocalDispatcher": "local",
    "ProcessDispatcher": "process",
    "RemoteDispatcher": "remote",
    "Result": "base",
    "ThreadDispatcher": "thread",
    "WorkerLostError": "base",
    "ZakuroDispatcher": "zakuro",
    "worker_state": "process",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value  # later lookups skip this hook
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "Compute",
    "Dispatcher",
    "Future",
    "InThreadDispatcher",
    "LocalDispatcher",
    "ProcessDispatcher",
    "RemoteDispatcher",
    "Result",
    "ThreadDispatcher",
    "WorkerLostError",
    "ZakuroDispatcher",
    "worker_state",
]
