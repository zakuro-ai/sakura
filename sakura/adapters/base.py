"""Adapter ABC: holds runtime reference + emit(event) helper.

Concrete adapters (LightningAdapter, HFAdapter, DDPAdapter) subclass both
Adapter and the framework's callback type (where one exists).
"""
from __future__ import annotations

from sakura.commands import Command
from sakura.events import Event, OnTrainStepEnd
from sakura.runtime import SakuraRuntime


class Adapter:
    """Base for framework adapters. Holds the runtime + emit() helper."""

    def __init__(self, runtime: SakuraRuntime) -> None:
        self._runtime = runtime

    @property
    def runtime(self) -> SakuraRuntime:
        return self._runtime

    def emit(self, event: Event) -> None:
        """Dispatch an event to the runtime (and thus to all installed services)."""
        self._runtime.dispatch(event)

    def end_step(self, event: OnTrainStepEnd) -> list[Command]:
        """The step boundary: dispatch ``event`` and return the commands to apply now (see
        :meth:`SakuraRuntime.end_step`). Each carries ``applied_at_step``."""
        return self._runtime.end_step(event)


__all__ = ["Adapter"]
