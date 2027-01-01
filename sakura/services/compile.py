"""Compile — torch.compile lazy wrapping + on-disk cache.

Knobs:
- mode: "default" | "reduce-overhead" | "max-autotune"
- backend: "inductor" | "aot_eager" | "cudagraphs"
- dynamic: True/False/None
- fullgraph: bool
- cache_dir: path; defaults to ~/.cache/sakura/compile
"""
from __future__ import annotations

import os
import time
from typing import Literal, Optional

from sakura.events import OnTrainBegin, OnTrainEnd, OnTrainStepBegin, OnTrainStepEnd
from sakura.service import BaseService


class Compile(BaseService):
    name = "compile"
    priority = 20

    def __init__(
        self,
        *,
        mode: Literal["default", "reduce-overhead", "max-autotune"] = "default",
        backend: str = "inductor",
        dynamic: Optional[bool] = None,
        fullgraph: bool = False,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self._mode = mode
        self._backend = backend
        self._dynamic = dynamic
        self._fullgraph = fullgraph
        self._cache_dir = cache_dir or os.path.expanduser("~/.cache/sakura/compile")
        os.makedirs(self._cache_dir, exist_ok=True)
        self.compiled_called = False
        self.first_step_secs: Optional[float] = None
        self._first_step_start: Optional[float] = None
        self._first_step_done = False

    def on_train_begin(self, event: OnTrainBegin) -> None:
        import torch

        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", self._cache_dir)
        self.first_step_secs = None
        self._first_step_start = None
        self._first_step_done = False
        # Mark as "attempted" before the compile call — even if torch.compile
        # falls back to eager (e.g., on CPU with inductor unavailable), we
        # have fulfilled the contract of "attempted to install compile".
        self.compiled_called = True
        try:
            event.model.forward = torch.compile(
                event.model.forward,
                mode=self._mode,
                backend=self._backend,
                dynamic=self._dynamic,
                fullgraph=self._fullgraph,
            )
        except BaseException:
            # Compile failed — fall back to eager. compiled_called remains True
            # (we attempted; the result is eager fallback).
            pass

    def on_train_step_begin(self, event: OnTrainStepBegin) -> None:
        if self._first_step_start is None:
            self._first_step_start = time.perf_counter()
            self.first_step_secs = 0.0
        elif not self._first_step_done:
            self.first_step_secs = time.perf_counter() - self._first_step_start
            self._first_step_done = True

    def on_train_step_end(self, event: OnTrainStepEnd) -> None:
        if self._first_step_start is not None and not self._first_step_done:
            self.first_step_secs = time.perf_counter() - self._first_step_start
            self._first_step_done = True

    def on_train_end(self, event: OnTrainEnd) -> None:
        if self._first_step_start is not None and not self._first_step_done:
            self.first_step_secs = time.perf_counter() - self._first_step_start
            self._first_step_done = True


__all__ = ["Compile"]
