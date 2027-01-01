"""Compile: torch.compile lazy wrapping + cache."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sakura.events import OnTrainBegin, OnTrainEnd, OnTrainStepBegin, OnTrainStepEnd
from sakura.runtime import SakuraRuntime
from sakura.services.compile import Compile


class _Lin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.lin(x)


class TestCompile:
    def test_priority_and_name(self):
        s = Compile()
        assert s.priority == 20
        assert s.name == "compile"

    def test_compile_wraps_model_at_train_begin(self):
        model = _Lin()
        s = Compile(mode="default")  # default mode is fastest to compile
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=model, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        # The service stores the original-vs-compiled mapping.
        assert s.compiled_called is True
        # First step records compile_secs.
        rt.dispatch(OnTrainStepBegin(model=model, batch=None, step=0,
                                      rank=0, world_size=1))
        assert s.first_step_secs is not None or s.first_step_secs == 0  # initialized

    def test_first_step_secs_measures_elapsed_delta(self):
        import time

        # Case 1: OnTrainStepBegin(0) -> OnTrainStepEnd(0)
        model = _Lin()
        s = Compile(backend="aot_eager")
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=model, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        rt.dispatch(OnTrainStepBegin(model=model, batch=None, step=0, rank=0, world_size=1))
        time.sleep(0.02)
        rt.dispatch(OnTrainStepEnd(step=0, global_step=1, rank=0, world_size=1))
        recorded = s.first_step_secs
        assert recorded is not None
        assert 0.01 <= recorded < 5.0

        # Subsequent steps must not overwrite first_step_secs.
        time.sleep(0.02)
        rt.dispatch(OnTrainStepBegin(model=model, batch=None, step=1, rank=0, world_size=1))
        rt.dispatch(OnTrainStepEnd(step=1, global_step=2, rank=0, world_size=1))
        assert s.first_step_secs == recorded

        # Case 2: loop without OnTrainStepEnd falls back to second OnTrainStepBegin
        s2 = Compile(backend="aot_eager")
        rt2 = SakuraRuntime()
        rt2.install(s2)
        rt2.dispatch(OnTrainBegin(model=_Lin(), optimizer=None, train_loader=None,
                                   val_loader=None, rank=0, world_size=1))
        rt2.dispatch(OnTrainStepBegin(model=model, batch=None, step=0, rank=0, world_size=1))
        time.sleep(0.02)
        rt2.dispatch(OnTrainStepBegin(model=model, batch=None, step=1, rank=0, world_size=1))
        assert s2.first_step_secs is not None
        assert 0.01 <= s2.first_step_secs < 5.0

        # Case 3: single-step loop finalized at OnTrainEnd
        s3 = Compile(backend="aot_eager")
        rt3 = SakuraRuntime()
        rt3.install(s3)
        rt3.dispatch(OnTrainBegin(model=_Lin(), optimizer=None, train_loader=None,
                                   val_loader=None, rank=0, world_size=1))
        rt3.dispatch(OnTrainStepBegin(model=model, batch=None, step=0, rank=0, world_size=1))
        time.sleep(0.02)
        rt3.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
        assert s3.first_step_secs is not None
        assert 0.01 <= s3.first_step_secs < 5.0
