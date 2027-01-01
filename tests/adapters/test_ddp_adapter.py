"""DDPAdapter: explicit hooks for raw PyTorch DDP loops."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sakura.adapters.ddp import DDPAdapter
from sakura.runtime import SakuraRuntime
from sakura.service import BaseService


class _EventCollector(BaseService):
    name = "collector"
    priority = 10

    def __init__(self):
        super().__init__()
        self.events: list[tuple[str, int]] = []  # (event_type, rank)

    def on_event(self, event):
        self.events.append((type(event).__name__, event.rank))


def test_ddp_adapter_emits_events_with_correct_rank_and_world_size():
    rt = SakuraRuntime()
    collector = _EventCollector()
    rt.install(collector)
    adapter = DDPAdapter(rt, rank=0, world_size=4)

    fake_model = object()
    fake_opt = object()
    fake_loader = object()

    adapter.on_train_begin(fake_model, fake_opt, fake_loader)
    adapter.on_epoch_begin(0)
    adapter.on_train_step_begin(fake_model, batch=("x", "y"), step=0)
    adapter.on_optimizer_step(fake_opt)
    adapter.on_epoch_end(0, fake_model, fake_opt, metrics={"val_loss": 0.3})
    adapter.on_train_end(fake_model)

    expected = [
        ("OnTrainBegin", 0),
        ("OnEpochBegin", 0),
        ("OnTrainStepBegin", 0),
        ("OnOptimizerStep", 0),
        ("OnEpochEnd", 0),
        ("OnTrainEnd", 0),
    ]
    assert collector.events == expected


def test_ddp_adapter_passes_world_size_through():
    rt = SakuraRuntime()
    seen_world: list[int] = []

    class _W(BaseService):
        name = "w"
        priority = 10

        def on_epoch_end(self, event):
            seen_world.append(event.world_size)

    rt.install(_W())
    adapter = DDPAdapter(rt, rank=2, world_size=8)
    adapter.on_epoch_end(epoch=0, model=None, optimizer=None, metrics={})
    assert seen_world == [8]


class _StepRecorder(BaseService):
    name = "steps"
    priority = 10

    def __init__(self):
        super().__init__()
        self.seen: list[tuple] = []

    def on_optimizer_step(self, event):
        self.seen.append(("opt", event.global_step))

    def on_train_step_end(self, event):
        self.seen.append(("end", event.step, event.global_step, event.loss, event.samples_seen))

    def on_epoch_end(self, event):
        self.seen.append(("epoch", event.epoch, event.global_step))


def test_ddp_adapter_counts_global_step_and_samples():
    rt = SakuraRuntime()
    rec = _StepRecorder()
    rt.install(rec)
    adapter = DDPAdapter(rt, rank=0, world_size=1)
    adapter.on_train_begin(object(), object(), None)
    for epoch in range(2):
        for step in range(2):
            adapter.on_optimizer_step(object())
            adapter.on_train_step_end(step, loss=0.25 * step, batch_size=8)
        adapter.on_epoch_end(epoch, None, None, metrics={})
    assert rec.seen == [
        ("opt", 0), ("end", 0, 1, 0.0, 8), ("opt", 1), ("end", 1, 2, 0.25, 16), ("epoch", 0, 2),
        ("opt", 2), ("end", 0, 3, 0.0, 24), ("opt", 3), ("end", 1, 4, 0.25, 32), ("epoch", 1, 4),
    ]
    assert adapter.global_step == 4


def test_ddp_step_end_without_a_batch_size_or_loss_reports_none_and_a_new_run_restarts_the_count():
    rt = SakuraRuntime()
    rec = _StepRecorder()
    rt.install(rec)
    adapter = DDPAdapter(rt, rank=0, world_size=1)
    adapter.on_optimizer_step(object())
    adapter.on_train_step_end(0)
    adapter.on_train_begin(object(), object(), None)
    adapter.on_train_step_end(0)
    assert rec.seen == [("opt", 0), ("end", 0, 1, None, None), ("end", 0, 0, None, None)]
