"""Tests for the typed event payloads emitted by adapters and consumed by services."""
from __future__ import annotations

from sakura.events import (
    Event,
    OnEpochBegin,
    OnEpochEnd,
    OnError,
    OnOptimizerStep,
    OnSave,
    OnTrainBegin,
    OnTrainEnd,
    OnTrainStepBegin,
    OnTrainStepEnd,
)


class TestEventTypes:
    def test_on_train_begin_carries_required_fields(self):
        evt = OnTrainBegin(model="model_obj", optimizer="optim_obj", train_loader="loader",
                           val_loader=None, rank=0, world_size=1)
        assert evt.model == "model_obj"
        assert evt.optimizer == "optim_obj"
        assert evt.train_loader == "loader"
        assert evt.val_loader is None
        assert evt.rank == 0
        assert evt.world_size == 1
        assert isinstance(evt, Event)

    def test_on_epoch_end_carries_metrics(self):
        evt = OnEpochEnd(epoch=3, model="m", optimizer="o", metrics={"val_loss": 0.21}, rank=0, world_size=2)
        assert evt.epoch == 3
        assert evt.metrics == {"val_loss": 0.21}
        assert evt.rank == 0
        assert evt.world_size == 2

    def test_on_train_step_begin(self):
        evt = OnTrainStepBegin(model="m", batch=("x", "y"), step=42, rank=1, world_size=4)
        assert evt.step == 42
        assert evt.batch == ("x", "y")

    def test_on_optimizer_step(self):
        evt = OnOptimizerStep(optimizer="o", rank=0, world_size=1)
        assert evt.optimizer == "o"

    def test_on_train_step_end_carries_step_global_step_loss_and_samples(self):
        evt = OnTrainStepEnd(step=3, global_step=17, loss=0.5, samples_seen=128, rank=1, world_size=2)
        assert (evt.step, evt.global_step, evt.loss, evt.samples_seen) == (3, 17, 0.5, 128)
        assert (evt.rank, evt.world_size) == (1, 2)
        assert OnTrainStepEnd.name() == "on_train_step_end"
        bare = OnTrainStepEnd(step=0, global_step=0, rank=0, world_size=1)
        assert bare.loss is None and bare.samples_seen is None

    def test_events_are_frozen(self):
        import dataclasses

        import pytest

        evt = OnTrainStepEnd(step=0, global_step=0, rank=0, world_size=1)
        with pytest.raises(dataclasses.FrozenInstanceError):
            evt.global_step = 1  # type: ignore[misc]

    def test_global_step_is_optional_on_optimizer_step_and_epoch_end(self):
        # Constructors written before global_step existed keep working.
        assert OnOptimizerStep(optimizer="o", rank=0, world_size=1).global_step is None
        assert OnEpochEnd(epoch=0, model="m", optimizer="o", rank=0, world_size=1).global_step is None
        assert OnOptimizerStep(optimizer="o", global_step=4, rank=0, world_size=1).global_step == 4
        assert OnEpochEnd(epoch=0, model="m", optimizer="o", metrics={}, global_step=9,
                          rank=0, world_size=1).global_step == 9

    def test_on_train_step_end_is_exported(self):
        import sakura
        import sakura.events

        assert sakura.OnTrainStepEnd is OnTrainStepEnd
        assert "OnTrainStepEnd" in sakura.__all__ and "OnTrainStepEnd" in sakura.events.__all__

    def test_on_save_carries_path_and_state_dict(self):
        evt = OnSave(path="/tmp/ckpt.pt", state_dict={"weights": 0}, rank=0, world_size=1)
        assert evt.path == "/tmp/ckpt.pt"
        assert evt.state_dict == {"weights": 0}

    def test_on_train_end_carries_history(self):
        history = [{"epoch": 0, "val_loss": 0.5}, {"epoch": 1, "val_loss": 0.4}]
        evt = OnTrainEnd(model="m", history=history, rank=0, world_size=1)
        assert evt.history == history

    def test_on_error_carries_exc_and_context(self):
        exc = RuntimeError("boom")
        evt = OnError(exc=exc, context={"hook": "lightning"}, rank=0, world_size=1)
        assert evt.exc is exc
        assert evt.context["hook"] == "lightning"

    def test_event_name_classmethod_returns_consistent_string(self):
        assert OnEpochEnd.name() == "on_epoch_end"
        assert OnTrainBegin.name() == "on_train_begin"
        assert OnError.name() == "on_error"

    def test_events_are_hashable_via_id(self):
        # Two distinct constructions must compare non-equal (content-identified).
        a = OnEpochEnd(epoch=0, model="m", optimizer="o", metrics={}, rank=0, world_size=1)
        b = OnEpochEnd(epoch=1, model="m", optimizer="o", metrics={}, rank=0, world_size=1)
        assert a != b
