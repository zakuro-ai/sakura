"""LightningAdapter — lightning.Callback that emits Sakura runtime events.

Hook mapping (per spec §10.1):
  setup-after / on_train_start  → on_train_begin
  on_train_epoch_start          → on_epoch_begin
  on_train_batch_start          → on_train_step_begin
  on_before_optimizer_step      → on_optimizer_step (global_step = trainer.global_step)
  on_train_batch_end            → on_train_step_end (global_step = trainer.global_step,
                                  loss from the training_step output when it has one)
  on_train_epoch_end            → on_epoch_end (carries trainer.callback_metrics)
  on_train_end                  → on_train_end
  on_exception                  → on_error

Commands drained at ``on_train_batch_end`` are applied through the trainer:
``stop`` sets ``trainer.should_stop`` (Lightning ends the epoch and the fit),
``save`` calls ``trainer.save_checkpoint`` at ``args["path"]``, by default
``<trainer.default_root_dir>/step-<global_step>.ckpt``, ``set_lr`` sets the
rate of each of ``trainer.optimizers`` and rescales the schedulers stepping
them (:func:`sakura.commands.apply_set_lr`), ``set_data_weights`` changes the
mix of the adapter's ``data_sampler`` (a :class:`~sakura.data_mix.ReweightableSampler`).
"""
from __future__ import annotations

import os
from typing import Any, Optional

try:
    from lightning.pytorch import Callback
except ImportError:  # pragma: no cover
    class Callback:  # type: ignore[no-redef]
        pass

from sakura.adapters.base import Adapter
from sakura.commands import Command, apply_set_lr
from sakura.data_mix import ReweightableSampler, apply_data_weights
from sakura.events import (
    OnEpochBegin,
    OnEpochEnd,
    OnError,
    OnOptimizerStep,
    OnTrainBegin,
    OnTrainEnd,
    OnTrainStepBegin,
    OnTrainStepEnd,
)
from sakura.runtime import SakuraRuntime


class LightningAdapter(Callback, Adapter):
    """Lightning callback that translates framework hooks into Sakura events."""

    def __init__(self, runtime: SakuraRuntime, *, rank: int = 0, world_size: int = 1,
                 data_sampler: Optional[ReweightableSampler] = None) -> None:
        # NOTE: we call Adapter.__init__ explicitly because Callback's __init__
        # may not accept positional args.
        Callback.__init__(self)
        Adapter.__init__(self, runtime)
        self._rank = rank
        self._world_size = world_size
        #: The sampler ``set_data_weights`` commands reweight (None: they are logged and not applied).
        self.data_sampler = data_sampler
        self._collected: list[dict[str, Any]] = []
        self._samples_seen: Optional[int] = None

    # ........................................................... lifecycle

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        self._samples_seen = None
        opt = trainer.optimizers[0] if trainer.optimizers else None
        self.emit(OnTrainBegin(
            model=pl_module,
            optimizer=opt,
            train_loader=getattr(trainer, "train_dataloader", None),
            val_loader=getattr(trainer, "val_dataloaders", None),
            rank=self._rank,
            world_size=self._world_size,
        ))

    def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        self.emit(OnEpochBegin(
            epoch=int(trainer.current_epoch),
            rank=self._rank,
            world_size=self._world_size,
        ))

    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        self.emit(OnTrainStepBegin(
            model=pl_module, batch=batch, step=int(batch_idx),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
        self.emit(OnOptimizerStep(
            optimizer=optimizer, global_step=_global_step(trainer),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any,
                           batch_idx: int) -> None:
        n = _batch_size(batch)
        if n is not None:
            self._samples_seen = (self._samples_seen or 0) + n
        cmds = self.end_step(OnTrainStepEnd(
            step=int(batch_idx), global_step=_global_step(trainer) or 0, loss=_step_loss(outputs),
            samples_seen=self._samples_seen, rank=self._rank, world_size=self._world_size,
        ))
        for cmd in cmds:
            if cmd.kind == "set_data_weights":
                apply_data_weights(self.data_sampler, cmd)
            else:
                _apply(trainer, cmd)

    def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        opt = trainer.optimizers[0] if getattr(trainer, "optimizers", None) else None
        metrics = dict(getattr(trainer, "callback_metrics", {}) or {})
        # Convert any tensor metrics to float for telemetry serializability.
        clean: dict[str, Any] = {}
        for k, v in metrics.items():
            try:
                clean[k] = float(v)
            except Exception:
                clean[k] = v
        self.emit(OnEpochEnd(
            epoch=int(trainer.current_epoch),
            model=pl_module, optimizer=opt, metrics=clean, global_step=_global_step(trainer),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        self.emit(OnTrainEnd(
            model=pl_module, history=list(self._collected),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
        self.emit(OnError(
            exc=exception, context={"hook": "lightning"},
            rank=self._rank, world_size=self._world_size,
        ))


def _apply(trainer: Any, cmd: Command) -> None:
    if cmd.kind == "stop":
        trainer.should_stop = True
    elif cmd.kind == "save":
        path = cmd.args.get("path") or os.path.join(
            getattr(trainer, "default_root_dir", None) or os.getcwd(), f"step-{cmd.applied_at_step}.ckpt")
        trainer.save_checkpoint(str(path))
    elif cmd.kind == "set_lr":
        configs = getattr(trainer, "lr_scheduler_configs", None) or []
        for opt in getattr(trainer, "optimizers", None) or []:
            sched = next((c.scheduler for c in configs if getattr(c.scheduler, "optimizer", None) is opt), None)
            apply_set_lr(opt, float(cmd.args["lr"]), sched)


def _global_step(trainer: Any) -> Optional[int]:
    """``trainer.global_step`` (optimizer steps taken so far), None when the trainer has none."""
    step = getattr(trainer, "global_step", None)
    return None if step is None else int(step)


def _step_loss(outputs: Any) -> Any:
    """The loss of a ``training_step`` output: the output itself when it is a tensor, its ``"loss"`` entry when it is
    a mapping, else None (a step that returned nothing, e.g. under manual optimization)."""
    if isinstance(outputs, dict):
        outputs = outputs.get("loss")
    detach = getattr(outputs, "detach", None)
    return detach() if callable(detach) else None


def _batch_size(batch: Any) -> Optional[int]:
    """Samples in a batch: the first dimension of its first tensor (the batch itself, its first item, or its first
    value), None when there is no tensor to read it from."""
    if isinstance(batch, dict):
        batch = next(iter(batch.values()), None)
    elif isinstance(batch, (list, tuple)):
        batch = batch[0] if batch else None
    shape = getattr(batch, "shape", None)
    return int(shape[0]) if shape is not None and len(shape) > 0 else None


__all__ = ["LightningAdapter"]
