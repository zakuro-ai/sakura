"""DDPAdapter — explicit-hook adapter for raw PyTorch DDP loops.

Unlike LightningAdapter / HFAdapter, DDPAdapter has no callback subclass.
Users invoke its methods directly from their training loop. Embeds rank
and world_size in every emitted event.

It counts ``global_step`` itself: one per ``on_optimizer_step`` call (an
optimizer step), as Lightning's ``trainer.global_step`` and the HF Trainer's
``state.global_step`` count. A loop calls ``on_train_step_end`` after each
batch so services can act at the step boundary.

Commands (``stop``, ``save``, ``set_lr``, ``set_data_weights``) are the loop's to apply: ``on_train_step_end``
returns the ones drained at that step end, and ``poll()`` hands the same list
over once::

    adapter.on_train_step_end(step, loss=loss.detach())
    for cmd in adapter.poll():
        if cmd.kind == "save":
            torch.save(model.state_dict(), cmd.args.get("path") or f"step-{cmd.applied_at_step}.pt")
        elif cmd.kind == "stop":
            stop = True
        elif cmd.kind == "set_lr":
            sakura.commands.apply_set_lr(optimizer, cmd.args["lr"], scheduler)
        elif cmd.kind == "set_data_weights":
            sakura.data_mix.apply_data_weights(sampler, cmd)  # the loader's ReweightableSampler
"""
from __future__ import annotations

from typing import Any, Optional

from sakura.adapters.base import Adapter
from sakura.commands import Command
from sakura.events import (
    OnEpochBegin,
    OnEpochEnd,
    OnOptimizerStep,
    OnTrainBegin,
    OnTrainEnd,
    OnTrainStepBegin,
    OnTrainStepEnd,
)
from sakura.runtime import SakuraRuntime


class DDPAdapter(Adapter):
    """Explicit-hook adapter for raw PyTorch DDP training loops."""

    def __init__(self, runtime: SakuraRuntime, *, rank: int, world_size: int):
        super().__init__(runtime)
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._global_step = 0
        self._samples_seen: Optional[int] = None
        self._polled: list[Command] = []

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def global_step(self) -> int:
        """Optimizer steps this adapter has seen (``on_optimizer_step`` calls)."""
        return self._global_step

    def on_train_begin(self, model: Any, optimizer: Any, train_loader: Any,
                        val_loader: Optional[Any] = None) -> None:
        self._global_step = 0
        self._samples_seen = None
        self._polled = []
        self.emit(OnTrainBegin(
            model=model, optimizer=optimizer, train_loader=train_loader,
            val_loader=val_loader, rank=self._rank, world_size=self._world_size,
        ))

    def on_epoch_begin(self, epoch: int) -> None:
        self.emit(OnEpochBegin(epoch=int(epoch), rank=self._rank, world_size=self._world_size))

    def on_train_step_begin(self, model: Any, batch: Any, step: int) -> None:
        self.emit(OnTrainStepBegin(
            model=model, batch=batch, step=int(step),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_optimizer_step(self, optimizer: Any) -> None:
        """Call before the optimizer steps. The event carries the steps completed before this one."""
        self.emit(OnOptimizerStep(
            optimizer=optimizer, global_step=self._global_step,
            rank=self._rank, world_size=self._world_size,
        ))
        self._global_step += 1

    def on_train_step_end(self, step: int, *, loss: Any = None,
                          batch_size: Optional[int] = None) -> list[Command]:
        """Call after each training batch. ``loss``: the step's loss (a detached tensor or a float; nothing here
        reads it, so passing a tensor costs no device sync). ``batch_size``: this batch's samples, counted into
        ``samples_seen`` (which stays None until a batch size is given).

        Returns the commands drained at this step end, for the loop to apply before the next batch; :meth:`poll`
        returns them too."""
        if batch_size is not None:
            self._samples_seen = (self._samples_seen or 0) + int(batch_size)
        cmds = self.end_step(OnTrainStepEnd(
            step=int(step), global_step=self._global_step, loss=loss, samples_seen=self._samples_seen,
            rank=self._rank, world_size=self._world_size,
        ))
        self._polled.extend(cmds)
        return cmds

    def poll(self) -> list[Command]:
        """The commands drained at the step ends since the last poll, oldest first; each is returned once."""
        out, self._polled = self._polled, []
        return out

    def on_epoch_end(self, epoch: int, model: Any, optimizer: Any,
                      metrics: dict[str, Any]) -> None:
        self.emit(OnEpochEnd(
            epoch=int(epoch), model=model, optimizer=optimizer, metrics=dict(metrics),
            global_step=self._global_step, rank=self._rank, world_size=self._world_size,
        ))

    def on_train_end(self, model: Any) -> None:
        self.emit(OnTrainEnd(
            model=model, history=[], rank=self._rank, world_size=self._world_size,
        ))


__all__ = ["DDPAdapter"]
