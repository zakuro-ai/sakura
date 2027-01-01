"""HFAdapter — transformers.TrainerCallback that emits Sakura runtime events.

``global_step`` on every event is the Trainer's ``state.global_step`` (optimizer
steps taken). ``on_step_end`` → ``OnTrainStepEnd`` with ``loss=None`` and
``samples_seen=None``: the Trainer's callback hooks expose neither the step's
loss (it reaches callbacks only through ``on_log``, every ``logging_steps``)
nor the batch. Its ``step`` is ``state.global_step`` as well, as on
``OnTrainStepBegin``: the Trainer gives callbacks no batch index.

Commands drained at ``on_step_end`` go through ``control``: ``stop`` sets
``should_training_stop``, ``save`` sets ``should_save`` (the Trainer then
saves ``checkpoint-<global_step>`` under ``args.output_dir``; a ``path`` arg
is not used, the Trainer picks the directory), ``set_lr`` sets the rate of
the Trainer's optimizer and rescales its scheduler
(:func:`sakura.commands.apply_set_lr`), ``set_data_weights`` changes the mix
of the adapter's ``data_sampler`` (a :class:`~sakura.data_mix.ReweightableSampler`;
pass it to the Trainer through a ``get_train_sampler`` override).
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Optional, Protocol

try:
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover
    class TrainerCallback:  # type: ignore[no-redef]
        pass

from sakura.adapters.base import Adapter
from sakura.commands import apply_set_lr
from sakura.data_mix import ReweightableSampler, apply_data_weights
from sakura.events import (
    OnEpochEnd,
    OnError,
    OnOptimizerStep,
    OnTrainBegin,
    OnTrainEnd,
    OnTrainStepBegin,
    OnTrainStepEnd,
)
from sakura.runtime import SakuraRuntime

_log = logging.getLogger(__name__)


class _RunControlWatch(Protocol):
    """Structural interface satisfied by cooperative run-control watchers."""

    def stop(self, epoch: float | None = None, step: int | None = None) -> bool: ...
    def is_paused(self) -> bool: ...
    def wait_while_paused(
        self,
        *,
        poll_interval: float = 0.5,
        on_pause: Callable[[], Any] | None = None,
        on_resume: Callable[[], Any] | None = None,
        epoch: float | None = None,
        step: int | None = None,
    ) -> str: ...
    def consume_checkpoint_now(self) -> bool: ...


class HFAdapter(TrainerCallback, Adapter):  # type: ignore[misc]
    """transformers.TrainerCallback that translates HF Trainer hooks into Sakura events."""

    min_transformers_version: str = "4.38"

    def __init__(
        self,
        runtime: SakuraRuntime,
        *,
        rank: int = 0,
        world_size: int = 1,
        data_sampler: Optional[ReweightableSampler] = None,
        watch: Optional[_RunControlWatch] = None,
        poll_interval: float = 0.5,
        on_pause: Optional[Callable[..., Any]] = None,
        on_resume: Optional[Callable[[], Any]] = None,
    ) -> None:
        TrainerCallback.__init__(self)
        Adapter.__init__(self, runtime)
        self._rank = rank
        self._world_size = world_size
        #: The sampler ``set_data_weights`` commands reweight (None: they are logged and not applied).
        self.data_sampler = data_sampler
        #: Optional cooperative run-control watcher (wrap-up, checkpoint_now, pause).
        self.watch = watch
        self._poll_interval = poll_interval
        self._on_pause = on_pause
        self._on_resume = on_resume

    # ........................................................... lifecycle

    def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self.emit(OnTrainBegin(
            model=kw.get("model"),
            optimizer=kw.get("optimizer"),
            train_loader=kw.get("train_dataloader"),
            val_loader=kw.get("eval_dataloader"),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_step_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self.emit(OnTrainStepBegin(
            model=kw.get("model"),
            batch=kw.get("inputs"),
            step=int(getattr(state, "global_step", 0)),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self.emit(OnOptimizerStep(
            optimizer=kw.get("optimizer"), global_step=_global_step(state),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        # The Trainer calls this after the optimizer step and after incrementing state.global_step; with
        # gradient accumulation, once per optimizer step (on_substep_end covers the others).
        step = _global_step(state) or 0
        cmds = self.end_step(OnTrainStepEnd(
            step=step, global_step=step, loss=None, samples_seen=None,
            rank=self._rank, world_size=self._world_size,
        ))
        for cmd in cmds:
            if cmd.kind == "stop":
                control.should_training_stop = True
            elif cmd.kind == "save":
                if cmd.args.get("path"):
                    _log.warning("save command %s: the Trainer saves under args.output_dir; path %r is not used",
                                 cmd.id, cmd.args["path"])
                control.should_save = True
            elif cmd.kind == "set_lr":
                optimizer = kw.get("optimizer")
                if optimizer is None:
                    _log.warning("set_lr command %s: the Trainer passed no optimizer; not applied", cmd.id)
                else:
                    apply_set_lr(optimizer, float(cmd.args["lr"]), kw.get("lr_scheduler"))
            elif cmd.kind == "set_data_weights":
                apply_data_weights(self.data_sampler, cmd)
        if self.watch is not None:
            _apply_run_control(
                self.watch,
                args,
                state,
                control,
                poll_interval=self._poll_interval,
                on_pause=self._on_pause,
                on_resume=self._on_resume,
                **kw,
            )
        return control

    def on_epoch_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        # Pull most-recent metrics from state.log_history if present.
        metrics: dict[str, Any] = {}
        log = getattr(state, "log_history", None)
        if log:
            metrics = dict(log[-1])
        self.emit(OnEpochEnd(
            epoch=int(state.epoch) if state.epoch is not None else 0,
            model=kw.get("model"),
            optimizer=kw.get("optimizer"),
            metrics=metrics, global_step=_global_step(state),
            rank=self._rank, world_size=self._world_size,
        ))

    def on_train_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
        self.emit(OnTrainEnd(
            model=kw.get("model"),
            history=list(getattr(state, "log_history", []) or []),
            rank=self._rank, world_size=self._world_size,
        ))


def _apply_run_control(
    watch: _RunControlWatch,
    args: Any,
    state: Any,
    control: Any,
    *,
    poll_interval: float = 0.5,
    on_pause: Optional[Callable[..., Any]] = None,
    on_resume: Optional[Callable[[], Any]] = None,
    **kw: Any,
) -> Any:
    """Apply wrap-up, pause, and checkpoint_now sentinels to a HF TrainerControl at a step boundary."""
    step = _global_step(state)
    raw_epoch = getattr(state, "epoch", None)
    epoch = None if raw_epoch is None else float(raw_epoch)

    if watch.stop(epoch, step):
        control.should_save = True
        control.should_training_stop = True
        return control

    if watch.is_paused():
        def _pause_save() -> None:
            control.should_save = True
            if on_pause is not None:
                on_pause(args, state, control, **kw)

        outcome = watch.wait_while_paused(
            poll_interval=poll_interval,
            on_pause=_pause_save,
            on_resume=on_resume,
            epoch=epoch,
            step=step,
        )
        if outcome == "wrap_up":
            control.should_save = True
            control.should_training_stop = True
            return control

    if watch.consume_checkpoint_now():
        control.should_save = True
        control.should_evaluate = True
        if not getattr(control, "should_training_stop", False):
            control.should_training_stop = False

    return control


class RunControlCallback(TrainerCallback):  # type: ignore[misc]
    """transformers.TrainerCallback for cooperative run-control sentinels (wrap-up, checkpoint_now, pause)."""

    def __init__(
        self,
        watch: _RunControlWatch,
        *,
        poll_interval: float = 0.5,
        on_pause: Optional[Callable[..., Any]] = None,
        on_resume: Optional[Callable[[], Any]] = None,
    ) -> None:
        TrainerCallback.__init__(self)
        self.watch = watch
        self._poll_interval = poll_interval
        self._on_pause = on_pause
        self._on_resume = on_resume

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        return _apply_run_control(
            self.watch,
            args,
            state,
            control,
            poll_interval=self._poll_interval,
            on_pause=self._on_pause,
            on_resume=self._on_resume,
            **kw,
        )


def _global_step(state: Any) -> Optional[int]:
    step = getattr(state, "global_step", None)
    return None if step is None else int(step)


__all__ = ["HFAdapter", "RunControlCallback"]
