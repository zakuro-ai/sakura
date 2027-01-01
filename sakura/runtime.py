"""SakuraRuntime — central orchestrator for events + services."""
from __future__ import annotations

import collections
import dataclasses
import logging
import os
import threading
from typing import Any, Callable, Optional

from sakura.commands import Command, CommandLog, CommandLogError, CommandRefused, PathLike, load_command_log
from sakura.events import Event, OnEpochBegin, OnEpochEnd, OnError, OnTrainStepEnd
from sakura.service import Service
from sakura.snapshot import (
    DEFAULT_GATHER_MAX_BYTES,
    Snapshot,
    SnapshotRef,
    make_sharded_snapshot,
    make_snapshot,
    ref_of,
)

_log = logging.getLogger(__name__)


class SakuraRuntime:
    def __init__(
        self,
        *,
        compute: Optional[object] = None,
        logger: Optional[Callable[[dict[str, Any]], None]] = None,
        record_history: bool = True,
        command_log: Optional[PathLike] = None,
        replay: Optional[PathLike] = None,
        broadcast_commands: bool = False,
    ) -> None:
        """`record_history=False` skips per-event bookkeeping (memory + ~0.4µs/event).

        Default True for backwards compatibility / debug visibility; benches
        and tight inner loops should pass False.

        ``command_log``: a JSONL file every applied or refused command is appended to (:class:`CommandLog`).
        ``replay``: a command log to replay. Its applied commands are issued again, each at the step end of its
        ``applied_at_step``, and live commands (:meth:`issue`) are refused while replaying, so the run takes the
        same decisions at the same steps. The log is read and checked here: a malformed or out-of-order one
        raises :class:`CommandLogError` before training starts.

        ``broadcast_commands``: in a multi-rank run (``torch.distributed`` initialised), rank 0 decides and every
        rank applies: only rank 0 may :meth:`issue`, and at each step end rank 0 sends what it drained to every
        rank with ``broadcast_object_list``, so all ranks apply the same commands at the same ``global_step``.
        That is one collective per step end, so every rank must call :meth:`end_step` at every step. Off (the
        default), commands are refused in a multi-rank run.
        """
        self._compute = compute
        self._logger = logger
        self._record_history = record_history
        self._services: list[Service] = []
        self._sorted: list[Service] = []
        self._by_name: dict[str, Service] = {}
        self._started = False
        self._history: list[dict[str, Any]] = []
        # Where training is, as the dispatched events say: the last global_step and epoch seen.
        self._global_step: Optional[int] = None
        self._epoch: Optional[int] = None
        self._snapshot_version = 0
        self._latest_snapshot: Optional[Snapshot] = None
        # Commands issued from any thread, taken off at the next step end (end_step).
        self._commands_lock = threading.Lock()
        self._commands: collections.deque[Command] = collections.deque()
        self._applied: list[Command] = []
        self._refused: list[tuple[Command, str]] = []
        self._world_size: Optional[int] = None
        self._rank = 0
        self._broadcast_commands = bool(broadcast_commands)
        if replay is not None and command_log is not None and \
                os.path.abspath(os.fspath(replay)) == os.path.abspath(os.fspath(command_log)):
            raise CommandLogError("command_log and replay name the same file: the run would append to the log "
                                  "it replays")
        self._command_log = CommandLog(command_log) if command_log is not None else None
        self._replay: Optional[collections.deque[Command]] = (
            collections.deque(load_command_log(replay)) if replay is not None else None)

    @property
    def compute(self) -> Optional[object]:
        return self._compute

    @property
    def services(self) -> tuple[Service, ...]:
        return tuple(self._sorted)

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for s in self._sorted:
            hook = getattr(s, "on_runtime_start", None)
            if callable(hook):
                try:
                    hook(self)
                except BaseException:
                    _log.exception("service '%s' on_runtime_start failed", s.name)

    def shutdown(self, *, timeout: float = 30.0) -> None:
        if not self._started:
            return
        for s in reversed(self._sorted):
            hook = getattr(s, "on_runtime_shutdown", None)
            if callable(hook):
                try:
                    hook(self)
                except BaseException:
                    _log.exception("service '%s' on_runtime_shutdown failed", s.name)
        self._started = False

    def __enter__(self) -> "SakuraRuntime":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.shutdown()

    def install(self, service: Service) -> None:
        if not service.name:
            raise ValueError("service.name must be a non-empty string")
        if service.name in self._by_name:
            raise ValueError(f"service '{service.name}' already installed")
        for req in service.requires:
            if req not in self._by_name:
                raise ValueError(
                    f"service '{service.name}' requires '{req}' but it is missing"
                )
        self._services.append(service)
        self._by_name[service.name] = service
        self._rebuild_sorted()
        service.on_install(self)
        if self._started:
            hook = getattr(service, "on_runtime_start", None)
            if callable(hook):
                try:
                    hook(self)
                except BaseException:
                    _log.exception("service '%s' on_runtime_start failed", service.name)

    def uninstall(self, name: str) -> None:
        if name not in self._by_name:
            raise KeyError(f"service '{name}' not installed")
        dependents = [s.name for s in self._services if name in s.requires]
        if dependents:
            raise ValueError(f"service '{name}' depended on by: {sorted(dependents)}")
        del self._by_name[name]
        self._services = [s for s in self._services if s.name != name]
        self._rebuild_sorted()

    def find(self, name: str) -> Optional[Service]:
        return self._by_name.get(name)

    @property
    def global_step(self) -> Optional[int]:
        """The last ``global_step`` a dispatched event carried (None before the first)."""
        return self._global_step

    @property
    def epoch(self) -> Optional[int]:
        """The epoch of the last dispatched event that names one (None before the first)."""
        return self._epoch

    # ............................................................. snapshots

    def snapshot(self, model: Any, ema: Any = None, *, step: Optional[int] = None,
                 epoch: Optional[int] = None) -> SnapshotRef:
        """Publish a copy of ``model``'s weights that later training steps cannot change (copy on publish).

        The copy holds ``model.state_dict()`` (parameters and buffers, e.g. BatchNorm running statistics) on the
        CPU, plus ``ema``'s weights when given (a module or a state dict). ``version`` goes up by one per publish;
        ``step`` and ``epoch`` default to where the dispatched events say training is. The runtime keeps the
        latest snapshot (:meth:`snapshot_state`); services that submit one hold their own reference to it.
        """
        self._snapshot_version += 1
        snap = make_snapshot(
            model, version=self._snapshot_version,
            step=self._global_step if step is None else int(step),
            epoch=self._epoch if epoch is None else int(epoch), ema=ema)
        self._latest_snapshot = snap
        return ref_of(snap)

    def sharded_snapshot(
        self,
        model: Any,
        ema: Any = None,
        *,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        gather_max_bytes: int = DEFAULT_GATHER_MAX_BYTES,
        model_bytes: Optional[int] = None,
        checkpoint_dir: Optional[PathLike] = None,
        dcp_save_fn: Optional[Callable[[Any, str], Any]] = None,
    ) -> SnapshotRef:
        """Publish a snapshot of a ZeRO- or FSDP-sharded model, choosing ``gather_rank0`` vs
        ``distributed_checkpoint`` by model size (:func:`~sakura.snapshot.make_sharded_snapshot`)."""
        self._snapshot_version += 1
        snap = make_sharded_snapshot(
            model,
            version=self._snapshot_version,
            step=self._global_step if step is None else int(step),
            epoch=self._epoch if epoch is None else int(epoch),
            ema=ema,
            gather_max_bytes=gather_max_bytes,
            model_bytes=model_bytes,
            checkpoint_dir=checkpoint_dir,
            rank=None if self._world_size is None else self._rank,
            world_size=self._world_size,
            zero_service=self.find("zero1"),
            dcp_save_fn=dcp_save_fn,
        )
        self._latest_snapshot = snap
        return ref_of(snap)

    @property
    def latest_snapshot(self) -> Optional[SnapshotRef]:
        return ref_of(self._latest_snapshot) if self._latest_snapshot is not None else None

    def snapshot_state(self, ref: "SnapshotRef | int") -> Optional[Snapshot]:
        """The published snapshot ``ref`` names (a ref or a version), None when the runtime no longer holds it."""
        version = ref.version if isinstance(ref, SnapshotRef) else int(ref)
        snap = self._latest_snapshot
        return snap if snap is not None and snap["version"] == version else None

    def snapshot_for(self, model: Any, *, epoch: Optional[int], step: Optional[int]) -> Snapshot:
        """The snapshot published for this ``epoch`` (and ``step``, when given); when there is none, publish a copy
        of ``model`` for it. Lets several services at one epoch end share one copy."""
        snap = self._latest_snapshot
        if snap is None or snap["epoch"] != epoch or (step is not None and snap["step"] != step):
            self.snapshot(model, step=step, epoch=epoch)
            snap = self._latest_snapshot
        assert snap is not None
        return snap

    # .............................................................. commands

    def issue(self, cmd: Command) -> Command:
        """Queue ``cmd`` for the training loop; it is applied at the next step end (:meth:`end_step`).

        Thread-safe: an eval thread, a controller or a remote listener may call it while the loop runs. When the
        issuer leaves ``based_on_step`` out, it is the ``global_step`` the runtime last saw. Returns the queued
        command.
        """
        if not isinstance(cmd, Command):
            raise CommandRefused(f"issue() takes a Command, got {type(cmd).__name__}")
        if cmd.applied_at_step is not None:
            raise CommandRefused(f"command {cmd.id} was already applied at step {cmd.applied_at_step}")
        if cmd.based_on_step is None and self._global_step is not None:
            cmd = dataclasses.replace(cmd, based_on_step=self._global_step)
        if self._world_size is not None and self._world_size > 1:
            if not self._broadcasting(self._world_size):
                reason = _multi_rank_reason(self._world_size)
            elif self._rank != 0:
                reason = _NOT_RANK0_REASON.format(rank=self._rank)
            else:
                reason = ""
            if reason:
                self._refuse(cmd, reason)
                raise CommandRefused(reason)
        if self._replay is not None:
            # Replaying: the log takes the decisions. Refused quietly, so the issuer's code runs unchanged.
            self._refuse(cmd, _REPLAY_REASON)
            return cmd
        with self._commands_lock:
            self._commands.append(cmd)
        return cmd

    @property
    def pending_commands(self) -> int:
        """Commands issued and not yet drained (when replaying: replayed commands not yet reached)."""
        with self._commands_lock:
            return len(self._commands) + (len(self._replay) if self._replay is not None else 0)

    @property
    def replaying(self) -> bool:
        """True when the runtime replays a command log (``replay=``)."""
        return self._replay is not None

    @property
    def applied_commands(self) -> tuple[Command, ...]:
        """Every command drained so far, in order, each with its ``applied_at_step``."""
        return tuple(self._applied)

    @property
    def refused_commands(self) -> tuple[tuple[Command, str], ...]:
        """Commands the runtime refused, with the reason, in order."""
        with self._commands_lock:
            return tuple(self._refused)

    def end_step(self, event: OnTrainStepEnd) -> list[Command]:
        """The step boundary: dispatch ``event`` to the services, then drain the command queue.

        Adapters call this once per step end instead of dispatching ``OnTrainStepEnd`` themselves, and apply what
        it returns. A command a service issues while handling ``event`` is drained here too. Each returned
        command is a copy with ``applied_at_step = event.global_step``, in the order it was issued (FIFO); a
        command is drained once.

        In a run with ``world_size > 1`` every drained command is refused (logged, kept in
        :attr:`refused_commands`) and nothing is returned: a stop or a save applied on one rank only would leave
        the other ranks waiting in a collective. With ``broadcast_commands=True`` and ``torch.distributed``
        initialised, rank 0's drained commands are broadcast instead and every rank returns them (a collective:
        every rank must call this at every step end).
        """
        self.dispatch(event)
        return self._drain(event.global_step, event.world_size)

    def _drain(self, step: Optional[int], world_size: int = 1) -> list[Command]:
        if world_size > 1 and self._broadcasting(world_size):
            return self._drain_broadcast(step)
        with self._commands_lock:
            if self._replay is not None:
                taken = self._take_replayed(step)
            elif self._commands:
                taken = list(self._commands)
                self._commands.clear()
            else:
                return []
        if not taken:
            return []
        if world_size > 1:
            reason = _multi_rank_reason(world_size)
            for c in taken:
                _log.warning("command %s (%s) refused: %s", c.id, c.kind, reason)
                self._refuse(c, reason)
            return []
        out = [c.applied(step) for c in taken]
        self._applied.extend(out)
        if self._command_log is not None:
            for c in out:
                self._command_log.append(c, status="applied")
        return out

    def _broadcasting(self, world_size: int) -> bool:
        """True when commands go through a rank-0 broadcast (``broadcast_commands``, not replaying, and a
        ``torch.distributed`` group of this ``world_size`` is up)."""
        if not self._broadcast_commands or self._replay is not None:
            return False
        try:
            import torch.distributed as dist
        except ImportError:
            return False
        return bool(dist.is_available() and dist.is_initialized() and dist.get_world_size() == world_size)

    def _drain_broadcast(self, step: Optional[int]) -> list[Command]:
        """Rank 0 sends the commands it drained at this step end; every rank applies them at ``step``."""
        import torch.distributed as dist

        with self._commands_lock:
            taken = list(self._commands)
            self._commands.clear()
        rank = dist.get_rank()
        if rank != 0:
            for c in taken:  # queued before the rank was known: only rank 0 decides
                self._refuse(c, _NOT_RANK0_REASON.format(rank=rank))
            taken = []
        box: list[Any] = [taken if rank == 0 else None]
        dist.broadcast_object_list(box, src=0)
        out = [c.applied(step) for c in (box[0] or [])]
        self._applied.extend(out)
        if self._command_log is not None:
            for c in out:
                self._command_log.append(c, status="applied")
        return out

    def _take_replayed(self, step: Optional[int]) -> list[Command]:
        assert self._replay is not None
        if step is None:
            return []
        taken: list[Command] = []
        while self._replay and (self._replay[0].applied_at_step or 0) <= step:
            c = self._replay.popleft()
            if c.applied_at_step != step:
                _log.warning("replayed command %s (%s) was applied at step %s; this run has no step end there, "
                             "applying it at step %s", c.id, c.kind, c.applied_at_step, step)
            taken.append(dataclasses.replace(c, applied_at_step=None))
        return taken

    def log_refusal(self, record: dict[str, Any], reason: str) -> None:
        """Record a command refused before it reached :meth:`issue` (a remote one that failed its checks).

        Written to the command log, when the run keeps one, with ``status: "refused"`` and ``reason``; see
        :meth:`CommandLog.append_record`. It never reaches the queue.
        """
        if self._command_log is not None:
            self._command_log.append_record(record, status="refused", reason=reason)

    def _refuse(self, cmd: Command, reason: str) -> None:
        with self._commands_lock:
            self._refused.append((cmd, reason))
        if self._command_log is not None:
            self._command_log.append(cmd, status="refused", reason=reason)

    def _track(self, event: Event) -> None:
        self._world_size = event.world_size
        self._rank = event.rank
        step = getattr(event, "global_step", None)
        if step is not None:
            self._global_step = step
        # Only the epoch events say where training is (an eval result names the epoch it scored).
        if isinstance(event, (OnEpochBegin, OnEpochEnd)):
            self._epoch = event.epoch

    def dispatch(self, event: Event) -> None:
        self._track(event)
        # Fast path: empty service list — common when the runtime is used as
        # a passive coordinator (e.g., bench harness with no services for
        # overhead measurement). Skip allocations entirely.
        services = self._sorted
        if not services:
            if self._record_history:
                self._history.append({
                    "event": type(event).__name__,
                    "rank": event.rank,
                    "world_size": event.world_size,
                    "n_services": 0,
                    "n_errors": 0,
                })
            return

        errors: Optional[list[tuple[Service, BaseException]]] = None
        for s in services:
            try:
                s.on_event(event)
            except BaseException as exc:  # noqa: BLE001
                if errors is None:
                    errors = []
                errors.append((s, exc))
                _log.exception("service '%s' raised during %s", s.name, type(event).__name__)
        if self._record_history:
            self._history.append({
                "event": type(event).__name__,
                "rank": event.rank,
                "world_size": event.world_size,
                "n_services": len(services),
                "n_errors": 0 if errors is None else len(errors),
            })
        if self._logger is not None:
            record = {
                "event": type(event).__name__,
                "rank": event.rank,
                "world_size": event.world_size,
                "n_services": len(services),
                "n_errors": 0 if errors is None else len(errors),
            }
            try:
                self._logger(record)
            except Exception:
                pass
        if errors and not isinstance(event, OnError):
            for svc, svc_exc in errors:
                err_evt = OnError(
                    rank=event.rank,
                    world_size=event.world_size,
                    exc=svc_exc,
                    context={"service": svc.name, "event": type(event).__name__},
                )
                self.dispatch(err_evt)

    def history(self) -> list[dict[str, Any]]:
        """Return a copy of the rolled-up event log."""
        return list(self._history)

    def scale_loss(self, loss: Any) -> Any:
        """Thread a loss tensor through every service that implements wrap_loss.

        Services iterate in priority order. Each can return a wrapped loss
        (e.g., MixedPrecision returns scaler.scale(loss) for fp16). Services
        that don't implement wrap_loss leave the loss unchanged.

        This is the runtime-level coordinator for "before backward" loss
        manipulation — services should not directly observe loss; the loop
        passes it through here so any combination of services compose.
        """
        for s in self._sorted:
            wrap = getattr(s, "wrap_loss", None)
            if callable(wrap):
                try:
                    loss = wrap(loss)
                except BaseException:
                    _log.exception("service '%s' wrap_loss failed", s.name)
        return loss

    def optimizer_step(self, optimizer: Any) -> bool:
        """Give services a chance to step the optimizer themselves.

        Returns True if any service handled the step (loop should NOT call
        opt.step() afterward). Returns False if no service claimed it (loop
        should call opt.step() as usual).

        First-claim-wins: once a service returns True, subsequent services
        are not called for the step. This avoids double-stepping when
        multiple services are installed but only one (typically
        MixedPrecision in fp16 mode) actually wants to drive the step.
        """
        for s in self._sorted:
            stepper = getattr(s, "optimizer_step", None)
            if callable(stepper):
                try:
                    if stepper(optimizer):
                        return True
                except BaseException:
                    _log.exception("service '%s' optimizer_step failed", s.name)
        return False

    def _rebuild_sorted(self) -> None:
        indexed = list(enumerate(self._services))
        indexed.sort(key=lambda pair: (pair[1].priority, pair[0]))
        self._sorted = [s for _, s in indexed]


_REPLAY_REASON = "replaying a command log: live commands are not applied"


_NOT_RANK0_REASON = "only rank 0 issues commands in a multi-rank run (this is rank {rank}); rank 0 broadcasts them"


def _multi_rank_reason(world_size: int) -> str:
    return (f"commands are not applied in a multi-rank run (world_size={world_size}): a stop or save applied on "
            "one rank only would leave the other ranks waiting in a collective; applying it on every rank at the "
            "same global_step needs the rank-0 broadcast (SakuraRuntime(broadcast_commands=True) with "
            "torch.distributed initialised)")


__all__ = ["SakuraRuntime"]
