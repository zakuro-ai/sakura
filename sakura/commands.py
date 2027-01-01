"""Commands: decisions sent back to the training loop.

Events flow from the loop to the services. A :class:`Command` goes the other way: a service, a controller or
another thread asks the loop to do something (stop, save). It is queued with :meth:`SakuraRuntime.issue` and
taken off the queue at the next step end (:meth:`SakuraRuntime.end_step`), the one point where the loop can act
on it safely. The drained copy carries ``applied_at_step``, the ``global_step`` it took effect at.

A run can keep a record of its decisions (:class:`CommandLog`, ``SakuraRuntime(command_log=...)``): one JSON object
per line, the command's fields plus ``status`` (``"applied"`` or ``"refused"``, with a ``reason``). Replaying that
record (``SakuraRuntime(replay=...)``, read with :func:`load_command_log`) issues each applied command again at its
``applied_at_step``.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from sakura.data_mix import check_weights

PathLike = Union[str, "os.PathLike[str]"]

#: Kinds the adapters apply today.
COMMAND_KINDS: tuple[str, ...] = ("stop", "save", "set_lr", "set_data_weights")
#: Kinds kept for later phases. Issuing one is refused until the loop can apply it.
RESERVED_KINDS: tuple[str, ...] = ("custom",)


class CommandRefused(ValueError):
    """A command the runtime will not apply (unknown or reserved kind, or a run that cannot apply it)."""


class CommandLogError(ValueError):
    """A command log that cannot be replayed (malformed line, unknown kind, steps out of order)."""


def _new_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True, kw_only=True)
class Command:
    """One decision for the training loop.

    ``kind``: ``"stop"``, ``"save"``, ``"set_lr"`` or ``"set_data_weights"``. ``args``: kind-specific options
    (``save`` takes an optional ``path``; ``set_lr`` needs ``lr``, a positive finite number, applied with
    :func:`apply_set_lr`; ``set_data_weights`` needs ``weights``, ``{source: weight >= 0}``, applied to a
    :class:`~sakura.data_mix.ReweightableSampler`). Other keys are kept for the command log (a controller's
    reason).
    ``based_on_step``: the ``global_step`` the decision was taken on (the runtime fills in the step it last saw
    when the issuer leaves it out). ``issued_at``: wall-clock seconds (``time.time()``). ``applied_at_step``: set
    by the runtime on the copy it drains, never by the issuer. ``source``: who issued it (a controller sets
    ``"controller:<name>"``); written to the command log only when set.
    """
    kind: str
    args: dict[str, Any] = field(default_factory=dict, hash=False)
    based_on_step: Optional[int] = None
    id: str = field(default_factory=_new_id)
    issued_at: float = field(default_factory=time.time)
    applied_at_step: Optional[int] = None
    source: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind in RESERVED_KINDS:
            raise CommandRefused(
                f"command kind {self.kind!r} is reserved and not implemented yet; "
                f"supported kinds: {', '.join(COMMAND_KINDS)}")
        if self.kind not in COMMAND_KINDS:
            raise CommandRefused(
                f"unknown command kind {self.kind!r}; supported kinds: {', '.join(COMMAND_KINDS)}")
        if not isinstance(self.args, dict):
            raise CommandRefused(f"command args must be a dict, got {type(self.args).__name__}")
        try:
            json.dumps(self.args, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise CommandRefused(f"command args must be JSON-serializable (they go to the command log): {exc}") \
                from None
        if not self.id or not isinstance(self.id, str):
            raise CommandRefused("command id must be a non-empty string")
        if self.kind == "set_lr":
            lr = self.args.get("lr")
            if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
                raise CommandRefused(f"set_lr needs a positive finite lr, got {lr!r}")
        if self.kind == "set_data_weights":
            try:
                check_weights(self.args.get("weights"), partial=True)
            except ValueError as exc:
                raise CommandRefused(f"set_data_weights needs weights: {exc}") from None
        if self.source is not None and not isinstance(self.source, str):
            raise CommandRefused(f"command source must be a string, got {type(self.source).__name__}")

    def applied(self, step: Optional[int]) -> "Command":
        """A copy that records the ``global_step`` the command took effect at."""
        return dataclasses.replace(self, applied_at_step=step)


    def to_record(self) -> dict[str, Any]:
        """The command as a JSON-ready dict, ``applied_at_step`` next to ``based_on_step`` (``source`` when set)."""
        rec: dict[str, Any] = {"id": self.id, "kind": self.kind, "args": dict(self.args),
                               "based_on_step": self.based_on_step, "applied_at_step": self.applied_at_step,
                               "issued_at": self.issued_at}
        if self.source is not None:
            rec["source"] = self.source
        return rec


class CommandLog:
    """An append-only JSONL record of the commands a run applied or refused.

    Each line is written, flushed and the file closed before :meth:`append` returns, so a run that dies keeps
    every decision it took. Thread-safe (a refusal can be recorded from the thread that issued the command).
    """

    def __init__(self, path: PathLike) -> None:
        self.path = os.fspath(path)
        self._lock = threading.Lock()

    def append(self, cmd: Command, *, status: str, reason: Optional[str] = None) -> None:
        self.append_record(cmd.to_record(), status=status, reason=reason)

    def append_record(self, record: dict[str, Any], *, status: str, reason: Optional[str] = None) -> None:
        """Append a record that is not (yet) a :class:`Command`: a remote command refused before it became one.

        ``record`` carries the :class:`Command` fields it has; the missing ones are written as ``None`` (``args``
        as ``{}``), so the line has every field :func:`load_command_log` checks. Extra keys (``source``) are kept.
        """
        if status not in ("applied", "refused"):
            raise ValueError(f"status must be 'applied' or 'refused', got {status!r}")
        full: dict[str, Any] = {"id": None, "kind": None, "args": {}, "based_on_step": None,
                                "applied_at_step": None, "issued_at": None}
        full.update(record)
        full["status"] = status
        if reason is not None:
            full["reason"] = reason
        line = json.dumps(full, sort_keys=True, allow_nan=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()


def apply_set_lr(optimizer: Any, lr: float, scheduler: Any = None) -> float:
    """Apply a ``set_lr``: the first param group's rate becomes ``lr`` and every group is scaled by the same
    ratio (groups keep their relative rates). Returns the ratio.

    A scheduler that recomputes the rate from ``base_lrs`` each step (``LambdaLR``, which the Hugging Face Trainer
    and the Atelier schedules use) would undo a change to the groups alone, so its ``base_lrs`` (and the groups'
    ``initial_lr``) are scaled too: the schedule goes on from the new level. When the current rate is 0 (the first
    warmup step), the ratio is taken against the scheduler's first base rate, or the groups are set to ``lr``.
    Schedulers that keep their own peak (``OneCycleLR``'s ``max_lr``) are not adjusted.
    """
    groups = optimizer.param_groups
    if not groups:
        raise ValueError("set_lr: the optimizer has no param groups")
    cur = float(groups[0]["lr"])
    base_lrs = getattr(scheduler, "base_lrs", None) if scheduler is not None else None
    if cur > 0:
        ratio = lr / cur
    elif base_lrs and float(base_lrs[0]) > 0:
        ratio = lr / float(base_lrs[0])
    else:
        for g in groups:
            g["lr"] = lr
        return 1.0
    if cur > 0:
        for g in groups:
            g["lr"] = float(g["lr"]) * ratio
    for g in groups:
        if "initial_lr" in g:
            g["initial_lr"] = float(g["initial_lr"]) * ratio
    if base_lrs:
        scheduler.base_lrs = [float(b) * ratio for b in base_lrs]
    if scheduler is not None and hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = [float(g["lr"]) for g in groups]  # what get_last_lr() reports, for the logs
    return ratio


_REQUIRED = ("id", "kind", "args", "based_on_step", "applied_at_step", "issued_at", "status")


def _opt_step(value: Any, name: str, where: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CommandLogError(f"{where}: {name} must be a non-negative integer, got {value!r}")
    return value


def load_command_log(path: PathLike) -> list[Command]:
    """The applied commands of a command log, in order, each with its ``applied_at_step``.

    Refused lines are skipped (they had no effect on the run). Raises :class:`CommandLogError` on a line that is
    not a JSON object with every field, a kind the runtime cannot apply, a repeated id, or an ``applied_at_step``
    lower than the line before: a log that cannot be replayed exactly is refused as a whole.
    """
    p = os.fspath(path)
    out: list[Command] = []
    seen: set[str] = set()
    with open(p, encoding="utf-8") as f:
        lines = f.readlines()
    for n, raw in enumerate(lines, start=1):
        where = f"{p}:{n}"
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CommandLogError(f"{where}: not JSON ({exc.msg})") from None
        if not isinstance(rec, dict):
            raise CommandLogError(f"{where}: a line must be a JSON object")
        missing = [k for k in _REQUIRED if k not in rec]
        if missing:
            raise CommandLogError(f"{where}: missing field(s) {', '.join(missing)}")
        if rec["status"] == "refused":
            continue
        if rec["status"] != "applied":
            raise CommandLogError(f"{where}: status must be 'applied' or 'refused', got {rec['status']!r}")
        applied_at = _opt_step(rec["applied_at_step"], "applied_at_step", where)
        if applied_at is None:
            raise CommandLogError(f"{where}: an applied command needs applied_at_step")
        based_on = _opt_step(rec["based_on_step"], "based_on_step", where)
        issued_at = rec["issued_at"]
        if isinstance(issued_at, bool) or not isinstance(issued_at, (int, float)) or not math.isfinite(issued_at):
            raise CommandLogError(f"{where}: issued_at must be a number, got {issued_at!r}")
        if out and applied_at < (out[-1].applied_at_step or 0):
            raise CommandLogError(
                f"{where}: out of order, applied_at_step {applied_at} after {out[-1].applied_at_step}")
        if not isinstance(rec["id"], str) or rec["id"] in seen:
            raise CommandLogError(f"{where}: command id {rec['id']!r} is not a new string id")
        try:
            cmd = Command(kind=rec["kind"], args=rec["args"], based_on_step=based_on, id=rec["id"],
                          issued_at=float(issued_at), applied_at_step=applied_at, source=rec.get("source"))
        except CommandRefused as exc:
            raise CommandLogError(f"{where}: {exc}") from None
        seen.add(cmd.id)
        out.append(cmd)
    return out


__all__ = ["Command", "CommandLog", "apply_set_lr", "CommandLogError", "CommandRefused", "COMMAND_KINDS", "RESERVED_KINDS",
           "load_command_log"]
