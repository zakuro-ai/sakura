"""Controllers: services that read eval results and steer the run with commands.

A :class:`Controller` subscribes to :class:`~sakura.events.OnEvalResult`, keeps a rolling ``window`` of one
metric, and when :meth:`Controller.decide` returns a :class:`Decision` it issues a :class:`~sakura.commands.Command`
through a :class:`CommandSink`. Every action goes the way other commands go:

- the kind must be in the allowlist (``limits.kinds``, the same :class:`~sakura.remote_commands.CommandLimits` the
  remote path uses, default ``stop`` and ``save``); a kind outside it is refused and the refusal is written to the
  run's command log with an ``allowlist:`` reason, as a remote refusal is;
- an allowed command goes to :meth:`SakuraRuntime.issue` (:class:`RuntimeSink`) and is logged ``applied`` when the
  loop drains it, with ``source = "controller:<name>"``; or it is queued on a
  :class:`~sakura.remote_commands.CommandOutbox` (:class:`OutboxSink`), and the training process takes it through
  :class:`~sakura.remote_commands.RemoteCommands`' checks (signature, allowlist, bounds, rate limit).

Lag-aware cooldown
------------------
An async eval scores weights some steps behind training: a result for ``step`` arrives ``lag_steps`` later. After
a command, the next results still score weights from *before* the command took effect, so acting on them again
would act twice on the same evidence (two LR cuts for one plateau). A controller therefore does not act, and does
not count results, until a result scores weights at or past the step the command takes effect:

    effect_step = (event.step + event.lag_steps) + sink.apply_delay_steps

(the training step when the result was dispatched, plus the steps until the sink's command is applied; the
runtime's ``global_step`` when the result carries no lag), and then ``cooldown_steps`` more. The wait in training
steps is therefore never shorter than the measured lag. Results that arrive out of order (a ``step`` not newer
than the last one seen) are ignored.

A ``stop`` is terminal: once one has been issued the controller issues nothing more.

Degraded eval
-------------
When AsyncEval runs with ``on_eval_lost="pause_controllers"`` and loses an eval, it dispatches
:class:`~sakura.events.OnEvalDegraded`; until the matching recovery event a controller acts on no result (the
evidence has holes) and counts them in :attr:`Controller.paused_results`.
"""
from __future__ import annotations

import collections
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Literal, Mapping, Optional, Protocol

from sakura.commands import Command, CommandRefused
from sakura.data_mix import check_weights
from sakura.events import OnEvalDegraded, OnEvalResult, is_holdout_split
from sakura.remote_commands import REMOTE_ARGS, CommandLimits, CommandOutbox
from sakura.service import BaseService

_log = logging.getLogger(__name__)

Mode = Literal["min", "max"]


@dataclass(frozen=True)
class Decision:
    """What a controller wants: a command ``kind`` with its ``args`` (JSON-ready; they go to the command log)."""
    kind: str
    args: dict[str, Any] = field(default_factory=dict)


class CommandSink(Protocol):
    """Where a controller's commands go. ``apply_delay_steps``: training steps between the send and the step
    the command is applied at, at most (0 when it is applied at the step end the result arrived on)."""
    apply_delay_steps: int

    def send(self, cmd: Command) -> Command: ...


class RuntimeSink:
    """Issue on the runtime the controller is installed in: applied at the step end the result was dispatched on."""
    apply_delay_steps = 0

    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime

    def send(self, cmd: Command) -> Command:
        issued: Command = self._runtime.issue(cmd)
        return issued


class OutboxSink:
    """Queue on a :class:`CommandOutbox` for ``run_id``: the training process picks it up at its next poll.

    Only the arguments a kind takes remotely are sent (:data:`REMOTE_ARGS`; ``stop`` takes none), so the decision's
    detail stays in the controller's :attr:`Controller.decisions`. ``apply_delay_steps``: the training side's poll
    interval (``RemoteCommands(every_steps=...)``).
    """

    def __init__(self, outbox: CommandOutbox, run_id: str, *, apply_delay_steps: int) -> None:
        if apply_delay_steps < 0:
            raise ValueError("apply_delay_steps must be >= 0")
        self._outbox = outbox
        self.run_id = run_id
        self.apply_delay_steps = apply_delay_steps

    def send(self, cmd: Command) -> Command:
        allowed = REMOTE_ARGS.get(cmd.kind, ())
        self._outbox.put(self.run_id, cmd.kind, {k: v for k, v in cmd.args.items() if k in allowed},
                         based_on_step=cmd.based_on_step)
        return cmd


class Controller(BaseService):
    """Base class: reads ``metric`` from eval results and issues what :meth:`decide` returns, with a lag-aware
    cooldown (module doc).

    ``mode``: ``"min"`` or ``"max"``, which way is better. ``min_delta``: the margin a value must beat the best
    by to count as an improvement (:meth:`improves`). ``window``: :meth:`decide` sees the mean of the last
    ``window`` values (it is not called until the window is full; the window restarts after each action).
    ``cooldown_steps``: training steps to wait past the step a command takes effect at. ``sink``: where commands
    go (default :class:`RuntimeSink` on the installing runtime). ``limits``: the allowlist (``limits.kinds``).
    """
    name = "controller"
    priority = 90  # after AsyncEval (80) and AsyncCheckpoint (85) on the same event
    terminal_kinds: tuple[str, ...] = ("stop",)

    def __init__(self, *, metric: str, mode: Mode = "min", min_delta: float = 0.0, window: int = 1,
                 cooldown_steps: int = 0, sink: Optional[CommandSink] = None,
                 limits: Optional[CommandLimits] = None) -> None:
        super().__init__()
        if not metric or not isinstance(metric, str):
            raise ValueError("metric must be a non-empty string")
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        if not (math.isfinite(min_delta) and min_delta >= 0):
            raise ValueError("min_delta must be a finite number >= 0")
        if window < 1:
            raise ValueError("window must be >= 1")
        if cooldown_steps < 0:
            raise ValueError("cooldown_steps must be >= 0")
        self.metric = metric
        self.mode: Mode = mode
        self.min_delta = float(min_delta)
        self.window = int(window)
        self.cooldown_steps = int(cooldown_steps)
        self.limits = limits or CommandLimits()
        self._sink = sink
        self._runtime: Any = None
        self._values: collections.deque[float] = collections.deque(maxlen=self.window)
        self._last_step: Optional[int] = None
        self._blocked_until: Optional[int] = None
        self._done = False
        #: Largest ``lag_steps`` seen on a result.
        self.max_lag_steps = 0
        #: Results not acted on because the last command's effect was not visible yet.
        self.suppressed = 0
        #: Results not acted on because AsyncEval paused the controllers (module doc, "Degraded eval").
        self.paused_results = 0
        #: Results ignored because they scored the held-out split (``"holdout"``), never exposed to controllers.
        self.holdout_ignored = 0
        self._paused = False
        #: Every decision taken: ``{"kind", "args", "based_on_step", "effect_step", "status", ...}``.
        self.decisions: list[dict[str, Any]] = []

    def on_install(self, runtime: Any) -> None:
        self._runtime = runtime
        if self._sink is None:
            self._sink = RuntimeSink(runtime)

    # ......................................................... subclasses

    def decide(self, event: OnEvalResult, value: float) -> Optional[Decision]:
        """The action for this result (``value``: the windowed metric), or None. Called outside cooldown only."""
        raise NotImplementedError

    def improves(self, value: float, best: Optional[float]) -> bool:
        """True when ``value`` beats ``best`` by more than ``min_delta`` (any value beats no best)."""
        if best is None:
            return True
        return value < best - self.min_delta if self.mode == "min" else value > best + self.min_delta

    # .............................................................. state

    @property
    def done(self) -> bool:
        """True once a terminal command (``stop``) was issued."""
        return self._done

    @property
    def blocked_until(self) -> Optional[int]:
        """Results scoring weights before this step are not acted on (None when no command is cooling down)."""
        return self._blocked_until

    def in_cooldown(self, event: OnEvalResult) -> bool:
        if self._blocked_until is None:
            return False
        return event.step is None or event.step < self._blocked_until

    # ............................................................... flow

    @property
    def paused(self) -> bool:
        """True while AsyncEval has paused the controllers after a lost eval."""
        return self._paused

    def on_eval_degraded(self, event: OnEvalDegraded) -> None:
        self._paused = event.degraded and event.mode == "pause_controllers"

    def on_eval_result(self, event: OnEvalResult) -> None:
        if is_holdout_split(event.split):
            self.holdout_ignored += 1
            return
        if self._done:
            return
        if self._paused:
            self.paused_results += 1
            return
        raw = event.metrics.get(self.metric)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            return
        if event.lag_steps is not None:
            self.max_lag_steps = max(self.max_lag_steps, int(event.lag_steps))
        if event.step is not None:
            if self._last_step is not None and event.step <= self._last_step:
                return  # out of order or repeated: not newer evidence
            self._last_step = event.step
        if self.in_cooldown(event):
            self.suppressed += 1
            return
        self._blocked_until = None
        self._values.append(float(raw))
        if len(self._values) < self.window:
            return
        decision = self.decide(event, sum(self._values) / len(self._values))
        if decision is not None:
            self._act(event, decision)

    def _training_step(self, event: OnEvalResult) -> Optional[int]:
        if event.step is not None and event.lag_steps is not None:
            return event.step + event.lag_steps
        rt_step = getattr(self._runtime, "global_step", None)
        return rt_step if rt_step is not None else event.step

    def _act(self, event: OnEvalResult, decision: Decision) -> None:
        assert self._sink is not None, "a controller acts only once installed"
        source = f"controller:{self.name}"
        record: dict[str, Any] = {"kind": decision.kind, "args": dict(decision.args), "based_on_step": event.step,
                                  "source": source}
        if decision.kind not in self.limits.kinds:
            self._refuse(record, f"allowlist: kind {decision.kind!r} is not allowed for controllers (allowed: "
                                 f"{', '.join(self.limits.kinds)})")
            return
        try:
            cmd = Command(kind=decision.kind, args=dict(decision.args), based_on_step=event.step, source=source)
        except CommandRefused as exc:  # a reserved kind or args that cannot go to the log
            self._refuse(record, f"runtime: {exc}")
            return
        try:
            issued = self._sink.send(cmd)
        except CommandRefused as exc:
            # The runtime refused it (multi-rank) and already wrote that to its log. No cooldown starts.
            self.decisions.append({**record, "status": "refused", "reason": f"runtime: {exc}"})
            return
        trained = self._training_step(event)
        effect = (trained if trained is not None else 0) + self._sink.apply_delay_steps
        self._blocked_until = effect + self.cooldown_steps
        self._values.clear()
        self.decisions.append({**record, "id": issued.id, "status": "issued", "effect_step": effect,
                               "blocked_until": self._blocked_until})
        if decision.kind in self.terminal_kinds:
            self._done = True

    def _refuse(self, record: dict[str, Any], reason: str) -> None:
        _log.warning("%s: command refused: %s", record["source"], reason)
        self.decisions.append({**record, "status": "refused", "reason": reason})
        if self._runtime is not None:
            self._runtime.log_refusal(record, reason)


class EarlyStopping(Controller):
    """Stop after ``patience`` evals without an improvement of more than ``min_delta`` on ``metric``.

    The best value is the best windowed value seen. ``checkpoint``: the name of an
    :class:`~sakura.services.async_checkpoint.AsyncCheckpoint` (``every="best"``) or a
    :class:`BestCheckpoint` installed on the same runtime, or None. It must rank the same ``metric`` the same way; when it is there, the stop names the checkpoint to
    keep (``args["best_checkpoint"]``: its ``path`` and ``step``), so the run ends on the scored weights that were
    best, not on the last ones. The stop's args are written to the command log with the decision.
    """
    name = "early_stopping"

    def __init__(self, *, metric: str, patience: int, mode: Mode = "min", min_delta: float = 0.0,
                 window: int = 1, cooldown_steps: int = 0, checkpoint: Optional[str] = "async_checkpoint",
                 sink: Optional[CommandSink] = None, limits: Optional[CommandLimits] = None) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        super().__init__(metric=metric, mode=mode, min_delta=min_delta, window=window,
                         cooldown_steps=cooldown_steps, sink=sink, limits=limits)
        self.patience = int(patience)
        self.checkpoint = checkpoint
        self.best: Optional[float] = None
        self.best_step: Optional[int] = None
        self.wait = 0

    def on_install(self, runtime: Any) -> None:
        super().on_install(runtime)
        ckpt = self._checkpoint_service()
        if ckpt is not None:
            # AsyncCheckpoint keeps them private; BestCheckpoint (a controller) has them public.
            c_metric = getattr(ckpt, "_metric", getattr(ckpt, "metric", None))
            c_mode = getattr(ckpt, "_mode", getattr(ckpt, "mode", None))
            if (c_metric, c_mode) != (self.metric, self.mode):
                raise ValueError(f"early_stopping ranks {self.metric!r} ({self.mode}) but checkpoint "
                                 f"{self.checkpoint!r} ranks {c_metric!r} ({c_mode}); the stop would keep a "
                                 "checkpoint that is not the best by this controller's measure")

    def _checkpoint_service(self) -> Any:
        if self.checkpoint is None or self._runtime is None:
            return None
        return self._runtime.find(self.checkpoint)

    @property
    def best_checkpoint(self) -> Optional[dict[str, Any]]:
        """The checkpoint service's ``best`` (``path``, ``step``, ``metric``, ...), or None."""
        ckpt = self._checkpoint_service()
        best = getattr(ckpt, "best", None) if ckpt is not None else None
        return dict(best) if best else None

    def decide(self, event: OnEvalResult, value: float) -> Optional[Decision]:
        if self.improves(value, self.best):
            self.best, self.best_step, self.wait = value, event.step, 0
            return None
        self.wait += 1
        if self.wait < self.patience:
            return None
        args: dict[str, Any] = {"reason": f"no improvement of {self.metric} in {self.wait} evals",
                                "metric": self.metric, "best": self.best, "best_step": self.best_step}
        ckpt = self.best_checkpoint
        if ckpt is not None:
            args["best_checkpoint"] = {"path": ckpt.get("path"), "step": ckpt.get("step")}
        return Decision("stop", args)


class BestCheckpoint(Controller):
    """Save the live weights each time ``metric`` improves by more than ``min_delta``, as a ``save`` command.

    Unlike :class:`~sakura.services.async_checkpoint.AsyncCheckpoint` (``every="best"``), which writes the scored
    snapshot itself, the save goes through the command path, so it is in the command log and a replay of the log
    saves at the same steps. What is saved is the weights at the step the command is applied, ``scored_step +
    lag_steps`` or later, not the weights the eval scored: :attr:`best` records both steps. The cooldown keeps it
    from saving again on a result that scores weights older than the last save (that file already holds later
    weights).

    ``path``: the save's ``path`` argument (the same file each time, e.g. ``"best.pt"``), or None to let the
    adapter choose (``step-<applied_at_step>``). A remote save takes no path (:class:`OutboxSink` drops it).
    The save's args also carry ``metric``, ``value`` and ``scored_step`` for the command log.
    """
    name = "best_checkpoint"

    def __init__(self, *, metric: str, mode: Mode = "min", min_delta: float = 0.0, window: int = 1,
                 cooldown_steps: int = 0, path: Optional[str] = None, sink: Optional[CommandSink] = None,
                 limits: Optional[CommandLimits] = None) -> None:
        if path is not None and (not isinstance(path, str) or not path):
            raise ValueError("path must be a non-empty string or None")
        super().__init__(metric=metric, mode=mode, min_delta=min_delta, window=window,
                         cooldown_steps=cooldown_steps, sink=sink, limits=limits)
        self.path = path
        self._best_value: Optional[float] = None
        #: The last save issued: ``path`` (None: the adapter's default), ``step`` (the training step it takes
        #: effect at), ``scored_step`` and ``metric`` (the windowed value). None before the first.
        self.best: Optional[dict[str, Any]] = None

    def decide(self, event: OnEvalResult, value: float) -> Optional[Decision]:
        if not self.improves(value, self._best_value):
            return None
        args: dict[str, Any] = {"metric": self.metric, "value": value, "scored_step": event.step}
        if self.path is not None:
            args["path"] = self.path
        return Decision("save", args)

    def _act(self, event: OnEvalResult, decision: Decision) -> None:
        n = len(self.decisions)
        super()._act(event, decision)
        record = self.decisions[n] if len(self.decisions) > n else None
        if record is None or record["status"] != "issued":
            return  # refused: the best is unchanged, so the next improvement tries again
        value = float(decision.args["value"])
        self._best_value = value
        self.best = {"path": self.path, "step": record["effect_step"], "scored_step": event.step, "metric": value}


class PlateauLR(Controller):
    """Cut the learning rate by ``factor`` after ``patience`` evals without an improvement of more than
    ``min_delta`` on ``metric`` (the rule of ``torch.optim.lr_scheduler.ReduceLROnPlateau``), as a ``set_lr``.

    The new rate is ``max(current * factor, min_lr)``; at ``min_lr`` it issues nothing more. ``current_lr``: a
    callable that returns the rate now (needed when the controller does not run in the training process, e.g.
    behind an :class:`OutboxSink`); by default it is read from the optimizer of the run's ``OnOptimizerStep``
    events (the first param group). With neither, a decision is refused and logged (``bounds:``).

    ``set_lr`` must be in ``limits.kinds`` (``CommandLimits(kinds=("set_lr", ...))``). Through an outbox the
    training side bounds ``lr`` to ``CommandLimits.lr_factor`` of its current rate (default x0.1 to x10), so a
    ``factor`` under its lower bound is refused there. With a scheduler, the adapters rescale it, so the
    schedule goes on from the cut (:func:`~sakura.commands.apply_set_lr`). The lag-aware cooldown means a cut is
    judged only on evals of weights trained after it.
    """
    name = "plateau_lr"

    def __init__(self, *, metric: str, patience: int, factor: float = 0.5, min_lr: float = 0.0,
                 mode: Mode = "min", min_delta: float = 0.0, window: int = 1, cooldown_steps: int = 0,
                 current_lr: Optional[Callable[[], float]] = None, sink: Optional[CommandSink] = None,
                 limits: Optional[CommandLimits] = None) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        if not (math.isfinite(factor) and 0 < factor < 1):
            raise ValueError("factor must be in (0, 1)")
        if not (math.isfinite(min_lr) and min_lr >= 0):
            raise ValueError("min_lr must be a finite number >= 0")
        super().__init__(metric=metric, mode=mode, min_delta=min_delta, window=window,
                         cooldown_steps=cooldown_steps, sink=sink, limits=limits)
        self.patience = int(patience)
        self.factor = float(factor)
        self.min_lr = float(min_lr)
        self._current_lr = current_lr
        self._seen_lr: Optional[float] = None
        self.best: Optional[float] = None
        self.wait = 0

    def on_optimizer_step(self, event: Any) -> None:
        groups = getattr(event.optimizer, "param_groups", None)
        if groups:
            try:
                self._seen_lr = float(groups[0]["lr"])
            except (KeyError, TypeError, ValueError):
                pass

    def current_lr(self) -> Optional[float]:
        """The rate a cut is taken from: ``current_lr()`` when given, else the last optimizer step's."""
        if self._current_lr is not None:
            return float(self._current_lr())
        return self._seen_lr

    def decide(self, event: OnEvalResult, value: float) -> Optional[Decision]:
        if self.improves(value, self.best):
            self.best, self.wait = value, 0
            return None
        self.wait += 1
        if self.wait < self.patience:
            return None
        cur = self.current_lr()
        if cur is None or not math.isfinite(cur) or cur <= 0:
            self._refuse({"kind": "set_lr", "args": {}, "based_on_step": event.step,
                          "source": f"controller:{self.name}"},
                         f"bounds: no current learning rate to cut (got {cur!r}); pass current_lr= or install "
                         "the controller where OnOptimizerStep events reach it")
            return None
        new = max(cur * self.factor, self.min_lr)
        self.wait = 0
        if new >= cur:
            return None  # at the floor already
        return Decision("set_lr", {"lr": new, "previous_lr": cur, "metric": self.metric, "best": self.best,
                                   "reason": f"no improvement of {self.metric} in {self.patience} evals"})


class DataMixController(Controller):
    """Shift the training mix toward the sources the model does worst on, as ``set_data_weights``.

    ``metrics``: ``{source: metric key}``, one eval metric per data source (e.g. ``{"web": "val_loss/web"}``);
    the source names are those of the run's :class:`~sakura.data_mix.ReweightableSampler`. ``weights``: the prior
    mix (default even). On each result that has every source's metric (averaged over ``window`` results), the
    target mix is

        w_s = prior_s * exp(gap_s / temperature), normalized, with gap_s = v_s - mean(v) (``mode="min"``, e.g. a
        loss: a higher loss draws more) or mean(v) - v_s (``mode="max"``),

    then floored: ``w_s = min_weight + (1 - n * min_weight) * w_s``, so no source drops under ``min_weight``.
    ``temperature`` is in the metric's units. The command is issued when some weight moves by at least
    ``min_change`` from the mix last issued; when the gaps close the target goes back to the prior. The lag-aware
    cooldown means a new mix is judged only on evals of weights trained on it.

    ``set_data_weights`` must be in ``limits.kinds``. Through an :class:`OutboxSink` the training side checks the
    weights (and the source names, with ``RemoteCommands(data_sources=...)``).
    """
    name = "data_mix"

    def __init__(self, *, metrics: Mapping[str, str], weights: Optional[Mapping[str, float]] = None,
                 mode: Mode = "min", temperature: float = 1.0, min_weight: float = 0.0, min_change: float = 0.05,
                 window: int = 1, cooldown_steps: int = 0, sink: Optional[CommandSink] = None,
                 limits: Optional[CommandLimits] = None) -> None:
        if not isinstance(metrics, Mapping) or len(metrics) < 2:
            raise ValueError("metrics must map at least two data sources to their eval metric")
        for src, key in metrics.items():
            if not isinstance(src, str) or not src or not isinstance(key, str) or not key:
                raise ValueError(f"metrics: source and metric names must be non-empty strings, got {src!r}: {key!r}")
        if not (math.isfinite(temperature) and temperature > 0):
            raise ValueError("temperature must be a finite number > 0")
        if not (math.isfinite(min_weight) and 0 <= min_weight * len(metrics) < 1):
            raise ValueError(f"min_weight must be >= 0 and under 1/{len(metrics)} (one per source)")
        if not (math.isfinite(min_change) and min_change > 0):
            raise ValueError("min_change must be a finite number > 0")
        if window < 1:
            raise ValueError("window must be >= 1")
        # The base gates on the first source's metric; the window over every source is kept here.
        super().__init__(metric=next(iter(metrics.values())), mode=mode, window=1,
                         cooldown_steps=cooldown_steps, sink=sink, limits=limits)
        self.metrics = dict(metrics)
        prior = check_weights(weights if weights is not None else {s: 1.0 for s in self.metrics})
        if set(prior) != set(self.metrics):
            raise ValueError(f"weights must name the same sources as metrics ({', '.join(self.metrics)})")
        total = sum(prior.values())
        self.prior = {s: prior[s] / total for s in self.metrics}
        self.temperature = float(temperature)
        self.min_weight = float(min_weight)
        self.min_change = float(min_change)
        self.source_window = int(window)
        self._recent: dict[str, collections.deque[float]] = {
            s: collections.deque(maxlen=self.source_window) for s in self.metrics}
        #: The mix last issued (the prior until then).
        self.weights: dict[str, float] = dict(self.prior)

    def target(self, values: Mapping[str, float]) -> dict[str, float]:
        """The mix for these per-source values (class doc)."""
        mean = sum(values.values()) / len(values)
        sign = 1.0 if self.mode == "min" else -1.0
        top = max(sign * (values[s] - mean) for s in self.metrics)  # shifts the exponents, for overflow only
        raw = {s: self.prior[s] * math.exp((sign * (values[s] - mean) - top) / self.temperature)
               for s in self.metrics}
        total = sum(raw.values())
        if not total > 0:
            return dict(self.prior)
        free = 1.0 - self.min_weight * len(raw)
        return {s: self.min_weight + free * w / total for s, w in raw.items()}

    def decide(self, event: OnEvalResult, value: float) -> Optional[Decision]:
        values: dict[str, float] = {}
        for src, key in self.metrics.items():
            raw = event.metrics.get(key)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                return None  # a result without every source says nothing about the mix
            values[src] = float(raw)
        for src, v in values.items():
            self._recent[src].append(v)
        if len(self._recent[next(iter(self.metrics))]) < self.source_window:
            return None
        means = {s: sum(d) / len(d) for s, d in self._recent.items()}
        new = self.target(means)
        if max(abs(new[s] - self.weights[s]) for s in new) < self.min_change:
            return None
        return Decision("set_data_weights", {"weights": new, "metrics": means})

    def _act(self, event: OnEvalResult, decision: Decision) -> None:
        n = len(self.decisions)
        super()._act(event, decision)
        if len(self.decisions) > n and self.decisions[n]["status"] == "issued":
            self.weights = dict(decision.args["weights"])
            for d in self._recent.values():
                d.clear()


class AtelierAgentHook(BaseService):
    """L'Atelier agent hook over the command channel: explicit command allowlist, per-build budget, and full
    command-log audit trail.

    Subscribes to :class:`~sakura.events.OnEvalResult` (ignoring ``holdout`` splits and paused degraded intervals)
    and invokes ``decide_fn(event)``; an external agent can also submit a :class:`Decision` directly with
    :meth:`propose`. Every decision goes through:

    1. **Allowlist**: ``decision.kind`` must be in ``limits.kinds`` (default ``("stop", "save")``; pass
       ``allowed_kinds=`` or ``limits=`` to allow ``set_lr`` or ``set_data_weights``). Refusals are written to the
       run's :class:`~sakura.commands.CommandLog` with an ``allowlist:`` reason and do not spend budget.
    2. **Per-build budget**: at most ``budget`` commands may be issued during a build. Further decisions are
       refused and logged with a ``budget:`` reason.
    3. **Command channel**: allowed decisions within budget are sent through ``sink`` (:class:`RuntimeSink` or
       :class:`OutboxSink`) with ``source="agent:<agent_id>"`` (and ``build_id`` in ``args`` when set), so every
       applied and refused decision lands in the run's existing command log and replays deterministically.
    """
    name = "atelier_agent"
    priority = 92
    terminal_kinds: tuple[str, ...] = ("stop",)

    def __init__(
        self,
        decide_fn: Optional[Callable[[OnEvalResult], Optional[Decision]]] = None,
        *,
        allowed_kinds: Optional[Collection[str]] = None,
        limits: Optional[CommandLimits] = None,
        budget: int = 5,
        cooldown_steps: int = 0,
        build_id: Optional[str] = None,
        agent_id: str = "atelier",
        sink: Optional[CommandSink] = None,
    ) -> None:
        super().__init__()
        if allowed_kinds is not None and limits is not None:
            raise ValueError("pass either allowed_kinds or limits, not both")
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError(f"budget must be an integer >= 0, got {budget!r}")
        if cooldown_steps < 0:
            raise ValueError("cooldown_steps must be >= 0")
        if not agent_id or not isinstance(agent_id, str):
            raise ValueError("agent_id must be a non-empty string")
        if build_id is not None and (not isinstance(build_id, str) or not build_id):
            raise ValueError("build_id must be a non-empty string or None")
        self._decide_fn = decide_fn
        self.limits = CommandLimits(kinds=tuple(allowed_kinds)) if allowed_kinds is not None \
            else (limits or CommandLimits())
        self.budget = int(budget)
        self.cooldown_steps = int(cooldown_steps)
        self.build_id = build_id
        self.agent_id = agent_id
        self._sink = sink
        self._runtime: Any = None
        self._last_step: Optional[int] = None
        self._blocked_until: Optional[int] = None
        self._done = False
        self._paused = False
        self.budget_used = 0
        self.max_lag_steps = 0
        self.suppressed = 0
        self.paused_results = 0
        self.holdout_ignored = 0
        self.decisions: list[dict[str, Any]] = []

    def on_install(self, runtime: Any) -> None:
        self._runtime = runtime
        if self._sink is None:
            self._sink = RuntimeSink(runtime)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def blocked_until(self) -> Optional[int]:
        return self._blocked_until

    @property
    def budget_remaining(self) -> int:
        return max(0, self.budget - self.budget_used)

    def in_cooldown(self, event: OnEvalResult) -> bool:
        if self._blocked_until is None:
            return False
        return event.step is None or event.step < self._blocked_until

    def on_eval_degraded(self, event: OnEvalDegraded) -> None:
        self._paused = event.degraded and event.mode == "pause_controllers"

    def on_eval_result(self, event: OnEvalResult) -> None:
        if is_holdout_split(event.split):
            self.holdout_ignored += 1
            return
        if self._done:
            return
        if self._paused:
            self.paused_results += 1
            return
        if event.lag_steps is not None:
            self.max_lag_steps = max(self.max_lag_steps, int(event.lag_steps))
        if event.step is not None:
            if self._last_step is not None and event.step <= self._last_step:
                return
            self._last_step = event.step
        if self.in_cooldown(event):
            self.suppressed += 1
            return
        self._blocked_until = None
        if self._decide_fn is None:
            return
        decision = self._decide_fn(event)
        if decision is not None:
            self._issue_decision(decision, based_on_step=event.step, trained_step=self._training_step(event))

    def propose(self, decision: Decision, *, based_on_step: Optional[int] = None) -> Optional[Command]:
        """Submit a decision directly over the command channel through the allowlist, budget, and command log.

        Returns the issued :class:`Command`, or ``None`` when refused (the refusal is recorded in :attr:`decisions`
        and logged to the runtime's command log).
        """
        if self._done:
            return None
        rt_step: Optional[int] = getattr(self._runtime, "global_step", None)
        step = based_on_step if based_on_step is not None else rt_step
        return self._issue_decision(decision, based_on_step=step, trained_step=rt_step if rt_step is not None else step)

    def _training_step(self, event: OnEvalResult) -> Optional[int]:
        if event.step is not None and event.lag_steps is not None:
            return event.step + event.lag_steps
        rt_step: Optional[int] = getattr(self._runtime, "global_step", None)
        return rt_step if rt_step is not None else event.step

    def _issue_decision(self, decision: Decision, *, based_on_step: Optional[int],
                        trained_step: Optional[int]) -> Optional[Command]:
        assert self._sink is not None, "AtelierAgentHook acts only once installed or given a sink"
        source = f"agent:{self.agent_id}"
        args = dict(decision.args)
        if self.build_id is not None:
            args.setdefault("build_id", self.build_id)
        record: dict[str, Any] = {"kind": decision.kind, "args": args, "based_on_step": based_on_step,
                                  "source": source}
        if decision.kind not in self.limits.kinds:
            self._refuse(record, f"allowlist: kind {decision.kind!r} is not allowed for {source} (allowed: "
                                 f"{', '.join(self.limits.kinds)})")
            return None
        if self.budget_used >= self.budget:
            self._refuse(record, f"budget: per-build command budget ({self.budget}) exhausted for {source}")
            return None
        try:
            cmd = Command(kind=decision.kind, args=args, based_on_step=based_on_step, source=source)
        except CommandRefused as exc:
            self._refuse(record, f"runtime: {exc}")
            return None
        try:
            issued = self._sink.send(cmd)
        except CommandRefused as exc:
            self.decisions.append({**record, "status": "refused", "reason": f"runtime: {exc}"})
            return None
        self.budget_used += 1
        effect = (trained_step if trained_step is not None else 0) + self._sink.apply_delay_steps
        self._blocked_until = effect + self.cooldown_steps
        self.decisions.append({**record, "id": issued.id, "status": "issued", "effect_step": effect,
                               "blocked_until": self._blocked_until, "budget_used": self.budget_used})
        if decision.kind in self.terminal_kinds:
            self._done = True
        return issued

    def _refuse(self, record: dict[str, Any], reason: str) -> None:
        _log.warning("%s: command refused: %s", record["source"], reason)
        self.decisions.append({**record, "status": "refused", "reason": reason})
        if self._runtime is not None:
            self._runtime.log_refusal(record, reason)


__all__ = ["AtelierAgentHook", "BestCheckpoint", "CommandSink", "Controller", "DataMixController", "Decision",
           "EarlyStopping", "OutboxSink", "PlateauLR", "RuntimeSink"]
