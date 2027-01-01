"""AsyncEval — dispatch eval_fn at epoch end, gather result, record to history.

Plan 3 implementation is framework-agnostic: eval_fn signature is
`fn(epoch: int, payload: Any) -> dict`. Plan 4 framework adapters wrap this
with model_factory/state_dict for real model evaluation.

Weights: every async eval carries the snapshot of the epoch it scores
(``sakura.snapshot``): the one published for that epoch through the runtime
(``SakuraRuntime.snapshot``), else a copy of ``OnEpochEnd.model`` taken at
submit. An ``eval_fn`` that takes a ``snapshot`` keyword receives it,
``fn(epoch, payload, snapshot=...)``, and scores ``snapshot["state_dict"]``;
one that does not is called as ``fn(epoch, payload)`` with its static
payload, as before. The epoch stays the first argument submitted, then the
snapshot, then the payload, so the snapshot reaches a process worker through
the dispatcher's own argument path (a ``ProcessDispatcher`` packs its tensors
into one shared buffer).

Results: every history record carries the ``global_step`` of the event that
triggered its eval. Installed on a runtime, AsyncEval also dispatches each
scored result as an ``OnEvalResult`` event (snapshot version, step and epoch of
the weights scored, metrics, latency), on the training thread, at the next poll
point after it is ready: a step end, an epoch end, or the drain at train end.
A skipped eval dispatches nothing.

Persistent evaluator
--------------------
With ``model_factory`` (a picklable no-argument callable returning the model), the model is built once per
worker of the dispatcher, the first time that worker scores (a thread of a ``ThreadDispatcher``, the calling
thread of an ``InThreadDispatcher``, the process of a ``ProcessDispatcher``), and each eval loads the snapshot it
scores into it with ``load_state_dict`` (``sakura.eval_watch.ModelSlot``, the loader ``CheckpointWatcher`` uses).
``eval_fn`` then receives that model, ``fn(epoch, payload, model=...)`` (and ``snapshot=`` when it takes it), and
never rebuilds it. A snapshot whose keys or shapes do not fit the built model is not loaded: the eval is recorded
as skipped with reason ``snapshot_mismatch`` and the mismatch in ``error``, and the worker goes on with the next.
The requests still waiting at train end are scored on the calling thread, which builds its own model once.

Pull latest: when an eval slot frees and the waiting request starts (``latest`` and ``skip``), the evaluator
scores the newest snapshot the runtime holds. If a snapshot newer than the request's step was published since
(``SakuraRuntime.snapshot``, by any service), that one is scored, and the request is recorded as skipped with
reason ``superseded``. ``queue`` scores its requests in order, as it says. A dispatcher keeps its own FIFO of
the calls submitted to it, so for the evaluator to always pull the latest, keep ``max_pending`` at the
dispatcher's worker count (1 for a ``ProcessDispatcher``): the requests beyond it then wait here, where the
newest wins.

Lag and duty cycle
------------------
Each ``OnEvalResult`` carries ``lag_steps``, the training ``global_step`` when it is dispatched minus the step of
the weights it scored, and ``eval_busy_s``, the time the evaluator spent on it (measured around ``eval_fn`` in the
worker, on ``clock``; a synchronous eval's own duration). ``eval_stats`` sums them up: lag median and p95 in steps,
and the duty cycle, the evaluator's busy seconds per wall second since train begin (given-up and refused evals
count as busy). ``Telemetry`` exports the same from the events.

Interval for a target duty cycle
--------------------------------
With ``target_duty_cycle=D`` (0 < D <= 1, step mode with ``every_steps``, which is the first interval), the
interval follows the measurements: after each result, ``every_steps`` becomes the smallest interval whose
predicted duty cycle, eval time / (interval x step time), is at most D,
``ceil(eval_s / (D x step_s))``, kept within ``[min_every_steps, max_every_steps]``. ``eval_s`` is the median
busy time of the last ``window`` evals, ``step_s`` the median time between the last ``window`` step ends (on
``clock``). Each change is recorded in ``decisions`` as ``(epoch, "every_steps=N")`` and in ``interval_changes``
with the measurements behind it.

``eval_stats["trainer_blocked_s"]`` is the time the training thread spent waiting on eval (K09.2): the waits on a
running eval (``block``, calibration, train end), the synchronous evals and the evals scored at train end.

Adaptive gate (the no-net-negative guarantee)
---------------------------------------------
Overlapping eval with the next epoch is only a win when async eval actually
reduces wall-clock. That depends on more than "is the eval expensive?": on a
CPU-saturated box the eval thread just contends for cores/GIL and overlap never
materialises, so naive always-async eval can be *net-negative* (measured -21% on
a tiny MLP under thread oversubscription).

When ``adaptive=True`` (with a ``sync_eval_fn``) AsyncEval does not trust a cost
model — it **measures both modes and keeps the faster one**:

  1. ``sync``  — run eval synchronously on the live model (cost == vanilla
     baseline) for ``calibration_epochs``, recording the full per-epoch
     wall-cost (train + eval).
  2. ``trial`` — run eval async (snapshot + dispatch) for ``trial_epochs``,
     recording the full per-epoch wall-cost (whose train time now also absorbs
     any contention from the concurrent eval).
  3. decide    — keep ``async`` only if its measured per-epoch cost beats the
     sync cost by at least ``min_gain``; otherwise lock to ``sync`` forever.

A cheap-eval pre-filter (eval ≪ measured overhead) and an epochs-remaining guard
skip the trial when it could not pay off, so short/cheap runs never even pay the
A/B cost. Worst case the wall-clock equals the synchronous baseline plus the few
trial epochs (only entered when there are spare epochs and the eval is non-trivial),
making a net-negative result structurally unreachable.

Step and time triggers
----------------------
By default an eval is submitted at every ``every``-th epoch end. With
``every_steps=N`` and/or ``every_seconds=T`` it is submitted instead at the
first step end (``OnTrainStepEnd``) where N optimizer steps, or T seconds on
``clock``, have passed since the last submit (since train begin for the first
one), whichever comes first; epoch ends are then only poll points. Each such
eval scores the snapshot of the step that triggered it (shared through the
runtime's ``snapshot_for`` with any other service that wants the same step),
and its result carries that step's ``global_step``. The model comes from
``OnTrainStepBegin.model``, else ``OnTrainBegin.model``. The adaptive gate and
the warmup profiler measure whole epochs, so in step or time mode they stay
off and every eval is async.

Backpressure
------------
At most ``max_pending`` evals run on the dispatcher at once. When a new eval
comes while they are all busy, ``on_backpressure`` says what happens; none of
the policies but ``block`` ever waits on the training thread:

* ``latest`` (the default): the request waits, not started, in a one-slot
  buffer. A newer request replaces it, and the replaced
  one is recorded as skipped with reason ``superseded``. So the eval that runs
  next always scores the newest snapshot, and no started eval is wasted.
* ``skip``: as ``latest``, and also the oldest
  running eval is given up: its result, which would score weights older than
  the request now waiting, is not reported, and it is recorded as skipped with
  reason ``backpressure``. The stale eval is dropped, never the newest. A
  given-up eval is not cancelled (dispatchers cannot all stop a started call),
  so it holds its eval slot until it finishes.
* ``queue``: requests wait, not started, in a FIFO of at most ``max_queued``
  and are all scored in order. A request that finds the FIFO full replaces the
  oldest waiting one (``superseded``), so the bound holds and the newest
  snapshot is still scored.
* ``block``: wait for the oldest running eval to finish, then submit.

A waiting request holds a copy of the weights it was made for, and publishes
it as a snapshot (``SakuraRuntime.snapshot``) only when it starts, so a
superseded request takes no snapshot version. Waiting requests are submitted at
the poll points (a step end, an epoch end) as soon as an eval slot frees. At train end the running evals are drained
first, then the requests still waiting are scored on the calling thread, in
order: with no training left there is nothing to overlap them with (the same
reason the final epoch's eval runs synchronously). A dispatcher that refuses a
submit (``BackpressureSaturatedError``) is a bound of its own: that request is
recorded as skipped with reason ``backpressure``. During the gate's sync and
trial calibration every policy blocks, so the gate measures the true async
cost.

Lost evals and coverage gaps
----------------------------
An eval whose worker died (the dispatcher fails it with ``WorkerLostError``; a ``ProcessDispatcher`` respawns
its worker) is resent once per snapshot (``max_resends``) with the newest weights there are: the runtime's
latest snapshot when one newer was published and not submitted yet, else the lost one. When a newer eval is
already in flight or waiting, or the resends are spent, nothing is resent and the lost eval is a coverage gap.

At train end the drain waits at most ``drain_timeout_s`` (``None``: without bound) for the running evals, so a
worker that is gone and never answers cannot hang the end of training. The evals still unanswered then are
coverage gaps too, recorded with reason ``drain_timeout`` (and cancelled, best effort).

A gap is a history record with ``skipped: True`` and its reason, and an entry of :attr:`AsyncEval.coverage_gaps`
naming the weights that went unscored (epoch, ``global_step``, snapshot version and step).

Heartbeat and degraded modes
----------------------------
With ``eval_timeout_s``, an eval still unanswered that long after its submit is taken as lost at the next poll
point: its worker is hung or gone. It becomes a coverage gap (reason ``eval_timeout``) and keeps its eval slot
until it does finish, as a given-up eval does (nothing is resent: it would queue behind the hung call).

The first lost eval (worker death or timeout) puts AsyncEval in degraded mode and dispatches
``OnEvalDegraded(degraded=True)``; ``on_eval_lost`` says what changes:

* ``continue`` (the default): nothing more; evals stay async, lost ones are resent or recorded as gaps.
* ``sync``: every later eval, resends included, is scored on the training thread, through the same scorer
  (the evaluator is not trusted any more; training pays the eval time, nothing is lost).
* ``pause_controllers``: as ``continue``, and controllers act on no result until the evaluator recovers.

It recovers (``OnEvalDegraded(degraded=False)``, dispatched just before the result) on the first result that
scores weights taken at or after the training step where the loss was noticed: a resent or late result for older
weights spans the outage and does not end it. Under ``sync`` it stays degraded for the rest of the run.

Every wall-clock measurement goes through the ``clock`` constructor argument (a
monotonic seconds counter, default :func:`time.perf_counter`). Tests inject a
scripted fake clock so the gate's decisions are exact and sleep-free.
"""
from __future__ import annotations

import collections
import concurrent.futures
import inspect
import math
import statistics
import threading
import time
import uuid
import weakref
from typing import Any, Callable, Literal, Optional

from sakura.dispatch.base import Dispatcher, Future, WorkerLostError
from sakura.events import (
    OnEpochBegin,
    OnEpochEnd,
    OnEvalDegraded,
    OnEvalResult,
    OnTrainBegin,
    OnTrainEnd,
    OnTrainStepBegin,
    OnTrainStepEnd,
)
from sakura.service import BaseService
from sakura.services.telemetry import summarize_eval
from sakura.snapshot import Snapshot, SnapshotRef, copy_state, make_snapshot
from sakura.validation import RotatingValShards


class BackpressureSaturatedError(Exception):
    """Raised by a dispatcher when its in-flight queue is full."""


def _noop_eval(epoch: int, payload: Any) -> dict[str, Any]:  # picklable for LocalDispatcher probe
    return {}


def _takes_snapshot(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "snapshot" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _takes_model(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return True  # cannot tell: let the call say
    return any(p.name == "model" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


# The models the persistent evaluators built, per worker thread (a process worker has one thread), keyed by the
# AsyncEval they belong to. Module-level state, so it outlives the scorer objects a dispatcher unpickles per call.
# Bounded LRU per worker thread plus cross-thread eviction on AsyncEval.close() / GC so multi-run sweeps do not
# permanently leak model replicas.
_WORKER_SLOTS = threading.local()
_MAX_WORKER_SLOTS = 8


class _SlotMap(collections.OrderedDict[str, Any]):
    """Weak-referenceable per-thread LRU map of evaluator tokens to ModelSlots."""


_SLOT_MAPS_LOCK = threading.Lock()
_ALL_SLOT_MAPS: list[weakref.ref[_SlotMap]] = []


def _evict_worker_slot(token: str) -> None:
    """Remove ``token``'s persistent model slot from every live worker thread in this process."""
    with _SLOT_MAPS_LOCK:
        alive: list[weakref.ref[_SlotMap]] = []
        for ref in _ALL_SLOT_MAPS:
            slots = ref()
            if slots is not None:
                slots.pop(token, None)
                alive.append(ref)
        _ALL_SLOT_MAPS[:] = alive


class _Evaluator:
    """The persistent evaluator of one AsyncEval: in each worker, a model built once by ``model_factory``, into
    which each snapshot is loaded. Pickles (with ``model_factory``) for the process and local dispatchers."""

    def __init__(self, model_factory: Callable[[], Any]) -> None:
        self.token = uuid.uuid4().hex
        self.model_factory = model_factory

    def slot(self) -> Any:
        from sakura.eval_watch import ModelSlot  # lazy: sakura.eval_watch imports sakura.services

        with _SLOT_MAPS_LOCK:
            slots: Optional[_SlotMap] = getattr(_WORKER_SLOTS, "slots", None)
            if not isinstance(slots, _SlotMap):
                slots = _SlotMap()
                _WORKER_SLOTS.slots = slots
                _ALL_SLOT_MAPS[:] = [r for r in _ALL_SLOT_MAPS if r() is not None]
                _ALL_SLOT_MAPS.append(weakref.ref(slots))
            slot = slots.get(self.token)
            if slot is not None:
                slots.move_to_end(self.token)
                return slot
            slot = ModelSlot(self.model_factory)
            slots[self.token] = slot
            cap = max(1, int(_MAX_WORKER_SLOTS))
            while len(slots) > cap:
                slots.popitem(last=False)
            return slot

    def load(self, snapshot: Snapshot) -> tuple[Any, Optional[str]]:
        """``(model, None)`` with the snapshot's weights loaded, or ``(None, why)`` when they do not fit."""
        from sakura.eval_watch import state_mismatch

        slot = self.slot()
        state = snapshot["state_dict"]
        why = state_mismatch(slot.model(), state)
        if why is not None:
            return None, why
        try:
            return slot.load(state), None
        except Exception as exc:  # noqa: BLE001 - a snapshot that does not load is refused, the worker goes on
            return None, f"{type(exc).__name__}: {exc}"


_SCORED = "__async_eval_scored__"  # marks the scorer's result wrapper: {_SCORED: True, "value": ..., "busy_s": ...}


def _unwrap_scored(r: Any) -> tuple[Any, Optional[float]]:
    """``(eval_fn's value, the evaluator's busy seconds)`` from a dispatcher result. A dispatcher that does not run
    the scorer as submitted returns the value bare; its busy time is then its ``elapsed_us`` when it reports one."""
    v = r.value if hasattr(r, "value") else r
    if isinstance(v, dict) and v.get(_SCORED) is True:
        return v.get("value"), float(v.get("busy_s") or 0.0)
    elapsed_us = getattr(r, "elapsed_us", 0)
    return v, (elapsed_us / 1e6 if isinstance(elapsed_us, (int, float)) and elapsed_us > 0 else None)


class _ScoreSnapshot:
    """What AsyncEval submits: ``(epoch, snapshot, payload) -> eval_fn(...)``. A module-level class, so it pickles
    for the process and local dispatchers whenever ``eval_fn`` (and ``model_factory``) does."""

    def __init__(self, eval_fn: Callable[..., dict[str, Any]], pass_snapshot: bool,
                 evaluator: Optional[_Evaluator] = None, clock: Callable[[], float] = time.perf_counter) -> None:
        self.eval_fn = eval_fn
        self.pass_snapshot = pass_snapshot
        self.evaluator = evaluator
        self.clock = clock

    def __call__(self, epoch: int, snapshot: Optional[Snapshot], payload: Any) -> dict[str, Any]:
        """The eval's value, wrapped with the time it took: ``{_SCORED: True, "value": ..., "busy_s": ...}``."""
        t0 = self.clock()
        value = self._score(epoch, snapshot, payload)
        return {_SCORED: True, "value": value, "busy_s": self.clock() - t0}

    def _score(self, epoch: int, snapshot: Optional[Snapshot], payload: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.evaluator is not None and snapshot is not None:
            model, why = self.evaluator.load(snapshot)
            if why is not None:
                return {"skipped": True, "reason": "snapshot_mismatch", "error": why}
            kwargs["model"] = model
        if self.pass_snapshot:
            kwargs["snapshot"] = snapshot
        return self.eval_fn(epoch, payload, **kwargs)


class _HeldWeights:
    """The weights a waiting request was made for, copied at request time (``copy_state``). Published as a snapshot
    only when the request starts, so a superseded request uses no snapshot version."""

    def __init__(self, model: Any) -> None:
        self._has_state_dict = callable(getattr(model, "state_dict", None))
        self._copy = copy_state(model)

    def source(self) -> Any:
        """What ``make_snapshot`` copies: an object whose ``state_dict()`` is the copy, or the copied object."""
        return self if self._has_state_dict else self._copy

    def state_dict(self) -> Any:
        return self._copy


class AsyncEval(BaseService):
    name = "async_eval"
    priority = 80

    def __init__(
        self,
        *,
        eval_fn: Callable[..., dict[str, Any]],
        eval_payload: Any,
        dispatcher: Dispatcher,
        model_factory: Optional[Callable[[], Any]] = None,
        sync_eval_fn: Optional[Callable[[Any, Any], dict[str, Any]]] = None,
        device_eval_fn: Optional[Callable[[Any, Any], dict[str, Any]]] = None,
        cpu_probe_fn: Optional[Callable[[Any], float]] = None,
        adaptive: bool = True,
        calibration_epochs: int = 2,
        trial_epochs: int = 2,
        min_gain: float = 0.03,
        total_epochs: Optional[int] = None,
        max_pending: int = 4,
        on_backpressure: Literal["latest", "skip", "queue", "block"] = "latest",
        max_queued: int = 8,
        every: int = 1,
        every_steps: Optional[int] = None,
        every_seconds: Optional[float] = None,
        target_duty_cycle: Optional[float] = None,
        min_every_steps: int = 1,
        max_every_steps: Optional[int] = None,
        window: int = 5,
        drain_timeout_s: Optional[float] = 600.0,
        max_resends: int = 1,
        eval_timeout_s: Optional[float] = None,
        on_eval_lost: Literal["continue", "sync", "pause_controllers"] = "continue",
        val_shards: Optional[RotatingValShards] = None,
        eval_split: str = "val",
        clock: Callable[[], float] = time.perf_counter,
    ):
        super().__init__()
        if every_steps is not None and int(every_steps) <= 0:
            raise ValueError("every_steps must be > 0")
        if every_seconds is not None:
            es = float(every_seconds)
            if not (math.isfinite(es) and es > 0):
                raise ValueError("every_seconds must be a finite number > 0")
        if target_duty_cycle is not None:
            if not 0.0 < float(target_duty_cycle) <= 1.0:
                raise ValueError("target_duty_cycle must be in (0, 1]")
            if every_steps is None:
                raise ValueError("target_duty_cycle steers every_steps: pass every_steps (the first interval)")
        if int(min_every_steps) < 1:
            raise ValueError("min_every_steps must be >= 1")
        if max_every_steps is not None and int(max_every_steps) < int(min_every_steps):
            raise ValueError("max_every_steps must be >= min_every_steps")
        if drain_timeout_s is not None:
            dt = float(drain_timeout_s)
            if not (math.isfinite(dt) and dt >= 0):
                raise ValueError("drain_timeout_s must be a finite number >= 0 or None")
        self._drain_timeout_s = float(drain_timeout_s) if drain_timeout_s is not None else None
        self._max_resends = max(0, int(max_resends))
        if eval_timeout_s is not None:
            et = float(eval_timeout_s)
            if not (math.isfinite(et) and et > 0):
                raise ValueError("eval_timeout_s must be a finite number > 0 or None")
        if on_eval_lost not in ("continue", "sync", "pause_controllers"):
            raise ValueError(f"on_eval_lost must be 'continue', 'sync' or 'pause_controllers', not {on_eval_lost!r}")
        self._eval_timeout_s = float(eval_timeout_s) if eval_timeout_s is not None else None
        self._on_eval_lost = on_eval_lost
        self._degraded: Optional[str] = None     # why the evaluator is degraded (None: healthy)
        self._degraded_at: Optional[int] = None  # the training step when it became degraded
        self._inline = False                     # on_eval_lost="sync" engaged: score on the training thread
        self._resends: dict[int, int] = {}       # snapshot version -> times resent after a lost eval
        self._gaps: list[dict[str, Any]] = []    # weights whose eval was lost and not resent
        self._drain_deadline: Optional[float] = None  # time.monotonic() the train-end drain stops waiting at
        self._target_duty = float(target_duty_cycle) if target_duty_cycle is not None else None
        self._min_every_steps = int(min_every_steps)
        self._max_every_steps = int(max_every_steps) if max_every_steps is not None else None
        self._recent_busy: collections.deque[float] = collections.deque(maxlen=max(1, int(window)))
        self._recent_step_s: collections.deque[float] = collections.deque(maxlen=max(1, int(window)))
        self._last_step_t: Optional[float] = None
        self._interval_changes: list[dict[str, Any]] = []
        self._blocked_s = 0.0  # training-thread seconds spent waiting on eval
        # Monotonic seconds counter behind every timing measurement. Injectable
        # so the adaptive gate / warmup profiler can be tested deterministically.
        self._clock = clock
        self._eval_fn = eval_fn
        self._eval_payload = eval_payload
        self._val_shards = val_shards
        self._eval_split = str(eval_split)
        self._submitted_split: dict[int, tuple[str, Optional[int]]] = {}
        self._runtime: Any = None
        self._world_size = 1
        self._local_snapshots = 0  # versions of the snapshots copied without a runtime
        self._dispatcher = dispatcher
        self._sync_eval_fn = sync_eval_fn
        self._device_eval_fn = device_eval_fn
        self._cpu_probe_fn = cpu_probe_fn
        self._adaptive = bool(adaptive)
        self._calibration_epochs = max(1, int(calibration_epochs))
        self._trial_epochs = max(1, int(trial_epochs))
        self._min_gain = float(min_gain)
        self._total_epochs = total_epochs
        self._max_pending = max(1, int(max_pending))
        if on_backpressure not in ("latest", "skip", "queue", "block"):
            raise ValueError(f"on_backpressure must be 'latest', 'skip', 'queue' or 'block', not {on_backpressure!r}")
        self._on_backpressure = on_backpressure
        # Requests not started yet: one slot for "latest", max_queued for "queue".
        self._wait_cap = max(1, int(max_queued)) if self._on_backpressure == "queue" else 1
        # (epoch, global_step, the weights copied at request time, request time)
        self._waiting: list[tuple[int, Optional[int], _HeldWeights, float]] = []
        self._given_up: list[Future] = []  # evals still running whose result "skip" no longer wants
        self._every = max(1, int(every))
        # Step / time triggers: submit at a step end instead of an epoch end.
        self._every_steps = int(every_steps) if every_steps is not None else None
        self._every_seconds = float(every_seconds) if every_seconds is not None else None
        self._step_mode = self._every_steps is not None or self._every_seconds is not None
        self._model: Any = None                  # the live model, from OnTrainBegin / OnTrainStepBegin
        self._epoch = 0                          # the epoch training is in (step-triggered evals carry it)
        self._last_submit_step: int = 0          # global_step of the last step-triggered submit
        self._last_submit_t: Optional[float] = None  # clock() at the last step-triggered submit
        self._pending: list[tuple[int, Future]] = []
        # id(future) -> (global_step of the triggering event, the snapshot it scores, submit time)
        self._submitted: dict[int, tuple[Optional[int], Snapshot, float]] = {}
        self._history: list[dict[str, Any]] = []

        # Without a sync_eval_fn we cannot run eval synchronously, so fall back
        # to the original always-async behaviour ("async" terminal mode).
        self._pass_snapshot = _takes_snapshot(eval_fn)
        if model_factory is not None and not _takes_model(eval_fn):
            raise ValueError("with model_factory, eval_fn must take a `model` keyword: fn(epoch, payload, model=...)")
        self._evaluator = _Evaluator(model_factory) if model_factory is not None else None
        self._slot_finalizer: Optional[Callable[[], Any]] = (
            weakref.finalize(self, _evict_worker_slot, self._evaluator.token)
            if self._evaluator is not None
            else None
        )
        self._scorer = _ScoreSnapshot(eval_fn, self._pass_snapshot, self._evaluator, clock)
        self._train_step: Optional[int] = None    # the training global_step, from the step and epoch ends
        self._lags: list[float] = []              # lag_steps of every result dispatched
        self._busy_s = 0.0                        # evaluator busy seconds
        self._t_begin: Optional[float] = None     # clock() at train begin
        self._t_end: Optional[float] = None       # clock() at train end
        self._last_version: Optional[int] = None  # version of the last snapshot submitted
        self._can_gate = self._adaptive and self._sync_eval_fn is not None
        # When the caller supplies an on-device eval fn we can *measure*, during a
        # short warmup, whether overlapping a CPU eval actually beats just running
        # eval on the (fast) training device — instead of assuming it does. This is
        # the resource-allocation profiler: it starts in "profile" mode and ends in
        # either "sync_device" (eval on-device, no overlap) or "async" (CPU overlap).
        self._can_profile = self._adaptive and self._device_eval_fn is not None
        if self._step_mode:
            # The gate and the profiler compare whole-epoch costs; with no eval at epoch end they have
            # nothing to compare, so step and time mode always run async.
            self._can_gate = self._can_profile = False
            self._mode = "async"
        elif self._can_profile:
            self._mode = "profile"
        elif self._can_gate:
            self._mode = "sync"
        else:
            self._mode = "async"
        self._sync_costs: list[float] = []    # ms, full per-epoch wall-cost in sync mode
        self._trial_costs: list[float] = []   # ms, full per-epoch wall-cost in trial mode
        self._sync_evals = 0
        self._trial_seen = 0
        self._eval_ewma: Optional[float] = None    # ms (eval-only cost, for pre-filter)
        self._overhead_ms: Optional[float] = None  # ms (one snapshot clone + one dispatch)
        self._last_exit: Optional[float] = None    # wall ts at end of previous on_epoch_end
        self._val_loader: Any = None
        self._model_cuda = False                   # training on GPU? (disjoint from CPU eval)
        self._decisions: list[tuple[int, str]] = []
        # warmup profiler state
        self._profile_seen = 0
        self._profile_samples: list[tuple[float, float]] = []  # (train_ms, eval_device_ms)
        self._t_eval_cpu_ms: Optional[float] = None            # one CPU-eval probe
        self._alloc: Optional[dict[str, Any]] = None           # the chosen allocation

    # ----- introspection -----
    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def decisions(self) -> list[tuple[int, str]]:
        return list(self._decisions)

    @property
    def allocation(self) -> Optional[dict[str, Any]]:
        """The warmup profiler's measured costs and chosen strategy (or None
        if profiling was not used / has not committed yet)."""
        return dict(self._alloc) if self._alloc is not None else None

    @property
    def overhead_ms(self) -> Optional[float]:
        return self._overhead_ms

    @property
    def timing(self) -> dict[str, Any]:
        return {
            "sync_cost_ms": statistics.median(self._sync_costs) if self._sync_costs else None,
            "trial_cost_ms": statistics.median(self._trial_costs) if self._trial_costs else None,
            "eval_ms": self._eval_ewma,
            "overhead_ms": self._overhead_ms,
        }

    @property
    def eval_stats(self) -> dict[str, Any]:
        """Eval lag in steps (median, p95) and the duty cycle (evaluator busy seconds per wall second since train
        begin), as ``sakura.services.telemetry.summarize_eval`` gives them."""
        wall = None
        if self._t_begin is not None:
            wall = (self._t_end if self._t_end is not None else self._clock()) - self._t_begin
        stats = summarize_eval(self._lags, self._busy_s, wall)
        stats["trainer_blocked_s"] = self._blocked_s
        stats["every_steps"] = self._every_steps
        return stats

    @property
    def interval_changes(self) -> list[dict[str, Any]]:
        """Each change of ``every_steps`` the duty-cycle target made, with the measurements behind it."""
        return [dict(c) for c in self._interval_changes]

    @property
    def coverage_gaps(self) -> list[dict[str, Any]]:
        """The evals that were lost and not resent (module docstring), oldest first: ``epoch``, ``global_step``,
        ``snapshot_version``, ``step`` and ``reason`` (``WorkerLostError``, ``drain_timeout``)."""
        return [dict(g) for g in self._gaps]

    @property
    def degraded(self) -> Optional[str]:
        """Why the evaluator is degraded (``WorkerLostError``, ``eval_timeout``), or None (module docstring)."""
        return self._degraded

    def in_flight_snapshots(self) -> list[Snapshot]:
        """The snapshots of the evals submitted and not recorded yet, oldest first (what a service that acts on
        their results, e.g. ``AsyncCheckpoint(every="best", source="async_eval")``, keeps until then)."""
        out = []
        for _epoch, fut in self._pending:
            meta = self._submitted.get(id(fut))
            if meta is not None:
                out.append(meta[1])
        return out

    def wants_snapshot(self) -> bool:
        """True iff the next on_epoch_end will dispatch async (so the caller's
        per-epoch state snapshot is actually needed). In sync mode the live
        model is evaluated in-place and no snapshot should be paid for. In step
        or time mode epoch ends submit nothing, so it is False."""
        return not self._step_mode and self._mode in ("trial", "async")

    # ----- lifecycle -----
    def close(self) -> None:
        """Evict this AsyncEval's persistent worker model slots in the current process."""
        if self._slot_finalizer is not None:
            self._slot_finalizer()
            self._slot_finalizer = None
        elif self._evaluator is not None:
            _evict_worker_slot(self._evaluator.token)

    def __enter__(self) -> "AsyncEval":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def on_runtime_shutdown(self, runtime: Any) -> None:
        self.close()

    # ----- event handlers -----
    def on_install(self, runtime: Any) -> None:
        self._runtime = runtime

    def on_train_begin(self, event: OnTrainBegin) -> None:
        self._world_size = event.world_size
        self._val_loader = event.val_loader
        self._model = event.model
        self._last_exit = self._clock()  # so epoch 0's full cost is measurable
        self._t_begin, self._t_end = self._last_exit, None
        self._lags, self._busy_s, self._blocked_s = [], 0.0, 0.0
        self._last_step_t = self._last_exit
        # The step and time triggers count from train begin.
        self._last_submit_t = self._last_exit
        self._last_submit_step = int(getattr(self._runtime, "global_step", None) or 0)

    def on_epoch_begin(self, event: OnEpochBegin) -> None:
        self._epoch = event.epoch

    def on_train_step_begin(self, event: OnTrainStepBegin) -> None:
        if event.model is not None:
            self._model = event.model

    def on_epoch_end(self, event: OnEpochEnd) -> None:
        if event.rank != 0:
            return
        if event.global_step is not None:
            self._train_step = event.global_step
        self._epoch = event.epoch + 1  # the steps after it are the next epoch's (OnEpochBegin confirms it)
        if self._step_mode:
            if self._pending or self._waiting:
                self._collect_done()  # only a poll point: the step ends trigger the evals
            return
        if event.epoch % self._every != 0:
            return

        entry_mode = self._mode
        if self._mode == "profile":
            self._run_profile(event)
        elif self._mode == "sync_device":
            self._run_sync_device(event)
        elif self._mode == "async":
            self._run_async(event)
        elif self._mode == "sync":
            self._run_sync(event)
            self._maybe_start_trial(event)
        elif self._mode == "trial":
            self._run_async(event)
            self._maybe_decide(event)
        else:  # "locked_sync"
            self._run_sync(event)

        # Full per-epoch wall-cost = exit-to-exit span = train(this epoch) +
        # eval-handling(this epoch). Cleanly attributed to one epoch and one mode.
        now = self._clock()
        if self._last_exit is not None:
            cost_ms = (now - self._last_exit) * 1e3
            if entry_mode == "sync":
                self._sync_costs.append(cost_ms)
            elif entry_mode == "trial" and self._trial_seen >= 2:
                # skip the first trial epoch: its train ran with no concurrent
                # eval (the prior epoch was sync), so it understates contention.
                self._trial_costs.append(cost_ms)
        self._last_exit = now

    def on_train_step_end(self, event: OnTrainStepEnd) -> None:
        """A poll point: results that are ready by now are recorded and dispatched before the next step. In step
        or time mode, also the trigger: an eval of this step's weights once N steps or T seconds have passed."""
        if event.rank != 0:
            return
        self._train_step = event.global_step
        if self._target_duty is not None:
            now = self._clock()
            if self._last_step_t is not None:
                dt = now - self._last_step_t
                if math.isfinite(dt) and dt >= 0:
                    self._recent_step_s.append(dt)
            self._last_step_t = now
        if self._pending or self._waiting:
            self._collect_done()
        if self._step_mode and self._step_due(event.global_step):
            self._last_submit_step = event.global_step
            self._last_submit_t = self._clock()
            self._submit(self._epoch, event.global_step, self._model)

    def _step_due(self, global_step: int) -> bool:
        if self._every_steps is not None and global_step - self._last_submit_step >= self._every_steps:
            return True
        if self._every_seconds is not None:
            if self._last_submit_t is None:  # no train begin seen: count from the first step end
                self._last_submit_t = self._clock()
                return False
            return self._clock() - self._last_submit_t >= self._every_seconds
        return False

    def on_train_end(self, event: OnTrainEnd) -> None:
        # A real-time deadline (it bounds waits, it measures nothing): a lost worker must not hang the end of training.
        deadline = None if self._drain_timeout_s is None else time.monotonic() + self._drain_timeout_s
        self._drain_deadline = deadline
        while self._pending:
            self._block_oldest(deadline=deadline)
        given_up, self._given_up = self._given_up, []
        t0 = self._clock()
        for fut in given_up:  # leave no eval running past train end; their results stay unreported
            self._count_given_up(fut, deadline=deadline)
        self._blocked_s += self._clock() - t0
        # Requests that never got an eval slot: no training is left to overlap them with, so score them here.
        waiting, self._waiting = self._waiting, []
        for epoch, global_step, held, t_request in waiting:
            snapshot = self._snapshot_for(held.source(), epoch=epoch, step=global_step)
            self._score_inline(epoch, global_step, snapshot, t_request)
        self._t_end = self._clock()

    # ----- mode transitions -----
    def _maybe_start_trial(self, event: OnEpochEnd) -> None:
        if self._sync_evals < self._calibration_epochs:
            return
        # cheap-eval pre-filter: eval not clearly bigger than the dispatch overhead
        # -> overlap cannot win -> stay sync.
        if self._overhead_ms is not None and self._eval_ewma is not None \
                and self._eval_ewma <= self._overhead_ms * 1.5:
            self._mode = "locked_sync"
            return
        # GPU fast-path: when training runs on the GPU, the CPU-worker eval runs
        # on disjoint hardware with its own interpreter/GIL, so a non-trivial eval
        # reliably overlaps the next epoch's GPU compute. Skip the short CPU A/B
        # trial, whose few epochs are dominated by one-time worker warm-up
        # (subprocess torch import) and so under-measure the steady-state win.
        if self._model_cuda:
            self._mode = "async"
            return
        # epochs-remaining guard: need (trial_epochs + 1) trial epochs (first is
        # discarded) plus at least one decided epoch to profit.
        if self._total_epochs is not None:
            remaining = self._total_epochs - 1 - event.epoch
            if remaining < self._trial_epochs + 2:
                self._mode = "locked_sync"
                return
        self._mode = "trial"
        self._trial_costs.clear()
        self._trial_seen = 0

    def _maybe_decide(self, event: OnEpochEnd) -> None:
        if not self._trial_costs:
            return  # still discarding the first trial epoch
        sync_t = statistics.median(self._sync_costs) if self._sync_costs else None
        # Early abort: a trial epoch already clearly worse than sync — stop the
        # trial immediately so a bad-async workload pays at most ~1 trial epoch.
        if sync_t is not None and self._trial_costs[-1] > sync_t * (1.0 + self._min_gain):
            self._mode = "locked_sync"
            return
        if len(self._trial_costs) < self._trial_epochs:
            return
        trial_t = statistics.median(self._trial_costs)
        if sync_t is not None and trial_t < sync_t * (1.0 - self._min_gain):
            self._mode = "async"   # async measurably faster — keep it
        else:
            self._mode = "locked_sync"  # async didn't help — revert and stay

    # ----- synchronous path -----
    @staticmethod
    def _is_cuda(model: Any) -> bool:
        try:
            return bool(next(model.parameters()).is_cuda)
        except Exception:  # noqa: BLE001
            return False

    def _run_sync(self, event: OnEpochEnd) -> None:
        if self._overhead_ms is None:
            self._overhead_ms = self._measure_overhead(event.model)
            self._model_cuda = self._is_cuda(event.model)
        # Prefer the on-device eval fn (evaluates the live model where it trains).
        # When training on GPU this is far faster than the CPU-copy sync_eval_fn,
        # so the gate's "don't overlap" fallback no longer pays a CPU penalty.
        eval_fn = self._device_eval_fn or self._sync_eval_fn
        t0 = self._clock()
        metrics = eval_fn(event.model, self._val_loader)  # type: ignore[misc]
        e_ms = (self._clock() - t0) * 1e3
        self._eval_ewma = e_ms if self._eval_ewma is None else 0.5 * self._eval_ewma + 0.5 * e_ms
        self._record_live(event, metrics, e_ms / 1e3)
        self._sync_evals += 1
        self._decisions.append((event.epoch, self._mode))

    # ----- warmup resource-allocation profiler -----
    def _run_sync_device(self, event: OnEpochEnd) -> None:
        """Terminal mode: evaluate the live model on its training device each epoch.

        Chosen by the warmup profiler when overlapping a CPU eval cannot beat
        just running eval on the (fast) training device — e.g. an RNN whose CPU
        eval is far slower than its GPU eval. No snapshot, no dispatch, no GIL
        contention with the training loop."""
        t0 = self._clock()
        metrics = self._device_eval_fn(event.model, self._val_loader)  # type: ignore[misc]
        e_ms = (self._clock() - t0) * 1e3
        self._eval_ewma = e_ms if self._eval_ewma is None else 0.5 * self._eval_ewma + 0.5 * e_ms
        self._record_live(event, metrics, e_ms / 1e3)
        self._decisions.append((event.epoch, "sync_device"))

    def _run_profile(self, event: OnEpochEnd) -> None:
        """Warmup: measure train cost + eval-on-device vs eval-on-CPU, then allocate.

        Evaluates on-device every profiling epoch (cheap + gives training accurate
        metrics) and probes the CPU-eval cost once. The first profiling epoch is
        discarded to absorb cudnn-autotune / worker warm-up. After
        ``calibration_epochs`` measured epochs (or when epochs are about to run
        out) it commits to ``sync_device`` or ``async``."""
        entry = self._clock()
        t_train_ms = (entry - self._last_exit) * 1e3 if self._last_exit is not None else 0.0
        if self._overhead_ms is None:
            self._overhead_ms = self._measure_overhead(event.model)
            self._model_cuda = self._is_cuda(event.model)
        t0 = self._clock()
        metrics = self._device_eval_fn(event.model, self._val_loader)  # type: ignore[misc]
        t_eval_device_ms = (self._clock() - t0) * 1e3
        self._eval_ewma = (
            t_eval_device_ms if self._eval_ewma is None
            else 0.5 * self._eval_ewma + 0.5 * t_eval_device_ms
        )
        self._record_live(event, metrics, t_eval_device_ms / 1e3)
        self._decisions.append((event.epoch, "profile"))
        self._profile_seen += 1
        if self._profile_seen == 1:
            return  # discard first sample (autotune / worker warm-up)
        # probe the CPU-eval cost once — it's the async-overlap candidate's cost.
        # Prefer the cheap estimator (times one batch and scales) so the warmup
        # doesn't pay a full, possibly-slow CPU eval just to measure it.
        if self._t_eval_cpu_ms is None:
            if self._cpu_probe_fn is not None:
                try:
                    self._t_eval_cpu_ms = float(self._cpu_probe_fn(event.model))
                except Exception:  # noqa: BLE001 — probe must never break training
                    self._t_eval_cpu_ms = float("inf")
            elif self._sync_eval_fn is not None:
                t1 = self._clock()
                try:
                    self._sync_eval_fn(event.model, self._val_loader)
                except Exception:  # noqa: BLE001
                    self._t_eval_cpu_ms = float("inf")
                else:
                    self._t_eval_cpu_ms = (self._clock() - t1) * 1e3
        self._profile_samples.append((t_train_ms, t_eval_device_ms))
        remaining = (
            self._total_epochs - 1 - event.epoch if self._total_epochs is not None else None
        )
        if len(self._profile_samples) >= self._calibration_epochs or (
            remaining is not None and remaining <= 1
        ):
            self._decide_allocation()

    def _decide_allocation(self) -> None:
        t_train = statistics.median([s[0] for s in self._profile_samples])
        t_eval_device = statistics.median([s[1] for s in self._profile_samples])
        t_eval_cpu = self._t_eval_cpu_ms if self._t_eval_cpu_ms is not None else t_eval_device
        overhead = self._overhead_ms or 0.0
        # Predicted per-epoch wall-cost of each allocation:
        #   sync_device : train, then eval on-device      -> t_train + t_eval_device
        #   async (CPU) : eval overlaps next epoch's train -> max(t_train, t_eval_cpu) + overhead
        # Overlap can at best hide the eval under training; it still pays the
        # *CPU* eval cost (not the cheaper device cost) plus snapshot+dispatch
        # overhead. Only commit to async when it beats on-device sync by min_gain.
        sync_device_cost = t_train + t_eval_device
        async_cost = max(t_train, t_eval_cpu) + overhead
        choose_async = sync_device_cost > 0 and async_cost < sync_device_cost * (1.0 - self._min_gain)
        self._mode = "async" if choose_async else "sync_device"
        self._alloc = {
            "t_train_ms": round(t_train, 3),
            "t_eval_device_ms": round(t_eval_device, 3),
            "t_eval_cpu_ms": round(t_eval_cpu, 3),
            "overhead_ms": round(overhead, 3),
            "sync_device_cost_ms": round(sync_device_cost, 3),
            "async_cost_ms": round(async_cost, 3),
            "choice": self._mode,
        }

    def _measure_overhead(self, model: Any) -> float:
        clone_ms = 0.0
        try:
            sd = model.state_dict()
            t0 = self._clock()
            _ = {k: (v.detach().cpu().clone() if hasattr(v, "detach") else v) for k, v in sd.items()}
            clone_ms = (self._clock() - t0) * 1e3
        except Exception:  # noqa: BLE001 — probe must never break training
            pass
        dispatch_ms = 0.0
        try:
            t0 = self._clock()
            self._dispatcher.submit(_noop_eval, -1, None).result()
            dispatch_ms = (self._clock() - t0) * 1e3
        except Exception:  # noqa: BLE001
            pass
        return clone_ms + dispatch_ms

    # ----- asynchronous path (trial + locked async) -----
    def _run_async(self, event: OnEpochEnd) -> None:
        if self._mode == "trial":
            self._trial_seen += 1
        # The final epoch's eval can never overlap; run it synchronously.
        # Prefer the on-device eval fn (matching _run_sync) over the CPU-copy fallback.
        final_eval_fn = self._device_eval_fn or self._sync_eval_fn
        if (
            self._total_epochs is not None
            and event.epoch >= self._total_epochs - 1
            and final_eval_fn is not None
        ):
            t0 = self._clock()
            metrics = final_eval_fn(event.model, self._val_loader)
            self._record_live(event, metrics, self._clock() - t0)
            self._decisions.append((event.epoch, "sync-final"))
            return

        self._submit(event.epoch, event.global_step, event.model)

    def _submit(self, epoch: int, global_step: Optional[int], model: Any) -> None:
        """Submit an async eval of ``model``'s weights now, tagged ``epoch`` / ``global_step``, under the
        backpressure policy (module docstring)."""
        # Record what is done, but start nothing yet: this request may supersede the one waiting.
        self._collect_done(start_waiting=False)
        # Only once the gate has locked into steady async does a full queue leave the trainer free; during
        # sync/trial calibration every policy blocks, so the gate measures the true async cost. (In the
        # un-gated always-async config the mode is "async" from the start.)
        steady = self._mode == "async" and self._on_backpressure != "block"
        if not steady:
            # The weights of THIS epoch (or step), copied now: the eval may start epochs later.
            snapshot = self._snapshot_for(model, epoch=epoch, step=global_step)
            if len(self._pending) >= self._max_pending:
                self._block_oldest()
            try:
                self._dispatch(epoch, global_step, snapshot)
            except BackpressureSaturatedError:
                self._block_oldest()
                self._dispatch(epoch, global_step, snapshot)
            return
        if self._on_backpressure == "skip" and self._busy() >= self._max_pending and self._pending:
            self._give_up_oldest()
        if self._on_backpressure != "queue":  # the newest wins: the waiting request is stale now
            for old_epoch, old_step, _held, _t in self._waiting:
                self._skip(old_epoch, old_step, "superseded")
            self._waiting.clear()
        self._start_waiting()  # queue: the older waiting requests go first
        if not self._waiting and self._busy() < self._max_pending:
            self._try_dispatch(epoch, global_step, self._snapshot_for(model, epoch=epoch, step=global_step))
            return
        # No slot: copy the weights now (training will change them), publish them when the request starts.
        self._waiting.append((epoch, global_step, _HeldWeights(model), self._clock()))
        while len(self._waiting) > self._wait_cap:
            old_epoch, old_step, _held, _t = self._waiting.pop(0)
            self._skip(old_epoch, old_step, "superseded")
        self._decisions.append((epoch, "queued" if self._on_backpressure == "queue" else "waiting"))

    def _start_waiting(self) -> None:
        """Submit the waiting requests, oldest first, while an eval slot is free."""
        while self._waiting and self._busy() < self._max_pending:
            epoch, global_step, held, _t = self._waiting.pop(0)
            newer = self._newer_published(global_step)
            if newer is not None:  # pull latest: a newer snapshot was published while the request waited
                self._skip(epoch, global_step, "superseded")
                epoch = newer["epoch"] if newer["epoch"] is not None else epoch
                global_step, snapshot = newer["step"], newer
            else:
                snapshot = self._snapshot_for(held.source(), epoch=epoch, step=global_step)
            if not self._try_dispatch(epoch, global_step, snapshot):
                return  # the dispatcher is full: the rest wait for the next poll point

    def _newer_published(self, global_step: Optional[int]) -> Optional[Snapshot]:
        """The runtime's latest snapshot when it is newer than a waiting request of ``global_step`` and was not
        submitted yet (``latest`` and ``skip`` only: ``queue`` scores its requests in order)."""
        if self._on_backpressure == "queue" or global_step is None:
            return None
        ref = getattr(self._runtime, "latest_snapshot", None)
        if not isinstance(ref, SnapshotRef) or ref.step is None or ref.step <= global_step:
            return None
        if self._last_version is not None and ref.version <= self._last_version:
            return None
        snap: Optional[Snapshot] = self._runtime.snapshot_state(ref)
        return snap

    def _try_dispatch(self, epoch: int, global_step: Optional[int], snapshot: Snapshot) -> bool:
        try:
            self._dispatch(epoch, global_step, snapshot)
            return True
        except BackpressureSaturatedError:
            self._skip(epoch, global_step, "backpressure")
            return False

    def _next_eval_target(self) -> tuple[Any, str, Optional[int]]:
        if self._val_shards is not None:
            sh = self._val_shards.next_shard()
            return sh.items, sh.split, sh.index
        return self._eval_payload, self._eval_split, None

    def _dispatch(self, epoch: int, global_step: Optional[int], snapshot: Snapshot) -> None:
        if self._inline:  # degraded, on_eval_lost="sync": the training thread scores it
            self._last_version = snapshot["version"]
            self._score_inline(epoch, global_step, snapshot, self._clock(), decision="degraded-sync")
            return
        payload, split, shard = self._next_eval_target()
        fut = self._dispatcher.submit(self._scorer, epoch, snapshot, payload)
        self._last_version = snapshot["version"]
        self._track_submit(fut, global_step, snapshot, split=split, shard=shard)
        self._pending.append((epoch, fut))
        self._decisions.append((epoch, self._mode))

    def _score_inline(self, epoch: int, global_step: Optional[int], snapshot: Snapshot, t_request: float,
                      decision: str = "drain") -> None:
        self._decisions.append((epoch, decision))
        payload, split, shard = self._next_eval_target()
        try:
            v, busy_s = _unwrap_scored(self._scorer(epoch, snapshot, payload))
        except Exception as exc:  # noqa: BLE001 — as a failed async eval: recorded, training is not failed
            self._skip(epoch, global_step, type(exc).__name__)
            return
        self._blocked_s += busy_s or 0.0  # scored on the training thread
        self._record_metrics(epoch, v, global_step=global_step, snapshot_version=snapshot["version"],
                             step=snapshot["step"], latency_s=self._clock() - t_request, busy_s=busy_s,
                             split=split, shard=shard)

    def _busy(self) -> int:
        """Eval slots in use: the evals in flight, and the given-up ones that have not finished."""
        if self._given_up:
            still = []
            for f in self._given_up:
                if f.done():
                    self._count_given_up(f)
                else:
                    still.append(f)
            self._given_up = still
        return len(self._pending) + len(self._given_up)

    def _count_given_up(self, fut: Future, *, deadline: Optional[float] = None) -> None:
        """Wait for a given-up eval (its result stays unreported), at most until ``deadline`` (``time.monotonic``),
        and count the time the evaluator spent on it."""
        try:
            _v, busy_s = _unwrap_scored(fut.result(_remaining(deadline)))
        except BaseException:  # noqa: BLE001 - lost, failed or still running at the deadline: nothing to count
            if not fut.done():
                fut.cancel()
            return
        self._busy_s += busy_s or 0.0

    def _give_up_oldest(self) -> None:
        """Stop wanting the oldest running eval's result. It keeps its slot until it finishes."""
        epoch, fut = self._pending.pop(0)
        global_step, _snap, _t = self._submitted.pop(id(fut), (None, None, None))
        self._submitted_split.pop(id(fut), None)
        self._given_up.append(fut)
        self._skip(epoch, global_step, "backpressure")

    def _skip(self, epoch: int, global_step: Optional[int], reason: str) -> None:
        self._history.append({"epoch": epoch, "global_step": global_step, "skipped": True, "reason": reason})
        self._decisions.append((epoch, "skip"))

    def _snapshot_for(self, model: Any, *, epoch: int, step: Optional[int]) -> Snapshot:
        """The snapshot published for this epoch and step through the runtime (publishing a copy of ``model`` when
        there is none), or, without a runtime, a copy of ``model`` of this service's own."""
        snapshot_for = getattr(self._runtime, "snapshot_for", None)
        if callable(snapshot_for):
            snap: Snapshot = snapshot_for(model, epoch=epoch, step=step)
            return snap
        self._local_snapshots += 1
        return make_snapshot(model, version=self._local_snapshots, step=step, epoch=epoch)

    def _collect_done(self, *, start_waiting: bool = True) -> None:
        still: list[tuple[int, Future]] = []
        now = self._clock()
        for epoch, fut in self._pending:
            if fut.done():
                self._record_future(epoch, fut)
            elif self._timed_out(fut, now):
                self._timeout(epoch, fut)
            else:
                still.append((epoch, fut))
        self._pending = still  # the loop also visited any resend appended while it ran
        if start_waiting and self._waiting:
            self._start_waiting()  # a slot may have freed: start the waiting requests now

    def _block_oldest(self, *, deadline: Optional[float] = None) -> None:
        """Wait for the oldest running eval and record it; at most until ``deadline`` (``time.monotonic``), after
        which it is a coverage gap (``drain_timeout``)."""
        if not self._pending:
            return
        epoch, fut = self._pending.pop(0)
        t0 = self._clock()
        timed_out = False
        try:
            fut.result(_remaining(deadline))  # the wait the training thread pays
        except (TimeoutError, concurrent.futures.TimeoutError):
            timed_out = not fut.done()
        except BaseException:  # noqa: BLE001 - recorded below
            pass
        self._blocked_s += self._clock() - t0
        if timed_out:
            global_step, snapshot, _t = self._submitted.pop(id(fut), (None, None, None))
            self._submitted_split.pop(id(fut), None)
            fut.cancel()  # best effort: not every dispatcher can stop a started call
            self._gap(epoch, global_step, snapshot, "drain_timeout")
            return
        self._record_future(epoch, fut)

    # ----- history -----
    def _track_submit(self, fut: Future, global_step: Optional[int], snapshot: Snapshot, *,
                      split: str = "val", shard: Optional[int] = None) -> None:
        self._submitted[id(fut)] = (global_step, snapshot, self._clock())
        self._submitted_split[id(fut)] = (split, shard)

    def _record_live(self, event: OnEpochEnd, metrics: Any, seconds: float) -> None:
        """A synchronous eval of the live model: no snapshot; its step is the event's."""
        self._record_metrics(event.epoch, metrics, global_step=event.global_step, snapshot_version=None,
                             step=event.global_step, latency_s=seconds, busy_s=seconds,
                             split=self._eval_split, shard=None)
        self._blocked_s += seconds  # it ran on the training thread

    def _record_metrics(self, epoch: int, v: Any, *, global_step: Optional[int] = None,
                        snapshot_version: Optional[int] = None, step: Optional[int] = None,
                        latency_s: float = 0.0, busy_s: Optional[float] = None,
                        split: Optional[str] = None, shard: Optional[int] = None) -> None:
        if busy_s is not None:
            if math.isfinite(busy_s):
                self._busy_s += busy_s  # a refused or failed eval kept the evaluator busy too
            self._steer_interval(epoch, busy_s)
        if not isinstance(v, dict):
            return
        rec = dict(v)
        rec.setdefault("epoch", epoch)
        rec.setdefault("global_step", global_step)
        eff_split = str(rec["split"]) if isinstance(rec.get("split"), str) else (split or self._eval_split)
        raw_shard = rec.get("shard")
        eff_shard: Optional[int] = int(raw_shard) if isinstance(raw_shard, int) and not isinstance(raw_shard, bool) \
            else shard
        if eff_split != "val" or eff_shard is not None:
            rec.setdefault("split", eff_split)
            if eff_shard is not None:
                rec.setdefault("shard", eff_shard)
        self._history.append(rec)
        if rec.get("skipped"):
            return  # a skipped eval dispatches nothing
        if self._degraded is not None and self._on_eval_lost != "sync" and (
                self._degraded_at is None or (step is not None and step >= self._degraded_at)):
            self._degraded = None  # fresh weights scored (module docstring); sync stays degraded for the run
            self._dispatch_degraded(False, "recovered")
        lag = self._lag_steps(step)
        if lag is not None:
            self._lags.append(float(lag))
        dispatch = getattr(self._runtime, "dispatch", None)
        if callable(dispatch):
            metrics = {k: x for k, x in rec.items() if k not in ("epoch", "global_step", "split", "shard")}
            dispatch(OnEvalResult(snapshot_version=snapshot_version, step=step, epoch=epoch, metrics=metrics,
                                  eval_latency_s=float(latency_s), lag_steps=lag, eval_busy_s=busy_s,
                                  split=eff_split, shard=eff_shard,
                                  rank=0, world_size=self._world_size))

    def _steer_interval(self, epoch: int, busy_s: float) -> None:
        """Pick ``every_steps`` for the target duty cycle from the measured eval and step times (module docstring)."""
        if self._target_duty is None or self._every_steps is None:
            return
        if not (math.isfinite(busy_s) and busy_s >= 0):
            return
        self._recent_busy.append(busy_s)
        if not self._recent_step_s:
            return
        eval_s = statistics.median(self._recent_busy)
        step_s = statistics.median(self._recent_step_s)
        if not (math.isfinite(eval_s) and math.isfinite(step_s) and step_s > 0):
            return
        ratio = eval_s / (self._target_duty * step_s) - 1e-9
        if not math.isfinite(ratio):
            return
        want = max(self._min_every_steps, math.ceil(ratio))
        if self._max_every_steps is not None:
            want = min(want, self._max_every_steps)
        if want == self._every_steps:
            return
        self._interval_changes.append({
            "epoch": epoch, "global_step": self._train_step, "from": self._every_steps, "to": want,
            "eval_s": eval_s, "step_s": step_s, "predicted_duty": eval_s / (want * step_s),
        })
        self._every_steps = want
        self._decisions.append((epoch, f"every_steps={want}"))

    def _lag_steps(self, step: Optional[int]) -> Optional[int]:
        """The training ``global_step`` now (the runtime's, else the last step or epoch end seen) minus ``step``."""
        now = getattr(self._runtime, "global_step", None)
        if not isinstance(now, int) or isinstance(now, bool):
            now = self._train_step
        if now is None or step is None:
            return None
        return max(0, int(now) - int(step))

    def _record_future(self, epoch: int, fut: Future) -> None:
        global_step, snapshot, t_submit = self._submitted.pop(id(fut), (None, None, None))
        split, shard = self._submitted_split.pop(id(fut), (self._eval_split, None))
        try:
            v, busy_s = _unwrap_scored(fut.result())
        except WorkerLostError:
            self._eval_lost(epoch, global_step, snapshot)
            return
        except BaseException as exc:  # noqa: BLE001
            self._history.append({"epoch": epoch, "global_step": global_step, "skipped": True,
                                  "reason": type(exc).__name__})
            return
        self._record_metrics(
            epoch, v, global_step=global_step,
            snapshot_version=snapshot["version"] if snapshot is not None else None,
            step=snapshot["step"] if snapshot is not None else None,
            latency_s=self._clock() - t_submit if t_submit is not None else 0.0, busy_s=busy_s,
            split=split, shard=shard)

    # ----- lost evals -----
    def _timed_out(self, fut: Future, now: float) -> bool:
        if self._eval_timeout_s is None:
            return False
        meta = self._submitted.get(id(fut))
        return meta is not None and now - meta[2] > self._eval_timeout_s

    def _timeout(self, epoch: int, fut: Future) -> None:
        """The heartbeat: an eval unanswered for ``eval_timeout_s`` is lost; it keeps its slot until it ends."""
        global_step, snapshot, _t = self._submitted.pop(id(fut), (None, None, None))
        self._submitted_split.pop(id(fut), None)
        self._given_up.append(fut)
        self._gap(epoch, global_step, snapshot, "eval_timeout")
        self._degrade("eval_timeout")

    def _degrade(self, reason: str) -> None:
        if self._on_eval_lost == "sync":
            self._inline = True
        if self._degraded is None:
            self._degraded, self._degraded_at = reason, self._train_step
            self._dispatch_degraded(True, reason)

    def _dispatch_degraded(self, degraded: bool, reason: str) -> None:
        dispatch = getattr(self._runtime, "dispatch", None)
        if callable(dispatch):
            dispatch(OnEvalDegraded(degraded=degraded, mode=self._on_eval_lost, reason=reason, gaps=len(self._gaps),
                                    rank=0, world_size=self._world_size))

    def _eval_lost(self, epoch: int, global_step: Optional[int], snapshot: Optional[Snapshot]) -> None:
        """The worker died under this eval: resend the newest weights, or record the gap (module docstring)."""
        self._degrade(WorkerLostError.__name__)
        if snapshot is None:
            self._gap(epoch, global_step, None, WorkerLostError.__name__)
            return
        past_deadline = self._drain_deadline is not None and time.monotonic() >= self._drain_deadline
        if past_deadline:
            self._gap(epoch, global_step, snapshot, WorkerLostError.__name__)
            return
        newer = self._newer_published(global_step)
        if newer is not None:  # newer weights were published and not submitted: score those instead
            self._gap(epoch, global_step, snapshot, WorkerLostError.__name__)
            self._resend(newer["epoch"] if newer["epoch"] is not None else epoch, newer["step"], newer)
            return
        if self._covered_later(snapshot) \
                or self._resends.get(snapshot["version"], 0) >= self._max_resends:
            self._gap(epoch, global_step, snapshot, WorkerLostError.__name__)
            return
        self._resends[snapshot["version"]] = self._resends.get(snapshot["version"], 0) + 1
        self._resend(epoch, global_step, snapshot)

    def _covered_later(self, snapshot: Snapshot) -> bool:
        """True when an eval of newer weights is in flight or waiting, so resending these would be stale."""
        if self._waiting:
            return True
        for _epoch, fut in self._pending:
            meta = self._submitted.get(id(fut))
            if meta is not None and meta[1]["version"] > snapshot["version"]:
                return True
        return False

    def _resend(self, epoch: int, global_step: Optional[int], snapshot: Snapshot) -> None:
        self._decisions.append((epoch, "resend"))
        self._try_dispatch(epoch, global_step, snapshot)

    def _gap(self, epoch: int, global_step: Optional[int], snapshot: Optional[Snapshot], reason: str) -> None:
        self._gaps.append({"epoch": epoch, "global_step": global_step, "reason": reason,
                           "snapshot_version": snapshot["version"] if snapshot is not None else None,
                           "step": snapshot["step"] if snapshot is not None else None})
        self._skip(epoch, global_step, reason)


def _remaining(deadline: Optional[float]) -> Optional[float]:
    """Seconds left until ``deadline`` (``time.monotonic``), never negative; None without a deadline."""
    return None if deadline is None else max(0.0, deadline - time.monotonic())


__all__ = ["AsyncEval", "BackpressureSaturatedError"]
