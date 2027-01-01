"""AsyncEval's persistent evaluator: ``model_factory`` builds the model once per worker, each eval loads its
snapshot into it, a snapshot that does not fit is refused, and an idle evaluator pulls the newest snapshot.

No wall-clock thresholds: the tests count factory calls and check the order of events.
"""
from __future__ import annotations

import gc
import os
import threading
from typing import Any

import pytest
import torch

from sakura.dispatch import InThreadDispatcher, ProcessDispatcher, ThreadDispatcher
from sakura.events import OnEpochEnd, OnTrainBegin, OnTrainEnd, OnTrainStepEnd
from sakura.runtime import SakuraRuntime
from sakura.services.async_eval import AsyncEval
from tests.services.test_async_eval_backpressure import _HoldingDispatcher

_BUILDS = 0  # factory calls in this process (a process worker has its own copy of this module)
_LOCK = threading.Lock()


def _factory() -> torch.nn.Module:
    global _BUILDS
    with _LOCK:
        _BUILDS += 1
    return torch.nn.Linear(4, 2)


def _model_at(value: float, out: int = 2) -> torch.nn.Module:
    m = torch.nn.Linear(4, out)
    with torch.no_grad():
        m.weight.fill_(value)
        m.bias.fill_(value)
    return m


def _eval(epoch: int, payload: Any, *, model: torch.nn.Module) -> dict[str, Any]:
    return {"w": float(model.weight[0, 0].detach()), "model_id": id(model), "thread": threading.get_ident(),
            "pid": os.getpid(), "builds": _BUILDS}


def _epoch_end(epoch: int, model: Any) -> OnEpochEnd:
    return OnEpochEnd(epoch=epoch, model=model, optimizer="o", global_step=10 * (epoch + 1), rank=0, world_size=1)


def _train_end() -> OnTrainEnd:
    return OnTrainEnd(model="m", history=[], rank=0, world_size=1)


def _scored(svc: AsyncEval) -> list[dict[str, Any]]:
    return [r for r in svc.history if not r.get("skipped")]


@pytest.fixture(autouse=True)
def _reset_builds():
    global _BUILDS
    _BUILDS = 0
    yield


def test_one_build_over_many_evals_and_each_eval_scores_its_own_snapshot():
    svc = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=InThreadDispatcher(), model_factory=_factory,
                    adaptive=False)
    for e in range(6):
        svc.on_epoch_end(_epoch_end(e, _model_at(float(e))))
    svc.on_train_end(_train_end())
    rows = _scored(svc)
    assert [r["w"] for r in rows] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert _BUILDS == 1
    assert len({r["model_id"] for r in rows}) == 1, "the model was rebuilt"


def test_one_build_per_thread_worker():
    disp = ThreadDispatcher(max_workers=2)
    try:
        # block: no request waits, so nothing is scored on the calling thread at train end
        svc = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=disp, model_factory=_factory,
                        adaptive=False, max_pending=2, on_backpressure="block")
        for e in range(8):
            svc.on_epoch_end(_epoch_end(e, _model_at(float(e))))
        svc.on_train_end(_train_end())
    finally:
        disp.shutdown()
    rows = _scored(svc)
    # two workers finish in either order: each eval scored its own epoch's snapshot
    assert sorted((r["epoch"], r["w"]) for r in rows) == [(e, float(e)) for e in range(8)]
    workers = {r["thread"] for r in rows}
    assert _BUILDS == len(workers) <= 2
    assert len({r["model_id"] for r in rows}) == len(workers)


def test_two_services_on_one_worker_keep_their_own_model():
    disp = InThreadDispatcher()
    a = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=disp, model_factory=_factory, adaptive=False)
    b = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=disp, model_factory=_factory, adaptive=False)
    for e in range(3):
        a.on_epoch_end(_epoch_end(e, _model_at(float(e))))
        b.on_epoch_end(_epoch_end(e, _model_at(float(10 + e))))
    a.on_train_end(_train_end())
    b.on_train_end(_train_end())
    assert [r["w"] for r in _scored(a)] == [0.0, 1.0, 2.0]
    assert [r["w"] for r in _scored(b)] == [10.0, 11.0, 12.0]
    assert _BUILDS == 2


def test_a_snapshot_that_does_not_fit_is_refused_and_the_next_one_is_scored():
    svc = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=InThreadDispatcher(), model_factory=_factory,
                    adaptive=False)
    svc.on_epoch_end(_epoch_end(0, _model_at(0.0)))
    svc.on_epoch_end(_epoch_end(1, _model_at(1.0, out=3)))       # wrong shapes
    svc.on_epoch_end(_epoch_end(2, {"other": torch.zeros(1)}))   # wrong keys
    svc.on_epoch_end(_epoch_end(3, _model_at(3.0)))
    svc.on_train_end(_train_end())
    assert [r["w"] for r in _scored(svc)] == [0.0, 3.0]
    refused = [r for r in svc.history if r.get("skipped")]
    assert [(r["epoch"], r["reason"]) for r in refused] == [(1, "snapshot_mismatch"), (2, "snapshot_mismatch")]
    assert "shape mismatch" in refused[0]["error"] and "weight" in refused[0]["error"]
    assert "missing keys: weight, bias" in refused[1]["error"] and "unexpected keys: other" in refused[1]["error"]
    assert _BUILDS == 1


def test_a_refused_snapshot_dispatches_no_result():
    rt = SakuraRuntime()
    svc = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=InThreadDispatcher(), model_factory=_factory,
                    adaptive=False)
    rt.install(svc)
    seen: list[Any] = []
    rt.dispatch = (lambda orig: (lambda ev: (seen.append(ev), orig(ev))[1]))(rt.dispatch)  # type: ignore[method-assign]
    svc.on_epoch_end(_epoch_end(0, _model_at(0.0, out=3)))
    svc.on_train_end(_train_end())
    assert [type(e).__name__ for e in seen] == []
    assert svc.history[0]["reason"] == "snapshot_mismatch"


def test_eval_fn_without_a_model_keyword_is_rejected():
    def no_model(epoch: int, payload: Any) -> dict[str, Any]:
        return {}

    with pytest.raises(ValueError, match="model"):
        AsyncEval(eval_fn=no_model, eval_payload=None, dispatcher=InThreadDispatcher(), model_factory=_factory)


def test_process_worker_builds_once_and_survives_a_bad_snapshot():
    disp = ProcessDispatcher()
    try:
        svc = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=disp, model_factory=_factory,
                        adaptive=False, max_pending=1, on_backpressure="block")
        svc.on_epoch_end(_epoch_end(0, _model_at(0.0)))
        svc.on_epoch_end(_epoch_end(1, _model_at(1.0, out=3)))
        for e in range(2, 5):
            svc.on_epoch_end(_epoch_end(e, _model_at(float(e))))
        svc.on_train_end(_train_end())
    finally:
        disp.shutdown()
    rows = _scored(svc)
    assert [r["w"] for r in rows] == [0.0, 2.0, 3.0, 4.0]
    assert {r["pid"] for r in rows} != {os.getpid()} and len({r["pid"] for r in rows}) == 1
    assert [r["builds"] for r in rows] == [1, 1, 1, 1], "the worker rebuilt the model"
    assert [(r["epoch"], r["reason"]) for r in svc.history if r.get("skipped")] == [(1, "snapshot_mismatch")]
    assert _BUILDS == 0, "the model was built in the training process"


# ----- pull latest ---------------------------------------------------------------------------------------------

def _score_step(epoch: int, payload: Any, snapshot: Any = None) -> dict[str, Any]:
    return {"scored_step": snapshot["step"]}


def _step_run(policy: str) -> tuple[AsyncEval, _HoldingDispatcher]:
    rt = SakuraRuntime()
    disp = _HoldingDispatcher()
    svc = AsyncEval(eval_fn=_score_step, eval_payload=None, dispatcher=disp, every_steps=10, max_pending=1,
                    on_backpressure=policy)  # type: ignore[arg-type]
    rt.install(svc)
    model = {"w": 0}
    rt.dispatch(OnTrainBegin(model=model, optimizer="o", train_loader=None, rank=0, world_size=1))
    rt.dispatch(OnTrainStepEnd(step=10, global_step=10, rank=0, world_size=1))  # eval of step 10 starts
    rt.dispatch(OnTrainStepEnd(step=20, global_step=20, rank=0, world_size=1))  # step 20 waits: the slot is busy
    rt.snapshot({"w": 25}, step=25, epoch=0)  # another service publishes newer weights
    disp.release(0)  # the evaluator goes idle
    rt.dispatch(OnTrainStepEnd(step=26, global_step=26, rank=0, world_size=1))  # a poll point
    disp.release_all()
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    return svc, disp


def test_idle_evaluator_pulls_the_newest_published_snapshot_not_the_waiting_one():
    svc, disp = _step_run("latest")
    assert [r["scored_step"] for r in _scored(svc)] == [10, 25]
    assert [r["global_step"] for r in _scored(svc)] == [10, 25]
    assert [(r["global_step"], r["reason"]) for r in svc.history if r.get("skipped")] == [(20, "superseded")]
    assert len(disp.futures) == 2


def test_queue_scores_its_waiting_request_in_order_instead_of_pulling():
    svc, _disp = _step_run("queue")
    assert [r["scored_step"] for r in _scored(svc)] == [10, 20]
    assert [r for r in svc.history if r.get("skipped")] == []


# ----- worker slot bounding & eviction ------------------------------------------------------------------------


def test_worker_slots_bounded_lru_caps_multi_run_sweeps():
    from sakura.services import async_eval as ae_mod

    disp = InThreadDispatcher()
    services = [
        AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=disp, model_factory=_factory, adaptive=False)
        for _ in range(ae_mod._MAX_WORKER_SLOTS + 6)
    ]
    try:
        for idx, svc in enumerate(services):
            svc.on_epoch_end(_epoch_end(0, _model_at(float(idx))))
            svc.on_train_end(_train_end())
        slots = getattr(ae_mod._WORKER_SLOTS, "slots", {})
        assert len(slots) <= ae_mod._MAX_WORKER_SLOTS
        # Most recent service stays warm (no rebuild); oldest service was evicted.
        assert services[-1]._evaluator is not None
        assert services[0]._evaluator is not None
        assert services[-1]._evaluator.token in slots
        assert services[0]._evaluator.token not in slots
        builds_before = _BUILDS
        services[-1].on_epoch_end(_epoch_end(1, _model_at(99.0)))
        services[-1].on_train_end(_train_end())
        assert _BUILDS == builds_before, "recent slot should stay warm in LRU"
    finally:
        for svc in services:
            svc.close()


def test_close_context_manager_runtime_shutdown_and_gc_evict_worker_slots():
    from sakura.services import async_eval as ae_mod

    # 1. Explicit close() evicts across worker threads (ThreadDispatcher).
    disp = ThreadDispatcher(max_workers=1)
    try:
        svc = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=disp, model_factory=_factory,
                        adaptive=False, max_pending=1, on_backpressure="block")
        svc.on_epoch_end(_epoch_end(0, _model_at(1.0)))
        svc.on_train_end(_train_end())
        assert svc._evaluator is not None
        tok = svc._evaluator.token
        worker_has = disp.submit(lambda t: t in getattr(ae_mod._WORKER_SLOTS, "slots", {}), tok).result().value
        assert worker_has is True
        svc.close()
        worker_has_after = disp.submit(lambda t: t in getattr(ae_mod._WORKER_SLOTS, "slots", {}), tok).result().value
        assert worker_has_after is False
    finally:
        disp.shutdown()

    # 2. Context manager __exit__ evicts on the in-thread worker.
    in_disp = InThreadDispatcher()
    with AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=in_disp, model_factory=_factory,
                   adaptive=False) as ctx_svc:
        ctx_svc.on_epoch_end(_epoch_end(0, _model_at(2.0)))
        ctx_svc.on_train_end(_train_end())
        assert ctx_svc._evaluator is not None
        ctx_tok = ctx_svc._evaluator.token
        assert ctx_tok in getattr(ae_mod._WORKER_SLOTS, "slots", {})
    assert ctx_tok not in getattr(ae_mod._WORKER_SLOTS, "slots", {})

    # 3. Runtime shutdown evicts installed AsyncEval's slot.
    with SakuraRuntime() as rt:
        rt_svc = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=in_disp, model_factory=_factory,
                           adaptive=False)
        rt.install(rt_svc)
        rt_svc.on_epoch_end(_epoch_end(0, _model_at(3.0)))
        rt_svc.on_train_end(_train_end())
        assert rt_svc._evaluator is not None
        rt_tok = rt_svc._evaluator.token
        assert rt_tok in getattr(ae_mod._WORKER_SLOTS, "slots", {})
    assert rt_tok not in getattr(ae_mod._WORKER_SLOTS, "slots", {})

    # 4. Garbage collection evicts via weakref.finalize when close() wasn't called.
    gc_svc = AsyncEval(eval_fn=_eval, eval_payload=None, dispatcher=in_disp, model_factory=_factory, adaptive=False)
    gc_svc.on_epoch_end(_epoch_end(0, _model_at(4.0)))
    gc_svc.on_train_end(_train_end())
    assert gc_svc._evaluator is not None
    gc_tok = gc_svc._evaluator.token
    assert gc_tok in getattr(ae_mod._WORKER_SLOTS, "slots", {})
    del gc_svc
    gc.collect()
    assert gc_tok not in getattr(ae_mod._WORKER_SLOTS, "slots", {})
