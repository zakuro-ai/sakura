"""Weight snapshots: SakuraRuntime.snapshot() copies on publish, and each async eval scores the snapshot of the
epoch it was submitted for (not the weights the model holds when the eval starts)."""
from __future__ import annotations

from typing import Any, Optional

import pytest

torch = pytest.importorskip("torch")

from sakura.dispatch.base import Dispatcher, Future, Result  # noqa: E402
from sakura.dispatch.in_thread import InThreadDispatcher  # noqa: E402
from sakura.events import OnEpochBegin, OnEpochEnd, OnTrainEnd, OnTrainStepEnd  # noqa: E402
from sakura.runtime import SakuraRuntime  # noqa: E402
from sakura.services.async_eval import AsyncEval  # noqa: E402
from sakura.snapshot import SnapshotRef  # noqa: E402


def _bn_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))


def _epoch_end(epoch: int, model: Any, global_step: Optional[int] = None) -> OnEpochEnd:
    return OnEpochEnd(epoch=epoch, model=model, optimizer=None, metrics={}, global_step=global_step,
                      rank=0, world_size=1)


def _train_end() -> OnTrainEnd:
    return OnTrainEnd(model=None, history=[], rank=0, world_size=1)


class _DeferredFuture(Future):
    """Runs the submitted work only when its result is first asked for: an eval queued behind others."""

    def __init__(self, fn, args, kwargs) -> None:
        self._work = (fn, args, kwargs)
        self._value: Any = None
        self._ran = False

    def result(self, timeout: Optional[float] = None) -> Result:
        if not self._ran:
            fn, args, kwargs = self._work
            self._value, self._ran = fn(*args, **kwargs), True
        return Result(value=self._value)

    def done(self) -> bool:
        return self._ran

    def cancel(self) -> bool:
        return False


class _DeferredDispatcher(Dispatcher):
    def submit(self, callable, *args, timeout_ms=None, **kwargs):  # noqa: A002
        return _DeferredFuture(callable, args, kwargs)


# ----------------------------------------------------------------------------- runtime.snapshot()

def test_snapshot_copies_parameters_and_buffers_on_publish():
    model = _bn_model()
    model.train()
    model(torch.randn(8, 3))  # moves the BatchNorm running statistics
    rt = SakuraRuntime()
    ref = rt.snapshot(model)
    snap = rt.snapshot_state(ref)
    assert isinstance(ref, SnapshotRef) and ref.version == 1
    assert set(snap["state_dict"]) == set(model.state_dict())  # running_mean, running_var, num_batches_tracked
    before = {k: v.clone() for k, v in snap["state_dict"].items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    model(torch.randn(8, 3))
    # Later training changes nothing in the published copy.
    assert all(torch.equal(before[k], v) for k, v in snap["state_dict"].items())
    assert snap["ema"] is None


def test_snapshot_versions_steps_epochs_and_ema():
    rt = SakuraRuntime()
    rt.dispatch(OnEpochBegin(epoch=2, rank=0, world_size=1))
    rt.dispatch(OnTrainStepEnd(step=0, global_step=41, rank=0, world_size=1))
    model, ema = _bn_model(), _bn_model()
    first = rt.snapshot(model, ema=ema)
    second = rt.snapshot(model, step=7, epoch=9)
    assert first == SnapshotRef(version=1, step=41, epoch=2)
    assert second == SnapshotRef(version=2, step=7, epoch=9)
    assert rt.latest_snapshot == second
    assert rt.snapshot_state(first) is None  # the runtime keeps the latest; submitters hold their own
    assert set(rt.snapshot_state(2)["state_dict"]) == set(model.state_dict())
    assert rt.snapshot_state(second)["ema"] is None
    # first's copy is gone from the runtime, but it carried the EMA weights when it was published:
    rt.snapshot(model, ema=ema.state_dict())
    assert set(rt.snapshot_state(3)["ema"]) == set(ema.state_dict())


def test_snapshot_of_a_ddp_style_wrapper_has_the_plain_module_keys():
    class DistributedDataParallel(torch.nn.Module):  # same name as torch's wrapper
        def __init__(self, module):
            super().__init__()
            self.module = module

    model = _bn_model()
    snap = SakuraRuntime().snapshot_for(DistributedDataParallel(model), epoch=0, step=None)
    assert set(snap["state_dict"]) == set(model.state_dict())


# --------------------------------------------------------------------------------- AsyncEval

def _weights_eval(epoch: int, payload: Any, snapshot: Any = None) -> dict[str, Any]:
    return {"w": float(snapshot["state_dict"]["0.weight"].sum()), "version": snapshot["version"],
            "static": payload}


def test_async_eval_scores_the_snapshot_published_for_its_epoch():
    model = _bn_model()
    rt = SakuraRuntime()
    ev = AsyncEval(eval_fn=_weights_eval, eval_payload="static", dispatcher=_DeferredDispatcher(),
                   adaptive=False, max_pending=3)
    rt.install(ev)
    expected = []
    for epoch in range(3):
        with torch.no_grad():
            model[0].weight.add_(1.0)  # an epoch of "training"
        rt.dispatch(OnEpochBegin(epoch=epoch, rank=0, world_size=1))
        ref = rt.snapshot(model)  # the loop publishes; AsyncEval submits that copy
        expected.append((float(model[0].weight.detach().sum()), ref.version))
        rt.dispatch(_epoch_end(epoch, model))
    rt.dispatch(_train_end())  # the queued evals only run now, after all three epochs
    got = [(h["w"], h["version"]) for h in ev.history]
    assert got == expected and len({w for w, _ in got}) == 3
    assert all(h["static"] == "static" for h in ev.history)


def test_async_eval_publishes_a_snapshot_when_the_loop_did_not():
    model = _bn_model()
    rt = SakuraRuntime()
    ev = AsyncEval(eval_fn=_weights_eval, eval_payload=None, dispatcher=_DeferredDispatcher(),
                   adaptive=False, max_pending=3)
    rt.install(ev)
    for epoch in range(2):
        with torch.no_grad():
            model[0].weight.add_(1.0)
        rt.dispatch(_epoch_end(epoch, model, global_step=10 * (epoch + 1)))
        assert rt.latest_snapshot == SnapshotRef(version=epoch + 1, step=10 * (epoch + 1), epoch=epoch)
    rt.dispatch(_train_end())
    assert [h["version"] for h in ev.history] == [1, 2]
    assert ev.history[0]["w"] != ev.history[1]["w"]


def test_a_legacy_eval_fn_still_gets_its_static_payload():
    seen = []

    def legacy(epoch, payload):
        seen.append((epoch, payload))
        return {"val_loss": 1.0}

    ev = AsyncEval(eval_fn=legacy, eval_payload={"static": True}, dispatcher=InThreadDispatcher(),
                   adaptive=False)
    ev.on_epoch_end(_epoch_end(0, _bn_model()))
    ev.on_train_end(_train_end())
    assert seen == [(0, {"static": True})]
    assert ev.history == [{"val_loss": 1.0, "epoch": 0, "global_step": None}]


def _sum_of_weights(epoch, payload, snapshot=None):
    return {"w": float(snapshot["state_dict"]["0.weight"].sum()), "epoch": epoch}


def test_the_snapshot_reaches_a_process_worker():
    from sakura.dispatch import ProcessDispatcher

    model = _bn_model()
    d = ProcessDispatcher()
    try:
        d.wait_ready(120)
        rt = SakuraRuntime()
        ev = AsyncEval(eval_fn=_sum_of_weights, eval_payload=None, dispatcher=d, adaptive=False, max_pending=2)
        rt.install(ev)
        expected = []
        for epoch in range(2):
            with torch.no_grad():
                model[0].weight.add_(1.0)
            expected.append(float(model[0].weight.detach().sum()))
            rt.dispatch(_epoch_end(epoch, model))
        rt.dispatch(_train_end())
    finally:
        d.shutdown(timeout_s=10)
    assert [round(h["w"], 5) for h in ev.history] == [round(w, 5) for w in expected]


# ------------------------------------------------------------- the bench: queued evals, Phase 0 mislabelling

def test_three_queued_bench_evals_score_three_weight_versions():
    """The CLI's async_eval, forced async with three evals queued until train end. The bench used to read one
    shared weights dict when an eval STARTED, so all three scored the last epoch's weights; each now scores its
    own epoch's snapshot, and matches a recompute on that epoch's weights."""
    from sakura.bench.__main__ import _make_async_eval
    from sakura.bench.harness import SakuraRunner, Workload
    from sakura.service import BaseService

    def make_loader():
        torch.manual_seed(0)
        ds = torch.utils.data.TensorDataset(torch.randn(64, 8), torch.randint(0, 4, (64,)))
        return torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)

    wl = Workload(name="queued-evals", tier="smoke",
                  make_model=lambda: torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(),
                                                         torch.nn.Linear(16, 4)),
                  make_train_loader=make_loader, make_val_loader=make_loader,
                  eval_fn=lambda m, loader: {}, epochs=4)
    ev = _make_async_eval("in_thread", wl)
    ev._dispatcher = _DeferredDispatcher()
    ev._mode, ev._max_pending = "async", 3

    weights: dict[int, dict] = {}

    class _Keep(BaseService):  # what the model held at each epoch end
        name = "keep"
        priority = 10

        def on_epoch_end(self, event):
            weights[event.epoch] = {k: v.detach().clone() for k, v in event.model.state_dict().items()}

    SakuraRunner(framework="pytorch-ddp", services=[_Keep(), ev], warmup_steps=0).run(wl)
    async_scored = {h["epoch"]: h["val_loss"] for h in ev.history if h["epoch"] < 3}
    assert sorted(async_scored) == [0, 1, 2]
    assert len(set(async_scored.values())) == 3
    for epoch, val_loss in async_scored.items():
        recomputed = ev._eval_fn(epoch, None, snapshot={"state_dict": weights[epoch]})["val_loss"]
        assert val_loss == pytest.approx(recomputed, abs=1e-6)
