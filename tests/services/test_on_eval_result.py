"""AsyncEval publishes every scored result as an OnEvalResult event, tagged with the global step."""
from __future__ import annotations

import threading
from typing import Any, Optional

import pytest

torch = pytest.importorskip("torch")

from sakura.dispatch.base import Dispatcher, Future, Result  # noqa: E402
from sakura.dispatch.in_thread import InThreadDispatcher  # noqa: E402
from sakura.events import OnEpochEnd, OnEvalResult, OnTrainEnd, OnTrainStepEnd  # noqa: E402
from sakura.runtime import SakuraRuntime  # noqa: E402
from sakura.service import BaseService  # noqa: E402
from sakura.services.async_eval import AsyncEval  # noqa: E402


class _Results(BaseService):
    name = "results"
    priority = 10

    def __init__(self):
        super().__init__()
        self.seen: list[OnEvalResult] = []
        self.errors: list[Any] = []

    def on_eval_result(self, event):
        self.seen.append(event)

    def on_error(self, event):
        self.errors.append(event)


class _HeldFuture(Future):
    def __init__(self, value: Any) -> None:
        self._value, self._event = value, threading.Event()

    def release(self) -> None:
        self._event.set()

    def result(self, timeout: Optional[float] = None) -> Result:
        self._event.wait(timeout)
        return Result(value=self._value)

    def done(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> bool:
        return False


class _Holding(Dispatcher):
    def __init__(self) -> None:
        self.futures: list[_HeldFuture] = []

    def submit(self, callable, *args, timeout_ms=None, **kwargs):  # noqa: A002
        fut = _HeldFuture(callable(*args, **kwargs))
        self.futures.append(fut)
        return fut


def _loss(epoch: int, payload: Any) -> dict[str, Any]:
    return {"val_loss": 1.0 / (epoch + 1)}


def _epoch_end(epoch: int, global_step: Optional[int], model: Any = None) -> OnEpochEnd:
    return OnEpochEnd(epoch=epoch, model=model if model is not None else torch.nn.Linear(2, 1), optimizer=None,
                      metrics={}, global_step=global_step, rank=0, world_size=1)


def _step_end(global_step: int) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=0, world_size=1)


def _train_end() -> OnTrainEnd:
    return OnTrainEnd(model=None, history=[], rank=0, world_size=1)


def test_on_eval_result_fields_and_export():
    import sakura
    import sakura.events

    evt = OnEvalResult(snapshot_version=3, step=120, epoch=2, metrics={"val_loss": 0.4}, eval_latency_s=1.5,
                       rank=0, world_size=1)
    assert (evt.snapshot_version, evt.step, evt.epoch, evt.metrics, evt.eval_latency_s) == \
        (3, 120, 2, {"val_loss": 0.4}, 1.5)
    assert OnEvalResult.name() == "on_eval_result"
    assert sakura.OnEvalResult is OnEvalResult and "OnEvalResult" in sakura.events.__all__


def test_a_ready_result_is_dispatched_at_the_next_step_end():
    rt = SakuraRuntime()
    rec = _Results()
    ev = AsyncEval(eval_fn=_loss, eval_payload=None, dispatcher=InThreadDispatcher(), adaptive=False)
    rt.install(ev)
    rt.install(rec)
    rt.dispatch(_epoch_end(0, global_step=5))
    assert rec.seen == []  # ready already, but only collected at a poll point
    rt.dispatch(_step_end(6))
    assert len(rec.seen) == 1
    got = rec.seen[0]
    assert (got.snapshot_version, got.step, got.epoch, got.metrics) == (1, 5, 0, {"val_loss": 1.0})
    assert got.eval_latency_s >= 0.0
    rt.dispatch(_train_end())
    assert len(rec.seen) == 1  # one event per scored result
    assert ev.history == [{"val_loss": 1.0, "epoch": 0, "global_step": 5}]


def test_results_are_dispatched_at_epoch_end_and_train_end_and_skipped_evals_dispatch_none():
    disp = _Holding()
    rt = SakuraRuntime()
    rec = _Results()
    ev = AsyncEval(eval_fn=_loss, eval_payload=None, dispatcher=disp, adaptive=False, max_pending=1)
    rt.install(ev)
    rt.install(rec)
    for epoch in range(3):  # epochs 1 and 2 find the one slot busy: skipped
        rt.dispatch(_epoch_end(epoch, global_step=10 * (epoch + 1)))
    disp.futures[0].release()
    rt.dispatch(_epoch_end(3, global_step=40))  # epoch end polls: epoch 0's result, then epoch 3 is submitted
    assert [e.epoch for e in rec.seen] == [0]
    disp.futures[1].release()
    rt.dispatch(_train_end())
    assert [(e.epoch, e.step, e.snapshot_version) for e in rec.seen] == [(0, 10, 1), (3, 40, 2)]
    skipped = [h for h in ev.history if h.get("skipped")]
    assert [(h["epoch"], h["global_step"]) for h in skipped] == [(1, 20), (2, 30)]
    assert all("global_step" in h for h in ev.history)


def test_a_synchronous_eval_is_published_too_without_a_snapshot():
    rt = SakuraRuntime()
    rec = _Results()
    ev = AsyncEval(eval_fn=_loss, eval_payload=None, dispatcher=InThreadDispatcher(),
                   sync_eval_fn=lambda model, loader: {"val_loss": 0.5}, adaptive=True, calibration_epochs=5)
    rt.install(ev)
    rt.install(rec)
    rt.dispatch(_epoch_end(0, global_step=7))
    assert ev.mode == "sync" and len(rec.seen) == 1
    got = rec.seen[0]
    assert (got.snapshot_version, got.step, got.epoch, got.metrics) == (None, 7, 0, {"val_loss": 0.5})
    assert ev.history[0]["global_step"] == 7


def test_a_service_that_raises_on_an_eval_result_does_not_stop_training():
    from sakura.bench.__main__ import _make_async_eval
    from sakura.bench.harness import SakuraRunner, Workload

    class _Raises(BaseService):
        name = "raises"
        priority = 20

        def on_eval_result(self, event):
            raise RuntimeError("controller bug")

    def make_loader():
        torch.manual_seed(0)
        ds = torch.utils.data.TensorDataset(torch.randn(32, 8), torch.randint(0, 4, (32,)))
        return torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)

    wl = Workload(name="raising-controller", tier="smoke",
                  make_model=lambda: torch.nn.Linear(8, 4), make_train_loader=make_loader,
                  make_val_loader=make_loader,
                  eval_fn=lambda m, loader: {"val_loss": 1.0}, epochs=3)
    ev = _make_async_eval("in_thread", wl)
    rec = _Results()
    report = SakuraRunner(framework="pytorch-ddp", services=[rec, _Raises(), ev], warmup_steps=0).run(wl)
    assert [h["epoch"] for h in ev.history] == [0, 1, 2]  # every epoch trained and scored
    assert len(rec.seen) == 3
    assert len(rec.errors) == 3 and all(e.context == {"service": "raises", "event": "OnEvalResult"}
                                        for e in rec.errors)
    assert report.final_metrics
