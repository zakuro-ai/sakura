"""AsyncCheckpoint(every="best", source="async_eval"): the best checkpoint follows AsyncEval's results and holds the
weights that were scored, not the weights the model has when the result arrives."""
from __future__ import annotations

import os
import threading
from typing import Any, Optional

import pytest

torch = pytest.importorskip("torch")

from sakura.dispatch.base import Dispatcher, Future, Result  # noqa: E402
from sakura.dispatch.in_thread import InThreadDispatcher  # noqa: E402
from sakura.events import OnEpochEnd, OnEvalResult, OnTrainBegin, OnTrainEnd  # noqa: E402
from sakura.runtime import SakuraRuntime  # noqa: E402
from sakura.services.async_checkpoint import AsyncCheckpoint  # noqa: E402
from sakura.services.async_eval import AsyncEval  # noqa: E402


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
    """Runs the eval at submit but holds its result until released: the results arrive epochs later."""

    def __init__(self) -> None:
        self.futures: list[_HeldFuture] = []

    def submit(self, callable, *args, timeout_ms=None, **kwargs):  # noqa: A002
        fut = _HeldFuture(callable(*args, **kwargs))
        self.futures.append(fut)
        return fut

    def release_all(self) -> None:
        for f in self.futures:
            f.release()


LOSSES = {0: 0.9, 1: 1.2, 2: 0.5, 3: 0.7}  # improves at epochs 0 and 2


def _loss_of_epoch(epoch: int, payload: Any, snapshot: Any = None) -> dict[str, Any]:
    return {"val_loss": LOSSES[epoch]}


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Linear(3, 2)


class _Writes:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, state: Any, path: str) -> dict[str, Any]:
        self.calls.append((os.path.basename(path), {k: v.clone() for k, v in state.items()}))
        return {"path": path}


def _train(rt: SakuraRuntime, model: torch.nn.Module, epochs: int) -> dict[int, dict]:
    """Each epoch moves the weights; returns what the model held at each epoch end."""
    held = {}
    rt.dispatch(OnTrainBegin(model=model, optimizer=None, train_loader=None, rank=0, world_size=1))
    for epoch in range(epochs):
        with torch.no_grad():
            model.weight.add_(1.0)
        held[epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        rt.dispatch(OnEpochEnd(epoch=epoch, model=model, optimizer=None, metrics={}, global_step=epoch + 1,
                               rank=0, world_size=1))
    return held


def _setup(tmp_path, *, eval_pending: int, ckpt_pending: int, dispatcher: Optional[Dispatcher] = None):
    writes = _Writes()
    ckpt = AsyncCheckpoint(dir=str(tmp_path), dispatcher=InThreadDispatcher(), writer=writes, every="best",
                           metric="val_loss", source="async_eval", max_pending=ckpt_pending)
    disp = dispatcher if dispatcher is not None else _Holding()
    ev = AsyncEval(eval_fn=_loss_of_epoch, eval_payload=None, dispatcher=disp, adaptive=False,
                   max_pending=eval_pending)
    rt = SakuraRuntime()
    rt.install(ev)
    rt.install(ckpt)
    return rt, ckpt, ev, disp, writes


def test_the_best_checkpoint_is_the_snapshot_that_was_scored(tmp_path):
    rt, ckpt, ev, disp, writes = _setup(tmp_path, eval_pending=4, ckpt_pending=4)
    model = _model()
    held = _train(rt, model, 4)
    # No result has arrived yet: the four snapshots are pinned, nothing is written.
    assert sorted(ckpt._pins) == [1, 2, 3, 4] and writes.calls == []
    disp.release_all()
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    # Written on improvement only (epochs 0 and 2), each with ITS epoch's weights, not the final ones.
    assert [name for name, _ in writes.calls] == ["epoch_0000.pt", "epoch_0002.pt"]
    for (name, state), epoch in zip(writes.calls, (0, 2)):
        assert all(torch.equal(state[k], held[epoch][k]) for k in state)
    assert not torch.equal(writes.calls[1][1]["weight"], model.weight.detach())
    assert ckpt.best == {"epoch": 2, "metric": 0.5, "path": os.path.join(str(tmp_path), "epoch_0002.pt"),
                         "snapshot_version": 3, "step": 3}
    assert ckpt._pins == {}  # every pin released


def test_pins_over_the_cap_are_released_and_recorded(tmp_path):
    rt, ckpt, ev, disp, writes = _setup(tmp_path, eval_pending=4, ckpt_pending=2)
    model = _model()
    _train(rt, model, 4)
    released = [h for h in ckpt.history if h.get("reason") == "pin_cap"]
    assert [(h["epoch"], h["snapshot_version"]) for h in released] == [(0, 1), (1, 2)]
    assert sorted(ckpt._pins) == [3, 4]
    disp.release_all()
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    # Epochs 0 and 1 would be the best so far, but their snapshots were released: nothing is written for them
    # and the best stays unset, so epoch 2 (pinned) is written.
    lost = [h for h in ckpt.history if h.get("reason") == "snapshot_released"]
    assert [(h["epoch"], h["snapshot_version"]) for h in lost] == [(0, 1), (1, 2)]
    assert [name for name, _ in writes.calls] == ["epoch_0002.pt"]
    assert ckpt._pins == {}


def test_a_synchronous_result_writes_the_live_weights(tmp_path):
    writes = _Writes()
    ckpt = AsyncCheckpoint(dir=str(tmp_path), dispatcher=InThreadDispatcher(), writer=writes, every="best",
                           metric="val_loss", source="async_eval")
    rt = SakuraRuntime()
    rt.install(ckpt)
    model = _model()
    rt.dispatch(OnTrainBegin(model=model, optimizer=None, train_loader=None, rank=0, world_size=1))
    rt.dispatch(OnEvalResult(snapshot_version=None, step=4, epoch=1, metrics={"val_loss": 0.3}, rank=0,
                             world_size=1))
    assert [name for name, _ in writes.calls] == ["epoch_0001.pt"]
    assert torch.equal(writes.calls[0][1]["weight"], model.weight.detach())
    assert ckpt.best["snapshot_version"] is None and ckpt.best["step"] == 4


class _WritesInFlight(Dispatcher):
    """A write is never reported done while training runs (a slow disk); its result is there when asked for."""

    def __init__(self) -> None:
        self.futures: list[Future] = []

    def submit(self, callable, *args, timeout_ms=None, **kwargs):  # noqa: A002
        value = callable(*args, **kwargs)

        class _Slow(Future):
            def result(self, timeout: Optional[float] = None) -> Result:
                return Result(value=value)

            def done(self) -> bool:
                return False

            def cancel(self) -> bool:
                return False

        self.futures.append(_Slow())
        return self.futures[-1]


def test_best_writes_from_async_eval_are_never_skipped_for_backpressure(tmp_path):
    held_writes = _WritesInFlight()
    ckpt = AsyncCheckpoint(dir=str(tmp_path), dispatcher=held_writes, writer=_Writes(), every="best",
                           metric="val_loss", source="async_eval", max_pending=4)
    ev = AsyncEval(eval_fn=_loss_of_epoch, eval_payload=None, dispatcher=InThreadDispatcher(), adaptive=False)
    rt = SakuraRuntime()
    rt.install(ev)
    rt.install(ckpt)
    model = _model()
    _train(rt, model, 3)
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    assert len(held_writes.futures) == 2  # epochs 0 and 2, the second while the first was still in flight
    assert not [h for h in ckpt.history if h.get("reason") == "backpressure"]


def test_without_source_the_best_follows_epoch_end_metrics_only(tmp_path):
    writes = _Writes()
    ckpt = AsyncCheckpoint(dir=str(tmp_path), dispatcher=InThreadDispatcher(), writer=writes, every="best",
                           metric="val_loss", state_provider=lambda: {"w": torch.zeros(1)})
    ev = AsyncEval(eval_fn=_loss_of_epoch, eval_payload=None, dispatcher=InThreadDispatcher(), adaptive=False)
    rt = SakuraRuntime()
    rt.install(ev)
    rt.install(ckpt)
    model = _model()
    _train(rt, model, 3)  # the epoch-end metrics are empty: nothing to compare
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    assert writes.calls == [] and ckpt.best is None and ckpt.wants_snapshot() is False


def test_source_is_checked():
    with pytest.raises(ValueError, match="every='best'"):
        AsyncCheckpoint(dir="/tmp/x-unused", dispatcher=InThreadDispatcher(), source="async_eval")
    with pytest.raises(ValueError, match="source must be"):
        AsyncCheckpoint(dir="/tmp/x-unused", dispatcher=InThreadDispatcher(), every="best", metric="m",
                        source="eval")  # type: ignore[arg-type]


def test_the_bench_factory_takes_best_from_async_eval(tmp_path):
    import shutil

    from sakura.bench.__main__ import _make_async_checkpoint, _make_async_eval
    from sakura.bench.harness import SakuraRunner, Workload

    def make_loader():
        torch.manual_seed(0)
        ds = torch.utils.data.TensorDataset(torch.randn(32, 8), torch.randint(0, 4, (32,)))
        return torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)

    wl = Workload(name="best-from-eval", tier="smoke", make_model=lambda: torch.nn.Linear(8, 4),
                  make_train_loader=make_loader, make_val_loader=make_loader,
                  eval_fn=lambda m, loader: {"val_loss": 1.0}, epochs=3)
    sync = _make_async_checkpoint("in_thread,best-sync", wl)
    best = _make_async_checkpoint("in_thread,best", wl)
    try:
        assert (sync._every, sync._source, best._every, best._source) == ("best", None, "best", "async_eval")
        with pytest.raises(ValueError):
            _make_async_checkpoint("thread,best,best-sync", wl)
        ev = _make_async_eval("in_thread", wl)
        SakuraRunner(framework="pytorch-ddp", services=[ev, best], warmup_steps=0).run(wl)
        assert best.best is not None and best.best["epoch"] in (0, 1, 2)
        m = wl.make_model()
        m.load_state_dict(torch.load(best.best["path"], map_location="cpu", weights_only=True))
    finally:
        shutil.rmtree(sync._bench_out_dir, ignore_errors=True)
        shutil.rmtree(best._bench_out_dir, ignore_errors=True)
