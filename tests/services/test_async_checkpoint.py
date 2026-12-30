"""AsyncCheckpoint: dispatches state-dict writes at configured triggers."""
from __future__ import annotations

import pytest

from sakura.dispatch.in_thread import InThreadDispatcher
from sakura.events import OnEpochEnd, OnTrainEnd
from sakura.runtime import SakuraRuntime
from sakura.services.async_checkpoint import AsyncCheckpoint


def _capture_write(state, path):
    """Toy 'writer' that returns where it would have written."""
    return {"path": str(path), "state_keys": sorted(state.keys()) if isinstance(state, dict) else None}


class TestAsyncCheckpoint:
    def test_writes_every_epoch(self, tmp_path):
        dispatcher = InThreadDispatcher()
        state_provider = lambda: {"weights": [1, 2, 3]}
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            every="epoch",
            dispatcher=dispatcher,
            writer=_capture_write,
            state_provider=state_provider,
        )
        rt = SakuraRuntime()
        rt.install(svc)
        rt.dispatch(OnEpochEnd(epoch=0, model="m", optimizer="o", metrics={},
                                rank=0, world_size=1))
        rt.dispatch(OnEpochEnd(epoch=1, model="m", optimizer="o", metrics={},
                                rank=0, world_size=1))
        rt.dispatch(OnTrainEnd(model="m", history=[], rank=0, world_size=1))
        assert len(svc.history) == 2
        assert svc.history[0]["state_keys"] == ["weights"]

    def test_writes_every_n(self, tmp_path):
        dispatcher = InThreadDispatcher()
        state_provider = lambda: {"weights": []}
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            every=2,
            dispatcher=dispatcher,
            writer=_capture_write,
            state_provider=state_provider,
        )
        rt = SakuraRuntime()
        rt.install(svc)
        for e in range(5):
            rt.dispatch(OnEpochEnd(epoch=e, model="m", optimizer="o", metrics={},
                                    rank=0, world_size=1))
        rt.dispatch(OnTrainEnd(model="m", history=[], rank=0, world_size=1))
        assert len(svc.history) == 3  # epochs 0, 2, 4

    def test_writes_only_when_metric_improves(self, tmp_path):
        """`every='best'` writes when the named metric improves (mode='min')."""
        dispatcher = InThreadDispatcher()
        state_provider = lambda: {"w": []}
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            every="best",
            metric="val_loss",
            mode="min",
            dispatcher=dispatcher,
            writer=_capture_write,
            state_provider=state_provider,
        )
        rt = SakuraRuntime()
        rt.install(svc)
        # Simulate metrics in events:
        for epoch, val_loss in [(0, 1.0), (1, 0.8), (2, 0.9), (3, 0.5)]:
            rt.dispatch(OnEpochEnd(epoch=epoch, model="m", optimizer="o",
                                    metrics={"val_loss": val_loss},
                                    rank=0, world_size=1))
        rt.dispatch(OnTrainEnd(model="m", history=[], rank=0, world_size=1))
        # Best at epochs 0, 1, 3 (each is a new minimum).
        assert len(svc.history) == 3

    def test_priority_is_85(self, tmp_path):
        dispatcher = InThreadDispatcher()
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=dispatcher,
            writer=_capture_write,
            state_provider=lambda: {},
        )
        assert svc.priority == 85
        assert svc.name == "async_checkpoint"

    def test_rank_nonzero_is_noop(self, tmp_path):
        dispatcher = InThreadDispatcher()
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=dispatcher,
            writer=_capture_write,
            state_provider=lambda: {"w": 0},
        )
        rt = SakuraRuntime()
        rt.install(svc)
        rt.dispatch(OnEpochEnd(epoch=0, model="m", optimizer="o", metrics={},
                                rank=2, world_size=4))
        assert svc.history == []


class TestKeepAndTimeCadence:
    def _svc(self, tmp_path, **kw):
        return AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=InThreadDispatcher(),
            state_provider=lambda: {"w": 1},
            **kw,
        )

    def _epoch_end(self, svc, epoch):
        svc.on_epoch_end(
            OnEpochEnd(epoch=epoch, model=None, optimizer=None, metrics={}, rank=0, world_size=1)
        )

    def test_keep_retains_only_newest(self, tmp_path):
        svc = self._svc(tmp_path, every="epoch", keep=2)
        for e in range(5):
            self._epoch_end(svc, e)
        svc.on_train_end(None)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["epoch_0003.pt", "epoch_0004.pt"]

    def test_keep_none_keeps_everything(self, tmp_path):
        svc = self._svc(tmp_path, every="epoch", keep=None)
        for e in range(4):
            self._epoch_end(svc, e)
        svc.on_train_end(None)
        assert len(list(tmp_path.iterdir())) == 4

    def test_failed_save_preserves_checkpoint_until_next_success(self, tmp_path):
        import torch

        state = {"step": 1}
        svc = AsyncCheckpoint(
            dir=str(tmp_path), dispatcher=InThreadDispatcher(),
            state_provider=lambda: state, keep=1,
        )
        self._epoch_end(svc, 1)
        state["callback"] = lambda: None  # torch.save cannot pickle a local function
        self._epoch_end(svc, 2)

        first = tmp_path / "epoch_0001.pt"
        assert torch.load(first, weights_only=True) == {"step": 1}
        assert list(tmp_path.iterdir()) == [first]
        assert svc.history[-1]["failed"]
        assert svc.history[-1]["epoch"] == 2

        state = {"step": 3}
        self._epoch_end(svc, 3)
        assert not first.exists()
        assert torch.load(tmp_path / "epoch_0003.pt", weights_only=True) == state

    def test_failed_write_at_train_end_does_not_evict_previous_file(self, tmp_path):
        from threading import Event

        from sakura.dispatch.thread import ThreadDispatcher

        gate = Event()
        dispatcher = ThreadDispatcher()

        def writer(state, path):
            if path.endswith("0002.pt"):
                gate.wait(5)
                raise OSError("disk full")
            with open(path, "wb") as f:
                f.write(b"saved")
            return {"path": path}

        svc = AsyncCheckpoint(
            dir=str(tmp_path), dispatcher=dispatcher,
            state_provider=dict, writer=writer, keep=1,
        )
        try:
            self._epoch_end(svc, 1)
            dispatcher.submit(int).result(timeout=5)
            self._epoch_end(svc, 2)
            gate.set()
            svc.on_train_end(None)
        finally:
            gate.set()
            dispatcher.shutdown()
        assert (tmp_path / "epoch_0001.pt").read_bytes() == b"saved"
        assert svc.history[-1] == {
            "epoch": 2, "path": str(tmp_path / "epoch_0002.pt"),
            "failed": True, "reason": "OSError",
        }

    def test_late_write_does_not_replace_newer_epoch(self, tmp_path):
        from concurrent.futures import Future
        from unittest.mock import Mock

        first, second = Future(), Future()
        dispatcher = Mock()
        dispatcher.submit.side_effect = [first, second]
        svc = AsyncCheckpoint(
            dir=str(tmp_path), dispatcher=dispatcher,
            state_provider=dict, keep=1, max_pending=2,
        )
        self._epoch_end(svc, 1)
        newer = tmp_path / "epoch_0002.pt"
        newer.write_bytes(b"newer")
        second.set_result({"path": str(newer)})
        self._epoch_end(svc, 2)

        older = tmp_path / "epoch_0001.pt"
        older.write_bytes(b"older")
        first.set_result({"path": str(older)})
        svc.on_train_end(None)
        assert not older.exists()
        assert newer.read_bytes() == b"newer"

    def test_every_seconds_throttles_writes(self, tmp_path):
        svc = self._svc(tmp_path, every_seconds=3600, keep=None)
        for e in range(5):
            self._epoch_end(svc, e)
        svc.on_train_end(None)
        assert [p.name for p in tmp_path.iterdir()] == ["epoch_0000.pt"]

    def test_every_seconds_writes_again_after_interval(self, tmp_path):
        import time

        svc = self._svc(tmp_path, every_seconds=0.05, keep=None)
        self._epoch_end(svc, 0)
        self._epoch_end(svc, 1)  # too soon
        time.sleep(0.08)
        self._epoch_end(svc, 2)
        svc.on_train_end(None)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["epoch_0000.pt", "epoch_0002.pt"]

    def test_every_seconds_must_be_positive(self, tmp_path):
        with pytest.raises(ValueError):
            self._svc(tmp_path, every_seconds=0)


class TestBackpressure:
    def test_skips_instead_of_queueing_when_writes_are_in_flight(self, tmp_path):
        import threading

        from sakura.dispatch.thread import ThreadDispatcher

        gate = threading.Event()

        def slow_writer(state, path):
            gate.wait(5)
            return {"path": path}

        calls = []
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=ThreadDispatcher(max_workers=1),
            state_provider=lambda: calls.append(1) or {"w": 1},
            writer=slow_writer,
            every="epoch",
            max_pending=1,
            keep=None,
        )
        for e in range(4):
            svc.on_epoch_end(
                OnEpochEnd(epoch=e, model=None, optimizer=None, metrics={}, rank=0, world_size=1)
            )
        assert len(calls) == 1  # the state is not even built for skipped triggers
        skipped = [h for h in svc.history if h.get("reason") == "backpressure"]
        assert len(skipped) == 3
        gate.set()
        svc.on_train_end(None)

    def test_max_pending_must_be_positive(self, tmp_path):
        with pytest.raises(ValueError):
            AsyncCheckpoint(
                dir=str(tmp_path),
                dispatcher=InThreadDispatcher(),
                state_provider=lambda: {},
                max_pending=0,
            )
