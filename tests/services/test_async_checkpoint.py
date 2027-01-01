"""AsyncCheckpoint: dispatches state-dict writes at configured triggers."""

from __future__ import annotations

import pytest

from sakura.dispatch.in_thread import InThreadDispatcher
from sakura.events import OnEpochEnd, OnTrainEnd
from sakura.runtime import SakuraRuntime
from sakura.services.async_checkpoint import AsyncCheckpoint


def _capture_write(state, path):
    """Toy 'writer' that returns where it would have written."""
    return {
        "path": str(path),
        "state_keys": sorted(state.keys()) if isinstance(state, dict) else None,
    }


class TestAsyncCheckpoint:
    def test_writes_every_epoch(self, tmp_path):
        dispatcher = InThreadDispatcher()

        def state_provider():
            return {"weights": [1, 2, 3]}

        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            every="epoch",
            dispatcher=dispatcher,
            writer=_capture_write,
            state_provider=state_provider,
        )
        rt = SakuraRuntime()
        rt.install(svc)
        rt.dispatch(
            OnEpochEnd(
                epoch=0, model="m", optimizer="o", metrics={}, rank=0, world_size=1
            )
        )
        rt.dispatch(
            OnEpochEnd(
                epoch=1, model="m", optimizer="o", metrics={}, rank=0, world_size=1
            )
        )
        rt.dispatch(OnTrainEnd(model="m", history=[], rank=0, world_size=1))
        assert len(svc.history) == 2
        assert svc.history[0]["state_keys"] == ["weights"]

    def test_writes_every_n(self, tmp_path):
        dispatcher = InThreadDispatcher()

        def state_provider():
            return {"weights": []}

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
            rt.dispatch(
                OnEpochEnd(
                    epoch=e, model="m", optimizer="o", metrics={}, rank=0, world_size=1
                )
            )
        rt.dispatch(OnTrainEnd(model="m", history=[], rank=0, world_size=1))
        assert len(svc.history) == 3  # epochs 0, 2, 4

    def test_writes_only_when_metric_improves(self, tmp_path):
        """`every='best'` writes when the named metric improves (mode='min')."""
        dispatcher = InThreadDispatcher()

        def state_provider():
            return {"w": []}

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
            rt.dispatch(
                OnEpochEnd(
                    epoch=epoch,
                    model="m",
                    optimizer="o",
                    metrics={"val_loss": val_loss},
                    rank=0,
                    world_size=1,
                )
            )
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
        rt.dispatch(
            OnEpochEnd(
                epoch=0, model="m", optimizer="o", metrics={}, rank=2, world_size=4
            )
        )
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
            OnEpochEnd(
                epoch=epoch,
                model=None,
                optimizer=None,
                metrics={},
                rank=0,
                world_size=1,
            )
        )

    def test_keep_retains_only_newest(self, tmp_path):
        svc = self._svc(tmp_path, every="epoch", keep=2)
        for e in range(5):
            self._epoch_end(svc, e)
        svc.on_train_end(None)
        assert sorted(p.name for p in tmp_path.glob("*.pt")) == [
            "epoch_0003.pt",
            "epoch_0004.pt",
        ]

    def test_keep_none_keeps_everything(self, tmp_path):
        svc = self._svc(tmp_path, every="epoch", keep=None)
        for e in range(4):
            self._epoch_end(svc, e)
        svc.on_train_end(None)
        assert len(list(tmp_path.glob("*.pt"))) == 4

    def test_every_seconds_throttles_writes(self, tmp_path):
        svc = self._svc(tmp_path, every_seconds=3600, keep=None)
        for e in range(5):
            self._epoch_end(svc, e)
        svc.on_train_end(None)
        assert [p.name for p in tmp_path.glob("*.pt")] == ["epoch_0000.pt"]

    def test_every_seconds_writes_again_after_interval(self, tmp_path):
        import time

        svc = self._svc(tmp_path, every_seconds=0.05, keep=None)
        self._epoch_end(svc, 0)
        self._epoch_end(svc, 1)  # too soon
        time.sleep(0.08)
        self._epoch_end(svc, 2)
        svc.on_train_end(None)
        assert sorted(p.name for p in tmp_path.glob("*.pt")) == [
            "epoch_0000.pt",
            "epoch_0002.pt",
        ]

    def test_default_writer_publishes_atomically_and_marks_the_end(self, tmp_path):
        import json

        from sakura.services.async_checkpoint import TRAIN_END_MARKER

        (tmp_path / TRAIN_END_MARKER).write_text("{}")  # left by an earlier run
        svc = self._svc(tmp_path, every="epoch", keep=2)
        assert not (tmp_path / TRAIN_END_MARKER).exists()
        for e in range(3):
            self._epoch_end(svc, e)
        assert not list(tmp_path.glob("*.partial"))
        assert not (tmp_path / TRAIN_END_MARKER).exists()
        svc.on_train_end(None)
        marker = json.loads((tmp_path / TRAIN_END_MARKER).read_text())
        assert marker["checkpoints"] == ["epoch_0001.pt", "epoch_0002.pt"]

    def test_no_end_marker_from_other_ranks(self, tmp_path):
        from sakura.services.async_checkpoint import TRAIN_END_MARKER

        svc = self._svc(tmp_path, every="epoch")
        svc.on_train_end(OnTrainEnd(model=None, history=[], rank=1, world_size=2))
        assert not (tmp_path / TRAIN_END_MARKER).exists()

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
                OnEpochEnd(
                    epoch=e,
                    model=None,
                    optimizer=None,
                    metrics={},
                    rank=0,
                    world_size=1,
                )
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


class TestSafetensorsAndReliability:
    def test_invalid_format_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="format must be"):
            AsyncCheckpoint(
                dir=str(tmp_path),
                dispatcher=InThreadDispatcher(),
                format="pickle",  # type: ignore[arg-type]
            )

    def test_safetensors_format_selects_safetensors_writer_and_roundtrips(
        self, tmp_path
    ):
        torch = pytest.importorskip("torch")
        pytest.importorskip("safetensors")
        from sakura.eval_watch import default_loader
        from sakura.services.async_checkpoint import _safetensors_save_writer

        model = torch.nn.Linear(4, 2)
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=InThreadDispatcher(),
            format="safetensors",
            state_provider=lambda: {
                k: v.detach().clone() for k, v in model.state_dict().items()
            },
        )
        assert svc._writer is _safetensors_save_writer
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=0, model=model, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        svc.on_train_end(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
        ckpt_path = tmp_path / "epoch_0000.safetensors"
        assert ckpt_path.is_file()
        assert not list(tmp_path.glob("*.partial"))
        loaded = default_loader(str(ckpt_path))
        assert set(loaded) == set(model.state_dict())
        for k, v in model.state_dict().items():
            assert torch.equal(loaded[k], v)

    def test_safetensors_writer_atomic_with_stub_and_errors(
        self, tmp_path, monkeypatch
    ):
        import json
        import sys
        import types

        torch = pytest.importorskip("torch")
        from sakura.eval_watch import default_loader
        from sakura.services.async_checkpoint import _safetensors_save_writer

        # Simulate safetensors.torch in environments where the optional package is absent.
        fake_pkg = types.ModuleType("safetensors")
        fake_torch = types.ModuleType("safetensors.torch")

        def fake_save_file(tensors, path):
            payload = {k: v.tolist() for k, v in tensors.items()}
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)

        def fake_load_file(path, device="cpu"):
            with open(path, encoding="utf-8") as fh:
                raw = json.load(fh)
            return {k: torch.tensor(v) for k, v in raw.items()}

        fake_torch.save_file = fake_save_file  # type: ignore[attr-defined]
        fake_torch.load_file = fake_load_file  # type: ignore[attr-defined]
        fake_pkg.torch = fake_torch  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "safetensors", fake_pkg)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_torch)

        non_contig = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
        assert not non_contig.is_contiguous()
        svc = AsyncCheckpoint(
            dir=str(tmp_path / "ok"),
            dispatcher=InThreadDispatcher(),
            format="safetensors",
            state_provider=lambda: {"w": non_contig},
        )
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))
        out_path = tmp_path / "ok" / "epoch_0001.safetensors"
        assert out_path.is_file()
        assert not list((tmp_path / "ok").glob("*.partial"))
        loaded = default_loader(str(out_path))
        assert torch.equal(loaded["w"], non_contig)

        # Non-mapping and non-tensor values raise ValueError.
        with pytest.raises(ValueError, match="mapping"):
            _safetensors_save_writer(
                ["not", "a", "dict"], str(tmp_path / "bad1.safetensors")
            )
        with pytest.raises(ValueError, match="torch.Tensor"):
            _safetensors_save_writer(
                {"w": [1, 2, 3]}, str(tmp_path / "bad2.safetensors")
            )

        # Missing safetensors raises clear ImportError.
        monkeypatch.setitem(sys.modules, "safetensors", None)
        monkeypatch.setitem(sys.modules, "safetensors.torch", None)
        with pytest.raises(ImportError, match="safetensors"):
            _safetensors_save_writer(
                {"w": torch.zeros(1)}, str(tmp_path / "missing.safetensors")
            )

    @pytest.mark.parametrize(
        "bad_metric", [True, False, float("nan"), float("inf"), float("-inf")]
    )
    def test_nan_inf_bool_metrics_never_poison_best_sync(self, tmp_path, bad_metric):
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=InThreadDispatcher(),
            writer=_capture_write,
            state_provider=lambda: {"w": [1]},
            every="best",
            metric="val_loss",
            mode="min",
        )
        # First epoch with invalid metric must not write or poison future finite epochs.
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=0,
                model=None,
                optimizer=None,
                metrics={"val_loss": bad_metric},
                rank=0,
                world_size=1,
            )
        )
        assert svc.best is None
        assert svc.history == []

        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1,
                model=None,
                optimizer=None,
                metrics={"val_loss": 0.9},
                rank=0,
                world_size=1,
            )
        )
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=2,
                model=None,
                optimizer=None,
                metrics={"val_loss": bad_metric},
                rank=0,
                world_size=1,
            )
        )
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=3,
                model=None,
                optimizer=None,
                metrics={"val_loss": 0.4},
                rank=0,
                world_size=1,
            )
        )
        svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))
        assert len(svc.history) == 2
        assert (
            svc.best is not None
            and svc.best["epoch"] == 3
            and svc.best["metric"] == 0.4
        )

    def test_nan_inf_bool_never_poison_best_from_async_eval(self, tmp_path):
        from sakura.events import OnEvalResult

        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=InThreadDispatcher(),
            writer=_capture_write,
            state_provider=lambda: {"w": [1]},
            every="best",
            metric="val_loss",
            mode="min",
            source="async_eval",
        )
        for bad in (float("nan"), float("inf"), float("-inf"), True, False):
            svc.on_eval_result(
                OnEvalResult(
                    snapshot_version=None,
                    step=1,
                    epoch=0,
                    metrics={"val_loss": bad},
                    rank=0,
                    world_size=1,
                )
            )
        assert svc.best is None
        svc.on_eval_result(
            OnEvalResult(
                snapshot_version=None,
                step=2,
                epoch=1,
                metrics={"val_loss": 0.5},
                rank=0,
                world_size=1,
            )
        )
        assert (
            svc.best is not None
            and svc.best["epoch"] == 1
            and svc.best["metric"] == 0.5
        )

    def test_failed_writes_not_rotated_or_committed_to_best(self, tmp_path):
        import json

        from sakura.dispatch.base import Dispatcher, Future, Result
        from sakura.services.async_checkpoint import TRAIN_END_MARKER

        class _ExcFuture(Future):
            def __init__(self, path: str, err: BaseException) -> None:
                self._path, self._err = path, err

            def done(self) -> bool:
                return True

            def cancel(self) -> bool:
                return False

            def exception(self) -> BaseException:
                return self._err

            def result(self, timeout=None) -> Result:
                raise self._err

        class _FailEpoch1Dispatcher(Dispatcher):
            def submit(self, fn, state, path, **kw):
                if "epoch_0001" in path:
                    return _ExcFuture(path, OSError("disk full"))
                return InThreadDispatcher().submit(fn, state, path)

        def real_writer(state, path):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("ok")
            return {"path": str(path)}

        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=_FailEpoch1Dispatcher(),
            writer=real_writer,
            state_provider=lambda: {"w": 1},
            every="best",
            metric="val_loss",
            mode="min",
            keep=1,
        )
        # Epoch 0 succeeds and writes epoch_0000.pt.
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=0,
                model=None,
                optimizer=None,
                metrics={"val_loss": 1.0},
                rank=0,
                world_size=1,
            )
        )
        assert (tmp_path / "epoch_0000.pt").is_file()
        assert svc.best is not None and svc.best["epoch"] == 0

        # Epoch 1 fails in writer (better metric 0.2, but disk full):
        # must NOT delete epoch_0000.pt via _rotate(), and must NOT commit best=0.2!
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1,
                model=None,
                optimizer=None,
                metrics={"val_loss": 0.2},
                rank=0,
                world_size=1,
            )
        )
        assert (tmp_path / "epoch_0000.pt").is_file()
        assert not (tmp_path / "epoch_0001.pt").exists()
        assert (
            svc.best is not None
            and svc.best["epoch"] == 0
            and svc.best["metric"] == 1.0
        )

        # Epoch 2 (0.6: worse than failed 0.2, better than committed 1.0) MUST still save and rotate!
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=2,
                model=None,
                optimizer=None,
                metrics={"val_loss": 0.6},
                rank=0,
                world_size=1,
            )
        )
        svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))
        assert not (tmp_path / "epoch_0000.pt").exists()
        assert (tmp_path / "epoch_0002.pt").is_file()
        assert (
            svc.best is not None
            and svc.best["epoch"] == 2
            and svc.best["metric"] == 0.6
        )
        marker = json.loads((tmp_path / TRAIN_END_MARKER).read_text())
        assert marker["checkpoints"] == ["epoch_0002.pt"]

    def test_every_best_takes_precedence_over_every_seconds(self, tmp_path):
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=InThreadDispatcher(),
            writer=_capture_write,
            state_provider=lambda: {"w": 1},
            every="best",
            metric="val_loss",
            mode="min",
            every_seconds=3600.0,
        )
        # Epoch 0 has no metric -> must NOT write despite every_seconds first-write trigger.
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=0, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        assert svc.history == []

        # Epoch 1 improves -> writes immediately.
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1,
                model=None,
                optimizer=None,
                metrics={"val_loss": 1.0},
                rank=0,
                world_size=1,
            )
        )
        # Epoch 2 degrades, even after simulated time elapsed -> must NOT write.
        svc._last_write_t = 0.0
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=2,
                model=None,
                optimizer=None,
                metrics={"val_loss": 1.5},
                rank=0,
                world_size=1,
            )
        )
        # Epoch 3 improves within every_seconds -> MUST still write because every="best".
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=3,
                model=None,
                optimizer=None,
                metrics={"val_loss": 0.5},
                rank=0,
                world_size=1,
            )
        )
        svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))
        assert [h["path"] for h in svc.history] == [
            str(tmp_path / "epoch_0001.pt"),
            str(tmp_path / "epoch_0003.pt"),
        ]

    def test_failed_torch_save_cleans_up_staging_and_preserves_checkpoint(
        self, tmp_path
    ):
        torch = pytest.importorskip("torch")

        state: dict[str, object] = {"step": 1}
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=InThreadDispatcher(),
            state_provider=lambda: state,
            keep=1,
        )
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        state["callback"] = lambda: None  # torch.save cannot pickle a local function
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=2, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )

        first = tmp_path / "epoch_0001.pt"
        assert torch.load(first, weights_only=True) == {"step": 1}
        assert list(tmp_path.iterdir()) == [first]
        assert svc.history[-1]["failed"] is True
        assert svc.history[-1]["skipped"] is True
        assert svc.history[-1]["epoch"] == 2
        assert svc.history[-1]["path"] == str(tmp_path / "epoch_0002.pt")

        state = {"step": 3}
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=3, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        assert not first.exists()
        assert torch.load(tmp_path / "epoch_0003.pt", weights_only=True) == {"step": 3}

    def test_failed_write_at_train_end_preserves_previous_checkpoint(self, tmp_path):
        import json
        from threading import Event

        from sakura.dispatch.thread import ThreadDispatcher
        from sakura.services.async_checkpoint import TRAIN_END_MARKER

        gate = Event()
        dispatcher = ThreadDispatcher()

        def writer(state, path):
            if path.endswith("0002.pt"):
                gate.wait(5)
                raise OSError("disk full")
            with open(path, "wb") as fh:
                fh.write(b"saved")
            return {"path": path}

        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=dispatcher,
            state_provider=dict,
            writer=writer,
            keep=1,
        )
        try:
            svc.on_epoch_end(
                OnEpochEnd(
                    epoch=1,
                    model=None,
                    optimizer=None,
                    metrics={},
                    rank=0,
                    world_size=1,
                )
            )
            dispatcher.submit(int).result(timeout=5)
            svc.on_epoch_end(
                OnEpochEnd(
                    epoch=2,
                    model=None,
                    optimizer=None,
                    metrics={},
                    rank=0,
                    world_size=1,
                )
            )
            gate.set()
            svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))
        finally:
            gate.set()
            dispatcher.shutdown()

        assert (tmp_path / "epoch_0001.pt").read_bytes() == b"saved"
        assert svc.history[-1] == {
            "epoch": 2,
            "path": str(tmp_path / "epoch_0002.pt"),
            "skipped": True,
            "failed": True,
            "reason": "OSError",
        }
        marker = json.loads((tmp_path / TRAIN_END_MARKER).read_text())
        assert marker["checkpoints"] == ["epoch_0001.pt"]

    def test_out_of_order_completion_keeps_newer_epoch(self, tmp_path):
        import json
        from concurrent.futures import Future as StdFuture
        from unittest.mock import Mock

        from sakura.services.async_checkpoint import TRAIN_END_MARKER

        first, second = StdFuture(), StdFuture()
        dispatcher = Mock()
        dispatcher.submit.side_effect = [first, second]
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=dispatcher,
            state_provider=dict,
            keep=1,
            max_pending=2,
        )
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        newer = tmp_path / "epoch_0002.pt"
        newer.write_bytes(b"newer")
        second.set_result({"path": str(newer)})
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=2, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )

        older = tmp_path / "epoch_0001.pt"
        older.write_bytes(b"older")
        first.set_result({"path": str(older)})
        svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))

        assert not older.exists()
        assert newer.read_bytes() == b"newer"
        marker = json.loads((tmp_path / TRAIN_END_MARKER).read_text())
        assert marker["checkpoints"] == ["epoch_0002.pt"]

    def test_same_epoch_overwrite_does_not_self_delete_or_corrupt_on_failure(
        self, tmp_path
    ):
        torch = pytest.importorskip("torch")

        state: dict[str, object] = {"step": 1}
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=InThreadDispatcher(),
            state_provider=lambda: state,
            keep=1,
        )
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        first = tmp_path / "epoch_0001.pt"
        assert torch.load(first, weights_only=True) == {"step": 1}

        # Failed overwrite of the same epoch must leave the existing archive intact and clean up staging.
        state["callback"] = lambda: None
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        assert torch.load(first, weights_only=True) == {"step": 1}
        assert list(tmp_path.iterdir()) == [first]

        # Successful overwrite of the same epoch must replace atomically and not evict itself.
        state = {"step": 2}
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))
        assert first.is_file()
        assert torch.load(first, weights_only=True) == {"step": 2}

    def test_async_eval_best_out_of_order_keeps_best_even_for_earlier_epoch(
        self, tmp_path
    ):
        import json
        from concurrent.futures import Future as StdFuture
        from unittest.mock import Mock

        from sakura.events import OnEvalResult
        from sakura.services.async_checkpoint import TRAIN_END_MARKER

        ep5_fut, ep3_fut = StdFuture(), StdFuture()
        dispatcher = Mock()
        dispatcher.submit.side_effect = [ep5_fut, ep3_fut]
        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=dispatcher,
            state_provider=dict,
            every="best",
            metric="val_loss",
            mode="min",
            source="async_eval",
            keep=1,
        )
        svc.on_eval_result(
            OnEvalResult(
                snapshot_version=None,
                step=50,
                epoch=5,
                metrics={"val_loss": 0.4},
                rank=0,
                world_size=1,
            )
        )
        best_file = tmp_path / "epoch_0003.pt"
        best_file.write_bytes(b"best_ep3")
        ep3_fut.set_result({"path": str(best_file)})
        svc.on_eval_result(
            OnEvalResult(
                snapshot_version=None,
                step=30,
                epoch=3,
                metrics={"val_loss": 0.2},
                rank=0,
                world_size=1,
            )
        )
        worse_file = tmp_path / "epoch_0005.pt"
        worse_file.write_bytes(b"worse_ep5")
        ep5_fut.set_result({"path": str(worse_file)})
        svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))

        assert not worse_file.exists()
        assert best_file.read_bytes() == b"best_ep3"
        assert (
            svc.best is not None
            and svc.best["epoch"] == 3
            and svc.best["metric"] == 0.2
        )
        marker = json.loads((tmp_path / TRAIN_END_MARKER).read_text())
        assert marker["checkpoints"] == ["epoch_0003.pt"]

    @pytest.mark.parametrize("bad_keep", [0, -1, False, True])
    def test_keep_validation_rejects_invalid_values(self, tmp_path, bad_keep):
        with pytest.raises(ValueError, match="keep"):
            AsyncCheckpoint(
                dir=str(tmp_path),
                dispatcher=InThreadDispatcher(),
                state_provider=dict,
                keep=bad_keep,
            )

    def test_keyboard_interrupt_propagates_during_train_end_drain(self, tmp_path):
        from sakura.dispatch.base import Dispatcher, Future, Result

        class _InterruptFuture(Future):
            def done(self) -> bool:
                return False

            def cancel(self) -> bool:
                return False

            def result(self, timeout=None) -> Result:
                raise KeyboardInterrupt()

        class _InterruptDispatcher(Dispatcher):
            def submit(self, fn, *args, **kw):
                return _InterruptFuture()

        svc = AsyncCheckpoint(
            dir=str(tmp_path),
            dispatcher=_InterruptDispatcher(),
            state_provider=dict,
            keep=1,
        )
        svc.on_epoch_end(
            OnEpochEnd(
                epoch=1, model=None, optimizer=None, metrics={}, rank=0, world_size=1
            )
        )
        with pytest.raises(KeyboardInterrupt):
            svc.on_train_end(OnTrainEnd(model=None, history=[], rank=0, world_size=1))

    def test_rlimit_fsize_truncated_writes_keep_previous_checkpoints_and_clean_dir(
        self, tmp_path
    ):
        """Exact #148 repro: 3 failed writes under RLIMIT_FSIZE must not evict keep=3 or leave partial files."""
        import subprocess
        import sys

        if sys.platform == "win32":
            pytest.skip("RLIMIT_FSIZE is POSIX-only")
        pytest.importorskip("torch")

        script = """
import json, os, resource, signal, sys
from pathlib import Path
import torch
from sakura.dispatch.thread import ThreadDispatcher
from sakura.events import OnEpochEnd, OnTrainEnd
from sakura.services.async_checkpoint import AsyncCheckpoint

ckpt_dir = Path(sys.argv[1])
model = torch.nn.Linear(64, 64)
opt = torch.optim.SGD(model.parameters(), lr=0.01)
disp = ThreadDispatcher()
svc = AsyncCheckpoint(
    dir=str(ckpt_dir),
    dispatcher=disp,
    state_provider=lambda: {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            "opt": opt.state_dict()},
    keep=3,
)
try:
    for epoch in range(1, 4):
        svc.on_epoch_end(OnEpochEnd(epoch=epoch, model=model, optimizer=opt, metrics={}, rank=0, world_size=1))
        disp.submit(int).result(timeout=10)
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4096, hard))
    for epoch in range(4, 7):
        svc.on_epoch_end(OnEpochEnd(epoch=epoch, model=model, optimizer=opt, metrics={}, rank=0, world_size=1))
        disp.submit(int).result(timeout=10)
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    svc.on_train_end(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
finally:
    disp.shutdown()

files = sorted(p.name for p in ckpt_dir.iterdir())
for epoch in range(1, 4):
    loaded = torch.load(ckpt_dir / f"epoch_{epoch:04d}.pt", weights_only=True)
    assert "model" in loaded and "opt" in loaded
failed = [h for h in svc.history if h.get("failed")]
print(json.dumps({"files": files, "failed_epochs": [h["epoch"] for h in failed]}))
"""
        proc = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        import json

        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out["files"] == [
            ".sakura-train-end.json",
            "epoch_0001.pt",
            "epoch_0002.pt",
            "epoch_0003.pt",
        ]
        assert out["failed_epochs"] == [4, 5, 6]
