"""Telemetry: per-event JSON record sink."""
from __future__ import annotations

import io
import json

import pytest

from sakura.events import OnEpochEnd, OnTrainBegin
from sakura.runtime import SakuraRuntime
from sakura.services.telemetry import Telemetry, percentile, summarize_eval


class TestTelemetry:
    def test_records_event_to_sink(self):
        sink: list[dict] = []
        rt = SakuraRuntime()
        rt.install(Telemetry(output=sink.append))
        rt.dispatch(OnTrainBegin(model="m", optimizer="o", train_loader="loader",
                                  val_loader=None, rank=0, world_size=1))
        rt.dispatch(OnEpochEnd(epoch=3, model="m", optimizer="o", metrics={"loss": 0.21},
                                rank=0, world_size=1))
        assert len(sink) == 2
        assert sink[0]["event"] == "OnTrainBegin"
        assert sink[1]["event"] == "OnEpochEnd"
        assert sink[1]["payload"]["epoch"] == 3
        assert sink[1]["payload"]["metrics"] == {"loss": 0.21}
        assert "ts" in sink[1]
        assert sink[1]["service"] == "telemetry"

    def test_writes_jsonl_to_file_path(self, tmp_path):
        path = tmp_path / "telemetry.jsonl"
        rt = SakuraRuntime()
        rt.install(Telemetry(output=str(path)))
        rt.dispatch(OnEpochEnd(epoch=0, model="m", optimizer="o", metrics={},
                                rank=0, world_size=1))
        rt.shutdown()  # flush
        with rt:
            pass  # restart and shut down again to confirm idempotent flush
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["event"] == "OnEpochEnd"

    def test_writes_jsonl_to_stream(self):
        buf = io.StringIO()
        rt = SakuraRuntime()
        rt.install(Telemetry(output=buf))
        rt.dispatch(OnEpochEnd(epoch=1, model="m", optimizer="o", metrics={"a": 1.0},
                                rank=0, world_size=1))
        rt.shutdown()
        rec = json.loads(buf.getvalue().strip())
        assert rec["event"] == "OnEpochEnd"
        assert rec["payload"]["metrics"] == {"a": 1.0}

    def test_priority_is_zero(self):
        t = Telemetry(output=lambda r: None)
        assert t.priority == 0
        assert t.name == "telemetry"

    def test_skips_non_serializable_payload_gracefully(self):
        sink: list[dict] = []
        rt = SakuraRuntime()
        rt.install(Telemetry(output=sink.append))
        # Non-serializable: an actual model object
        class _Mdl:
            pass
        rt.dispatch(OnEpochEnd(epoch=0, model=_Mdl(), optimizer=_Mdl(), metrics={},
                                rank=0, world_size=1))
        # Should record without raising; payload omits non-serializable fields.
        assert len(sink) == 1
        # epoch must still be there (it's an int)
        assert sink[0]["payload"]["epoch"] == 0

    @pytest.mark.parametrize("bad_q", [-1.0, 100.1, float("nan"), float("inf"), float("-inf"), True])
    def test_percentile_rejects_out_of_range_or_non_finite_q(self, bad_q):
        with pytest.raises(ValueError, match="percentile q"):
            percentile([1.0, 2.0, 3.0], bad_q)

    def test_percentile_bounds_and_filters_nan(self):
        assert percentile([], 50) is None
        assert percentile([float("nan"), float("inf")], 95) is None
        assert percentile([10.0, 20.0, 30.0], 0) == 10.0
        assert percentile([10.0, 20.0, 30.0], 100) == 30.0
        assert percentile([3.0, float("nan"), 1.0, float("inf"), 2.0], 50) == 2.0

    def test_summarize_eval_guards_non_finite_wall_and_lags(self):
        stats = summarize_eval([1.0, float("nan"), 3.0], busy_s=2.0, wall_s=-1.0)
        assert stats["evals"] == 2
        assert stats["lag_steps_median"] == 2.0
        assert stats["lag_steps_p95"] == 3.0
        assert stats["duty_cycle"] is None
        assert summarize_eval([1.0], busy_s=1.0, wall_s=float("nan"))["duty_cycle"] is None
        assert summarize_eval([1.0], busy_s=1.0, wall_s=float("inf"))["duty_cycle"] is None
        assert summarize_eval([1.0], busy_s=float("nan"), wall_s=10.0)["duty_cycle"] is None
