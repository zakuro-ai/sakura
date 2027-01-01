"""Data mixing: a reweightable sampler, set_data_weights through the command path, and DataMixController."""
from __future__ import annotations

import collections
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from sakura.commands import Command, CommandRefused, load_command_log
from sakura.controllers import DataMixController, OutboxSink
from sakura.data_mix import ReweightableSampler, apply_data_weights
from sakura.events import OnEvalResult, OnTrainStepEnd
from sakura.remote_commands import CommandLimits, CommandOutbox, RemoteCommands
from sakura.runtime import SakuraRuntime

KEY = bytes(range(32))
MIX = CommandLimits(kinds=("stop", "save", "set_data_weights"))
SOURCES = {"web": "val_loss/web", "code": "val_loss/code"}


def _step_end(global_step: int) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=0, world_size=1)


def _result(step: int, lag: Optional[int] = 0, **losses: float) -> OnEvalResult:
    return OnEvalResult(snapshot_version=step, step=step, epoch=0,
                        metrics={f"val_loss/{k}": v for k, v in losses.items()}, lag_steps=lag, rank=0, world_size=1)


def _deliver(rt: SakuraRuntime, ev: OnEvalResult) -> list[Command]:
    rt.dispatch(ev)
    return rt.end_step(_step_end(ev.step + (ev.lag_steps or 0)))


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _source_of(idx: int) -> str:
    return "a" if idx < 10 else "b"


# ------------------------------------------------------------------- sampler


def test_the_sampler_draws_sources_by_weight_and_a_change_applies_to_the_draws_that_follow():
    s = ReweightableSampler({"a": 10, "b": 1000}, {"a": 3, "b": 1}, num_samples=4000, seed=1)
    it = iter(s)
    first = collections.Counter(_source_of(next(it)) for _ in range(2000))
    assert 0.70 < first["a"] / 2000 < 0.80  # 3:1, whatever the sizes
    s.set_weights({"a": 0})
    rest = collections.Counter(_source_of(i) for i in it)
    assert rest == {"b": 2000}
    assert s.weights == {"a": 0.0, "b": 1.0}


def test_the_sampler_is_deterministic_per_seed_and_epoch():
    def draws(seed: int, epoch: int) -> list[int]:
        s = ReweightableSampler({"a": 5, "b": 7}, num_samples=50, seed=seed)
        s.set_epoch(epoch)
        return list(s)
    assert draws(0, 0) == draws(0, 0)
    assert draws(0, 0) != draws(0, 1) and draws(0, 0) != draws(1, 0)
    assert all(0 <= i < 12 for i in draws(3, 2)) and len(draws(3, 2)) == 50


def test_the_sampler_feeds_a_dataloader_over_a_concat_dataset():
    torch = pytest.importorskip("torch")
    a = torch.utils.data.TensorDataset(torch.zeros(4, 1))
    b = torch.utils.data.TensorDataset(torch.ones(6, 1))
    s = ReweightableSampler({"a": 4, "b": 6}, {"b": 0}, num_samples=8)
    loader = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset([a, b]), sampler=s, batch_size=4)
    assert all(float(x.sum()) == 0.0 for (x,) in loader)


@pytest.mark.parametrize("weights, match", [
    ({"c": 1.0}, "unknown data source"),
    ({"a": -1.0}, ">= 0"),
    ({"a": float("nan")}, ">= 0"),
    ({"a": 0, "b": 0}, "all be 0"),
    ({}, "non-empty"),
])
def test_bad_weights_are_refused_and_change_nothing(weights, match):
    s = ReweightableSampler({"a": 1, "b": 1}, {"a": 1, "b": 3}, num_samples=1)
    with pytest.raises(ValueError, match=match):
        s.set_weights(weights)
    assert s.weights == {"a": 0.25, "b": 0.75}


def test_apply_data_weights_logs_and_skips_what_it_cannot_apply(caplog):
    s = ReweightableSampler({"a": 1, "b": 1}, num_samples=1)
    cmd = Command(kind="set_data_weights", args={"weights": {"zzz": 1.0}})
    with caplog.at_level(logging.ERROR, logger="sakura.data_mix"):
        assert not apply_data_weights(s, cmd)
        assert not apply_data_weights(None, cmd)
    assert "unknown data source" in caplog.text and "no data_sampler" in caplog.text
    assert apply_data_weights(s, Command(kind="set_data_weights", args={"weights": {"a": 3.0}}))
    assert s.weights == {"a": 0.75, "b": 0.25}


# ------------------------------------------------------------------ command


def test_set_data_weights_is_a_command_kind_with_checked_weights():
    assert Command(kind="set_data_weights", args={"weights": {"a": 1}}).kind == "set_data_weights"
    for bad in ({}, {"weights": {}}, {"weights": {"a": -1}}, {"weights": [1, 2]}):
        with pytest.raises(CommandRefused, match="weights"):
            Command(kind="set_data_weights", args=bad)


# --------------------------------------------------------------- controller


def test_the_controller_moves_weight_toward_the_worse_source_and_logs_it(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    ctl = DataMixController(metrics=SOURCES, temperature=0.5, min_change=0.05, limits=MIX)
    rt.install(ctl)
    (cmd,) = _deliver(rt, _result(10, lag=2, web=1.0, code=2.0))
    w = cmd.args["weights"]
    assert cmd.kind == "set_data_weights" and cmd.applied_at_step == 12
    assert w["code"] > w["web"] and sum(w.values()) == pytest.approx(1.0)
    # exp(+-0.5 / 0.5) from an even prior: code = e / (e + 1/e).
    assert w["code"] == pytest.approx(0.8808, abs=1e-4)
    assert ctl.weights == pytest.approx(w)
    # The same gap again moves nothing (already at that mix); a closed gap moves back toward the prior.
    assert _deliver(rt, _result(20, lag=2, web=1.0, code=2.0)) == []
    (back,) = _deliver(rt, _result(30, lag=2, web=1.0, code=1.0))
    assert back.args["weights"] == pytest.approx({"web": 0.5, "code": 0.5})
    lines = _lines(log)
    assert [(ln["kind"], ln["source"]) for ln in lines] == [("set_data_weights", "controller:data_mix")] * 2
    assert [c.args["weights"]["code"] for c in load_command_log(log)] == pytest.approx([0.8808, 0.5], abs=1e-4)


def test_the_controller_keeps_a_floor_and_a_prior_and_skips_results_missing_a_source():
    rt = SakuraRuntime()
    ctl = DataMixController(metrics=SOURCES, weights={"web": 3, "code": 1}, temperature=0.1, min_weight=0.1,
                            limits=MIX)
    rt.install(ctl)
    assert ctl.weights == pytest.approx({"web": 0.75, "code": 0.25})
    assert _deliver(rt, _result(1, web=1.0)) == []  # code missing
    (cmd,) = _deliver(rt, _result(2, web=1.0, code=5.0))
    assert cmd.args["weights"]["web"] == pytest.approx(0.1)


def test_max_mode_moves_weight_toward_the_lower_score():
    rt = SakuraRuntime()
    ctl = DataMixController(metrics={"web": "acc/web", "code": "acc/code"}, mode="max", limits=MIX)
    rt.install(ctl)
    rt.dispatch(OnEvalResult(snapshot_version=1, step=1, epoch=0, metrics={"acc/web": 0.9, "acc/code": 0.4},
                             lag_steps=0, rank=0, world_size=1))
    (cmd,) = rt.end_step(_step_end(1))
    assert cmd.args["weights"]["code"] > cmd.args["weights"]["web"]


def test_set_data_weights_is_refused_unless_allowlisted(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.install(DataMixController(metrics=SOURCES))
    assert _deliver(rt, _result(1, web=1.0, code=2.0)) == []
    (line,) = _lines(log)
    assert line["status"] == "refused" and line["reason"].startswith("allowlist:")


def test_remote_weights_are_checked_against_the_runs_sources(tmp_path):
    outbox = CommandOutbox(key=KEY)
    ctl_rt = SakuraRuntime()
    ctl = DataMixController(metrics=SOURCES, limits=MIX, sink=OutboxSink(outbox, "run-a", apply_delay_steps=2))
    ctl_rt.install(ctl)
    log = tmp_path / "commands.jsonl"
    train = SakuraRuntime(command_log=log)
    train.install(RemoteCommands(lambda poll: outbox.handle([], poll)[1], run_id="run-a", key=KEY, every_steps=2,
                                 limits=CommandLimits(kinds=("set_data_weights",)), data_sources=("web", "code")))
    ctl_rt.dispatch(_result(4, web=1.0, code=2.0))
    (cmd,) = train.end_step(_step_end(6))
    assert cmd.kind == "set_data_weights" and set(cmd.args) == {"weights"}
    outbox.put("run-a", "set_data_weights", {"weights": {"web": 1.0, "secret": 9.0}})
    assert train.end_step(_step_end(8)) == []
    refused = _lines(log)[-1]
    assert refused["status"] == "refused" and "unknown data source" in refused["reason"]


# ------------------------------------------------------------------ adapters


def test_the_adapters_apply_set_data_weights_to_their_sampler():
    pytest.importorskip("lightning")
    pytest.importorskip("transformers")
    from sakura.adapters.huggingface import HFAdapter
    from sakura.adapters.lightning import LightningAdapter

    for make in (lambda rt, s: LightningAdapter(rt, data_sampler=s), lambda rt, s: HFAdapter(rt, data_sampler=s)):
        rt = SakuraRuntime()
        s = ReweightableSampler({"web": 1, "code": 1}, num_samples=1)
        adapter = make(rt, s)
        rt.issue(Command(kind="set_data_weights", args={"weights": {"code": 3.0}}))
        if isinstance(adapter, LightningAdapter):
            adapter.on_train_batch_end(SimpleNamespace(global_step=1, should_stop=False), None, None, None, 0)
        else:
            adapter.on_step_end(None, SimpleNamespace(global_step=1),
                                SimpleNamespace(should_training_stop=False, should_save=False))
        assert s.weights == {"web": 0.25, "code": 0.75}


def test_bad_parameters_are_refused():
    with pytest.raises(ValueError):
        DataMixController(metrics={"web": "a"})  # one source mixes nothing
    with pytest.raises(ValueError):
        DataMixController(metrics=SOURCES, temperature=0)
    with pytest.raises(ValueError):
        DataMixController(metrics=SOURCES, weights={"web": 1, "other": 1})
    with pytest.raises(ValueError):
        DataMixController(metrics=SOURCES, min_weight=0.5)  # 2 * 0.5 leaves nothing to move
