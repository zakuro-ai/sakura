"""CheckpointWatcher: scores checkpoint files from disk, during a run or after it."""
from __future__ import annotations

import json
import os
import sys
import textwrap

import pytest

from sakura.eval_watch import CheckpointWatcher, parse_checkpoint_name
from sakura.services.async_checkpoint import TRAIN_END_MARKER


def _write(d, name, value):
    p = d / name
    p.write_text(json.dumps({"value": value}))
    return p


def _json_loader(path):
    with open(path) as fh:
        return json.load(fh)


def _score(state, info):
    return {"loss": float(state["value"]), "epoch_seen": info.epoch}


def _watcher(d, **kw):
    kw.setdefault("loader", _json_loader)
    kw.setdefault("settle_seconds", 0)
    kw.setdefault("patterns", ("*.pt",))
    return CheckpointWatcher(str(d), kw.pop("eval_fn", _score), **kw)


def _names(recs, skipped=False):
    return [r["checkpoint"] for r in recs if bool(r.get("skipped")) == skipped]


class TestNames:
    @pytest.mark.parametrize("name,expected", [
        ("epoch_0003.pt", (3, None)),
        ("step-1200.safetensors", (None, 1200)),
        ("ckpt-7.pt", (None, 7)),
        ("epoch_2_step_40.pt", (2, 40)),
        ("model.pt", (None, None)),
    ])
    def test_epoch_and_step_come_from_the_file_name(self, name, expected):
        assert parse_checkpoint_name(name) == expected


class TestLatest:
    def test_scores_the_newest_and_records_the_rest_as_superseded(self, tmp_path):
        for e in range(3):
            _write(tmp_path, f"epoch_{e:04d}.pt", 10 - e)
        w = _watcher(tmp_path, mode="latest")
        recs = w.run_once()
        assert _names(recs) == ["epoch_0002.pt"]
        assert _names(recs, skipped=True) == ["epoch_0000.pt", "epoch_0001.pt"]
        assert {r["reason"] for r in recs if r.get("skipped")} == {"superseded"}
        assert w.run_once() == []

        _write(tmp_path, "epoch_0003.pt", 6)
        assert _names(w.run_once()) == ["epoch_0003.pt"]

    def test_a_file_older_than_the_last_scored_one_is_not_scored(self, tmp_path):
        _write(tmp_path, "epoch_0005.pt", 1)
        w = _watcher(tmp_path, mode="latest")
        w.run_once()
        _write(tmp_path, "epoch_0004.pt", 2)  # written late
        recs = w.run_once()
        assert _names(recs) == [] and _names(recs, skipped=True) == ["epoch_0004.pt"]


class TestAllAndResume:
    def test_all_scores_every_file_in_order(self, tmp_path):
        for e in (2, 0, 1):
            _write(tmp_path, f"epoch_{e:04d}.pt", e)
        recs = _watcher(tmp_path, mode="all").run_once()
        assert _names(recs) == ["epoch_0000.pt", "epoch_0001.pt", "epoch_0002.pt"]
        assert [r["metrics"]["loss"] for r in recs] == [0.0, 1.0, 2.0]

    def test_a_restarted_watcher_skips_what_it_already_scored(self, tmp_path):
        ck = tmp_path / "ck"
        ck.mkdir()
        results = tmp_path / "out" / "eval.jsonl"
        for e in range(2):
            _write(ck, f"epoch_{e:04d}.pt", e)
        assert len(_watcher(ck, mode="all", results=str(results)).run_once()) == 2

        _write(ck, "epoch_0002.pt", 2)
        w = _watcher(ck, mode="all", results=str(results))
        assert len(w.records) == 2
        assert _names(w.run_once()) == ["epoch_0002.pt"]
        lines = [json.loads(x) for x in results.read_text().splitlines()]
        assert [x["checkpoint"] for x in lines] == ["epoch_0000.pt", "epoch_0001.pt", "epoch_0002.pt"]

    def test_all_after_latest_scores_the_superseded_files(self, tmp_path):
        ck = tmp_path / "ck"
        ck.mkdir()
        results = tmp_path / "eval.jsonl"
        for e in range(3):
            _write(ck, f"epoch_{e:04d}.pt", e)
        _watcher(ck, mode="latest", results=str(results)).run_once()
        recs = _watcher(ck, mode="all", results=str(results)).run_once()
        assert _names(recs) == ["epoch_0000.pt", "epoch_0001.pt"]

    def test_a_line_cut_by_a_crash_is_ignored(self, tmp_path):
        ck = tmp_path / "ck"
        ck.mkdir()
        results = tmp_path / "eval.jsonl"
        _write(ck, "epoch_0000.pt", 0)
        _watcher(ck, mode="all", results=str(results)).run_once()
        with open(results, "a") as fh:
            fh.write('{"checkpoint": "epoch_00')
        _write(ck, "epoch_0001.pt", 1)
        assert _names(_watcher(ck, mode="all", results=str(results)).run_once()) == ["epoch_0001.pt"]


class TestPartialFiles:
    def test_a_fresh_file_waits_until_it_is_unchanged_between_scans(self, tmp_path):
        p = _write(tmp_path, "epoch_0000.pt", 1)
        w = _watcher(tmp_path, mode="all", settle_seconds=3600)
        assert w.run_once() == []          # first sight: could still be growing
        p.write_text(json.dumps({"value": 12345}))  # it was: size changed
        assert w.run_once() == []
        recs = w.run_once()                # unchanged since the last scan
        assert recs[0]["metrics"]["loss"] == 12345.0

    def test_an_old_file_is_ready_at_once(self, tmp_path):
        p = _write(tmp_path, "epoch_0000.pt", 1)
        os.utime(p, (1, 1))
        assert len(_watcher(tmp_path, mode="all", settle_seconds=60).run_once()) == 1

    def test_partial_and_other_files_are_ignored(self, tmp_path):
        _write(tmp_path, "epoch_0000.pt.partial", 1)
        _write(tmp_path, "notes.txt", 1)
        (tmp_path / TRAIN_END_MARKER).write_text("{}")
        assert _watcher(tmp_path, mode="all").run_once() == []


class TestRun:
    def test_follows_a_live_run_until_its_end_marker(self, tmp_path):
        steps = iter(range(4))
        sleeps = []

        def fake_sleep(s):  # each poll interval, the "trainer" writes one more checkpoint
            sleeps.append(s)
            i = next(steps, None)
            if i is None:
                raise AssertionError("watcher kept polling after the run ended")
            if i < 3:
                _write(tmp_path, f"epoch_{i:04d}.pt", i)
            else:
                (tmp_path / TRAIN_END_MARKER).write_text("{}")

        w = _watcher(tmp_path, mode="all", poll_seconds=5, sleep=fake_sleep)
        recs = w.run()
        assert _names(recs) == ["epoch_0000.pt", "epoch_0001.pt", "epoch_0002.pt"]
        assert sleeps == [5, 5, 5, 5]

    def test_does_not_stop_on_the_marker_while_a_file_is_still_settling(self, tmp_path):
        p = _write(tmp_path, "epoch_0000.pt", 1)
        (tmp_path / TRAIN_END_MARKER).write_text("{}")
        sleeps = []
        w = _watcher(tmp_path, mode="all", settle_seconds=3600, sleep=sleeps.append)
        recs = w.run()
        assert _names(recs) == ["epoch_0000.pt"] and len(sleeps) == 1
        assert p.exists()

    def test_timeout(self, tmp_path):
        now = [0.0]

        def fake_sleep(s):
            now[0] += s

        w = _watcher(tmp_path, poll_seconds=10, timeout=25, clock=lambda: now[0], sleep=fake_sleep)
        assert w.run() == []
        assert now[0] == 30.0

    def test_max_evaluations(self, tmp_path):
        for e in range(3):
            _write(tmp_path, f"epoch_{e:04d}.pt", e)
        w = _watcher(tmp_path, mode="all", max_evaluations=2,
                     sleep=lambda s: pytest.fail("should not poll"))
        assert len(w.run()) == 2 and w.evaluations == 2


class TestFailures:
    def test_a_rotated_file_and_a_failing_eval_are_recorded_and_the_watcher_goes_on(self, tmp_path):
        for e in range(3):
            _write(tmp_path, f"epoch_{e:04d}.pt", e)

        def loader(path):
            if path.endswith("epoch_0000.pt"):
                raise FileNotFoundError(path)
            return _json_loader(path)

        def eval_fn(state, info):
            if info.epoch == 1:
                raise RuntimeError("boom")
            return _score(state, info)

        recs = _watcher(tmp_path, mode="all", loader=loader, eval_fn=eval_fn).run_once()
        assert [(r["checkpoint"], r.get("reason")) for r in recs] == [
            ("epoch_0000.pt", "vanished"), ("epoch_0001.pt", "eval_failed"), ("epoch_0002.pt", None)]
        assert "boom" in recs[1]["error"]

    def test_eval_fn_must_return_a_dict(self, tmp_path):
        _write(tmp_path, "epoch_0000.pt", 1)
        recs = _watcher(tmp_path, mode="all", eval_fn=lambda s, i: 0.5).run_once()
        assert recs[0]["reason"] == "eval_failed"

    @pytest.mark.parametrize("kw", [
        {"mode": "every"},
        {"metric_mode": "up"},
        {"poll_seconds": 0},
        {"poll_seconds": float("nan")},
        {"poll_seconds": float("inf")},
        {"settle_seconds": -1},
        {"settle_seconds": float("nan")},
        {"settle_seconds": float("inf")},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"max_evaluations": 0},
    ])
    def test_bad_arguments(self, tmp_path, kw):
        with pytest.raises(ValueError):
            _watcher(tmp_path, **kw)

    def test_max_evaluations_stops_superseding_in_latest_mode(self, tmp_path):
        """Once max_evaluations is reached, subsequent run_once() calls in latest mode
        must not mark newer checkpoints as superseded."""
        results = tmp_path / "eval.jsonl"
        ck = tmp_path / "ck"
        ck.mkdir()
        _write(ck, "epoch_0000.pt", 1.0)
        w = _watcher(ck, mode="latest", max_evaluations=1, results=str(results))
        first = w.run_once()
        assert _names(first) == ["epoch_0000.pt"] and w.evaluations == 1

        # More checkpoints arrive after max_evaluations is exhausted.
        for e in (1, 2, 3):
            _write(ck, f"epoch_{e:04d}.pt", float(e))
        second = w.run_once()
        assert second == []
        assert not any(r.get("reason") == "superseded" for r in w.records)
        # A fresh watcher resuming from results still sees all 3 unscored checkpoints.
        w2 = _watcher(ck, mode="all", results=str(results))
        resumed = w2.run_once()
        assert _names(resumed) == ["epoch_0001.pt", "epoch_0002.pt", "epoch_0003.pt"]


class TestBest:
    def test_best_json_points_at_the_best_checkpoint(self, tmp_path):
        ck = tmp_path / "ck"
        ck.mkdir()
        results = tmp_path / "eval.jsonl"
        for e, v in enumerate([5, 3, 4]):
            _write(ck, f"epoch_{e:04d}.pt", v)
        w = _watcher(ck, mode="all", results=str(results), metric="loss")
        w.run_once()
        best = json.loads((tmp_path / "best.json").read_text())
        assert best["checkpoint"] == "epoch_0001.pt" and best["value"] == 3.0
        assert w.best["checkpoint"] == "epoch_0001.pt"
        # A restarted watcher knows the best so far and only moves it on a real improvement.
        _write(ck, "epoch_0003.pt", 3.5)
        w2 = _watcher(ck, mode="all", results=str(results), metric="loss")
        w2.run_once()
        assert json.loads((tmp_path / "best.json").read_text())["checkpoint"] == "epoch_0001.pt"

    def test_max_mode(self, tmp_path):
        for e, v in enumerate([1, 3, 2]):
            _write(tmp_path, f"epoch_{e:04d}.pt", v)
        w = _watcher(tmp_path, mode="all", metric="loss", metric_mode="max")
        w.run_once()
        assert w.best["checkpoint"] == "epoch_0001.pt"


def test_cli_scores_a_finished_run(tmp_path, monkeypatch, capsys):
    from sakura.eval_watch.__main__ import main

    ck = tmp_path / "ck"
    ck.mkdir()
    for e, v in enumerate([3, 1, 2]):
        os.utime(_write(ck, f"epoch_{e:04d}.pt", v), (1, 1))  # a finished run's files
    _write(ck, "epoch_0003.pt", 0)  # still being written for all --once can tell
    (tmp_path / "watch_helpers_cli.py").write_text(textwrap.dedent("""
        import json
        def load(path):
            with open(path) as fh:
                return json.load(fh)
        def score(state, info):
            return {"loss": state["value"]}
    """))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    rc = main([str(ck), "--eval", "watch_helpers_cli:score", "--loader", "watch_helpers_cli:load",
               "--pattern", "*.pt", "--mode", "all", "--once", "--metric", "loss"])
    assert rc == 0
    cap = capsys.readouterr()
    out = [json.loads(x) for x in cap.out.splitlines()]
    assert json.loads(cap.err)["summary"]["still_being_written"] == 1
    assert [r["checkpoint"] for r in out] == ["epoch_0000.pt", "epoch_0001.pt", "epoch_0002.pt"]
    assert (ck / "eval.jsonl").exists()
    assert json.loads((ck / "best.json").read_text())["checkpoint"] == "epoch_0001.pt"


def test_scoring_after_the_run_matches_async_eval_during_it(tmp_path):
    """A run with AsyncCheckpoint's default writer, scored afterwards from disk, gives the same
    per-epoch metrics AsyncEval reported in-run."""
    torch = pytest.importorskip("torch")
    from sakura.dispatch.in_thread import InThreadDispatcher
    from sakura.events import OnEpochEnd, OnTrainBegin, OnTrainEnd
    from sakura.runtime import SakuraRuntime
    from sakura.services import AsyncCheckpoint, AsyncEval

    torch.manual_seed(0)
    x, y = torch.randn(64, 8), torch.randint(0, 3, (64,))
    xv, yv = torch.randn(32, 8), torch.randint(0, 3, (32,))

    def build():
        return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))

    def evaluate(model):
        model.eval()
        with torch.no_grad():
            out = model(xv)
        return {"val_loss": float(torch.nn.functional.cross_entropy(out, yv)),
                "val_acc": float((out.argmax(1) == yv).float().mean())}

    model = build()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    snapshots = {}

    def eval_snapshot(epoch, payload):
        m = build()
        m.load_state_dict(payload[epoch])
        return evaluate(m)

    ckdir = tmp_path / "ckpt"
    rt = SakuraRuntime()
    ae = AsyncEval(eval_fn=eval_snapshot, eval_payload=snapshots,
                   dispatcher=InThreadDispatcher(), adaptive=False)
    rt.install(ae)
    rt.install(AsyncCheckpoint(dir=str(ckdir), dispatcher=InThreadDispatcher(), keep=None,
                               state_provider=lambda: {k: v.detach().clone()
                                                       for k, v in model.state_dict().items()}))
    rt.dispatch(OnTrainBegin(model=model, optimizer=opt, train_loader=None, rank=0, world_size=1))
    for epoch in range(4):
        model.train()
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
        snapshots[epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        rt.dispatch(OnEpochEnd(epoch=epoch, model=model, optimizer=opt, metrics={},
                               rank=0, world_size=1))
    rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
    in_run = {h["epoch"]: {k: h[k] for k in ("val_loss", "val_acc")} for h in ae.history}
    assert sorted(in_run) == [0, 1, 2, 3]
    assert (ckdir / TRAIN_END_MARKER).exists()

    w = CheckpointWatcher(str(ckdir), lambda m, info: evaluate(m), model_factory=build,
                          mode="all", results=str(tmp_path / "eval.jsonl"), metric="val_loss",
                          sleep=lambda s: pytest.fail("the run had ended; no polling needed"))
    recs = w.run()
    after = {r["epoch"]: r["metrics"] for r in recs}
    assert after == in_run
    assert w.best is not None and w.best["epoch"] == min(in_run, key=lambda e: in_run[e]["val_loss"])
