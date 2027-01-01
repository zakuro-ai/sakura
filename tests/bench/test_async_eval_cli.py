"""sakura-bench CLI: --service async_eval bridges to workload.eval_fn."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sakura.bench.__main__ import _build_services, _make_async_eval
from sakura.bench.harness import SakuraRunner, Workload


def _make_synthetic_overlap_workload() -> Workload:
    """Tiny workload (3 epochs × 16 batches × eval=64 batches) — exercises
    the overlap path without making the test slow."""
    def make_model():
        return torch.nn.Sequential(
            torch.nn.Linear(8, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 4),
        )

    def make_loader(n=128):
        torch.manual_seed(0)
        ds = torch.utils.data.TensorDataset(
            torch.randn(n, 8), torch.randint(0, 4, (n,))
        )
        return torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)

    def eval_fn(model, loader):
        # Reference impl — used by baseline path only when async_eval is
        # NOT installed. The CLI bridge replaces this with its own
        # tensor-slice path inside the eval thread.
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in loader:
                logits = model(x)
                correct += int((logits.argmax(dim=-1) == y).sum())
                total += int(y.numel())
        return {"val_acc": correct / max(total, 1)}

    return Workload(
        name="async-eval-bridge-test",
        tier="smoke",
        make_model=make_model,
        make_train_loader=make_loader,
        make_val_loader=make_loader,
        eval_fn=eval_fn,
        epochs=3,
    )


def test_make_async_eval_thread_dispatcher():
    """The factory's eval fn scores the snapshot submitted with each eval (no shared weights dict)."""
    wl = _make_synthetic_overlap_workload()
    svc = _make_async_eval("thread", wl)
    assert svc.name == "async_eval"
    assert not hasattr(svc, "_bench_snapshot")
    assert svc._pass_snapshot is True
    model = wl.make_model()
    snapshot = {"version": 1, "step": 0, "epoch": 0, "ema": None,
                "state_dict": {k: v.clone() for k, v in model.state_dict().items()}}
    scored = svc._eval_fn(0, None, snapshot=snapshot)
    assert set(scored) == {"val_loss", "val_acc", "epoch"}
    assert svc._eval_fn(0, None, snapshot=None)["reason"] == "no-snapshot"


def test_make_async_eval_unknown_kind_raises():
    wl = _make_synthetic_overlap_workload()
    with pytest.raises(ValueError, match=r"thread.*local.*in_thread"):
        _make_async_eval("bogus", wl)


def test_build_services_passes_workload_to_async_eval_factory():
    wl = _make_synthetic_overlap_workload()
    services = _build_services(["telemetry", "async_eval:in_thread"], wl)
    assert [s.name for s in services] == ["telemetry", "async_eval"]
    assert services[1]._pass_snapshot is True


def test_sakura_runner_with_async_eval_completes_and_reports_metrics():
    """End-to-end: sakura+async_eval bridges through to workload.eval_fn,
    final metrics on the RunReport are populated, and the report carries
    'async_eval' as an installed service."""
    wl = _make_synthetic_overlap_workload()
    svc = _make_async_eval("in_thread", wl)  # synchronous for test determinism
    runner = SakuraRunner(framework="pytorch-ddp", services=[svc])
    report = runner.run(wl)

    assert report.workload == "async-eval-bridge-test"
    assert "async_eval" in report.sakura_services
    assert "val_acc" in report.final_metrics
    assert isinstance(report.final_metrics["val_acc"], float)
    # AsyncEval ran one eval per epoch (3 total).
    assert len(svc.history) == 3
    assert all("val_acc" in h for h in svc.history)


def test_sakura_runner_with_async_eval_reports_eval_lag_and_duty():
    wl = _make_synthetic_overlap_workload()
    svc = _make_async_eval("in_thread", wl)
    report = SakuraRunner(framework="pytorch-ddp", services=[svc]).run(wl)
    assert report.eval_lag_steps_median is not None and report.eval_lag_steps_median >= 0
    assert report.eval_lag_steps_p95 is not None and report.eval_lag_steps_p95 >= report.eval_lag_steps_median
    assert report.eval_duty_cycle is not None and report.eval_duty_cycle > 0


def test_make_async_eval_streaming_options():
    wl = _make_synthetic_overlap_workload()
    svc = _make_async_eval("in_thread,every_steps=5,duty=0.2,max_every_steps=40", wl)
    assert svc._every_steps == 5 and svc._target_duty == 0.2 and svc._max_every_steps == 40
    report = SakuraRunner(framework="pytorch-ddp", services=[svc]).run(wl)
    assert report.eval_trainer_blocked_s is not None
    with pytest.raises(ValueError, match="unknown async_eval option"):
        _make_async_eval("thread,bogus=1", wl)


def test_bridged_eval_fn_handles_dict_batches_like_distilbert():
    """Workloads yielding (dict[str, Tensor], labels) tuples (e.g. distilbert-sst2)
    must collate per dict key in _materialize_val instead of crashing torch.cat(xs)."""
    class _DictModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(32, 8)
            self.head = torch.nn.Linear(8, 2)

        def forward(self, x):
            ids = x["input_ids"]
            mask = x["attention_mask"].unsqueeze(-1).float()
            pooled = (self.emb(ids) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            return self.head(pooled)

    def make_loader():
        torch.manual_seed(0)
        batches = []
        for _ in range(3):
            x = {
                "input_ids": torch.randint(0, 32, (6, 8)),
                "attention_mask": torch.ones((6, 8), dtype=torch.long),
            }
            y = torch.randint(0, 2, (6,))
            batches.append((x, y))
        return batches

    def eval_fn(model, loader):
        return {"val_acc": 0.5, "val_loss": 0.7}

    wl = Workload(
        name="dict-batch-test",
        tier="smoke",
        make_model=_DictModel,
        make_train_loader=make_loader,
        make_val_loader=make_loader,
        eval_fn=eval_fn,
        epochs=1,
    )
    svc = _make_async_eval("in_thread", wl)
    model = wl.make_model()
    snap = {"version": 1, "step": 0, "epoch": 0, "ema": None,
            "state_dict": {k: v.clone() for k, v in model.state_dict().items()}}
    scored = svc._eval_fn(0, None, snapshot=snap)
    assert set(scored) == {"val_loss", "val_acc", "epoch"}
    assert scored["val_loss"] > 0.0 and 0.0 <= scored["val_acc"] <= 1.0


@pytest.mark.parametrize("layout", ["BVT", "BTV"])
def test_bridged_eval_fn_handles_3d_lm_logits_both_layouts(layout):
    """3D causal-LM logits — both (B, V, T) like gpt2 GPTLMWrapper and (B, T, V) —
    against 2D (B, T) targets must compute exact cross-entropy without shape errors."""
    vocab, seq_len = 24, 6

    class _LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, 8)
            self.head = torch.nn.Linear(8, vocab)

        def forward(self, idx):
            logits = self.head(self.emb(idx))  # (B, T, V)
            return logits.transpose(1, 2) if layout == "BVT" else logits

    def make_loader():
        torch.manual_seed(7)
        ds = torch.utils.data.TensorDataset(
            torch.randint(0, vocab, (12, seq_len)),
            torch.randint(0, vocab, (12, seq_len)),
        )
        return torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)

    wl = Workload(
        name=f"lm-{layout}",
        tier="smoke",
        make_model=_LM,
        make_train_loader=make_loader,
        make_val_loader=make_loader,
        eval_fn=lambda m, loader: {"val_loss": 0.0},
        epochs=1,
        tokens_per_sample=seq_len,
    )
    svc = _make_async_eval("in_thread", wl)
    model = wl.make_model()
    snap = {"version": 1, "step": 0, "epoch": 0, "ema": None,
            "state_dict": {k: v.clone() for k, v in model.state_dict().items()}}
    scored = svc._eval_fn(0, None, snapshot=snap)
    assert {"val_loss", "val_acc", "epoch", "perplexity"} <= set(scored)
    assert scored["val_loss"] > 0.0 and scored["perplexity"] >= 1.0
    assert 0.0 <= scored["val_acc"] <= 1.0
