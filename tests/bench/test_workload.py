"""Workload dataclass tests."""
from __future__ import annotations

from sakura.bench.harness import Workload


def test_workload_carries_required_fields():
    w = Workload(
        name="dummy",
        tier="smoke",
        make_model=lambda: object(),
        make_train_loader=lambda: [(1, 2)],
        make_val_loader=lambda: [(3, 4)],
        eval_fn=lambda model, payload: {"loss": 0.0},
        epochs=1,
    )
    assert w.name == "dummy"
    assert w.tier == "smoke"
    assert w.epochs == 1
    assert w.metric_target is None


def test_workload_metric_target_optional():
    w = Workload(
        name="x", tier="ci",
        make_model=lambda: None,
        make_train_loader=lambda: [],
        make_val_loader=lambda: [],
        eval_fn=lambda m, p: {},
        epochs=3,
        metric_target=("val_acc", 0.85),
    )
    assert w.metric_target == ("val_acc", 0.85)


def test_asr_cer_matches_reference_dp():
    import random

    from sakura.bench.workloads.asr import _cer

    def ref_cer(ref, hyp):
        if not ref:
            return 1.0 if hyp else 0.0
        prev = list(range(len(hyp) + 1))
        for i, r in enumerate(ref, 1):
            cur = [i]
            for j, h in enumerate(hyp, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
            prev = cur
        return prev[-1] / len(ref)

    assert _cer([], []) == 0.0
    assert _cer([], [1, 2]) == 1.0
    assert _cer([1] * 300, [1] * 300) == 0.0
    assert _cer([1] * 300, [2] * 300) == 1.0

    rng = random.Random(99)
    for _ in range(150):
        ref = [rng.randint(1, 28) for _ in range(rng.choice([0, 1, rng.randint(2, 40), rng.randint(60, 280)]))]
        hyp = [rng.randint(1, 28) for _ in range(rng.choice([0, 1, rng.randint(2, 40), rng.randint(60, 280)]))]
        assert _cer(ref, hyp) == ref_cer(ref, hyp)
