"""ZeRO1: sharded optimizer wrap (Plan 3: single-rank correctness only)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sakura.events import OnOptimizerStep, OnTrainBegin
from sakura.runtime import SakuraRuntime
from sakura.services.zero1 import ZeRO1


class _Lin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 2)


class TestZeRO1SingleRank:
    def test_priority_and_name(self):
        s = ZeRO1()
        assert s.priority == 30
        assert s.name == "zero1"

    def test_wraps_optimizer_at_train_begin_and_steps(self):
        model = _Lin()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        s = ZeRO1()
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=model, optimizer=opt, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        # Make a fake gradient so step does something.
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        # Step via the event; world_size=1 means no actual sharding happens —
        # just a passthrough — but the wrap must not break.
        rt.dispatch(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        # Optimizer should have stepped without error.

    def test_world_size_1_is_passthrough(self):
        """world_size=1 → no sharding. ZeRO1 claims the step and it is identical to opt.step()."""
        model = _Lin()
        ref = _Lin()
        ref.load_state_dict(model.state_dict())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        ref_opt = torch.optim.Adam(ref.parameters(), lr=1e-3)
        s = ZeRO1()
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=model, optimizer=opt, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        for p in list(model.parameters()) + list(ref.parameters()):
            p.grad = torch.ones_like(p)
        before = [p.detach().clone() for p in model.parameters()]
        # The event is bookkeeping only: the step is claimed through the runtime.
        rt.dispatch(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        assert all(torch.equal(b, p.detach()) for b, p in zip(before, model.parameters()))
        assert rt.optimizer_step(opt) is True
        ref_opt.step()
        after = [p.detach().clone() for p in model.parameters()]
        # Params moved (Adam step took effect), exactly as a plain opt.step() moves them:
        assert any(not torch.allclose(b, a) for b, a in zip(before, after))
        assert all(torch.equal(a, r.detach()) for a, r in zip(after, ref.parameters()))

    def test_on_train_begin_with_none_optimizer_does_not_crash(self):
        model = _Lin()
        s = ZeRO1()
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=model, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=2))
        assert s._sharded is None
        assert rt.optimizer_step(torch.optim.SGD(model.parameters(), lr=0.1)) is False

    def test_bucket_size_mb_wired_to_sharded_optimizer_and_validated(self):
        with pytest.raises(ValueError, match="bucket_size_mb"):
            ZeRO1(bucket_size_mb=0)
        with pytest.raises(ValueError, match="bucket_size_mb"):
            ZeRO1(bucket_size_mb=False)

        model = _Lin()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        s = ZeRO1(bucket_size_mb=4)
        s.on_train_begin(OnTrainBegin(model=model, optimizer=opt, train_loader=None,
                                      val_loader=None, rank=0, world_size=2))
        assert s._sharded is not None
        assert s._sharded._bucket_bytes == 4 * 1024 * 1024
