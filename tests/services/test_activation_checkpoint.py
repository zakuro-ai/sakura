"""ActivationCheckpoint: wrap matching submodules with torch.utils.checkpoint."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sakura.events import OnTrainBegin
from sakura.runtime import SakuraRuntime
from sakura.services.activation_checkpoint import ActivationCheckpoint


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.lin(x)


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.b1 = _Block()
        self.b2 = _Block()
        self.b3 = _Block()


class TestActivationCheckpoint:
    def test_priority_is_15(self):
        s = ActivationCheckpoint(target_types=(_Block,))
        assert s.priority == 15
        assert s.name == "activation_checkpoint"

    def test_wraps_all_target_modules(self):
        s = ActivationCheckpoint(target_types=(_Block,), selective=True)
        net = _Net()
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=net, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        # All 3 blocks should have their forward wrapped.
        assert s.wrapped_count == 3

    def test_selective_int_wraps_every_n(self):
        s = ActivationCheckpoint(target_types=(_Block,), selective=2)
        net = _Net()
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=net, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        # Wraps every 2nd block: b1 (idx 0), b3 (idx 2) → 2 wrapped.
        assert s.wrapped_count == 2

    def test_selective_false_wraps_zero_layers(self):
        s = ActivationCheckpoint(target_types=(_Block,), selective=False)
        net = _Net()
        orig_forwards = [b.forward for b in (net.b1, net.b2, net.b3)]
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=net, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        assert s.wrapped_count == 0
        assert [b.forward for b in (net.b1, net.b2, net.b3)] == orig_forwards

    def test_skips_checkpoint_in_eval_and_no_grad_modes(self, monkeypatch):
        import torch.utils.checkpoint as ck

        calls = []
        orig_ckpt = ck.checkpoint

        def spy_ckpt(fn, *args, **kwargs):
            calls.append(fn)
            return orig_ckpt(fn, *args, **kwargs)

        monkeypatch.setattr(ck, "checkpoint", spy_ckpt)

        s = ActivationCheckpoint(target_types=(_Block,), selective=True)
        net = _Net()
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=net, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))

        x = torch.randn(2, 4, requires_grad=True)
        # Train mode with grad enabled -> checkpoint runs
        net.train()
        _ = net.b1(x)
        assert len(calls) == 1

        # Eval mode -> skips checkpoint even with grad enabled
        net.eval()
        _ = net.b1(x)
        assert len(calls) == 1

        # Train mode under torch.no_grad() -> skips checkpoint
        net.train()
        with torch.no_grad():
            _ = net.b1(x)
        assert len(calls) == 1

    def test_on_train_end_restores_forward_and_repeated_train_begin_never_double_wraps(self, monkeypatch):
        import torch.utils.checkpoint as ck
        from sakura.events import OnTrainEnd

        calls = []
        orig_ckpt = ck.checkpoint

        def spy_ckpt(fn, *args, **kwargs):
            calls.append(fn)
            return orig_ckpt(fn, *args, **kwargs)

        monkeypatch.setattr(ck, "checkpoint", spy_ckpt)

        net = _Net()
        # Give b2 a custom instance forward override to verify instance overrides are preserved too
        b2_orig = net.b2.forward

        def custom_b2_forward(x):
            return b2_orig(x) + 1.0

        net.b2.forward = custom_b2_forward
        b1_orig_bound = net.b1.forward

        s = ActivationCheckpoint(target_types=(_Block,), selective=True)
        rt = SakuraRuntime()
        rt.install(s)

        # Call OnTrainBegin twice in a row without OnTrainEnd -> must NOT double-wrap!
        rt.dispatch(OnTrainBegin(model=net, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        rt.dispatch(OnTrainBegin(model=net, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        assert s.wrapped_count == 3
        x = torch.randn(2, 4, requires_grad=True)
        _ = net.b1(x)
        assert len(calls) == 1  # single wrapper, not nested!

        # OnTrainEnd restores class method on b1 and custom instance forward on b2
        rt.dispatch(OnTrainEnd(model=net, history=[], rank=0, world_size=1))
        assert s.wrapped_count == 0
        assert "forward" not in net.b1.__dict__
        assert net.b1.forward == b1_orig_bound
        assert net.b2.forward is custom_b2_forward
        _ = net.b1(x)
        assert len(calls) == 1  # no longer checkpointed after train end
