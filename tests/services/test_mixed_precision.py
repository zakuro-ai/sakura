"""MixedPrecision: autocast wrapping + GradScaler for fp16."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sakura.events import OnOptimizerStep, OnTrainBegin, OnTrainEnd, OnTrainStepBegin
from sakura.runtime import SakuraRuntime
from sakura.services.mixed_precision import MixedPrecision


class _DummyParam:
    def __init__(self, dtype=torch.float32):
        self.dtype = dtype
        self.grad = torch.zeros(1)


class _DummyModel:
    def parameters(self):
        return iter([_DummyParam()])

    def forward(self, *args, **kwargs):
        return None


class _DummyOptimizer:
    def __init__(self):
        self.stepped = 0
        self.zero_graded = 0

    def step(self, closure=None):
        self.stepped += 1

    def zero_grad(self, set_to_none=True):
        self.zero_graded += 1


class TestMixedPrecision:
    def test_priority_is_10(self):
        s = MixedPrecision(dtype="bf16")
        assert s.priority == 10
        assert s.name == "mixed_precision"

    def test_bf16_does_not_use_grad_scaler(self):
        opt = _DummyOptimizer()
        s = MixedPrecision(dtype="bf16")
        rt = SakuraRuntime()
        rt.install(s)
        rt.dispatch(OnTrainBegin(model=_DummyModel(), optimizer=opt, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        rt.dispatch(OnTrainStepBegin(model=_DummyModel(), batch=("x",), step=0,
                                      rank=0, world_size=1))
        rt.dispatch(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        # MixedPrecision must NOT call opt.step() — the framework's training loop
        # is responsible for stepping. Calling it here would double-step.
        assert opt.stepped == 0
        assert s._scaler is None  # bf16 = no scaler

    def test_fp16_creates_grad_scaler_if_cuda_available(self):
        s = MixedPrecision(dtype="fp16")
        if torch.cuda.is_available():
            opt = _DummyOptimizer()
            rt = SakuraRuntime()
            rt.install(s)
            rt.dispatch(OnTrainBegin(model=_DummyModel(), optimizer=opt, train_loader=None,
                                      val_loader=None, rank=0, world_size=1))
            assert s._scaler is not None
        else:
            # On CPU, MixedPrecision(dtype="fp16") still installs but the scaler is a no-op
            # (autocast on CPU with fp16 is supported via torch.autocast(device_type='cpu')).
            pass

    def test_invalid_dtype_raises_at_install(self):
        rt = SakuraRuntime()
        with pytest.raises(ValueError, match="dtype"):
            rt.install(MixedPrecision(dtype="bogus"))

    def test_bf16_wrap_loss_is_passthrough_optimizer_step_returns_false(self):
        """bf16 has no scaler; loss is unwrapped and the loop owns opt.step()."""
        s = MixedPrecision(dtype="bf16")
        # No on_train_begin needed — no scaler regardless of CUDA.
        loss = torch.tensor(2.0)
        assert s.wrap_loss(loss) is loss  # passthrough (same object)
        opt = _DummyOptimizer()
        assert s.optimizer_step(opt) is False
        assert opt.stepped == 0  # service did not step

    def test_fp16_wrap_loss_and_optimizer_step_with_fake_scaler(self):
        """fp16 path: wrap_loss scales, optimizer_step calls scaler.step+update.

        Validates the protocol on CPU by injecting a fake scaler — the real
        GradScaler is CUDA-gated, so we exercise the contract here. Real
        CUDA validation runs when a GPU is available.
        """
        class _FakeScaler:
            def __init__(self):
                self.scaled_calls = 0
                self.step_calls = 0
                self.update_calls = 0

            def scale(self, loss):
                self.scaled_calls += 1
                return loss * 1024.0  # canonical "fp16 init scale"

            def step(self, opt):
                self.step_calls += 1
                # Real scaler calls opt.step() iff grads finite — fake always does.
                opt.step()

            def update(self):
                self.update_calls += 1

            def unscale_(self, opt):
                pass

        s = MixedPrecision(dtype="fp16")
        s._scaler = _FakeScaler()  # bypass on_train_begin (CUDA-gated)

        # wrap_loss
        loss = torch.tensor(2.0)
        scaled = s.wrap_loss(loss)
        assert float(scaled) == pytest.approx(2048.0)
        assert s._scaler.scaled_calls == 1

        # optimizer_step
        opt = _DummyOptimizer()
        assert s.optimizer_step(opt) is True
        assert s._scaler.step_calls == 1
        assert s._scaler.update_calls == 1
        assert opt.stepped == 1  # scaler.step internally called opt.step()

    def test_fp16_loop_integration_no_double_step_via_runtime(self):
        """End-to-end: runtime.optimizer_step returns True for fp16 — loop must not double-step.

        Mirrors the real bench-harness loop semantics:
            adapter.on_optimizer_step(opt)            # unscale + grad-clip
            if not rt.optimizer_step(opt): opt.step() # scaler.step or fallback

        With a fake scaler installed, scaler.step calls opt.step exactly
        once — and the loop's fallback is skipped. Total: 1 step per batch.
        """
        class _FakeScaler:
            def scale(self, loss): return loss
            def step(self, opt): opt.step()
            def update(self): pass
            def unscale_(self, opt): pass

        opt = _DummyOptimizer()
        s = MixedPrecision(dtype="fp16")
        s._scaler = _FakeScaler()
        rt = SakuraRuntime()
        rt.install(s)

        # Pre-step (unscale + clip — no-op here since fake unscale_ is no-op)
        rt.dispatch(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        # Step — runtime delegates to MixedPrecision; returns True.
        handled = rt.optimizer_step(opt)
        if not handled:
            opt.step()  # would double-step under the old contract

        assert handled is True
        assert opt.stepped == 1  # exactly one step per batch — no double


class TestBf16HardwareGate:
    """bf16 must be hardware-gated: pre-Ampere GPUs have no native bf16 and
    autocast emulates it ~16x slower (measured on a 2080 Ti), so we fall back
    to fp16 (which still hits the tensor cores)."""

    def test_bf16_falls_back_to_fp16_on_pre_ampere(self, monkeypatch):
        # Turing sm_75 — is_bf16_supported() lies (counts emulation), so the
        # gate must use the compute capability directly.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
        s = MixedPrecision(dtype="bf16")
        with pytest.warns(UserWarning, match="bf16"):
            assert s._resolve_dtype("cuda") == torch.float16

    def test_bf16_kept_on_bf16_capable_gpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
        s = MixedPrecision(dtype="bf16")
        assert s._resolve_dtype("cuda") == torch.bfloat16

    def test_auto_picks_fp16_on_pre_ampere(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
        s = MixedPrecision(dtype="auto")
        assert s._resolve_dtype("cuda") == torch.float16

    def test_fp16_is_always_fp16(self):
        # No CUDA needed: fp16 never depends on bf16 support.
        assert MixedPrecision(dtype="fp16")._resolve_dtype("cuda") == torch.float16

    def test_cpu_run_on_pre_ampere_gpu_machine_keeps_bf16_and_no_cuda_scaler(self, monkeypatch):
        import warnings

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))

        cpu_model = torch.nn.Linear(4, 2)
        opt = torch.optim.SGD(cpu_model.parameters(), lr=0.1)

        s_auto = MixedPrecision(dtype="auto")
        assert s_auto._resolve_dtype("cpu") == torch.bfloat16
        s_auto.on_train_begin(OnTrainBegin(model=cpu_model, optimizer=opt, train_loader=None,
                                           val_loader=None, rank=0, world_size=1))
        assert s_auto._scaler is None
        assert cpu_model(torch.randn(2, 4)).dtype == torch.bfloat16
        s_auto.on_train_end(OnTrainEnd(model=cpu_model, history=[], rank=0, world_size=1))

        s_bf16 = MixedPrecision(dtype="bf16")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert s_bf16._resolve_dtype("cpu") == torch.bfloat16
        assert [w for w in caught if "bf16" in str(w.message)] == []

        s_fp16 = MixedPrecision(dtype="fp16")
        s_fp16.on_train_begin(OnTrainBegin(model=cpu_model, optimizer=opt, train_loader=None,
                                           val_loader=None, rank=0, world_size=1))
        assert s_fp16._scaler is None
        s_fp16.on_train_end(OnTrainEnd(model=cpu_model, history=[], rank=0, world_size=1))

    def test_on_train_end_preserves_compile_and_prior_forward_wrapper(self):
        from sakura.services.compile import Compile

        # 1. MixedPrecision (priority 10) + Compile (priority 20): Compile's wrapper must not be deleted.
        model = torch.nn.Linear(4, 2)
        rt = SakuraRuntime()
        mp = MixedPrecision(dtype="bf16")
        comp = Compile(backend="aot_eager")
        rt.install(mp)
        rt.install(comp)
        rt.dispatch(OnTrainBegin(model=model, optimizer=None, train_loader=None,
                                  val_loader=None, rank=0, world_size=1))
        compiled_forward = model.forward
        assert compiled_forward is not mp._wrapped_forward
        assert model(torch.randn(2, 4)).dtype == torch.bfloat16

        rt.dispatch(OnTrainEnd(model=model, history=[], rank=0, world_size=1))
        assert model.forward is compiled_forward
        assert model(torch.randn(2, 4)).dtype == torch.float32

        # 2. Pre-existing instance forward wrapper is restored instead of deleted.
        model2 = torch.nn.Linear(4, 2)
        orig = model2.forward

        def custom_forward(x):
            return orig(x) + 1.0

        model2.forward = custom_forward
        mp2 = MixedPrecision(dtype="bf16")
        mp2.on_train_begin(OnTrainBegin(model=model2, optimizer=None, train_loader=None,
                                        val_loader=None, rank=0, world_size=1))
        assert model2.forward is not custom_forward
        mp2.on_train_end(OnTrainEnd(model=model2, history=[], rank=0, world_size=1))
        assert model2.forward is custom_forward

    def test_unscale_guarded_by_scaled_this_step(self):
        class _CountingScaler:
            def __init__(self):
                self.unscale_calls = 0

            def scale(self, loss):
                return loss

            def unscale_(self, opt):
                self.unscale_calls += 1

            def step(self, opt):
                opt.step()

            def update(self):
                pass

        opt = _DummyOptimizer()
        s = MixedPrecision(dtype="fp16")
        scaler = _CountingScaler()
        s._scaler = scaler

        # HF/Lightning adapters emit OnOptimizerStep without calling wrap_loss: must not unscale_.
        s.on_optimizer_step(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        assert scaler.unscale_calls == 0

        # Calling wrap_loss once allows one unscale_; a duplicate OnOptimizerStep must not double-unscale.
        s.wrap_loss(torch.tensor(1.0))
        s.on_optimizer_step(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        s.on_optimizer_step(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        assert scaler.unscale_calls == 1

    def test_resolve_dtype_passes_full_torch_device_to_get_device_capability(self, monkeypatch):
        seen_devices = []

        def fake_cap(device=None):
            seen_devices.append(device)
            # GPU 0 is Ampere (8, 0), GPU 1 is Turing (7, 5)
            if device == torch.device("cuda:1"):
                return (7, 5)
            return (8, 0)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", fake_cap)

        class _Gpu1Param:
            device = torch.device("cuda:1")

        class _Gpu1Model:
            def parameters(self):
                return iter([_Gpu1Param()])

            def forward(self, *args, **kwargs):
                return None

        s = MixedPrecision(dtype="auto")
        assert s._device_from(_Gpu1Model()) == torch.device("cuda:1")
        assert s._resolve_dtype(torch.device("cuda:1")) == torch.float16
        assert s._resolve_dtype(torch.device("cuda:0")) == torch.bfloat16
        assert seen_devices == [torch.device("cuda:1"), torch.device("cuda:0")]

    def test_loss_scale_validation_and_fixed_scale_never_drifts(self):
        for bad in (True, False, 0, -1.0, float("nan"), float("inf"), float("-inf"), "static"):
            with pytest.raises(ValueError, match="loss_scale"):
                MixedPrecision(dtype="fp16", loss_scale=bad)  # type: ignore[arg-type]

        class _RecordingScaler:
            def __init__(self):
                self.update_args = []

            def scale(self, loss):
                return loss

            def step(self, opt):
                opt.step()

            def update(self, new_scale=None):
                self.update_args.append(new_scale)

            def unscale_(self, opt):
                pass

        s_fixed = MixedPrecision(dtype="fp16", loss_scale=512.0)
        scaler = _RecordingScaler()
        s_fixed._scaler = scaler
        opt = _DummyOptimizer()
        s_fixed.wrap_loss(torch.tensor(1.0))
        assert s_fixed.optimizer_step(opt) is True
        assert scaler.update_args == [512.0]

        s_dyn = MixedPrecision(dtype="fp16", loss_scale="dynamic")
        scaler_dyn = _RecordingScaler()
        s_dyn._scaler = scaler_dyn
        s_dyn.wrap_loss(torch.tensor(1.0))
        assert s_dyn.optimizer_step(opt) is True
        assert scaler_dyn.update_args == [None]

    def test_optimizer_step_without_wrap_loss_falls_back_without_assertion_error(self):
        class _StrictScaler:
            def __init__(self):
                self.scaled = False
                self.step_calls = 0

            def scale(self, loss):
                self.scaled = True
                return loss

            def unscale_(self, opt):
                if not self.scaled:
                    raise AssertionError("unscale_() called before scale()")

            def step(self, opt):
                if not self.scaled:
                    raise AssertionError("step() has been called before scale().")
                self.step_calls += 1
                opt.step()

            def update(self, new_scale=None):
                self.scaled = False

        opt = _DummyOptimizer()
        s = MixedPrecision(dtype="fp16")
        scaler = _StrictScaler()
        s._scaler = scaler

        # Without wrap_loss: must fall back cleanly to opt.step() without calling scaler.step()
        s.on_optimizer_step(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        assert s.optimizer_step(opt) is True
        assert opt.stepped == 1
        assert scaler.step_calls == 0

        # With wrap_loss: drives through scaler.step() + scaler.update()
        s.wrap_loss(torch.tensor(1.0))
        s.on_optimizer_step(OnOptimizerStep(optimizer=opt, rank=0, world_size=1))
        assert s.optimizer_step(opt) is True
        assert opt.stepped == 2
        assert scaler.step_calls == 1

        # Next step without wrap_loss again falls back cleanly
        assert s.optimizer_step(opt) is True
        assert opt.stepped == 3
        assert scaler.step_calls == 1
