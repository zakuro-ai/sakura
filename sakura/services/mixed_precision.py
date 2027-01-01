"""MixedPrecision — autocast wrapping + optional GradScaler for fp16.

Knobs:
- dtype: "fp16" | "bf16" | "fp8" | "auto"
- loss_scale: float | "dynamic" | None (only for fp16)
- grad_clip: float | None (applied after unscale)

bf16 / fp8 / auto don't use a GradScaler. fp16 does. CPU autocast for fp16 is
supported via torch.autocast(device_type='cpu', dtype=torch.float16) but the
GradScaler is a no-op on CPU.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Literal, Optional, Union

from sakura.events import OnOptimizerStep, OnTrainBegin, OnTrainEnd, OnTrainStepBegin
from sakura.service import BaseService


_VALID_DTYPES = ("fp16", "bf16", "fp8", "auto")


class MixedPrecision(BaseService):
    name = "mixed_precision"
    priority = 10

    def __init__(
        self,
        *,
        dtype: Literal["fp16", "bf16", "fp8", "auto"] = "auto",
        loss_scale: Union[float, Literal["dynamic"], None] = "dynamic",
        grad_clip: Optional[float] = None,
        cache_enabled: bool = True,
    ):
        super().__init__()
        if dtype not in _VALID_DTYPES:
            raise ValueError(f"dtype must be one of {_VALID_DTYPES}, got {dtype!r}")
        if loss_scale is not None and loss_scale != "dynamic":
            if (
                isinstance(loss_scale, bool)
                or not isinstance(loss_scale, (int, float))
                or not math.isfinite(float(loss_scale))
                or float(loss_scale) <= 0.0
            ):
                raise ValueError(
                    f"loss_scale must be 'dynamic', None, or a finite positive float, got {loss_scale!r}"
                )
            loss_scale = float(loss_scale)
        self._dtype = dtype
        self._loss_scale = loss_scale
        self._grad_clip = grad_clip
        self._cache_enabled = cache_enabled
        self._scaler: Optional[Any] = None
        self._autocast_ctx: Optional[Any] = None
        self._original_forward: Optional[bool] = None
        self._wrapped_forward: Optional[Any] = None
        self._prior_forward_attr: Optional[tuple[bool, Any]] = None
        self._autocast_active = False
        self._scaled_this_step = False
        self._step_needs_scaler = False
        self._bf16_fallback_warned = False

    def on_install(self, runtime: Any) -> None:
        # No-op at install — we wait for OnTrainBegin to inspect the model device.
        pass

    def on_train_begin(self, event: OnTrainBegin) -> None:
        import torch

        self._scaler = None
        self._scaled_this_step = False
        self._step_needs_scaler = False
        self._autocast_active = False

        # Determine device + actual dtype.
        device = self._device_from(event.model)
        device_type = device.type
        actual_dtype = self._resolve_dtype(device)

        # GradScaler only for CUDA fp16 (never initialize CUDA GradScaler for CPU runs).
        if actual_dtype == torch.float16 and device_type == "cuda" and torch.cuda.is_available():
            init_scale = (
                2.0 ** 16
                if self._loss_scale in (None, "dynamic")
                else float(self._loss_scale)
            )
            # Prefer torch.amp.GradScaler (torch 2.x new API); fall back to
            # torch.cuda.amp.GradScaler for older torch versions.
            if hasattr(torch.amp, "GradScaler"):
                self._scaler = torch.amp.GradScaler(
                    device="cuda",
                    enabled=True,
                    init_scale=init_scale,
                )
            else:
                self._scaler = torch.cuda.amp.GradScaler(
                    enabled=True,
                    init_scale=init_scale,
                )

        # Wrap forward with autocast for the duration of training, preserving any prior instance forward.
        model_dict = getattr(event.model, "__dict__", None)
        if isinstance(model_dict, dict) and "forward" in model_dict:
            self._prior_forward_attr = (True, model_dict["forward"])
        else:
            self._prior_forward_attr = (False, None)
        original_forward = event.model.forward
        autocast_dtype = actual_dtype
        self._autocast_active = True

        def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
            if not self._autocast_active:
                return original_forward(*args, **kwargs)
            with torch.autocast(device_type=device_type, dtype=autocast_dtype,
                                enabled=True, cache_enabled=self._cache_enabled):
                return original_forward(*args, **kwargs)

        # Stash wrapper identity and prior attr so on_train_end never clobbers downstream wrappers (e.g. Compile).
        self._wrapped_forward = _wrapped_forward
        self._original_forward = True  # sentinel: wrapping is active
        event.model.forward = _wrapped_forward

    def on_train_end(self, event: OnTrainEnd) -> None:
        self._autocast_active = False
        if self._wrapped_forward is not None:
            if getattr(event.model, "forward", None) is self._wrapped_forward:
                had_attr, prior_val = self._prior_forward_attr or (False, None)
                if had_attr:
                    event.model.forward = prior_val
                else:
                    try:
                        del event.model.forward
                    except AttributeError:
                        pass  # model already exposes class descriptor without an instance override
            self._wrapped_forward = None
            self._prior_forward_attr = None
        self._original_forward = None
        self._scaled_this_step = False
        self._step_needs_scaler = False

    def on_train_step_begin(self, event: OnTrainStepBegin) -> None:
        # Enter autocast context. We rely on caller to wrap the forward.
        # Plan 3 stores the context manager but does NOT auto-wrap forward —
        # framework adapters (Plan 4) integrate this with each framework's
        # model forward step. For Plan 3 the context is a no-op stash.
        pass

    def on_optimizer_step(self, event: OnOptimizerStep) -> None:
        """Pre-step hook: unscale (fp16) and clip gradients.

        For fp16: unscales in place so subsequent ops (grad-clip here, and
        the scaler's own step in optimizer_step()) see real magnitudes.
        Does NOT call opt.step() — that's coordinated by
        SakuraRuntime.optimizer_step which delegates to this service's
        optimizer_step() method (returns True for fp16, False otherwise).
        """
        opt = event.optimizer
        if opt is None:
            return
        if self._scaler is not None and self._scaled_this_step:
            self._scaler.unscale_(opt)
            self._scaled_this_step = False
        if self._grad_clip is not None:
            import torch

            params = []
            for group in opt.param_groups:
                params.extend(group["params"])
            torch.nn.utils.clip_grad_norm_(params, self._grad_clip)

    # ............................................. runtime-coordinated hooks

    def wrap_loss(self, loss: Any) -> Any:
        """fp16: scale the loss so backward produces representable gradients.

        bf16/fp8/auto: passthrough. Called by SakuraRuntime.scale_loss
        before the loop's loss.backward().
        """
        if self._scaler is not None:
            self._scaled_this_step = True
            self._step_needs_scaler = True
            return self._scaler.scale(loss)
        return loss

    def optimizer_step(self, optimizer: Any) -> bool:
        """fp16: drive the step via scaler (inf/nan check + scale-factor update).

        Returns True for fp16 so the loop's default opt.step() is skipped.
        Returns False otherwise. If ``wrap_loss`` did not scale a loss for this
        step, falls back directly to ``optimizer.step()`` without invoking
        ``scaler.step()`` (which would raise ``AssertionError``). When a fixed
        float ``loss_scale`` is configured, passes it to ``scaler.update(...)``
        so the scale never dynamically drifts.
        """
        if self._scaler is None:
            return False
        self._scaled_this_step = False
        if not self._step_needs_scaler:
            optimizer.step()
            return True
        self._step_needs_scaler = False
        self._scaler.step(optimizer)
        if isinstance(self._loss_scale, float):
            self._scaler.update(self._loss_scale)
        else:
            self._scaler.update()
        return True

    # ............................................................. helpers

    def _device_from(self, model: Any) -> Any:
        import torch

        try:
            p = next(iter(model.parameters()))
            dev = getattr(p, "device", None)
            if isinstance(dev, torch.device):
                return dev
            if isinstance(dev, str):
                return torch.device(dev)
            return torch.device("cpu")
        except Exception:
            return torch.device("cpu")

    def _resolve_dtype(self, device: Any) -> Any:
        import torch

        dev = device if isinstance(device, torch.device) else torch.device(device)
        cuda = dev.type == "cuda" and torch.cuda.is_available()
        # Native bf16 requires compute capability >= 8.0 (Ampere). Pre-Ampere
        # GPUs (sm < 80, e.g. Turing 2080 Ti) have NO bf16 datapath: autocast
        # bf16 falls back to emulation that is catastrophically slow (measured
        # ~16x slowdown on a 2080 Ti), while fp16 runs on the tensor cores.
        # NOTE: torch.cuda.is_bf16_supported() returns True on Turing because it
        # counts *emulation* as "supported", so we check the capability directly.
        bf16_native = cuda and torch.cuda.get_device_capability(dev)[0] >= 8

        if self._dtype == "auto":
            if cuda:
                return torch.bfloat16 if bf16_native else torch.float16
            return torch.bfloat16  # CPU autocast handles bf16 fine

        if self._dtype == "fp16":
            return torch.float16
        if self._dtype == "fp8":
            return torch.float8_e4m3fn if hasattr(torch, "float8_e4m3fn") else torch.bfloat16

        # explicit bf16: hardware-gate it on CUDA, falling back to fp16 (which
        # still gets the GradScaler path below) rather than emulated bf16.
        if cuda and not bf16_native:
            if not self._bf16_fallback_warned:
                warnings.warn(
                    "mixed_precision: bf16 requested but this GPU has no native bf16 "
                    "(pre-Ampere, e.g. Turing); falling back to fp16 to avoid a large "
                    "emulation slowdown.",
                    stacklevel=2,
                )
                self._bf16_fallback_warned = True
            return torch.float16
        return torch.bfloat16


__all__ = ["MixedPrecision"]
