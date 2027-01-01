"""ActivationCheckpoint — wrap matching submodules with torch.utils.checkpoint."""
from __future__ import annotations

from typing import Any, Callable, Literal, Union

from sakura.events import OnTrainBegin, OnTrainEnd
from sakura.service import BaseService


class ActivationCheckpoint(BaseService):
    name = "activation_checkpoint"
    priority = 15

    def __init__(
        self,
        *,
        target_types: tuple[type, ...] = (),
        selective: Union[bool, int, Literal["auto"]] = True,
        non_reentrant: bool = True,
        preserve_rng_state: bool = True,
    ):
        super().__init__()
        if not target_types:
            raise ValueError("target_types must include at least one nn.Module subclass")
        self._target_types = target_types
        self._selective = selective
        self._non_reentrant = non_reentrant
        self._preserve_rng_state = preserve_rng_state
        self.wrapped_count = 0
        self._wrapped: list[tuple[Any, Callable[..., Any], tuple[bool, Any]]] = []

    def _restore(self) -> None:
        for mod, wrapped_forward, (had_attr, prior_val) in self._wrapped:
            if getattr(mod, "forward", None) is wrapped_forward:
                if had_attr:
                    mod.forward = prior_val
                else:
                    try:
                        del mod.forward
                    except AttributeError:
                        pass  # class descriptor already restored without an instance override
        self._wrapped.clear()
        self.wrapped_count = 0

    def on_train_begin(self, event: OnTrainBegin) -> None:
        import torch
        import torch.utils.checkpoint as _ck

        # Restore any prior wrapping first so repeated on_train_begin never double-wraps.
        self._restore()

        target_modules: list[Any] = []
        for module in event.model.modules():
            if isinstance(module, self._target_types):
                target_modules.append(module)

        if isinstance(self._selective, bool):
            wrap_indices = set(range(len(target_modules))) if self._selective else set()
        elif isinstance(self._selective, int):
            n = max(1, int(self._selective))
            wrap_indices = set(range(0, len(target_modules), n))
        elif self._selective == "auto":
            # Wrap every other one.
            wrap_indices = set(range(0, len(target_modules), 2))
        else:
            wrap_indices = set()

        for i, mod in enumerate(target_modules):
            if i not in wrap_indices:
                continue
            mod_dict = getattr(mod, "__dict__", None)
            if isinstance(mod_dict, dict) and "forward" in mod_dict:
                prior: tuple[bool, Any] = (True, mod_dict["forward"])
            else:
                prior = (False, None)
            original_forward = mod.forward
            use_reentrant = not self._non_reentrant
            preserve_rng = self._preserve_rng_state

            def make_wrapper(target_mod: Any, orig: Callable[..., Any]) -> Callable[..., Any]:
                def _ckpt_forward(*args: Any, **kwargs: Any) -> Any:
                    if not torch.is_grad_enabled() or not target_mod.training:
                        return orig(*args, **kwargs)
                    return _ck.checkpoint(
                        orig, *args, use_reentrant=use_reentrant,
                        preserve_rng_state=preserve_rng, **kwargs,
                    )
                return _ckpt_forward

            wrapped = make_wrapper(mod, original_forward)
            mod.forward = wrapped
            self._wrapped.append((mod, wrapped, prior))
            self.wrapped_count += 1

    def on_train_end(self, event: OnTrainEnd) -> None:
        self._restore()


__all__ = ["ActivationCheckpoint"]
