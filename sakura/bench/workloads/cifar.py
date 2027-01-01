"""CIFAR-10 + ResNet-50 workload (CI tier).

Smoke variant: 1 epoch with batch size 64 on a small subset (256 train,
64 val), runs in ~30s on CPU. Real CIFAR-10 via torchvision when network
is available; synthetic 3×32×32 random tensors otherwise.
"""
from __future__ import annotations

import math
import os
import queue
import tempfile
import threading
from typing import Any, cast

import torch

from sakura.bench.harness import Workload


def _download_cifar_with_budget(cache_dir: str, transform: Any) -> tuple[Any, Any]:
    """torchvision CIFAR-10 download bounded by a wall-clock budget.

    The upstream mirror (cs.toronto.edu) intermittently throttles to ~33 KB/s;
    a 170 MB tarball then takes >80 min and a CI job dies at its timeout with
    pytest reported as an orphan process. A slow transfer raises nothing, so
    the synthetic-data fallback in the caller never triggers. Run the download
    in a daemon thread (must not block interpreter exit) and convert budget
    expiry into an exception the caller's fallback path already handles.
    """
    raw_budget = os.environ.get("SAKURA_DATASET_BUDGET_S", "180")
    try:
        budget_s = float(raw_budget)
    except ValueError:
        raise ValueError(
            f"SAKURA_DATASET_BUDGET_S must be a finite number, got {raw_budget!r}"
        ) from None
    if not math.isfinite(budget_s):
        raise ValueError(
            f"SAKURA_DATASET_BUDGET_S must be a finite number, got {raw_budget!r}"
        )
    # Budget <= 0 means "don't even try". Expiring the budget does not stop the
    # transfer: the daemon thread below cannot be cancelled, so it keeps pulling
    # the 170 MB tarball in the background for the rest of the process, starving
    # everything else of bandwidth. Where the mirror is slower than the budget
    # the download can never land, so starting one only buys the saturation.
    if budget_s <= 0:
        raise RuntimeError(
            "CIFAR-10 download disabled (SAKURA_DATASET_BUDGET_S<=0); "
            "falling back to synthetic data"
        )
    from torchvision import datasets
    out: "queue.Queue[Any]" = queue.Queue()

    def _dl() -> None:
        try:
            tr = datasets.CIFAR10(cache_dir, train=True, download=True,
                                  transform=transform)
            va = datasets.CIFAR10(cache_dir, train=False, download=True,
                                  transform=transform)
            out.put((tr, va))
        except Exception as e:  # noqa: BLE001 — relayed to the caller
            out.put(e)

    threading.Thread(target=_dl, daemon=True).start()
    got = out.get(timeout=budget_s)  # queue.Empty on budget expiry
    if isinstance(got, Exception):
        raise got
    return cast("tuple[Any, Any]", got)


def _make_model(num_classes: int = 10) -> torch.nn.Module:
    """ResNet-50 from torchvision (no pretrained weights for benchmarking)."""
    from torchvision import models
    m = models.resnet50(weights=None)
    # Replace final classification head for CIFAR-10's 10 classes.
    m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
    model: torch.nn.Module = m
    return model


def _make_loaders(batch_size: int = 64, n_train: int = 256, n_val: int = 64) -> tuple[Any, Any]:
    try:
        from torchvision import transforms
        cache_dir = os.path.join(tempfile.gettempdir(), "sakura-cifar-cache")
        os.makedirs(cache_dir, exist_ok=True)
        # ResNet-50 expects roughly ImageNet-statistics normalization; for a
        # smoke benchmark the exact normalization doesn't matter, but we
        # apply a sensible default so the model doesn't see raw [0,1] floats.
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        train, val = _download_cifar_with_budget(cache_dir, transform)
        train = torch.utils.data.Subset(train, list(range(min(n_train, len(train)))))
        val = torch.utils.data.Subset(val, list(range(min(n_val, len(val)))))
        return (
            torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True),
            torch.utils.data.DataLoader(val, batch_size=batch_size),
        )
    except Exception:
        torch.manual_seed(0)
        train_imgs = torch.randn(n_train, 3, 32, 32)
        train_lbls = torch.randint(0, 10, (n_train,))
        val_imgs = torch.randn(n_val, 3, 32, 32)
        val_lbls = torch.randint(0, 10, (n_val,))
        return (
            torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(train_imgs, train_lbls),
                batch_size=batch_size, shuffle=True,
            ),
            torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(val_imgs, val_lbls),
                batch_size=batch_size,
            ),
        )


def _eval_fn(model: torch.nn.Module, loader: Any) -> dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    correct = total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            if hasattr(x, "to"):
                x = x.to(device)
            if hasattr(y, "to"):
                y = y.to(device)
            logits = model(x)
            loss_sum += float(torch.nn.functional.cross_entropy(logits, y, reduction="sum"))
            correct += int((logits.argmax(dim=-1) == y).sum())
            total += int(y.numel())
    return {
        "val_loss": loss_sum / max(total, 1),
        "val_acc": correct / max(total, 1),
    }


def _make_imagenet_loaders(batch_size: int, n_train: int, n_val: int) -> tuple[Any, Any]:
    """Same CIFAR-10 labels but images upscaled to 224×224 — ResNet-50's natural
    input shape. The 32×32 native CIFAR shape leaves ResNet-50 GPU-underutilized
    (per-op overhead dominates); 224×224 saturates the kernels and is the
    regime where bf16 / compile / fp16 actually pay off.

    Falls back to synthetic 3×224×224 random tensors if torchvision is
    unavailable or the dataset can't be downloaded.
    """
    try:
        from torchvision import transforms
        cache_dir = os.path.join(tempfile.gettempdir(), "sakura-cifar-cache")
        os.makedirs(cache_dir, exist_ok=True)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
        train, val = _download_cifar_with_budget(cache_dir, transform)
        train = torch.utils.data.Subset(train, list(range(min(n_train, len(train)))))
        val = torch.utils.data.Subset(val, list(range(min(n_val, len(val)))))
        return (
            torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True,
                                          num_workers=2, pin_memory=True),
            torch.utils.data.DataLoader(val, batch_size=batch_size,
                                          num_workers=2, pin_memory=True),
        )
    except Exception:
        torch.manual_seed(0)
        train_imgs = torch.randn(n_train, 3, 224, 224)
        train_lbls = torch.randint(0, 10, (n_train,))
        val_imgs = torch.randn(n_val, 3, 224, 224)
        val_lbls = torch.randint(0, 10, (n_val,))
        return (
            torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(train_imgs, train_lbls),
                batch_size=batch_size, shuffle=True,
            ),
            torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(val_imgs, val_lbls),
                batch_size=batch_size,
            ),
        )


def make_workload(*, batch_size: int = 64, epochs: int = 1, n_train: int = 256,
                   n_val: int = 64) -> Workload:
    """Build the CIFAR-10 + ResNet-50 workload. Default is fast smoke shape."""
    train_loader, val_loader = _make_loaders(
        batch_size=batch_size, n_train=n_train, n_val=n_val,
    )
    return Workload(
        name="cifar10-resnet50",
        tier="ci",
        make_model=_make_model,
        make_train_loader=lambda: train_loader,
        make_val_loader=lambda: val_loader,
        eval_fn=_eval_fn,
        epochs=epochs,
    )


def make_workload_imagenet_shape(
    *, batch_size: int = 128, epochs: int = 3, n_train: int = 4096, n_val: int = 1024,
) -> Workload:
    """ResNet-50 on CIFAR-10 labels with images upscaled to 224×224.

    The natural ImageNet input shape that saturates the GPU and makes bf16,
    `torch.compile`, and fp16 GradScaler integration pay off. On RTX 4090
    at batch=128, fp32 is ~170ms/step and bf16 is ~95ms/step (1.8x speedup,
    ~50% memory).

    Defaults are sized to fit 24GB VRAM headroom at batch=128 (peak ~5GB
    bf16 / ~11GB fp32) while running in roughly 30-60s end-to-end so the
    benchmark turns around quickly.
    """
    train_loader, val_loader = _make_imagenet_loaders(
        batch_size=batch_size, n_train=n_train, n_val=n_val,
    )
    return Workload(
        name="cifar10-resnet50-imagenet",
        tier="perf",
        make_model=_make_model,
        make_train_loader=lambda: train_loader,
        make_val_loader=lambda: val_loader,
        eval_fn=_eval_fn,
        epochs=epochs,
    )


__all__ = ["make_workload", "make_workload_imagenet_shape"]
