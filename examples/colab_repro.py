#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "sakura-ml>=1.2.2,<2",
#     "torch",
#     "torchvision",
# ]
# ///
"""Reproduce Sakura training benchmarks and services on Google Colab (via google-colab-cli) or locally.

One-shot execution on a Google Colab CPU runtime (AsyncEval + loopback Federation):

    uv tool install google-colab-cli
    colab run --timeout 0 examples/colab_repro.py

One-shot execution on a Google Colab GPU runtime (adds ResNet-50 MixedPrecision/Compile/AsyncEval):

    colab run --gpu T4 --timeout 0 examples/colab_repro.py --suite gpu-resnet50
    colab run --gpu T4 --timeout 0 examples/colab_repro.py --suite gpu-gpt2

Keep the VM to download a structured JSON report, then release it:

    colab run --gpu T4 --keep -s sakura-repro --timeout 0 examples/colab_repro.py --output-json /content/sakura_repro.json
    colab download -s sakura-repro /content/sakura_repro.json ./sakura_repro.json
    colab stop -s sakura-repro

Run locally without Colab:

    uv run examples/colab_repro.py --suite async-eval
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


def _has_sakura_v1() -> bool:
    """Return True when the v1.x SakuraRuntime surface is already importable."""
    if importlib.util.find_spec("sakura") is None:
        return False
    try:
        from sakura import SakuraRuntime  # noqa: F401
        from sakura.services.federation import Leader  # noqa: F401
    except ImportError:
        return False
    return True


def _ensure_sakura_installed() -> None:
    """Ensure Sakura v1.2+ is importable on a fresh Colab VM.

    Tries ``sakura-ml>=1.2.0`` from PyPI first; if PyPI does not yet serve a
    1.2+ wheel for this Python version, falls back to a shallow clone of the
    public ``zakuro-ai/sakura`` repository (pure-Python lazy-native path).
    """
    if _has_sakura_v1():
        return

    pip_base = (
        ["uv", "pip", "install", "--system", "--quiet"]
        if shutil.which("uv")
        else [sys.executable, "-m", "pip", "install", "--quiet"]
    )
    print("[setup] installing sakura-ml>=1.2.0 ...", flush=True)
    res = subprocess.run([*pip_base, "sakura-ml>=1.2.0"], capture_output=True, text=True)
    if res.returncode == 0 and _has_sakura_v1():
        return

    src_dir = Path(tempfile.gettempdir()) / "sakura-public-src"
    if not (src_dir / "sakura" / "__init__.py").is_file():
        print("[setup] cloning https://github.com/zakuro-ai/sakura.git ...", flush=True)
        shutil.rmtree(src_dir, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/zakuro-ai/sakura.git", str(src_dir)],
            check=True,
        )
    deps = [
        pkg
        for pkg, mod in (
            ("zakuro-ai>=0.2.23", "zakuro"),
            ("cloudpickle", "cloudpickle"),
            ("pydantic>=2", "pydantic"),
            ("pyyaml", "yaml"),
        )
        if importlib.util.find_spec(mod) is None
    ]
    if deps:
        print(f"[setup] installing runtime deps: {' '.join(deps)} ...", flush=True)
        subprocess.run([*pip_base, *deps], check=True)
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    os.environ["PYTHONPATH"] = (
        str(src_dir) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    )
    if not _has_sakura_v1():
        raise RuntimeError("Failed to import Sakura v1.x (SakuraRuntime / federation)")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _best_amp_dtype() -> str:
    """Pick bf16 on Ampere+ (L4/A100/H100) and fp16 on Volta/Turing (Colab T4)."""
    import torch

    if torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability(0)
        return "bf16" if major >= 8 else "fp16"
    return "fp16"


def run_async_eval(epochs: int = 6, trials: int = 3, threads: int | None = None) -> dict[str, Any]:
    """Reproduce the plain PyTorch vs Sakura AsyncEval wall-clock speedup."""
    import torch
    from torch import nn

    from sakura import SakuraRuntime
    from sakura.adapters import DDPAdapter
    from sakura.dispatch import ThreadDispatcher
    from sakura.services import AsyncEval

    features, classes, batch = 128, 10, 64
    n_train, n_val = 4096, 32768

    torch.manual_seed(0)
    teacher = nn.Sequential(nn.Linear(features, 64), nn.Tanh(), nn.Linear(64, classes))
    with torch.no_grad():
        x = torch.randn(n_train + n_val, features)
        y = teacher(x).argmax(dim=-1)
    data = (x[:n_train], y[:n_train], x[n_train:], y[n_train:])

    def make_model() -> nn.Module:
        return nn.Sequential(
            nn.Linear(features, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, classes),
        )

    def train_one_epoch(
        model: nn.Module,
        opt: torch.optim.Optimizer,
        xt: torch.Tensor,
        yt: torch.Tensor,
        gen: torch.Generator,
    ) -> None:
        model.train()
        for idx in torch.randperm(len(xt), generator=gen).split(batch):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(xt[idx]), yt[idx]).backward()
            opt.step()

    @torch.no_grad()
    def evaluate(model: nn.Module, xv: torch.Tensor, yv: torch.Tensor) -> float:
        model.eval()
        correct = sum(
            int((model(xb).argmax(-1) == yb).sum())
            for xb, yb in zip(xv.split(256), yv.split(256))
        )
        return correct / len(xv)

    def run_plain() -> tuple[float, float]:
        xt, yt, xv, yv = data
        torch.manual_seed(1)
        model, gen = make_model(), torch.Generator().manual_seed(2)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        t0 = time.perf_counter()
        acc = 0.0
        for _ in range(epochs):
            train_one_epoch(model, opt, xt, yt, gen)
            acc = evaluate(model, xv, yv)
        return time.perf_counter() - t0, acc

    def run_sakura() -> tuple[float, float]:
        xt, yt, xv, yv = data
        torch.manual_seed(1)
        model, gen = make_model(), torch.Generator().manual_seed(2)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        snapshots: dict[int, dict[str, torch.Tensor]] = {}

        def eval_epoch(epoch: int, snaps: dict[int, dict[str, torch.Tensor]]) -> dict[str, float]:
            m = make_model()
            m.load_state_dict(snaps.pop(epoch))
            return {"val_acc": evaluate(m, xv, yv)}

        async_eval = AsyncEval(
            eval_fn=eval_epoch,
            eval_payload=snapshots,
            dispatcher=ThreadDispatcher(),
            adaptive=False,
            on_backpressure="block",
        )
        t0 = time.perf_counter()
        with SakuraRuntime() as rt:
            rt.install(async_eval)
            loop = DDPAdapter(rt, rank=0, world_size=1)
            loop.on_train_begin(model, opt, None)
            for epoch in range(epochs):
                loop.on_epoch_begin(epoch)
                train_one_epoch(model, opt, xt, yt, gen)
                snapshots[epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                loop.on_epoch_end(epoch, model, opt, metrics={})
            loop.on_train_end(model)
        elapsed = time.perf_counter() - t0
        accs = [h["val_acc"] for h in async_eval.history if "val_acc" in h]
        assert len(accs) == epochs, f"expected {epochs} evals, got {len(accs)}"
        return elapsed, accs[-1]

    run_plain()  # warm-up
    default_threads = torch.get_num_threads()
    setups = {"plain_pytorch": run_plain, "sakura_async_eval": run_sakura}

    if threads is not None:
        chosen = {name: threads for name in setups}
    else:
        candidates = sorted({1, 2, max(1, default_threads // 2), default_threads})
        chosen = {}
        for name, fn in setups.items():
            best_t, best_secs = candidates[0], float("inf")
            for cand in candidates:
                torch.set_num_threads(cand)
                secs = min(fn()[0] for _ in range(2))
                if secs < best_secs:
                    best_secs, best_t = secs, cand
            chosen[name] = best_t

    times: dict[str, list[float]] = {k: [] for k in setups}
    accs: dict[str, float] = {}
    for trial in range(1, trials + 1):
        order = list(setups) if trial % 2 else list(reversed(setups))
        for name in order:
            torch.set_num_threads(chosen[name])
            secs, acc = setups[name]()
            times[name].append(secs)
            accs[name] = acc

    base_med = statistics.median(times["plain_pytorch"])
    sakura_med = statistics.median(times["sakura_async_eval"])
    speedup = base_med / max(sakura_med, 1e-9)
    return {
        "epochs": epochs,
        "trials": trials,
        "threads": chosen,
        "plain_median_s": round(base_med, 3),
        "sakura_median_s": round(sakura_med, 3),
        "speedup": round(speedup, 2),
        "plain_val_acc": round(accs["plain_pytorch"], 4),
        "sakura_val_acc": round(accs["sakura_async_eval"], 4),
    }


def run_federation_loopback(rounds: int = 3, gap_s: float = 0.5) -> dict[str, Any]:
    """Run a self-contained loopback FederationService demo (1 leader + 2 workers, int8 codec)."""
    import torch
    from torch import nn

    from sakura import SakuraRuntime
    from sakura.adapters import DDPAdapter
    from sakura.services.federation import FederationService, Leader

    def make_net() -> nn.Module:
        return nn.Sequential(
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    port = _free_port()
    leader = Leader(
        model_fn=make_net,
        port=port,
        expected=["site-a", "site-b"],
        codec="int8",
        gap_s=gap_s,
        max_rounds=rounds,
    )
    leader_done = threading.Event()
    leader_err: list[BaseException] = []

    def _serve() -> None:
        try:
            leader.serve_forever(warmup_s=0.3)
        except BaseException as exc:  # pragma: no cover - surfaced to main thread
            leader_err.append(exc)
        finally:
            leader_done.set()

    leader_thread = threading.Thread(target=_serve, name="fed-leader", daemon=True)
    leader_thread.start()

    worker_records: dict[str, list[dict[str, Any]]] = {}
    worker_errors: list[BaseException] = []

    def _run_worker(worker_id: str, seed: int, batch_size: int) -> None:
        try:
            torch.manual_seed(seed)
            model = make_net()
            opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
            x = torch.randn(batch_size, 64)
            y = torch.randint(0, 10, (batch_size,))
            fed = FederationService(
                leader_host="127.0.0.1",
                leader_port=port,
                worker_id=worker_id,
                batch_size=batch_size,
                codec="int8",
                region=worker_id,
                reconnect_backoff_max_s=1.0,
            )
            with SakuraRuntime() as rt:
                rt.install(fed)
                adapter = DDPAdapter(rt, rank=0, world_size=1)
                adapter.on_train_begin(model=model, optimizer=opt, train_loader=None)
                adapter.on_epoch_begin(0)
                step = 0
                deadline = time.monotonic() + 30.0
                while not leader_done.is_set() and time.monotonic() < deadline:
                    adapter.on_train_step_begin(model=model, batch=(x, y), step=step)
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(model(x), y)
                    loss.backward()
                    adapter.on_optimizer_step(optimizer=opt)
                    opt.step()
                    step += 1
                    time.sleep(0.01)
                adapter.on_train_end(model=model)
            worker_records[worker_id] = list(fed.records)
        except BaseException as exc:  # pragma: no cover - surfaced to main thread
            worker_errors.append(exc)

    t0 = time.perf_counter()
    workers = [
        threading.Thread(target=_run_worker, args=("site-a", 10, 16), daemon=True),
        threading.Thread(target=_run_worker, args=("site-b", 20, 32), daemon=True),
    ]
    for t in workers:
        t.start()
    leader_done.wait(timeout=30.0)
    leader.stop.set()
    for t in workers:
        t.join(timeout=10.0)
    leader_thread.join(timeout=10.0)
    elapsed = time.perf_counter() - t0

    if leader_err:
        raise leader_err[0]
    if worker_errors:
        raise worker_errors[0]

    round_stats = list(leader.stats)
    consensus_ok = bool(round_stats) and all(bool(r.get("consensus_ok")) for r in round_stats)
    assert leader.round >= rounds, f"expected {rounds} rounds, got {leader.round}"
    assert consensus_ok, f"consensus failure in leader stats: {round_stats}"
    return {
        "codec": "int8",
        "rounds_committed": leader.round,
        "consensus_ok": consensus_ok,
        "worker_rounds": {wid: len(recs) for wid, recs in worker_records.items()},
        "last_hash16": round_stats[-1]["hash16"],
        "last_contraction": round_stats[-1]["contraction"],
        "elapsed_s": round(elapsed, 2),
    }


def run_gpu_resnet50(epochs: int = 2, batch_size: int = 64, n_train: int = 1024, n_val: int = 256) -> dict[str, Any]:
    """Benchmark ResNet-50 on CUDA: baseline vs MixedPrecision (+ Compile + AsyncEval)."""
    import torch

    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "no CUDA GPU available (pass --gpu T4 to colab run)"}

    amp = _best_amp_dtype()
    configs = ["baseline", f"sakura+{amp}", f"sakura+{amp}+async_eval"]

    snippet = """
import json, sys
from sakura.bench.harness import BaselineRunner, SakuraRunner, _DeviceLoader
from sakura.bench.workloads.cifar import make_workload_imagenet_shape

cfg, epochs, batch_size, n_train, n_val = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
wl = make_workload_imagenet_shape(batch_size=batch_size, epochs=epochs, n_train=n_train, n_val=n_val)
if cfg == "baseline":
    runner = BaselineRunner(framework="pytorch-ddp")
else:
    services = []
    if "bf16" in cfg:
        from sakura.services.mixed_precision import MixedPrecision
        services.append(MixedPrecision(dtype="bf16"))
    elif "fp16" in cfg:
        from sakura.services.mixed_precision import MixedPrecision
        services.append(MixedPrecision(dtype="fp16"))
    if "async_eval" in cfg:
        from sakura.dispatch import ThreadDispatcher
        from sakura.services.async_eval import AsyncEval
        def evf(epoch, payload, snapshot=None):
            loader = wl.make_val_loader()
            if snapshot is None or loader is None:
                return {"epoch": epoch, "skipped": True}
            m = wl.make_model()
            m.load_state_dict(snapshot["state_dict"])
            m = m.cpu()
            return wl.eval_fn(m, _DeviceLoader(loader, "cpu"))
        services.append(AsyncEval(eval_fn=evf, eval_payload=None, dispatcher=ThreadDispatcher(max_workers=1), max_pending=1, on_backpressure="block"))
    runner = SakuraRunner(framework="pytorch-ddp", services=services)
rep = runner.run(wl)
print(json.dumps({
    "config": cfg,
    "elapsed_s": round(rep.elapsed_secs, 3),
    "samples_per_sec": round(rep.samples_per_sec, 1),
    "peak_gpu_mem_mb": round(rep.peak_gpu_mem_mb, 1),
}))
"""

    rows: list[dict[str, Any]] = []
    for cfg in configs:
        out = subprocess.check_output(
            [sys.executable, "-c", snippet, cfg, str(epochs), str(batch_size), str(n_train), str(n_val)],
            text=True,
        )
        line = next(ln for ln in reversed(out.splitlines()) if ln.strip().startswith("{"))
        rows.append(json.loads(line))

    base = rows[0]["elapsed_s"]
    for row in rows:
        row["speedup"] = round(base / max(row["elapsed_s"], 1e-9), 2)
    return {
        "device": torch.cuda.get_device_name(0),
        "amp_dtype": amp,
        "rows": rows,
    }


def run_gpu_gpt2(seq_len: int = 256, batch_size: int = 4, epochs: int = 2, n_train_batches: int = 32) -> dict[str, Any]:
    """Run the GPT-2 124M ablation via `sakura.bench`: baseline -> +amp -> +compile -> +activation_checkpoint."""
    import torch

    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "no CUDA GPU available (pass --gpu T4 to colab run)"}

    amp = _best_amp_dtype()
    configs = [
        ("baseline", ["--runner", "baseline"]),
        ("amp", ["--runner", "sakura", "--service", f"mixed_precision:{amp}"]),
        ("activation_ckpt", [
            "--runner", "sakura",
            "--service", f"mixed_precision:{amp}",
            "--service", "activation_checkpoint",
        ]),
    ]

    env = dict(os.environ)
    env["SAKURA_GPT2_SEQ_LEN"] = str(seq_len)
    env["SAKURA_GPT2_BATCH_SIZE"] = str(batch_size)
    env["SAKURA_GPT2_EPOCHS"] = str(epochs)
    env["SAKURA_GPT2_N_TRAIN_BATCHES"] = str(n_train_batches)
    env["SAKURA_GPT2_N_VAL_BATCHES"] = "4"

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="sakura-colab-gpt2-") as tmp_dir:
        for label, extra in configs:
            out_path = os.path.join(tmp_dir, f"{label}.json")
            cmd = [
                sys.executable, "-m", "sakura.bench", "run",
                "--workload", "gpt2-124m", "--framework", "pytorch-ddp",
                *extra, "--output", out_path,
            ]
            subprocess.run(cmd, env=env, check=True)
            data = json.loads(Path(out_path).read_text(encoding="utf-8"))
            rows.append({
                "config": label,
                "elapsed_s": round(float(data["elapsed_secs"]), 3),
                "tokens_per_sec": round(float(data.get("tokens_per_sec", 0.0)), 1),
                "peak_gpu_mem_mb": round(float(data.get("peak_gpu_mem_mb", 0.0)), 1),
            })

    return {
        "device": torch.cuda.get_device_name(0),
        "amp_dtype": amp,
        "rows": rows,
    }


def _print_summary(report: dict[str, Any]) -> None:
    env = report["environment"]
    print(
        f"\nSakura {env['sakura_version']} | PyTorch {env['torch_version']} | "
        f"Python {env['python']} | {env['platform']} | GPU: {env['gpu']}\n"
    )
    if "async_eval" in report:
        ae = report["async_eval"]
        print("| Setup | Threads | Median (s) | Val Acc |")
        print("|---|---:|---:|---:|")
        print(
            f"| Plain PyTorch | {ae['threads']['plain_pytorch']} | "
            f"{ae['plain_median_s']:.3f} | {ae['plain_val_acc']:.4f} |"
        )
        print(
            f"| Sakura AsyncEval | {ae['threads']['sakura_async_eval']} | "
            f"{ae['sakura_median_s']:.3f} | {ae['sakura_val_acc']:.4f} |"
        )
        print(f"Speedup: {ae['speedup']:.2f}x\n")
    if "federation" in report:
        fed = report["federation"]
        print(
            f"[federation] codec={fed['codec']} rounds={fed['rounds_committed']} "
            f"consensus_ok={fed['consensus_ok']} contraction={fed['last_contraction']} "
            f"hash16={fed['last_hash16'][:12]}... elapsed={fed['elapsed_s']:.2f}s"
        )
    for key in ("gpu_resnet50", "gpu_gpt2"):
        if key not in report:
            continue
        sec = report[key]
        if sec.get("skipped"):
            print(f"[{key}] skipped: {sec['reason']}")
            continue
        print(f"\n[{key}] device={sec['device']} amp={sec['amp_dtype']}")
        for row in sec["rows"]:
            print(" ", json.dumps(row))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce Sakura training benchmarks locally or via google-colab-cli."
    )
    parser.add_argument(
        "--suite",
        choices=("all", "async-eval", "federation", "gpu-resnet50", "gpu-gpt2"),
        default="all",
        help="Which reproduction suite to run (default: all).",
    )
    parser.add_argument("--epochs", type=int, default=6, help="Epochs for async-eval suite (default: 6).")
    parser.add_argument("--trials", type=int, default=3, help="Timed trials for async-eval suite (default: 3).")
    parser.add_argument("--threads", type=int, default=None, help="Force CPU thread count for async-eval.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save structured JSON results (downloadable via `colab download`).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _ensure_sakura_installed()

    import torch

    try:
        sakura_ver = version("sakura-ml")
    except PackageNotFoundError:
        sakura_ver = "dev"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    report: dict[str, Any] = {
        "environment": {
            "sakura_version": sakura_ver,
            "torch_version": torch.__version__,
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "gpu": gpu_name,
        }
    }

    if args.suite == "all":
        suites = ["async-eval", "federation"]
        if torch.cuda.is_available():
            suites.append("gpu-resnet50")
    else:
        suites = [args.suite]

    for name in suites:
        print(f"==> running suite: {name}", flush=True)
        if name == "async-eval":
            report["async_eval"] = run_async_eval(
                epochs=args.epochs, trials=args.trials, threads=args.threads
            )
        elif name == "federation":
            report["federation"] = run_federation_loopback()
        elif name == "gpu-resnet50":
            report["gpu_resnet50"] = run_gpu_resnet50()
        elif name == "gpu-gpt2":
            report["gpu_gpt2"] = run_gpu_gpt2()

    _print_summary(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
