"""``python -m sakura.eval_watch`` / ``sakura-eval-watch``: score a run's checkpoints from disk.

Examples::

    # sidecar: follow a live run, score the newest checkpoint, stop when training ends
    sakura-eval-watch runs/x/ckpt --model-factory mypkg.model:build --eval mypkg.eval:score

    # after the fact: score every checkpoint of a finished run once, then exit
    sakura-eval-watch runs/x/ckpt --model-factory mypkg.model:build --eval mypkg.eval:score \\
        --mode all --once --metric val_loss

Callables are given as ``module:attribute`` and imported from the current directory or the
installed packages. ``--eval`` is called as ``fn(model, checkpoint_info) -> dict``.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from typing import Any, Callable, Optional, Sequence, cast

from sakura.eval_watch import DEFAULT_PATTERNS, CheckpointWatcher, default_loader


def _import_callable(spec: str) -> Callable[..., Any]:
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise SystemExit(f"expected module:attribute, got {spec!r}")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise SystemExit(f"{spec} is not callable")
    return cast(Callable[..., Any], obj)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sakura-eval-watch",
        description="Evaluate the checkpoints in a directory, during a run or after it.",
    )
    p.add_argument("checkpoint_dir")
    p.add_argument("--eval", required=True, metavar="MODULE:FN",
                   help="fn(model, checkpoint_info) -> dict of metrics")
    p.add_argument("--model-factory", metavar="MODULE:FN",
                   help="builds the model once; without it --eval receives the loaded state")
    p.add_argument("--loader", metavar="MODULE:FN",
                   help="fn(path) -> state (default: safetensors, or torch.load with weights_only=True)")
    p.add_argument("--mode", choices=("latest", "all"), default="latest")
    p.add_argument("--pattern", action="append", dest="patterns", metavar="GLOB",
                   help=f"file names to evaluate (repeatable; default {' '.join(DEFAULT_PATTERNS)})")
    p.add_argument("--results", help="JSONL results file (default: <checkpoint_dir>/eval.jsonl)")
    p.add_argument("--metric", help="metric that picks the best checkpoint (writes best.json)")
    p.add_argument("--metric-mode", choices=("min", "max"), default="min")
    p.add_argument("--poll", type=float, default=10.0, help="seconds between scans (default 10)")
    p.add_argument("--settle", type=float, default=2.0,
                   help="a file this many seconds old counts as complete (default 2)")
    p.add_argument("--once", action="store_true", help="score what is there now and exit")
    p.add_argument("--no-stop-on-train-end", action="store_true",
                   help="keep watching after the run's end-of-training marker")
    p.add_argument("--max-evaluations", type=int)
    p.add_argument("--timeout", type=float, help="stop after this many seconds")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    results = args.results or os.path.join(args.checkpoint_dir, "eval.jsonl")
    watcher = CheckpointWatcher(
        args.checkpoint_dir,
        _import_callable(args.eval),
        model_factory=_import_callable(args.model_factory) if args.model_factory else None,
        loader=_import_callable(args.loader) if args.loader else default_loader,
        mode=args.mode,
        patterns=tuple(args.patterns) if args.patterns else DEFAULT_PATTERNS,
        results=results,
        metric=args.metric,
        metric_mode=args.metric_mode,
        poll_seconds=args.poll,
        settle_seconds=args.settle,
        stop_on_train_end=not args.no_stop_on_train_end,
        max_evaluations=args.max_evaluations,
        timeout=args.timeout,
    )
    added = watcher.run_once() if args.once else watcher.run()
    for rec in added:
        print(json.dumps(rec, sort_keys=True), flush=True)
    scored = sum(1 for r in added if not r.get("skipped"))
    summary: dict[str, Any] = {"scored": scored, "skipped": len(added) - scored, "results": results}
    if watcher.unsettled:
        summary["still_being_written"] = watcher.unsettled
    if watcher.best is not None:
        summary["best"] = watcher.best["checkpoint"]
    print(json.dumps({"summary": summary}, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
