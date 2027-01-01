# CheckpointWatcher: evaluate checkpoints from disk

`AsyncEval` scores the model inside the training process, from an in-memory snapshot. `CheckpointWatcher` scores the files `AsyncCheckpoint` (or anything else) writes, from a separate process, during the run or after it:

| | `AsyncEval` | `CheckpointWatcher` |
|---|---|---|
| Runs | inside training, at epoch end | its own process or job; shares only storage |
| Model comes from | in-memory snapshot | checkpoint file |
| After the run | no | yes: re-score, new metric, new validation set |
| Restartable | with the run | on its own, resumes from its results file |
| Feeds the trainer | `history` (and the reactive-training work in #249) | no |

## Library

```python
from sakura.eval_watch import CheckpointWatcher

CheckpointWatcher(
    "runs/x/ckpt",                     # AsyncCheckpoint(dir=...)
    eval_fn=lambda model, info: evaluate(model, val_loader),   # -> dict
    model_factory=build_model,         # built once, each checkpoint loaded into it
    mode="latest",                     # or "all" to score every file
    results="runs/x/eval.jsonl",
    metric="val_loss", metric_mode="min",   # writes runs/x/best.json
    poll_seconds=10,
).run()                                # or .run_once()
```

## Command line

```bash
# follow a live run
sakura-eval-watch runs/x/ckpt --model-factory mypkg.model:build --eval mypkg.eval:score

# score a finished run once
sakura-eval-watch runs/x/ckpt --model-factory mypkg.model:build --eval mypkg.eval:score \
    --mode all --once --metric val_loss
```

Each scored or skipped checkpoint is one JSON line on stdout and in `--results` (default `<dir>/eval.jsonl`); a summary goes to stderr.

## Semantics

- **Complete files only.** A file is scored once it is complete: `AsyncCheckpoint`'s default writer renames the finished file into place; for other writers a file counts once its size and mtime are unchanged between two scans, once it is `settle_seconds` (default 2) old, or once the end-of-training marker lists it. `--once` makes a single scan, so a file written in the last `--settle` seconds is left for later and counted as `still_being_written` in the summary.
- **Latest mode** scores the newest complete checkpoint, and only if it is newer than the last one scored. Files it jumps over are recorded with `skipped: true, reason: "superseded"`, never dropped silently.
- **Resume.** A watcher started on an existing results file does not score again a file that has metrics there. Files recorded as skipped can still be scored, so `mode="all"` after a `latest` run fills the gaps.
- **Stopping.** `run()` stops once `AsyncCheckpoint` has written `.sakura-train-end.json` and every complete file is dealt with, or at `max_evaluations` / `timeout`.
- **Failures.** A file rotated away by `AsyncCheckpoint(keep=N)` before it was read is recorded as `vanished`; a loader or `eval_fn` error as `load_failed` / `eval_failed` with the message. The watcher goes on.
- **Loading.** The default loader reads `.safetensors` with `safetensors` and anything else with `torch.load(map_location="cpu", weights_only=True)`, so a checkpoint file cannot run code. The state is loaded with `model.load_state_dict`, using `state["model"]` when the file holds a dict with a `"model"` entry. Pass `loader=` / `restore=` for anything else. Without `model_factory`, `eval_fn` receives the loaded state.
