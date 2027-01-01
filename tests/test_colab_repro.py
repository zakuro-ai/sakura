"""Tests for the Colab CLI reproduction script and curated notebooks."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REPRO_SCRIPT = REPO_ROOT / "examples" / "colab_repro.py"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def _load_repro_module() -> Any:
    spec = importlib.util.spec_from_file_location("sakura_colab_repro", REPRO_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_colab_repro_script_parses_and_exposes_cli() -> None:
    src = REPRO_SCRIPT.read_text(encoding="utf-8")
    ast.parse(src, filename=str(REPRO_SCRIPT))
    mod = _load_repro_module()
    args = mod.parse_args(
        ["--suite", "async-eval", "--epochs", "2", "--trials", "1", "--threads", "1"]
    )
    assert args.suite == "async-eval"
    assert args.epochs == 2
    assert args.trials == 1
    assert args.threads == 1


def test_colab_repro_async_eval_suite_passes(tmp_path: Path) -> None:
    mod = _load_repro_module()
    out_json = tmp_path / "sakura_repro.json"
    rc = mod.main(
        [
            "--suite",
            "async-eval",
            "--epochs",
            "2",
            "--trials",
            "1",
            "--threads",
            "1",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    ae = report["async_eval"]
    assert ae["epochs"] == 2
    assert ae["trials"] == 1
    assert ae["plain_median_s"] > 0
    assert ae["sakura_median_s"] > 0
    assert abs(ae["plain_val_acc"] - ae["sakura_val_acc"]) < 1e-3


def test_curated_notebooks_are_valid_nbformat4() -> None:
    if not NOTEBOOKS_DIR.is_dir():
        pytest.skip("notebooks/ is not synced to the public mirror")
    notebooks = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
    assert [nb.name for nb in notebooks] == [
        "01_async_eval_quickstart.ipynb",
        "02_gpu_services_and_federation.ipynb",
    ]
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        cells = nb["cells"]
        assert cells, f"{nb_path.name} has no cells"
        has_visible_output = False
        for idx, cell in enumerate(cells):
            src = "".join(cell.get("source", []))
            if cell["cell_type"] == "code":
                ast.parse(src, filename=f"{nb_path.name}:cell-{idx}")
                outputs = cell.get("outputs", [])
                if outputs:
                    has_visible_output = True
                for out in outputs:
                    assert out.get("output_type") != "error", (
                        f"{nb_path.name} cell {idx} contains an error output"
                    )
                    text = "".join(out.get("text", []))
                    assert "Traceback (most recent call last):" not in text, (
                        f"{nb_path.name} cell {idx} output contains a traceback"
                    )
        assert has_visible_output, (
            f"{nb_path.name} should retain executed result traces in cell outputs"
        )
