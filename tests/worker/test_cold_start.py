"""What the worker imports before it can listen.

`python -m sakura.worker` prints its listen line only after its imports. They
used to pull torch, lightning and every service through `sakura/__init__.py`;
on a loaded host that cold start ran into the supervisor's startup deadline.
The worker needs numpy, cloudpickle and the native wire, nothing heavier: a
cloudpickled callable that needs torch imports it when it is unpickled.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HEAVY = ("torch", "lightning", "pandas", "pydantic", "zakuro")


def _loaded_after(code: str) -> list[str]:
    probe = f"{code}\nimport json, sys\nprint(json.dumps(sorted(m for m in {HEAVY!r} if m in sys.modules)))"
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=ROOT, env=env, check=True, capture_output=True, text=True
    )
    return list(json.loads(out.stdout.strip().splitlines()[-1]))


def test_import_sakura_loads_no_heavy_dependency():
    assert _loaded_after("import sakura") == []


def test_the_worker_entry_point_loads_no_heavy_dependency():
    # everything `python -m sakura.worker` imports before it binds, except the native wire
    assert _loaded_after("import sakura.worker.__main__, sakura.worker.handlers") == []


def test_the_public_names_still_resolve_on_first_use():
    import sakura
    import sakura.dispatch

    for name in sakura.__all__:
        assert getattr(sakura, name) is not None, name
    for name in sakura.dispatch.__all__:
        assert getattr(sakura.dispatch, name) is not None, name
    assert set(sakura.__all__) <= set(dir(sakura))
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        sakura.nope  # noqa: B018
    from sakura import SakuraRuntime
    from sakura.runtime import SakuraRuntime as direct

    assert SakuraRuntime is direct
