"""A controller on localhost steers a run over sakura-wire; the training side connects out and polls."""
from __future__ import annotations

import json
import secrets
import sys

import pytest

from sakura.wire._native import load_native

try:
    sakura_wire = load_native()
except ImportError:
    pytest.skip("zak-core-rs>=0.5.0 (sakura_wire) not installed", allow_module_level=True)

from sakura.dispatch.spawn import resolve_startup_timeout_s  # noqa: E402 -- after importorskip(sakura_wire)
from sakura.events import OnTrainStepEnd  # noqa: E402 -- after importorskip(sakura_wire)
from sakura.remote_commands import COMMAND_KEY_ENV_VAR, RemoteCommands, WireTransport  # noqa: E402 -- after importorskip(sakura_wire)
from sakura.runtime import SakuraRuntime  # noqa: E402 -- after importorskip(sakura_wire)
from sakura.wire import WorkerSupervisor  # noqa: E402 -- after importorskip(sakura_wire)

pytestmark = pytest.mark.wire


def _step_end(global_step: int) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=0, world_size=1)


def test_a_controller_stops_a_run_over_the_wire_and_a_wrong_key_cannot(tmp_path):
    key = secrets.token_bytes(32)
    spool = tmp_path / "spool.jsonl"
    spool.write_text("")
    sup = WorkerSupervisor(shutdown_timeout_s=5.0)
    try:
        uri, cert = sup.spawn(
            cmd=[sys.executable, "-m", "sakura.remote_commands", "--listen", "quic://127.0.0.1:0",
                 "--spool", str(spool)],
            env={COMMAND_KEY_ENV_VAR: key.hex()},
            startup_timeout_s=resolve_startup_timeout_s(),
        )
        assert uri.startswith("quic://127.0.0.1:")
        log = tmp_path / "commands.jsonl"
        rt = SakuraRuntime(command_log=log)
        rt.install(RemoteCommands(WireTransport(uri, cert, timeout_s=10.0), run_id="r1", key=key, every_steps=1))

        assert rt.end_step(_step_end(1)) == [], "nothing queued yet"
        with spool.open("a") as f:
            f.write(json.dumps({"run": "r1", "kind": "save", "args": {}}) + "\n")
            f.write(json.dumps({"run": "r1", "kind": "stop"}) + "\n")
        assert [(c.kind, c.applied_at_step) for c in rt.end_step(_step_end(2))] == [("save", 2), ("stop", 2)]

        # A training process with another key: the controller refuses its poll, the run goes on unsteered.
        with spool.open("a") as f:
            f.write(json.dumps({"run": "r2", "kind": "stop"}) + "\n")
        other = SakuraRuntime()
        svc = RemoteCommands(WireTransport(uri, cert, timeout_s=5.0), run_id="r2", key=secrets.token_bytes(32),
                             every_steps=1)
        other.install(svc)
        assert other.end_step(_step_end(1)) == []
        assert svc.poll_failures == 1
    finally:
        sup.shutdown()
    assert [r["status"] for r in map(json.loads, log.read_text().splitlines())] == ["applied", "applied"]
