"""Remote commands: signed, bounded and rate-limited before they reach SakuraRuntime.issue().

The transport here is in memory (the controller's handler called directly, or a crafted response); the
sakura-wire round trip is in tests/wire/test_remote_commands_e2e.py.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from sakura.commands import load_command_log
from sakura.dispatch import signing
from sakura.events import OnTrainStepEnd
from sakura.remote_commands import (
    COMMAND_KEY_ENV_VAR,
    COMMAND_MAGIC,
    POLL_MAGIC,
    CommandLimits,
    CommandOutbox,
    RemoteCommands,
    pack_batch,
    unpack_batch,
)
from sakura.runtime import SakuraRuntime

KEY = bytes(range(32))
OTHER_KEY = bytes(range(1, 33))
RUN = "run-a"
T0 = 1_900_000_000.0


class _Clock:
    def __init__(self, t: float = T0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _step_end(global_step: int, world_size: int = 1, rank: int = 0) -> OnTrainStepEnd:
    return OnTrainStepEnd(step=0, global_step=global_step, rank=rank, world_size=world_size)


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _body(kind: str = "stop", args: Optional[dict[str, Any]] = None, run: str = RUN) -> bytes:
    return COMMAND_MAGIC + json.dumps({"run": run, "kind": kind, "args": args or {}}).encode()


def _cmd(poll: bytes, kind: str = "stop", args: Optional[dict[str, Any]] = None, *, key: bytes = KEY,
         run: str = RUN, now: float = T0, env_kind: int = signing.KIND_COMMAND) -> bytes:
    """A command envelope answering ``poll``, as a controller holding ``key`` would sign it."""
    bound = signing.nonce_of(poll) if env_kind in (signing.KIND_COMMAND, signing.KIND_RESULT) else None
    return signing.sign(_body(kind, args, run), key=key, kind=env_kind, bound_to=bound, now=now)


def _rig(tmp_path: Path, respond: Callable[[bytes], list[bytes]], **kw: Any):
    """A runtime with a command log and RemoteCommands polling every step; ``respond(poll)`` -> envelopes."""
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    clock = kw.pop("clock", _Clock())
    svc = RemoteCommands(lambda poll: pack_batch(respond(poll)), run_id=RUN, key=KEY, every_steps=1,
                         clock=clock, **kw)
    rt.install(svc)
    return rt, svc, log, clock


# ------------------------------------------------------------------ accepted


def test_a_signed_stop_is_issued_and_applied_at_the_step_it_was_polled(tmp_path):
    rt, svc, log, _ = _rig(tmp_path, lambda poll: [_cmd(poll, "stop")])
    applied = rt.end_step(_step_end(4))
    assert [(c.kind, c.applied_at_step) for c in applied] == [("stop", 4)]
    (line,) = _lines(log)
    assert line["status"] == "applied" and line["kind"] == "stop" and line["applied_at_step"] == 4


def test_the_outbox_hands_each_queued_command_out_once_to_its_run(tmp_path):
    box = CommandOutbox(key=KEY)
    box.put(RUN, "save")
    box.put("run-b", "stop")
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.install(RemoteCommands(lambda poll: box.handle([], poll)[1], run_id=RUN, key=KEY, every_steps=1))
    assert [c.kind for c in rt.end_step(_step_end(1))] == ["save"]
    assert rt.end_step(_step_end(2)) == []
    assert box.pending("run-b") == 1, "another run's command stays queued for it"


def test_the_controller_refuses_a_poll_it_cannot_authenticate():
    box = CommandOutbox(key=KEY)
    box.put(RUN, "stop")
    for bad in (b"SKPOLL1{}", signing.sign(b"SKPOLL1" + json.dumps({"run": RUN}).encode(), key=OTHER_KEY,
                                          kind=signing.KIND_COMMAND_POLL),
                signing.sign(b"SKPOLL1" + json.dumps({"run": RUN}).encode(), key=KEY)):  # a dispatch request
        with pytest.raises(signing.SignatureError):
            box.handle([], bad)
    assert box.pending(RUN) == 1


def test_the_key_comes_from_its_own_variable_not_the_dispatch_one(monkeypatch):
    monkeypatch.delenv(COMMAND_KEY_ENV_VAR, raising=False)
    monkeypatch.setenv(signing.KEY_ENV_VAR, KEY.hex())
    with pytest.raises(signing.SignatureError, match=COMMAND_KEY_ENV_VAR):
        CommandOutbox()
    monkeypatch.setenv(COMMAND_KEY_ENV_VAR, "ab" * 4)
    with pytest.raises(signing.SignatureError, match="at least"):
        CommandOutbox()


# ------------------------------------------------- refused before issue()


def _refused_one(tmp_path: Path, respond: Callable[[bytes], list[bytes]], match: str, **kw: Any) -> None:
    issued: list[Any] = []
    rt, svc, log, _ = _rig(tmp_path, respond, **kw)
    real_issue = rt.issue
    rt.issue = lambda cmd: issued.append(cmd) or real_issue(cmd)  # type: ignore[method-assign]
    assert rt.end_step(_step_end(1)) == []
    assert issued == [], "a refused command never reaches runtime.issue()"
    (line,) = _lines(log)
    assert line["status"] == "refused" and line["source"] == "remote"
    assert match in line["reason"], line["reason"]
    assert line["applied_at_step"] is None
    assert load_command_log(log) == [], "the refusal keeps the log replayable"


def test_an_unsigned_command_is_refused(tmp_path):
    _refused_one(tmp_path, lambda poll: [_body("stop")], "signature")


def test_a_tampered_command_is_refused(tmp_path):
    def respond(poll: bytes) -> list[bytes]:
        env = bytearray(_cmd(poll, "save"))
        env[-3] ^= 0x01  # inside the JSON payload
        return [bytes(env)]
    _refused_one(tmp_path, respond, "HMAC")


def test_a_command_signed_with_another_key_is_refused(tmp_path):
    _refused_one(tmp_path, lambda poll: [_cmd(poll, key=OTHER_KEY)], "HMAC")


@pytest.mark.parametrize("env_kind", [signing.KIND_REQUEST, signing.KIND_RESULT, signing.KIND_COMMAND_POLL])
def test_a_dispatch_envelope_is_not_accepted_as_a_command(tmp_path, env_kind):
    _refused_one(tmp_path, lambda poll: [_cmd(poll, env_kind=env_kind)], "kind")


def test_an_expired_command_is_refused(tmp_path):
    _refused_one(tmp_path, lambda poll: [_cmd(poll, now=T0 - 3600)], "stale")


def test_a_command_stamped_in_the_future_is_refused(tmp_path):
    _refused_one(tmp_path, lambda poll: [_cmd(poll, now=T0 + 3600)], "future")


def test_a_command_replayed_in_the_same_poll_is_refused(tmp_path):
    rt, svc, log, _ = _rig(tmp_path, lambda poll: [_cmd(poll)] * 2)
    assert [c.kind for c in rt.end_step(_step_end(1))] == ["stop"]
    assert [(r["status"], "replayed" in r.get("reason", "")) for r in _lines(log)] == \
        [("refused", True), ("applied", False)]


def test_a_command_replayed_as_the_answer_to_a_later_poll_is_refused(tmp_path):
    captured: list[bytes] = []

    def respond(poll: bytes) -> list[bytes]:
        if not captured:
            captured.append(_cmd(poll, "save"))
        return [captured[0]]
    rt, svc, log, _ = _rig(tmp_path, respond)
    assert [c.kind for c in rt.end_step(_step_end(1))] == ["save"]
    assert rt.end_step(_step_end(2)) == []
    assert [r["status"] for r in _lines(log)] == ["applied", "refused"]
    assert "different request" in _lines(log)[1]["reason"]


def test_a_command_for_another_run_is_refused(tmp_path):
    _refused_one(tmp_path, lambda poll: [_cmd(poll, run="run-b")], "addressed to run")


# ------------------------------------------------------------ safety limits


@pytest.mark.parametrize("kind", ["set_lr", "custom", "rm -rf"])
def test_a_kind_outside_the_allowlist_is_refused(tmp_path, kind):
    _refused_one(tmp_path, lambda poll: [_cmd(poll, kind, {"lr": 0.1})], "allowlist")


def test_the_allowlist_only_takes_kinds_with_remote_arguments():
    with pytest.raises(ValueError, match="remotely"):
        CommandLimits(kinds=("stop", "custom"))


def test_a_remote_save_cannot_choose_where_it_writes(tmp_path):
    _refused_one(tmp_path, lambda poll: [_cmd(poll, "save", {"path": "/etc/cron.d/x"})], "no remote argument")


@pytest.mark.parametrize("lr", [0.0009, 0.11, -0.01, "0.01", float("inf")])
def test_set_lr_outside_its_bounds_is_refused(tmp_path, lr):
    def respond(poll: bytes) -> list[bytes]:
        body = COMMAND_MAGIC + json.dumps({"run": RUN, "kind": "set_lr", "args": {"lr": lr}}).encode()
        return [signing.sign(body, key=KEY, kind=signing.KIND_COMMAND, bound_to=signing.nonce_of(poll), now=T0)]
    _refused_one(tmp_path, respond, "bounds", limits=CommandLimits(kinds=("stop", "set_lr")),
                 current_lr=lambda: 0.01)


def test_set_lr_within_bounds_is_accepted_and_applied(tmp_path):
    # x0.1 .. x10 of 0.01 holds 0.05.
    rt, svc, log, _ = _rig(tmp_path, lambda poll: [_cmd(poll, "set_lr", {"lr": 0.05})],
                           limits=CommandLimits(kinds=("set_lr",)), current_lr=lambda: 0.01)
    (cmd,) = rt.end_step(_step_end(1))
    assert (cmd.kind, cmd.args, cmd.applied_at_step) == ("set_lr", {"lr": 0.05}, 1)
    assert svc.refused == []


def test_set_lr_without_a_current_learning_rate_is_refused(tmp_path):
    _refused_one(tmp_path, lambda poll: [_cmd(poll, "set_lr", {"lr": 0.05})], "current learning rate",
                 limits=CommandLimits(kinds=("set_lr",)))


def test_the_rate_limit_refuses_commands_over_it_until_the_window_moves(tmp_path):
    clock = _Clock()

    def respond(poll: bytes) -> list[bytes]:
        return [_cmd(poll, "save", now=clock.t) for _ in range(3)]
    rt, svc, log, _ = _rig(tmp_path, respond, clock=clock,
                           limits=CommandLimits(max_commands=2, per_seconds=60.0))
    assert len(rt.end_step(_step_end(1))) == 2
    # The third is refused (and logged) during the poll; the first two are logged as the step end drains them.
    assert [r["status"] for r in _lines(log)] == ["refused", "applied", "applied"]
    assert "rate limit" in _lines(log)[0]["reason"]
    clock.t += 30
    assert rt.end_step(_step_end(2)) == [], "still inside the window"
    clock.t += 31
    assert len(rt.end_step(_step_end(3))) == 2, "the window moved on"


def test_a_poll_response_over_max_per_poll_is_cut_and_the_rest_refused(tmp_path):
    rt, svc, log, _ = _rig(tmp_path, lambda poll: [_cmd(poll, "save") for _ in range(4)],
                           limits=CommandLimits(max_per_poll=2))
    assert len(rt.end_step(_step_end(1))) == 2
    assert [r["status"] for r in _lines(log)].count("refused") == 1
    assert "max_per_poll" in [r for r in _lines(log) if r["status"] == "refused"][0]["reason"]


# -------------------------------------------------------------- the channel


def test_a_controller_that_is_down_does_not_stop_the_run_and_polls_back_off(tmp_path):
    polls: list[int] = []

    def down(poll: bytes) -> bytes:
        polls.append(json.loads(signing.verify(poll, key=KEY, kind=signing.KIND_COMMAND_POLL,
                                               replay_cache=signing.ReplayCache())[7:])["step"])
        raise ConnectionError("no route")
    rt = SakuraRuntime()
    svc = RemoteCommands(down, run_id=RUN, key=KEY, every_steps=1, max_backoff_steps=4)
    rt.install(svc)
    for step in range(1, 20):
        assert rt.end_step(_step_end(step)) == []
    assert polls == [1, 3, 7, 11, 15, 19], "intervals 2, 4, then capped at 4"
    assert svc.poll_failures == len(polls)


def test_polls_run_every_n_steps(tmp_path):
    polls: list[bytes] = []
    rt = SakuraRuntime()
    rt.install(RemoteCommands(lambda p: polls.append(p) or pack_batch([]), run_id=RUN, key=KEY, every_steps=5))
    for step in range(1, 12):
        rt.end_step(_step_end(step))
    assert len(polls) == 3  # steps 1, 6, 11


def test_only_rank_zero_polls_in_a_multi_rank_run():
    polls: list[bytes] = []
    rt = SakuraRuntime()
    rt.install(RemoteCommands(lambda p: polls.append(p) or pack_batch([]), run_id=RUN, key=KEY, every_steps=1))
    rt.end_step(_step_end(1, world_size=2, rank=1))
    assert polls == []


def test_a_garbled_poll_response_is_logged_and_the_run_goes_on(tmp_path):
    log = tmp_path / "commands.jsonl"
    rt = SakuraRuntime(command_log=log)
    rt.install(RemoteCommands(lambda p: b"garbage", run_id=RUN, key=KEY, every_steps=1))
    assert rt.end_step(_step_end(1)) == []
    assert "not a command batch" in _lines(log)[0]["reason"]


def test_the_log_of_a_run_steered_remotely_replays_its_applied_commands(tmp_path):
    rt, svc, log, _ = _rig(tmp_path, lambda poll: [_cmd(poll, "save"), _body("stop")])
    rt.end_step(_step_end(3))
    replay = SakuraRuntime(replay=log)
    assert [(c.kind, c.applied_at_step) for c in replay.end_step(_step_end(3))] == [("save", 3)]


@pytest.mark.parametrize("per_seconds", [0.0, -5.0, float("inf"), float("-inf"), float("nan"), True])
def test_command_limits_rejects_non_finite_or_non_positive_per_seconds(per_seconds):
    with pytest.raises(ValueError, match="per_seconds"):
        CommandLimits(per_seconds=per_seconds)  # type: ignore[arg-type]


def test_outbox_concurrent_handle_delivers_each_spooled_command_strictly_once(tmp_path):
    """Concurrent poll handlers reading a shared spool file must serialize spool reads
    so no operator command is ever enqueued or delivered twice."""
    spool = tmp_path / "commands.jsonl"
    n_cmds = 60
    with spool.open("w", encoding="utf-8") as fh:
        for i in range(n_cmds):
            fh.write(json.dumps({"run": RUN, "kind": "set_lr", "args": {"lr": 0.001 * (i + 1)},
                                 "based_on_step": i}) + "\n")

    box = CommandOutbox(key=KEY, max_per_poll=4, spool=str(spool))
    n_threads = 8
    barrier = threading.Barrier(n_threads)
    delivered: list[int] = []
    delivered_lock = threading.Lock()
    errors: list[BaseException] = []

    def _poll_once(step: int) -> list[int]:
        poll_body = POLL_MAGIC + json.dumps({"run": RUN, "step": step}, sort_keys=True).encode()
        poll_env = signing.sign(poll_body, key=KEY, kind=signing.KIND_COMMAND_POLL)
        _, resp = box.handle([], poll_env)
        envs, dropped = unpack_batch(resp, max_count=64)
        assert dropped == 0
        steps: list[int] = []
        poll_nonce = signing.nonce_of(poll_env)
        for env in envs:
            ver = signing.verify_envelope(env, key=KEY, kind=signing.KIND_COMMAND, bound_to=poll_nonce)
            body = json.loads(ver.payload[len(COMMAND_MAGIC):])
            steps.append(int(body["based_on_step"]))
        return steps

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            local: list[int] = []
            for k in range(20):
                got = _poll_once(tid * 100 + k)
                local.extend(got)
            with delivered_lock:
                delivered.extend(local)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)
    assert not errors, errors
    assert len(delivered) == n_cmds, f"expected {n_cmds} unique deliveries, got {len(delivered)}"
    assert sorted(delivered) == list(range(n_cmds))


def test_outbox_spool_truncation_resets_cursor(tmp_path):
    """If an operator truncates/rotates the spool file, the cursor resets to 0."""
    spool = tmp_path / "commands.jsonl"
    spool.write_text(
        json.dumps({"run": RUN, "kind": "save", "based_on_step": 1}) + "\n"
        + json.dumps({"run": RUN, "kind": "save", "based_on_step": 2}) + "\n",
        encoding="utf-8",
    )
    box = CommandOutbox(key=KEY, spool=str(spool))

    def _poll(step: int) -> list[dict[str, Any]]:
        poll_body = POLL_MAGIC + json.dumps({"run": RUN, "step": step}, sort_keys=True).encode()
        poll_env = signing.sign(poll_body, key=KEY, kind=signing.KIND_COMMAND_POLL)
        _, resp = box.handle([], poll_env)
        envs, _ = unpack_batch(resp, max_count=16)
        poll_nonce = signing.nonce_of(poll_env)
        return [
            json.loads(signing.verify_envelope(e, key=KEY, kind=signing.KIND_COMMAND,
                                               bound_to=poll_nonce).payload[len(COMMAND_MAGIC):])
            for e in envs
        ]

    first = _poll(1)
    assert [b["based_on_step"] for b in first] == [1, 2]
    assert _poll(2) == []

    # Truncate spool to a shorter file containing a brand-new command.
    spool.write_text(json.dumps({"run": RUN, "kind": "stop", "based_on_step": 99}) + "\n", encoding="utf-8")
    after_trunc = _poll(3)
    assert [(b["kind"], b["based_on_step"]) for b in after_trunc] == [("stop", 99)]
