"""Remote commands: a controller steers a run over sakura-wire, and only signed, bounded commands get in.

Who opens the connection
------------------------
The **training process connects out**; it opens no listening port. The controller runs the QUIC server
(:class:`CommandOutbox`, served with :meth:`CommandOutbox.serve` or ``python -m sakura.remote_commands``). The
training process installs :class:`RemoteCommands`, a service that, at every ``every_steps``-th step end, sends
one poll RPC (``HANDLER_COMMAND_POLL``) and receives the commands queued for its run since the last poll. The
poll runs while the runtime dispatches ``OnTrainStepEnd`` (:meth:`SakuraRuntime.end_step`), so a command it
accepts is drained, and applied by the adapter, at that same step.

Envelopes
---------
Both directions use the dispatch HMAC envelope (``sakura.dispatch.signing``, v2 with nonce replay protection),
with kinds of their own so no dispatch request or result is accepted here, nor a command there:

- the poll is a ``KIND_COMMAND_POLL`` envelope; its payload names the run and the step;
- each command is a ``KIND_COMMAND`` envelope **bound to the nonce of the poll it answers**, so a command
  captured from one poll is refused as the answer to any other, a restarted run included (its replay cache is
  new, its poll nonces are too).

Checks, in order, on the training side; a command that fails one is refused, written to the run's command log
with the reason (:meth:`SakuraRuntime.log_refusal`) and never reaches :meth:`SakuraRuntime.issue`:

1. the envelope: unsigned, tampered, wrong key, wrong kind, bound to another poll, expired, stamped in the
   future, replayed (``SignatureError``);
2. the payload: a JSON object for this run, with a string ``kind`` and a dict ``args``;
3. the kind allowlist (:class:`CommandLimits`, default ``stop`` and ``save``);
4. the arguments: only the ones a kind takes remotely (``save`` takes none: a path from the wire would let the
   controller write anywhere the run can, so the run saves to its own location), and bounds (``set_lr``:
   ``lr`` within x0.1 to x10 of the current learning rate; ``set_data_weights``: finite weights >= 0
   for the run's ``data_sources`` when it names them);
5. the rate limit: at most ``max_commands`` accepted per ``per_seconds``, and ``max_per_poll`` per poll.

A poll that fails (controller down, timeout) is logged and the run goes on; polls then back off.

The key: ``SAKURA_COMMAND_HMAC_KEY`` (hex), not the dispatch key, so a dispatch worker that holds the dispatch
key cannot steer a run. Both ends must hold it.
"""
from __future__ import annotations

import collections
import hashlib
import json
import logging
import math
import os
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Collection, Optional

from sakura.commands import Command, CommandRefused
from sakura.data_mix import check_weights
from sakura.dispatch import signing
from sakura.events import OnTrainStepEnd
from sakura.service import BaseService

_log = logging.getLogger(__name__)

#: The controller's handler id for a poll.
HANDLER_COMMAND_POLL = 0x0010
#: The key both ends hold (hex). Separate from the dispatch key.
COMMAND_KEY_ENV_VAR = "SAKURA_COMMAND_HMAC_KEY"
#: Payload format tags.
POLL_MAGIC = b"SKPOLL1"
COMMAND_MAGIC = b"SKCMD1"
#: Frame of a poll response: magic | u16 count | (u32 length | envelope) * count.
BATCH_MAGIC = b"SKCB"
_U16 = struct.Struct(">H")
_U32 = struct.Struct(">I")
#: Largest command envelope accepted (header, tag and a small JSON payload).
MAX_ENVELOPE_BYTES = 4096

#: The arguments each kind takes from the wire, and nothing else.
REMOTE_ARGS: dict[str, tuple[str, ...]] = {"stop": (), "save": (), "set_lr": ("lr",),
                                           "set_data_weights": ("weights",)}

Transport = Callable[[bytes], bytes]


def command_key(key: Optional[bytes] = None) -> bytes:
    """``key`` or the hex key in ``SAKURA_COMMAND_HMAC_KEY``; ``SignatureError`` when there is none."""
    if key is not None:
        return bytes(key)
    raw = os.environ.get(COMMAND_KEY_ENV_VAR)
    if not raw:
        raise signing.SignatureError(
            f"{COMMAND_KEY_ENV_VAR} is not set and no key was given; remote commands need the same HMAC key "
            "on the controller and the training process")
    try:
        return bytes.fromhex(raw)
    except ValueError:
        raise signing.SignatureError(f"{COMMAND_KEY_ENV_VAR} must be hex (e.g. `openssl rand -hex 32`)") from None


def pack_batch(envelopes: list[bytes]) -> bytes:
    out = [BATCH_MAGIC, _U16.pack(len(envelopes))]
    for env in envelopes:
        out += [_U32.pack(len(env)), env]
    return b"".join(out)


def unpack_batch(data: bytes, *, max_count: int) -> tuple[list[bytes], int]:
    """The envelopes of a poll response, at most ``max_count``, and how many more the frame announced."""
    data = bytes(data)
    if not data.startswith(BATCH_MAGIC) or len(data) < len(BATCH_MAGIC) + _U16.size:
        raise ValueError("not a command batch")
    pos = len(BATCH_MAGIC)
    (count,) = _U16.unpack_from(data, pos)
    pos += _U16.size
    out: list[bytes] = []
    for _ in range(min(count, max_count)):
        if pos + _U32.size > len(data):
            raise ValueError("command batch truncated")
        (n,) = _U32.unpack_from(data, pos)
        pos += _U32.size
        if n > MAX_ENVELOPE_BYTES or pos + n > len(data):
            raise ValueError(f"command envelope of {n} bytes is truncated or over {MAX_ENVELOPE_BYTES}")
        out.append(data[pos:pos + n])
        pos += n
    return out, max(0, count - max_count)


@dataclass(frozen=True)
class CommandLimits:
    """Per-run safety limits on remote commands.

    ``kinds``: the allowlist, a subset of the kinds with remote arguments (:data:`REMOTE_ARGS`).
    ``lr_factor``: the range ``set_lr``'s ``lr`` must fall in, as factors of the current learning rate.
    ``max_commands`` per ``per_seconds``: the rate limit on accepted commands. ``max_per_poll``: envelopes read
    from one poll response; the rest are refused.
    """
    kinds: tuple[str, ...] = ("stop", "save")
    lr_factor: tuple[float, float] = (0.1, 10.0)
    max_commands: int = 10
    per_seconds: float = 60.0
    max_per_poll: int = 16

    def __post_init__(self) -> None:
        unknown = [k for k in self.kinds if k not in REMOTE_ARGS]
        if unknown:
            raise ValueError(f"kinds {unknown} cannot be sent remotely; allowed: {sorted(REMOTE_ARGS)}")
        lo, hi = self.lr_factor
        if not (0 < lo <= 1 <= hi and math.isfinite(hi)):
            raise ValueError(f"lr_factor must satisfy 0 < low <= 1 <= high, got {self.lr_factor}")
        if (
            self.max_commands < 1
            or isinstance(self.per_seconds, bool)
            or not (math.isfinite(self.per_seconds) and self.per_seconds > 0)
            or self.max_per_poll < 1
        ):
            raise ValueError("max_commands, per_seconds and max_per_poll must be finite and positive")


class _Refused(Exception):
    def __init__(self, reason: str, record: dict[str, Any]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.record = record


class RemoteCommands(BaseService):
    """Polls a controller at the step end and issues the commands that pass every check (see the module doc).

    ``transport``: sends a poll and returns the response (:class:`WireTransport` for sakura-wire; tests pass a
    callable). ``run_id``: the run the controller addresses. ``current_lr``: the learning rate ``set_lr`` bounds
    are taken from. ``data_sources``: the source names a ``set_data_weights`` may name (None: any; the sampler
    then refuses an unknown one when the adapter applies it). ``clock``: wall-clock seconds, for the rate limit and
    the envelope window.
    """
    name = "remote_commands"
    priority = 5

    def __init__(
        self,
        transport: Transport,
        *,
        run_id: str,
        key: Optional[bytes] = None,
        limits: Optional[CommandLimits] = None,
        every_steps: int = 10,
        current_lr: Optional[Callable[[], float]] = None,
        data_sources: Optional[Collection[str]] = None,
        replay_cache: Optional[signing.ReplayCache] = None,
        clock: Callable[[], float] = time.time,
        max_backoff_steps: int = 100,
    ) -> None:
        super().__init__()
        if not run_id or not isinstance(run_id, str):
            raise ValueError("run_id must be a non-empty string")
        if every_steps < 1:
            raise ValueError("every_steps must be >= 1")
        self._transport = transport
        self.run_id = run_id
        self._key = command_key(key)
        signing._resolve_key(self._key)  # refuse a short key now, not at the first poll
        self.limits = limits or CommandLimits()
        self.every_steps = every_steps
        self._current_lr = current_lr
        self._data_sources = frozenset(data_sources) if data_sources is not None else None
        self._cache = replay_cache if replay_cache is not None else signing.ReplayCache()
        self._clock = clock
        self._max_backoff = max(every_steps, max_backoff_steps)
        self._interval = every_steps
        self._next_poll: Optional[int] = None
        self._accepted_at: collections.deque[float] = collections.deque()
        self._runtime: Any = None
        self._lock = threading.Lock()
        self.refused: list[tuple[dict[str, Any], str]] = []
        self.accepted: list[Command] = []
        self.poll_failures = 0

    def on_install(self, runtime: Any) -> None:
        self._runtime = runtime

    def on_train_step_end(self, event: OnTrainStepEnd) -> None:
        if event.world_size > 1 and event.rank != 0:
            return  # the runtime refuses commands in a multi-rank run; only rank 0 would poll
        step = event.global_step
        if self._next_poll is not None and step < self._next_poll:
            return
        ok = self.poll(step)
        self._interval = self.every_steps if ok else min(self._interval * 2, self._max_backoff)
        self._next_poll = step + self._interval

    # ................................................................ poll

    def poll(self, step: Optional[int]) -> bool:
        """One poll: send it, check every command it returns, issue the good ones. False when the poll failed."""
        with self._lock:
            now = self._clock()
            body = POLL_MAGIC + json.dumps({"run": self.run_id, "step": step}, sort_keys=True).encode()
            poll_env = signing.sign(body, key=self._key, kind=signing.KIND_COMMAND_POLL, now=now)
            try:
                response = self._transport(poll_env)
            except Exception as exc:  # noqa: BLE001 - a controller that is down must not stop the run
                self.poll_failures += 1
                _log.warning("remote command poll at step %s failed: %s", step, exc)
                return False
            try:
                envelopes, dropped = unpack_batch(response, max_count=self.limits.max_per_poll)
            except ValueError as exc:
                self._refuse({"source": "remote"}, f"payload: poll response: {exc}")
                return True
            poll_nonce = signing.nonce_of(poll_env)
            for env in envelopes:
                try:
                    cmd = self._check(env, poll_nonce)
                except _Refused as r:
                    self._refuse(r.record, r.reason)
                    continue
                try:
                    issued = self._runtime.issue(cmd)
                except CommandRefused:
                    continue  # the runtime logged it (multi-rank)
                self.accepted.append(issued)
            if dropped:
                self._refuse({"source": "remote"},
                             f"poll response held {dropped} more command(s) than max_per_poll="
                             f"{self.limits.max_per_poll}")
            return True

    def _check(self, env: bytes, poll_nonce: bytes) -> Command:
        now = self._clock()
        base: dict[str, Any] = {"id": "remote-" + hashlib.sha256(env).hexdigest()[:32], "source": "remote"}
        try:
            verified = signing.verify_envelope(env, key=self._key, kind=signing.KIND_COMMAND, bound_to=poll_nonce,
                                               replay_cache=self._cache, now=now)
        except signing.SignatureError as exc:
            raise _Refused(f"signature: {exc}", base) from None
        base = {"id": verified.nonce.hex(), "issued_at": verified.issued_at, "source": "remote"}
        payload = verified.payload
        if not payload.startswith(COMMAND_MAGIC):
            raise _Refused("payload: not a command", base)
        try:
            body = json.loads(payload[len(COMMAND_MAGIC):])
        except ValueError:
            raise _Refused("payload: not JSON", base) from None
        if not isinstance(body, dict) or not isinstance(body.get("kind"), str) \
                or not isinstance(body.get("args", {}), dict):
            raise _Refused("payload: needs a string kind and a dict args", base)
        kind, args = body["kind"], body.get("args", {})
        base.update(kind=kind, args=args if _json_ok(args) else {})
        if body.get("run") != self.run_id:
            raise _Refused(f"payload: addressed to run {body.get('run')!r}, this is {self.run_id!r}", base)
        based_on = body.get("based_on_step")
        if based_on is not None and (isinstance(based_on, bool) or not isinstance(based_on, int) or based_on < 0):
            raise _Refused("payload: based_on_step must be a non-negative integer", base)
        if kind not in self.limits.kinds:
            raise _Refused(f"allowlist: kind {kind!r} is not allowed remotely (allowed: "
                           f"{', '.join(self.limits.kinds)})", base)
        extra = sorted(set(args) - set(REMOTE_ARGS[kind]))
        if extra:
            raise _Refused(f"bounds: {kind} takes no remote argument(s) {', '.join(extra)}", base)
        if kind == "set_lr":
            self._check_lr(args, base)
        if kind == "set_data_weights":
            self._check_weights(args, base)
        window = self.limits.per_seconds
        while self._accepted_at and self._accepted_at[0] <= now - window:
            self._accepted_at.popleft()
        if len(self._accepted_at) >= self.limits.max_commands:
            raise _Refused(f"rate limit: {self.limits.max_commands} commands per {window:g}s already accepted",
                           base)
        try:
            cmd = Command(kind=kind, args=dict(args), based_on_step=based_on, id=verified.nonce.hex(),
                          issued_at=verified.issued_at)
        except CommandRefused as exc:
            raise _Refused(f"runtime: {exc}", base) from None
        self._accepted_at.append(now)
        return cmd

    def _check_lr(self, args: dict[str, Any], base: dict[str, Any]) -> None:
        lr = args.get("lr")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
            raise _Refused(f"bounds: set_lr needs a positive finite lr, got {lr!r}", base)
        if self._current_lr is None:
            raise _Refused("bounds: set_lr needs the current learning rate to bound against (current_lr=)", base)
        cur = float(self._current_lr())
        lo, hi = self.limits.lr_factor
        if not (cur * lo <= lr <= cur * hi):
            raise _Refused(f"bounds: lr {lr:g} is outside x{lo:g} to x{hi:g} of the current {cur:g}", base)

    def _check_weights(self, args: dict[str, Any], base: dict[str, Any]) -> None:
        try:
            weights = check_weights(args.get("weights"), partial=True)
        except ValueError as exc:
            raise _Refused(f"bounds: set_data_weights: {exc}", base) from None
        if self._data_sources is not None:
            unknown = sorted(set(weights) - self._data_sources)
            if unknown:
                raise _Refused(f"bounds: set_data_weights names unknown data source(s) "
                               f"{', '.join(map(repr, unknown))}", base)

    def _refuse(self, record: dict[str, Any], reason: str) -> None:
        _log.warning("remote command refused: %s", reason)
        self.refused.append((record, reason))
        if self._runtime is not None:
            self._runtime.log_refusal(record, reason)


def _json_ok(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


# ...................................................................... controller


class CommandOutbox:
    """The controller's side: commands queued per run, signed and handed out when that run polls.

    :meth:`handle` is a sakura-wire handler (``(tensors, aux) -> (tensors, aux)``); :meth:`serve` binds a QUIC
    server with it. A poll that fails verification raises ``SignatureError`` and gets no commands.
    """

    def __init__(self, *, key: Optional[bytes] = None, max_per_poll: int = 16,
                 replay_cache: Optional[signing.ReplayCache] = None, spool: Optional[str] = None) -> None:
        """``spool``: a JSONL file of ``{"run", "kind", "args"}`` lines an operator appends to; lines added
        since the last poll are queued before each poll is answered."""
        self._spool = spool
        self._spool_pos = 0
        self._key = command_key(key)
        signing._resolve_key(self._key)
        self.max_per_poll = max_per_poll
        self._cache = replay_cache if replay_cache is not None else signing.ReplayCache()
        self._queues: dict[str, collections.deque[dict[str, Any]]] = collections.defaultdict(collections.deque)
        self._lock = threading.Lock()

    def _enqueue_locked(self, run_id: str, kind: str, args: Optional[dict[str, Any]] = None,
                        based_on_step: Optional[int] = None) -> None:
        body: dict[str, Any] = {"run": run_id, "kind": kind, "args": dict(args or {})}
        if based_on_step is not None:
            body["based_on_step"] = based_on_step
        json.dumps(body, allow_nan=False)
        self._queues[run_id].append(body)

    def put(self, run_id: str, kind: str, args: Optional[dict[str, Any]] = None,
            based_on_step: Optional[int] = None) -> None:
        body: dict[str, Any] = {"run": run_id, "kind": kind, "args": dict(args or {})}
        if based_on_step is not None:
            body["based_on_step"] = based_on_step
        json.dumps(body, allow_nan=False)
        with self._lock:
            self._queues[run_id].append(body)

    def pending(self, run_id: str) -> int:
        with self._lock:
            return len(self._queues.get(run_id, ()))

    def handle(self, tensors: list[dict[str, Any]], aux: bytes) -> tuple[list[dict[str, Any]], bytes]:
        verified = signing.verify_envelope(aux, key=self._key, kind=signing.KIND_COMMAND_POLL,
                                           replay_cache=self._cache)
        if not verified.payload.startswith(POLL_MAGIC):
            raise signing.SignatureError("signed payload is not a command poll")
        poll = json.loads(verified.payload[len(POLL_MAGIC):])
        run = poll.get("run") if isinstance(poll, dict) else None
        if not isinstance(run, str):
            raise ValueError("a poll names its run")
        with self._lock:
            self._read_spool_locked()
            q = self._queues.get(run)
            bodies = [q.popleft() for _ in range(min(len(q), self.max_per_poll))] if q else []
        envs = [signing.sign(COMMAND_MAGIC + json.dumps(b, sort_keys=True).encode(), key=self._key,
                             kind=signing.KIND_COMMAND, bound_to=verified.nonce) for b in bodies]
        return [], pack_batch(envs)

    def _read_spool_locked(self) -> None:
        if self._spool is None:
            return
        try:
            fh = open(self._spool, "rb")
        except FileNotFoundError:
            return
        with fh:
            size = os.fstat(fh.fileno()).st_size
            if size < self._spool_pos:
                self._spool_pos = 0
            fh.seek(self._spool_pos)
            while True:
                raw_line = fh.readline()
                if not raw_line.endswith(b"\n"):
                    break  # a line still being written is read at the next poll
                self._spool_pos = fh.tell()
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    _log.warning("spool %s: skipped a line (%s)", self._spool, exc)
                    continue
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    self._enqueue_locked(rec["run"], rec["kind"], rec.get("args"), rec.get("based_on_step"))
                except (ValueError, KeyError, TypeError) as exc:
                    _log.warning("spool %s: skipped a line (%s)", self._spool, exc)

    def serve(self, listen: str, *, print_handshake: bool = True) -> None:
        """Serve polls on ``quic://host:port`` until the process ends (prints the worker handshake line)."""
        if not listen.startswith("quic://"):
            raise ValueError(f"listen must be a quic:// URI, got {listen!r}")
        from sakura.wire._native import load_native
        from sakura.worker.registry import HandlerRegistry

        _native = load_native()
        registry = HandlerRegistry()
        registry.register(HANDLER_COMMAND_POLL, self.handle)
        _native.run_server(addr=listen[len("quic://"):], callback=registry.dispatch,
                           print_handshake=print_handshake)


class WireTransport:
    """Sends a poll to a controller over sakura-wire (QUIC, the controller's self-signed cert)."""

    def __init__(self, uri: str, cert_der: bytes, *, server_name: str = "localhost",
                 timeout_s: float = 2.0) -> None:
        from sakura.wire._native import load_native

        _native = load_native()
        self._dispatcher = _native.Dispatcher(uri, _native.TlsConfig(cert_der, server_name))
        self._timeout_s = timeout_s

    def __call__(self, poll: bytes) -> bytes:
        fut = self._dispatcher.submit(HANDLER_COMMAND_POLL, [], poll, timeout_ms=int(self._timeout_s * 1000))
        return bytes(fut.result(timeout=self._timeout_s).aux)


def main(argv: Optional[list[str]] = None) -> int:
    """``python -m sakura.remote_commands --listen quic://127.0.0.1:0 --spool commands.jsonl``: a controller."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m sakura.remote_commands")
    parser.add_argument("--listen", default="quic://127.0.0.1:0")
    parser.add_argument("--spool", required=True, help="JSONL file of {run, kind, args} lines to hand out")
    args = parser.parse_args(argv)
    CommandOutbox(spool=args.spool).serve(args.listen)
    return 0


__all__ = ["COMMAND_KEY_ENV_VAR", "CommandLimits", "CommandOutbox", "HANDLER_COMMAND_POLL", "REMOTE_ARGS",
           "RemoteCommands", "WireTransport", "command_key", "pack_batch", "unpack_batch"]


if __name__ == "__main__":
    raise SystemExit(main())
