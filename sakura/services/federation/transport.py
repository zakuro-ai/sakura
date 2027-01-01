"""Wire protocol, framing, and connection utilities for sakura federation."""

from __future__ import annotations

import bisect
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

log = __import__("logging").getLogger("sakura.federation")

# ----------------------------------------------------------------- protocol

MAGIC = 0x5A4B  # "ZK"
# v2: HELLO carries `region`, ROUND_BEGIN/BCAST_META carry shard `lo`/`hi`.
# Mixed versions fail at the frame header — one stale binary must reject at
# handshake, not crash every round on a shard-sized payload it can't parse.
PROTO_VER = 2
HDR = struct.Struct("<HBBIQ")  # magic, ver, ftype, round, payload_len
CHUNK_HDR = struct.Struct("<Q")  # offset within the logical payload
CHUNK_FRAME_HDR = struct.Struct("<HBBIQQ")  # HDR + CHUNK_HDR (24 bytes)
CHUNK_BYTES = 1 << 20  # 1 MiB data chunks
MAX_BLOB_BYTES = 1 << 31  # 2 GiB safety ceiling on frame/blob payloads

(
    FT_HELLO,
    FT_HELLO_ACK,
    FT_ROUND_BEGIN,
    FT_UPLOAD_META,
    FT_UPLOAD_CHUNK,
    FT_BCAST_META,
    FT_BCAST_CHUNK,
    FT_ACK_APPLIED,
    FT_ROUND_ABORT,
    FT_FULLSYNC_META,
    FT_FULLSYNC_CHUNK,
    FT_HEARTBEAT,
    FT_BYE,
) = range(1, 14)

# Progress-based timeouts: sockets carry a short POLL slice; _recv_exact/
# _send_all loop on slice timeouts and enforce real deadlines themselves —
# the slice must never floor a longer wait.
POLL_SLICE = 5.0  # socket-level timeout slice; NOT a deadline
STALL_LIMIT = 45.0  # zero-progress ceiling: documented WAN stalls reach 30s+
IO_TIMEOUT = 20.0  # ctl ops deadline
DATA_IO_TIMEOUT = 40.0  # data-chunk per-frame deadline
ROUND_HARD_TIMEOUT = 180.0  # absolute per-round ceiling
HEARTBEAT_PERIOD = 5.0


class WireDead(Exception):
    """Socket-level failure. The connection must be closed and re-established."""


def _recv_into(
    sock: socket.socket, view: memoryview, deadline: Optional[float] = None
) -> None:
    n = len(view)
    got = 0
    last_progress = time.monotonic()
    while got < n:
        now = time.monotonic()
        if deadline is not None and now > deadline:
            raise WireDead(f"recv deadline exceeded ({got}/{n} bytes)")
        if now - last_progress > STALL_LIMIT:
            raise WireDead(f"recv stall ({got}/{n} bytes)")
        try:
            if got == 0:
                k = sock.recv_into(view, min(n, CHUNK_BYTES))
            else:
                with view[got:] as rem:
                    k = sock.recv_into(rem, min(n - got, CHUNK_BYTES))
        except socket.timeout:
            continue  # poll slice; loop re-checks deadline/stall
        except OSError as e:
            raise WireDead(f"recv error: {e}") from e
        if k == 0:
            raise WireDead(f"peer closed ({got}/{n} bytes)")
        got += k
        last_progress = time.monotonic()


def _recv_exact(sock: socket.socket, n: int, deadline: Optional[float] = None) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    with memoryview(buf) as view:
        _recv_into(sock, view, deadline)
    return bytes(buf)


def _send_all(sock: socket.socket, data: bytes | bytearray | memoryview) -> None:
    with memoryview(data) as raw:
        view = raw if (raw.ndim == 1 and raw.format == "B") else raw.cast("B")
        try:
            n = len(view)
            sent = 0
            last_progress = time.monotonic()
            while sent < n:
                if time.monotonic() - last_progress > STALL_LIMIT:
                    raise WireDead(f"send stall ({sent}/{n} bytes)")
                try:
                    if sent == 0 and n <= CHUNK_BYTES:
                        k = sock.send(view)
                    else:
                        with view[sent : sent + CHUNK_BYTES] as chunk:
                            k = sock.send(chunk)
                except socket.timeout:
                    continue  # poll slice; loop re-checks the stall budget
                except OSError as e:
                    raise WireDead(f"send error: {e}") from e
                if k:
                    sent += k
                    last_progress = time.monotonic()
        finally:
            if view is not raw:
                view.release()


def _send_all_parts(
    sock: socket.socket,
    hdr: bytes | bytearray | memoryview,
    data: bytes | bytearray | memoryview,
) -> None:
    """Send header + payload without concatenating them into a temporary buffer."""
    with memoryview(data) as raw_data:
        data_view = (
            raw_data
            if (raw_data.ndim == 1 and raw_data.format == "B")
            else raw_data.cast("B")
        )
        try:
            d_len = len(data_view)
            if d_len == 0:
                _send_all(sock, hdr)
                return
            if not hasattr(sock, "sendmsg"):
                _send_all(sock, hdr)
                _send_all(sock, data_view)
                return
            with memoryview(hdr) as hdr_view:
                h_len = len(hdr_view)
                h_sent = 0
                d_sent = 0
                last_progress = time.monotonic()
                while h_sent < h_len:
                    if time.monotonic() - last_progress > STALL_LIMIT:
                        raise WireDead(f"send stall ({h_sent}/{h_len + d_len} bytes)")
                    try:
                        if h_sent == 0 and d_sent == 0 and d_len <= CHUNK_BYTES:
                            k = sock.sendmsg([hdr_view, data_view])
                        else:
                            with (
                                hdr_view[h_sent:] as h_part,
                                data_view[d_sent : d_sent + CHUNK_BYTES] as d_part,
                            ):
                                k = sock.sendmsg([h_part, d_part])
                    except socket.timeout:
                        continue  # poll slice; loop re-checks the stall budget
                    except NotImplementedError:
                        with hdr_view[h_sent:] as h_rem_view:
                            _send_all(sock, h_rem_view)
                        with data_view[d_sent:] as d_rem_view:
                            _send_all(sock, d_rem_view)
                        return
                    except OSError as e:
                        raise WireDead(f"send error: {e}") from e
                    if k:
                        last_progress = time.monotonic()
                        h_rem = h_len - h_sent
                        if k <= h_rem:
                            h_sent += k
                        else:
                            h_sent = h_len
                            d_sent += k - h_rem
                if d_sent < d_len:
                    with data_view[d_sent:] as d_rem_view:
                        _send_all(sock, d_rem_view)
        finally:
            if data_view is not raw_data:
                data_view.release()


def send_frame(
    sock: socket.socket,
    ftype: int,
    rnd: int,
    payload: bytes | bytearray | memoryview = b"",
) -> None:
    plen = payload.nbytes if isinstance(payload, memoryview) else len(payload)
    hdr = HDR.pack(MAGIC, PROTO_VER, ftype, rnd, plen)
    _send_all_parts(sock, hdr, payload)


def recv_frame(
    sock: socket.socket, deadline: Optional[float] = None
) -> Tuple[int, int, bytes]:
    hdr = _recv_exact(sock, HDR.size, deadline)
    magic, ver, ftype, rnd, plen = HDR.unpack(hdr)
    if magic != MAGIC or ver != PROTO_VER:
        raise WireDead(f"bad frame header magic={magic:#x} ver={ver}")
    if plen > MAX_BLOB_BYTES:
        raise WireDead(f"absurd payload length {plen}")
    payload = _recv_exact(sock, plen, deadline) if plen else b""
    return ftype, rnd, payload


def _send_blob_at(
    sock: socket.socket,
    ftype_chunk: int,
    rnd: int,
    blob: bytes | bytearray | memoryview,
    base: int = 0,
) -> None:
    """Stream `blob` as offset-tagged chunks starting at logical offset `base`."""
    hdr_buf = bytearray(CHUNK_FRAME_HDR.size)
    with memoryview(blob) as raw, memoryview(hdr_buf) as hdr_view:
        view = raw if (raw.ndim == 1 and raw.format == "B") else raw.cast("B")
        try:
            n = len(view)
            off = 0
            while off < n:
                end = min(off + CHUNK_BYTES, n)
                dlen = end - off
                CHUNK_FRAME_HDR.pack_into(
                    hdr_buf,
                    0,
                    MAGIC,
                    PROTO_VER,
                    ftype_chunk,
                    rnd,
                    CHUNK_HDR.size + dlen,
                    base + off,
                )
                with view[off:end] as part:
                    _send_all_parts(sock, hdr_view, part)
                off = end
        finally:
            if view is not raw:
                view.release()


def send_blob(
    sock: socket.socket, ftype_chunk: int, rnd: int, blob: bytes | bytearray | memoryview
) -> None:
    """Stream a large logical payload as offset-tagged chunks on one socket."""
    _send_blob_at(sock, ftype_chunk, rnd, blob, 0)


def _record_chunk_range(
    off: int,
    end: int,
    span_lo: int,
    span_hi: int,
    intervals: Optional[List[Tuple[int, int]]],
) -> Tuple[int, int, Optional[List[Tuple[int, int]]]]:
    """Record non-overlapping half-open byte range [off, end); raise on overlap."""
    if intervals is None:
        if span_lo < 0:
            return off, end, None
        if off == span_hi:
            return span_lo, end, None
        if end == span_lo:
            return off, span_hi, None
        if off < span_hi and end > span_lo:
            raise WireDead(
                f"overlapping chunk range [{off}, {end}) vs [{span_lo}, {span_hi})"
            )
        if end < span_lo:
            return span_lo, span_hi, [(off, end), (span_lo, span_hi)]
        return span_lo, span_hi, [(span_lo, span_hi), (off, end)]

    idx = bisect.bisect_left(intervals, (off, end))
    if idx > 0 and intervals[idx - 1][1] > off:
        prev_lo, prev_hi = intervals[idx - 1]
        raise WireDead(
            f"overlapping chunk range [{off}, {end}) vs [{prev_lo}, {prev_hi})"
        )
    if idx < len(intervals) and end > intervals[idx][0]:
        next_lo, next_hi = intervals[idx]
        raise WireDead(
            f"overlapping chunk range [{off}, {end}) vs [{next_lo}, {next_hi})"
        )
    merge_left = idx > 0 and intervals[idx - 1][1] == off
    merge_right = idx < len(intervals) and intervals[idx][0] == end
    if merge_left and merge_right:
        intervals[idx - 1] = (intervals[idx - 1][0], intervals[idx][1])
        del intervals[idx]
    elif merge_left:
        intervals[idx - 1] = (intervals[idx - 1][0], end)
    elif merge_right:
        intervals[idx] = (off, intervals[idx][1])
    else:
        intervals.insert(idx, (off, end))
    if len(intervals) == 1:
        return intervals[0][0], intervals[0][1], None
    return span_lo, span_hi, intervals


def recv_blob(
    sock: socket.socket, ftype_chunk: int, rnd: int, total: int, out: bytearray
) -> None:
    """Receive `total` chunk bytes on this socket. Chunk offsets are ABSOLUTE
    within the logical payload; `out` is the full payload buffer (chunks from
    different stripes land in disjoint ranges, so concurrent writers are safe).

    Wire offsets and lengths are bounds-checked before reading payload bytes
    directly into `out`: a bytearray slice-assign past the end would silently
    append in Python, and short, empty, or overlapping chunks would crash or
    stall forever, so any framing violation raises WireDead immediately."""
    out_len = len(out)
    if total < 0 or out_len > MAX_BLOB_BYTES or total > out_len:
        raise WireDead(f"invalid blob size total={total} out={out_len}")
    if total == 0:
        return

    hdr_buf = bytearray(HDR.size)
    chunk_hdr_buf = bytearray(CHUNK_HDR.size)
    got = 0
    span_lo = -1
    span_hi = -1
    intervals: Optional[List[Tuple[int, int]]] = None

    with (
        memoryview(out) as out_view,
        memoryview(hdr_buf) as hdr_view,
        memoryview(chunk_hdr_buf) as chunk_hdr_view,
    ):
        while got < total:
            deadline = time.monotonic() + DATA_IO_TIMEOUT
            _recv_into(sock, hdr_view, deadline)
            magic, ver, ftype, frnd, plen = HDR.unpack(hdr_buf)
            if magic != MAGIC or ver != PROTO_VER:
                raise WireDead(f"bad frame header magic={magic:#x} ver={ver}")
            if plen > MAX_BLOB_BYTES:
                raise WireDead(f"absurd payload length {plen}")
            if ftype == FT_HEARTBEAT:
                if plen > CHUNK_BYTES:
                    raise WireDead(f"absurd heartbeat payload length {plen}")
                if plen:
                    _recv_exact(sock, plen, deadline)
                continue
            if ftype != ftype_chunk or frnd != rnd:
                raise WireDead(
                    f"unexpected frame ftype={ftype} rnd={frnd} "
                    f"(want {ftype_chunk}/{rnd})"
                )
            if plen < CHUNK_HDR.size:
                raise WireDead(
                    f"short chunk payload {plen} < {CHUNK_HDR.size}"
                )
            dlen = plen - CHUNK_HDR.size
            if dlen == 0:
                raise WireDead("empty chunk payload (dlen=0)")
            if dlen > total - got:
                raise WireDead(
                    f"chunk length {dlen} exceeds remaining {total - got} "
                    f"(total={total})"
                )
            _recv_into(sock, chunk_hdr_view, deadline)
            (off,) = CHUNK_HDR.unpack(chunk_hdr_buf)
            end = off + dlen
            if end > out_len:
                raise WireDead(
                    f"chunk offset {off}+{dlen} exceeds payload {out_len}"
                )
            span_lo, span_hi, intervals = _record_chunk_range(
                off, end, span_lo, span_hi, intervals
            )
            with out_view[off:end] as target:
                _recv_into(sock, target, deadline)
            got += dlen


def recv_ctl(
    sock: socket.socket, deadline: Optional[float] = None
) -> Tuple[int, int, bytes]:
    """recv_frame for ctl sockets: transparently skips heartbeats. EVERY ctl
    read outside recv_blob must use this — heartbeats land between any two
    ctl frames whenever a transfer outlasts HEARTBEAT_PERIOD."""
    while True:
        ftype, rnd, payload = recv_frame(sock, deadline)
        if ftype != FT_HEARTBEAT:
            return ftype, rnd, payload


class ExThread(threading.Thread):
    """Thread that captures its target's exception instead of dumping it to
    the default excepthook. join_all() turns silent stripe death into a
    visible WireDead."""

    def __init__(
        self,
        target: Callable[..., Any],
        args: Tuple[Any, ...] = (),
        name: Optional[str] = None,
    ) -> None:
        super().__init__(daemon=True, name=name)
        self._t, self._a = target, args
        self.exc: Optional[BaseException] = None

    def run(self) -> None:
        try:
            self._t(*self._a)
        except BaseException as e:  # noqa: BLE001
            self.exc = e


def join_all(threads: List[ExThread], timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    alive = [t for t in threads if t.is_alive()]
    failed = [t for t in threads if t.exc is not None]
    if alive or failed:
        raise WireDead(
            f"{what}: {len(alive)} stalled, " f"{[repr(t.exc) for t in failed]} failed"
        )


def _keepalive(s: socket.socket) -> None:
    """Dead-peer detection on idle sockets (conntrack evicts idle wg0 flows)."""
    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    try:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 15)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
    except (AttributeError, OSError):
        pass  # darwin in local tests


def shutclose(s: Optional[socket.socket]) -> None:
    """shutdown-then-close: wakes any thread blocked in recv on this socket
    BEFORE the fd is released, so fd-number reuse can't hand the old reader
    a brand-new connection's bytes."""
    if s is None:
        return
    try:
        s.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        s.close()
    except OSError:
        pass


def connect(host: str, port: int, timeout: float = 10.0) -> socket.socket:
    s = socket.create_connection((host, port), timeout=timeout)
    s.settimeout(POLL_SLICE)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    _keepalive(s)
    # NEVER setsockopt SO_SNDBUF/SO_RCVBUF on this mesh — rmem_max caps at
    # 416 KB and kills autotune → 0.86 MB/s.
    return s


@dataclass
class _WorkerConn:
    worker_id: str
    region: str = "?"
    ctl: Optional[socket.socket] = None
    data: Dict[int, socket.socket] = field(default_factory=dict)
    last_committed: int = -1
    ema_n: float = 0.0
    alive: bool = True
    syncing: bool = False  # excluded from rounds while a resync is in flight
    gen: int = 0  # bumped on every drop; stale threads must not touch us
    # Serializes ctl-socket writes (heartbeat thread vs round loop vs the
    # accept thread's resync path). Data sockets get per-stripe locks for the
    # same reason (resync send_blob vs round broadcast).
    send_lock: threading.Lock = field(default_factory=threading.Lock)
    data_locks: Dict[int, threading.Lock] = field(default_factory=dict)

    def send(self, ftype: int, rnd: int, payload: bytes = b"") -> None:
        with self.send_lock:
            if self.ctl is None:
                raise WireDead(f"{self.worker_id}: ctl gone")
            send_frame(self.ctl, ftype, rnd, payload)

    def send_data_blob(
        self,
        stripe: int,
        ftype_chunk: int,
        rnd: int,
        part: bytes | bytearray | memoryview,
        base: int,
    ) -> None:
        lock = self.data_locks.setdefault(stripe, threading.Lock())
        with lock:
            sock = self.data.get(stripe)
            if sock is None:
                raise WireDead(f"{self.worker_id}: data[{stripe}] gone")
            _send_blob_at(sock, ftype_chunk, rnd, part, base)
