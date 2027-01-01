"""Unit tests for sakura.services.federation.transport framing, hardening, and zero-copy."""

from __future__ import annotations

import os
import socket
import threading
import time
import tracemalloc
from typing import List

import pytest

from sakura.services.federation.transport import (
    CHUNK_BYTES,
    CHUNK_HDR,
    FT_BCAST_CHUNK,
    FT_HEARTBEAT,
    FT_UPLOAD_CHUNK,
    HDR,
    MAGIC,
    MAX_BLOB_BYTES,
    POLL_SLICE,
    PROTO_VER,
    ExThread,
    WireDead,
    _WorkerConn,
    join_all,
    recv_blob,
    recv_frame,
    send_blob,
    send_frame,
)


def _tcp_pair() -> tuple[socket.socket, socket.socket]:
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    cli = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    acc, _ = srv.accept()
    srv.close()
    for s in (cli, acc):
        s.settimeout(POLL_SLICE)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return cli, acc


def _legacy_wire_blob(ftype: int, rnd: int, blob: bytes, base: int = 0) -> bytes:
    """Reference framing matching the original wire protocol byte for byte."""
    parts: List[bytes] = []
    off = 0
    while off < len(blob):
        chunk = blob[off : off + CHUNK_BYTES]
        payload = CHUNK_HDR.pack(base + off) + chunk
        parts.append(HDR.pack(MAGIC, PROTO_VER, ftype, rnd, len(payload)) + payload)
        off += len(chunk)
    return b"".join(parts)


def _make_chunk_frame(ftype: int, rnd: int, off: int, data: bytes) -> bytes:
    payload = CHUNK_HDR.pack(off) + data
    return HDR.pack(MAGIC, PROTO_VER, ftype, rnd, len(payload)) + payload


def _drain_socket(sock: socket.socket) -> bytes:
    chunks: List[bytes] = []
    while True:
        buf = sock.recv(1 << 20)
        if not buf:
            break
        chunks.append(buf)
    return b"".join(chunks)


# ------------------------------------------------------------------ P1 validation


class TestRecvBlobValidation:
    @pytest.mark.parametrize("plen", [0, 1, 4, 7])
    def test_short_chunk_payload_raises_wire_dead(self, plen: int) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            a.sendall(HDR.pack(MAGIC, PROTO_VER, FT_UPLOAD_CHUNK, 1, plen) + b"\xab" * plen)
            out = bytearray(64)
            with pytest.raises(WireDead, match="short chunk"):
                recv_blob(b, FT_UPLOAD_CHUNK, 1, 64, out)
            # No memoryview export may remain pinned on `out` after WireDead.
            out.clear()
        finally:
            a.close()
            b.close()

    def test_empty_data_chunk_raises_wire_dead_immediately(self) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            # Valid 8-byte offset header, 0 bytes of data: must never loop forever.
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 3, 0, b""))
            out = bytearray(32)
            t0 = time.monotonic()
            with pytest.raises(WireDead, match="empty chunk"):
                recv_blob(b, FT_UPLOAD_CHUNK, 3, 32, out)
            assert time.monotonic() - t0 < 0.5
            out.clear()
        finally:
            a.close()
            b.close()

    @pytest.mark.parametrize(
        "off,dlen",
        [
            (32, 1),
            (28, 8),
            ((1 << 64) - 1, 1),
        ],
    )
    def test_out_of_bounds_offset_raises_wire_dead(self, off: int, dlen: int) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 2, off, b"\x55" * dlen))
            out = bytearray(32)
            with pytest.raises(WireDead, match="exceeds payload"):
                recv_blob(b, FT_UPLOAD_CHUNK, 2, 32, out)
            assert len(out) == 32
            assert out == bytearray(32)
            out.clear()
        finally:
            a.close()
            b.close()

    def test_chunk_exceeding_remaining_total_raises_wire_dead(self) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            # First chunk delivers 10 of 16 bytes; second claims 10 more (> 6 remaining).
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 5, 0, b"a" * 10))
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 5, 10, b"b" * 10))
            out = bytearray(32)
            with pytest.raises(WireDead, match="exceeds remaining"):
                recv_blob(b, FT_UPLOAD_CHUNK, 5, 16, out)
            out.clear()
        finally:
            a.close()
            b.close()

    def test_absurd_plen_raises_wire_dead_without_allocating(self) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            a.sendall(
                HDR.pack(MAGIC, PROTO_VER, FT_UPLOAD_CHUNK, 1, MAX_BLOB_BYTES + 1)
            )
            out = bytearray(16)
            with pytest.raises(WireDead, match="absurd payload length"):
                recv_blob(b, FT_UPLOAD_CHUNK, 1, 16, out)
        finally:
            a.close()
            b.close()

    @pytest.mark.parametrize("total,out_len", [(-1, 16), (32, 16)])
    def test_invalid_total_raises_wire_dead(self, total: int, out_len: int) -> None:
        a, b = socket.socketpair()
        try:
            with pytest.raises(WireDead, match="invalid blob size"):
                recv_blob(b, FT_UPLOAD_CHUNK, 1, total, bytearray(out_len))
        finally:
            a.close()
            b.close()

    @pytest.mark.parametrize(
        "chunks",
        [
            # Exact duplicate range
            [(0, b"12345678"), (0, b"abcdefgh")],
            # Partial overlap on the right
            [(0, b"0123456789"), (6, b"abcdef")],
            # Contained overlap
            [(0, b"0123456789ab"), (4, b"xxxx")],
            # Out-of-order overlap with left interval
            [(0, b"0123"), (8, b"89ab"), (3, b"xxxx")],
            # Out-of-order overlap with right interval
            [(0, b"0123"), (8, b"89ab"), (5, b"xxxx")],
        ],
    )
    def test_overlapping_chunks_raise_wire_dead(
        self, chunks: List[tuple[int, bytes]]
    ) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            for off, data in chunks:
                a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 9, off, data))
            out = bytearray(16)
            with pytest.raises(WireDead, match="overlapping chunk"):
                recv_blob(b, FT_UPLOAD_CHUNK, 9, 16, out)
            out.clear()
        finally:
            a.close()
            b.close()

    def test_out_of_order_disjoint_chunks_succeed(self) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 4, 8, b"IJKL"))
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 4, 0, b"ABCD"))
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 4, 4, b"EFGH"))
            out = bytearray(12)
            recv_blob(b, FT_UPLOAD_CHUNK, 4, 12, out)
            assert bytes(out) == b"ABCDEFGHIJKL"
        finally:
            a.close()
            b.close()

    def test_mismatched_ftype_round_and_magic_raise_wire_dead(self) -> None:
        # Wrong ftype
        a, b = socket.socketpair()
        try:
            a.sendall(_make_chunk_frame(FT_BCAST_CHUNK, 1, 0, b"abcd"))
            with pytest.raises(WireDead, match="unexpected frame"):
                recv_blob(b, FT_UPLOAD_CHUNK, 1, 4, bytearray(4))
        finally:
            a.close()
            b.close()

        # Wrong round
        a, b = socket.socketpair()
        try:
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 99, 0, b"abcd"))
            with pytest.raises(WireDead, match="unexpected frame"):
                recv_blob(b, FT_UPLOAD_CHUNK, 1, 4, bytearray(4))
        finally:
            a.close()
            b.close()

        # Bad magic
        a, b = socket.socketpair()
        try:
            a.sendall(HDR.pack(0x0000, PROTO_VER, FT_UPLOAD_CHUNK, 1, 12) + b"\x00" * 12)
            with pytest.raises(WireDead, match="bad frame header"):
                recv_blob(b, FT_UPLOAD_CHUNK, 1, 4, bytearray(4))
        finally:
            a.close()
            b.close()

    def test_interleaved_heartbeats_skipped_and_oversized_heartbeat_rejected(self) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            a.sendall(HDR.pack(MAGIC, PROTO_VER, FT_HEARTBEAT, 7, 0))
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 7, 0, b"hello"))
            a.sendall(HDR.pack(MAGIC, PROTO_VER, FT_HEARTBEAT, 7, 2) + b"ok")
            a.sendall(_make_chunk_frame(FT_UPLOAD_CHUNK, 7, 5, b"world"))
            out = bytearray(10)
            recv_blob(b, FT_UPLOAD_CHUNK, 7, 10, out)
            assert bytes(out) == b"helloworld"
        finally:
            a.close()
            b.close()

        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            a.sendall(HDR.pack(MAGIC, PROTO_VER, FT_HEARTBEAT, 7, CHUNK_BYTES + 1))
            with pytest.raises(WireDead, match="absurd heartbeat"):
                recv_blob(b, FT_UPLOAD_CHUNK, 7, 10, bytearray(10))
        finally:
            a.close()
            b.close()


# ------------------------------------------------------------------ wire compat & zero-copy


class TestZeroCopyWireCompatibility:
    @pytest.mark.parametrize(
        "size",
        [0, 1, 17, CHUNK_BYTES, CHUNK_BYTES + 137, 2 * CHUNK_BYTES],
    )
    def test_send_blob_wire_bytes_match_legacy(self, size: int) -> None:
        blob = os.urandom(size)
        expected = _legacy_wire_blob(FT_UPLOAD_CHUNK, 11, blob, base=0)

        tx, rx = _tcp_pair()
        captured: List[bytes] = []

        def reader() -> None:
            captured.append(_drain_socket(rx))

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            send_blob(tx, FT_UPLOAD_CHUNK, 11, blob)
            tx.shutdown(socket.SHUT_WR)
            t.join(timeout=10.0)
            assert not t.is_alive()
            assert captured[0] == expected
        finally:
            tx.close()
            rx.close()

    def test_worker_conn_send_data_blob_wire_bytes_match_legacy(self) -> None:
        blob = os.urandom(CHUNK_BYTES + 4096)
        base = 12345
        expected = _legacy_wire_blob(FT_BCAST_CHUNK, 42, blob, base=base)

        tx, rx = _tcp_pair()
        wc = _WorkerConn(worker_id="w0", data={0: tx})
        captured: List[bytes] = []

        def reader() -> None:
            captured.append(_drain_socket(rx))

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            with memoryview(blob) as mv:
                wc.send_data_blob(0, FT_BCAST_CHUNK, 42, mv, base)
            tx.shutdown(socket.SHUT_WR)
            t.join(timeout=10.0)
            assert not t.is_alive()
            assert captured[0] == expected
        finally:
            tx.close()
            rx.close()

    @pytest.mark.parametrize(
        "size",
        [0, 1, CHUNK_BYTES, 5 * CHUNK_BYTES + 313, 40 * CHUNK_BYTES],
    )
    def test_roundtrip_sizes_over_tcp_loopback(self, size: int) -> None:
        pattern = bytes(i & 0xFF for i in range(4096))
        blob = (pattern * ((size // len(pattern)) + 1))[:size]
        out = bytearray(size)

        tx, rx = _tcp_pair()
        exc: List[BaseException] = []

        def sender() -> None:
            try:
                send_blob(tx, FT_UPLOAD_CHUNK, 19, blob)
            except BaseException as e:  # noqa: BLE001
                exc.append(e)

        t = threading.Thread(target=sender, daemon=True)
        t.start()
        try:
            recv_blob(rx, FT_UPLOAD_CHUNK, 19, size, out)
            t.join(timeout=30.0)
            assert not t.is_alive()
            assert not exc, exc
            assert out == blob
        finally:
            tx.close()
            rx.close()

    def test_zero_copy_peak_allocation_bounded(self) -> None:
        size = 5 * CHUNK_BYTES
        blob = bytes(i & 0xFF for i in range(4096)) * (size // 4096)
        out = bytearray(size)

        tx, rx = _tcp_pair()
        exc: List[BaseException] = []

        def sender() -> None:
            try:
                send_blob(tx, FT_UPLOAD_CHUNK, 21, blob)
            except BaseException as e:  # noqa: BLE001
                exc.append(e)

        try:
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                t = threading.Thread(target=sender, daemon=True)
                t.start()
                recv_blob(rx, FT_UPLOAD_CHUNK, 21, size, out)
                t.join(timeout=15.0)
                _cur, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert not exc, exc
            assert out == blob
            # Old code peaked > 6 MiB on chunk copies; zero-copy stays well under 256 KiB.
            assert peak < 256 * 1024, f"unexpected transient peak allocation: {peak} bytes"
        finally:
            tx.close()
            rx.close()

    def test_two_stripe_concurrent_transfer(self) -> None:
        size = 3 * CHUNK_BYTES + 777
        blob = os.urandom(size)
        half = size // 2
        shares = [half, size - half]
        bases = [0, half]

        tx0, rx0 = _tcp_pair()
        tx1, rx1 = _tcp_pair()
        wc = _WorkerConn(worker_id="w-stripe", data={0: tx0, 1: tx1})
        out = bytearray(size)
        try:
            with memoryview(blob) as mv:
                tx_threads = [
                    ExThread(
                        wc.send_data_blob,
                        (st, FT_BCAST_CHUNK, 7, mv[b : b + sh], b),
                        name=f"tx-{st}",
                    )
                    for st, sh, b in zip((0, 1), shares, bases)
                ]
                rx_threads = [
                    ExThread(
                        recv_blob,
                        (rx_sock, FT_BCAST_CHUNK, 7, sh, out),
                        name=f"rx-{st}",
                    )
                    for st, rx_sock, sh in zip((0, 1), (rx0, rx1), shares)
                ]
                for t in tx_threads + rx_threads:
                    t.start()
                join_all(tx_threads, 15.0, "tx stripes")
                join_all(rx_threads, 15.0, "rx stripes")
            assert bytes(out) == blob
        finally:
            for s in (tx0, rx0, tx1, rx1):
                s.close()

    def test_send_frame_and_recv_frame_with_memoryview_and_empty(self) -> None:
        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)
        try:
            send_frame(a, FT_HEARTBEAT, 3)
            ftype, rnd, payload = recv_frame(b, time.monotonic() + 5.0)
            assert (ftype, rnd, payload) == (FT_HEARTBEAT, 3, b"")

            buf = bytearray(b"hello zero-copy frame")
            with memoryview(buf) as mv:
                send_frame(a, FT_UPLOAD_CHUNK, 8, mv)
            ftype, rnd, payload = recv_frame(b, time.monotonic() + 5.0)
            assert (ftype, rnd, payload) == (FT_UPLOAD_CHUNK, 8, bytes(buf))
        finally:
            a.close()
            b.close()

    def test_send_fallback_without_sendmsg_and_partial_sendmsg(self) -> None:
        blob = os.urandom(64 * 1024 + 13)
        expected = _legacy_wire_blob(FT_UPLOAD_CHUNK, 5, blob, base=0)

        class _NoSendmsgSock:
            def __init__(self) -> None:
                self.buf = bytearray()

            def send(self, data: memoryview) -> int:
                chunk = bytes(data[:997])
                self.buf.extend(chunk)
                return len(chunk)

        fake1 = _NoSendmsgSock()
        send_blob(fake1, FT_UPLOAD_CHUNK, 5, blob)  # type: ignore[arg-type]
        assert bytes(fake1.buf) == expected

        class _NotImplSendmsgSock(_NoSendmsgSock):
            def sendmsg(self, buffers: List[memoryview]) -> int:
                raise NotImplementedError

        fake2 = _NotImplSendmsgSock()
        send_blob(fake2, FT_UPLOAD_CHUNK, 5, blob)  # type: ignore[arg-type]
        assert bytes(fake2.buf) == expected

        class _PartialSendmsgSock(_NoSendmsgSock):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def sendmsg(self, buffers: List[memoryview]) -> int:
                self.calls += 1
                joined = b"".join(bytes(b) for b in buffers)
                # First call sends only 5 bytes (mid-header); second crosses into body.
                take = 5 if self.calls == 1 else min(37, len(joined))
                self.buf.extend(joined[:take])
                return take

        fake3 = _PartialSendmsgSock()
        send_blob(fake3, FT_UPLOAD_CHUNK, 5, blob)  # type: ignore[arg-type]
        assert bytes(fake3.buf) == expected
        assert fake3.calls >= 2

    def test_recv_blob_dribbled_reads(self) -> None:
        blob = os.urandom(200_000)
        wire = _legacy_wire_blob(FT_UPLOAD_CHUNK, 13, blob, base=0)

        a, b = socket.socketpair()
        a.settimeout(5.0)
        b.settimeout(5.0)

        def dribble() -> None:
            for i in range(0, len(wire), 1313):
                a.sendall(wire[i : i + 1313])

        t = threading.Thread(target=dribble, daemon=True)
        t.start()
        try:
            out = bytearray(len(blob))
            recv_blob(b, FT_UPLOAD_CHUNK, 13, len(blob), out)
            t.join(timeout=10.0)
            assert not t.is_alive()
            assert bytes(out) == blob
        finally:
            a.close()
            b.close()


# ------------------------------------------------------------------ join_all


class TestJoinAllDeadline:
    def test_expired_deadline_does_not_sleep_per_thread(self) -> None:
        release = threading.Event()
        threads = [
            ExThread(release.wait, (10.0,), name=f"stuck-{i}") for i in range(10)
        ]
        for t in threads:
            t.start()
        try:
            t0 = time.monotonic()
            with pytest.raises(WireDead, match="10 stalled"):
                join_all(threads, timeout=0.0, what="stuck test")
            elapsed = time.monotonic() - t0
            # With the old max(0.1, ...) bug, 10 stuck threads slept >= 1.0 s.
            assert elapsed < 0.05, f"join_all overslept past expired deadline: {elapsed:.3f}s"

            # Also verify a short positive timeout that expires on thread 0 doesn't
            # add 100 ms per remaining thread.
            t1 = time.monotonic()
            with pytest.raises(WireDead, match="10 stalled"):
                join_all(threads, timeout=0.02, what="short timeout test")
            elapsed2 = time.monotonic() - t1
            assert elapsed2 < 0.2, f"join_all overslept after timeout: {elapsed2:.3f}s"
        finally:
            release.set()
            for t in threads:
                t.join(timeout=5.0)

    def test_surfaces_thread_exception(self) -> None:
        def boom() -> None:
            raise RuntimeError("stripe exploded")

        t = ExThread(boom, name="boom")
        t.start()
        with pytest.raises(WireDead, match="stripe exploded"):
            join_all([t], timeout=5.0, what="boom test")
