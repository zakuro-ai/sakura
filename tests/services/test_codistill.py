"""SAK-0012 / #101: co-distillation round mode with a shared probe batch."""
from __future__ import annotations

import socket
import threading
import time

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from sakura.services.federation import codistill as cd_mod  # noqa: E402
from sakura.services.federation.codistill import (  # noqa: E402
    FT_CD_HELLO,
    FT_CD_LOGITS,
    FT_CD_ROUND_BEGIN,
    FT_CD_TARGET,
    CodistillLeader,
    CodistillWorker,
    _CDConn,
    decode_target,
    encode_target,
    kd_loss,
    leave_one_out_targets,
    make_probe,
    probe_indices,
)
from sakura.services.federation.transport import (  # noqa: E402
    POLL_SLICE,
    WireDead,
    recv_frame,
    send_frame,
    shutclose,
)

MB = 2_000_000  # acceptance bound, decimal MB
DISTILL_STEPS = 30  # per worker, before the e2e test measures what they learned


def _wait(pred, timeout=30.0, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


# ------------------------------------------------------------------ units

def test_probe_is_deterministic_and_rng_independent():
    torch.manual_seed(1)
    a = make_probe(7, 16, (3, 4, 4))
    torch.manual_seed(2)
    b = make_probe(7, 16, (3, 4, 4))
    assert torch.equal(a, b) and a.shape == (16, 3, 4, 4)
    assert not torch.equal(a, make_probe(8, 16, (3, 4, 4)))
    idx = probe_indices(7, 10, 100)
    assert torch.equal(idx, probe_indices(7, 10, 100))
    assert len(set(idx.tolist())) == 10 and int(idx.max()) < 100
    with pytest.raises(ValueError):
        probe_indices(0, 11, 10)


def test_leave_one_out_targets():
    a, b, c = torch.full((2, 3), 1.0), torch.full((2, 3), 3.0), torch.full((2, 3), 8.0)
    t = leave_one_out_targets({"a": a, "b": b, "c": c}, ["a", "b", "c", "late"])
    assert torch.allclose(t["a"], torch.full((2, 3), 5.5))  # mean(b, c)
    assert torch.allclose(t["c"], torch.full((2, 3), 2.0))  # mean(a, b)
    assert torch.allclose(t["late"], torch.full((2, 3), 4.0))  # mean(a, b, c)
    # a lone contributor has no peer to learn from: no target, no KL term
    assert leave_one_out_targets({"a": a}, ["a"]) == {"a": None}
    assert leave_one_out_targets({}, ["a"]) == {"a": None}


@pytest.mark.parametrize("codec,tol", [("fp16", 1e-2), ("int8", 0.05)])
def test_target_codec_roundtrip(codec, tol):
    t = torch.randn(64, 100) * 4
    back = decode_target(encode_target(t, codec), 64, 100)
    assert back is not None and back.shape == t.shape
    assert float((back - t).abs().max()) <= tol * float(t.abs().max())
    assert decode_target(encode_target(None, codec), 64, 100) is None


def test_int8_target_bytes_for_the_adr_probe():
    body = encode_target(torch.zeros(512, 1000), "int8")
    assert len(body) == 1 + 512 * 4 + 512 * 1000
    assert len(encode_target(torch.zeros(512, 1000), "fp16")) == 1 + 512 * 1000 * 2
    with pytest.raises(ValueError):
        encode_target(torch.zeros(2, 2), "int4")


def test_kd_loss_zero_on_match_and_pulls_student():
    t = torch.randn(8, 5)
    assert float(kd_loss(t.clone(), t)) == pytest.approx(0.0, abs=1e-6)
    s = torch.zeros(8, 5, requires_grad=True)
    opt = torch.optim.SGD([s], lr=1.0)
    first = float(kd_loss(s, t).detach())
    for _ in range(50):
        opt.zero_grad()
        kd_loss(s, t).backward()
        opt.step()
    assert float(kd_loss(s, t).detach()) < 0.1 * first


# ------------------------------------------------------------------ e2e

class _MLP(nn.Module):
    def __init__(self, d_in, classes):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, classes))

    def forward(self, x):
        return self.net(x)


class _CNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten()
        )
        self.fc = nn.Linear(32, classes)

    def forward(self, x):
        return self.fc(self.conv(x))


def _train(worker, model, steps_done, distilled, stop, alpha=1.0, rows_per_step=64):
    """Probe-only KL training loop: every step evaluates a probe slice with
    grad, adds the KL toward the latest ensemble target, publishes the full
    probe logits for the next round. Concurrent with the other worker.
    `distilled` counts the steps taken toward a target."""
    probe = make_probe(worker.probe_seed, worker.probe_rows, (3, 8, 8))
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    g = torch.Generator().manual_seed(hash(worker.worker_id) & 0xFFFF)
    while not stop.is_set():
        idx = torch.randint(0, worker.probe_rows, (rows_per_step,), generator=g)
        tgt = worker.target()
        if tgt is not None:
            opt.zero_grad()
            (alpha * kd_loss(model(probe[idx]), tgt[idx])).backward()
            opt.step()
            distilled[worker.worker_id] += 1
        with torch.no_grad():
            worker.publish(model(probe))
        steps_done[worker.worker_id] += 1
        time.sleep(0.005)


def _disagreement(m1, m2, probe):
    with torch.no_grad():
        return float(kd_loss(m1(probe), m2(probe), temperature=1.0))


def test_two_architectures_codistill_within_2mb_per_round():
    rows, classes = 512, 1000
    leader = CodistillLeader(
        0, ["mlp", "cnn"], probe_rows=rows, num_classes=classes, probe_seed=3,
        gap_s=0.3, host="127.0.0.1",
    ).start()
    workers = {
        "mlp": CodistillWorker("mlp", "127.0.0.1", leader.port, arch="mlp").start(),
        "cnn": CodistillWorker("cnn", "127.0.0.1", leader.port, arch="cnn").start(),
    }
    torch.manual_seed(0)
    models = {"mlp": _MLP(3 * 8 * 8, classes), "cnn": _CNN(classes)}
    with torch.no_grad():  # confident, disagreeing heads: something to transfer
        models["mlp"].net[-1].weight.mul_(20)
        models["cnn"].fc.weight.mul_(20)
    shapes = {k: sorted(tuple(p.shape) for p in m.parameters()) for k, m in models.items()}
    assert shapes["mlp"] != shapes["cnn"]  # weight averaging could not pair them
    probe = make_probe(3, rows, (3, 8, 8))
    before = _disagreement(models["mlp"], models["cnn"], probe)
    steps = {"mlp": 0, "cnn": 0}
    distilled = {"mlp": 0, "cnn": 0}
    stop = threading.Event()
    threads = [
        threading.Thread(
            target=_train, args=(workers[k], models[k], steps, distilled, stop), daemon=True
        )
        for k in workers
    ]
    try:
        for t in threads:
            t.start()
        # Rounds run on the leader's clock (gap_s), training on whatever CPU the
        # host leaves. Four targets alone are not enough training: at one step
        # per round (a starved trainer) the disagreement went from 11.4 to 12-14,
        # the shape of the CI failure. 30 steps toward a target bring it below
        # 0.7 even at one step per round.
        _wait(
            lambda: all(w.targets_received >= 4 for w in workers.values())
            and all(n >= DISTILL_STEPS for n in distilled.values()),
            what=f"4 ensemble targets and {DISTILL_STEPS} distillation steps per worker",
        )
    finally:
        stop.set()
        for t in threads:
            t.join(10)
        for w in workers.values():
            w.close()
        leader.close()

    # both trained concurrently, and both learned from the other
    assert steps["mlp"] > 0 and steps["cnn"] > 0
    after = _disagreement(models["mlp"], models["cnn"], probe)
    assert after < 0.5 * before, (before, after)
    # every round any worker saw stayed within the bound, counted on the wire
    for w in workers.values():
        assert w.round_bytes
        for rb in w.round_bytes:
            assert rb["up"] + rb["down"] <= MB, rb
        full = [rb for rb in w.round_bytes if rb["up"] > 1_000_000]
        assert full and max(rb["up"] + rb["down"] for rb in full) == 1_538_097
    # leader's accounting agrees and both workers sat in the ensemble
    both = [st for st in leader.stats if st["ensemble"] == ["cnn", "mlp"]]
    assert both
    for st in leader.stats:
        for wid in st["participants"]:
            assert st["bytes_up"][wid] + st["bytes_down"][wid] <= MB


def test_target_is_peer_logits_and_stale_peer_still_teaches():
    rows, classes = 4, 3
    leader = CodistillLeader(
        0, ["a", "b"], probe_rows=rows, num_classes=classes, gap_s=3600,
        target_codec="fp16", max_stale_rounds=1, host="127.0.0.1",
    ).start()
    a = CodistillWorker("a", "127.0.0.1", leader.port).start()
    b = CodistillWorker("b", "127.0.0.1", leader.port).start()
    try:
        _wait(lambda: len(leader.conns) == 2, what="both workers connected")
        la, lb = torch.full((rows, classes), 1.0), torch.full((rows, classes), -2.0)
        a.publish(la)
        b.publish(lb)
        conns = lambda: list(leader.conns.values())  # noqa: E731
        st = leader.run_round(conns())
        assert st["fresh"] == ["a", "b"]
        _wait(lambda: a.target_round == 1 and b.target_round == 1, what="round 1 targets")
        assert torch.allclose(a.target(), lb) and torch.allclose(b.target(), la)
        # round 2: only `a` refreshes; b's round-1 logits are 1 round stale (kept)
        a.publish(la * 3)
        st = leader.run_round(conns())
        assert st["fresh"] == ["a"] and st["ensemble"] == ["a", "b"]
        _wait(lambda: a.target_round == 2 and b.target_round == 2, what="round 2 targets")
        assert torch.allclose(a.target(), lb) and torch.allclose(b.target(), la * 3)
        # an empty upload costs a header, not a matrix
        assert b.round_bytes[-1]["up"] == 16
        # round 4: b's logits are 3 rounds old > max_stale_rounds -> a gets none
        leader.run_round(conns())
        a.publish(la)
        st = leader.run_round(conns())
        assert st["ensemble"] == ["a"]
        _wait(lambda: len(a.round_bytes) == 4, what="round 4 reply")
        assert a.target_round == 2  # TGT_NONE leaves the previous target in place
    finally:
        a.close()
        b.close()
        leader.close()


def test_unknown_worker_and_wrong_shape_rejected():
    leader = CodistillLeader(0, ["a"], probe_rows=2, num_classes=2, gap_s=3600,
                             host="127.0.0.1").start()
    try:
        with pytest.raises(Exception):
            CodistillWorker("intruder", "127.0.0.1", leader.port).start()
        a = CodistillWorker("a", "127.0.0.1", leader.port).start()
        with pytest.raises(ValueError):
            a.publish(torch.zeros(3, 2))
        a.close()
    finally:
        leader.close()


# ------------------------------------------------------------------ regressions


def test_leave_one_out_targets_excludes_non_finite_contributors():
    a = torch.full((2, 3), 2.0)
    b = torch.full((2, 3), 6.0)
    bad_nan = torch.full((2, 3), 1.0)
    bad_nan[0, 1] = float("nan")
    bad_pos_inf = torch.full((2, 3), 1.0)
    bad_pos_inf[1, 2] = float("inf")
    bad_neg_inf = torch.full((2, 3), -float("inf"))
    bad_f64_overflow = torch.full((2, 3), 1e300, dtype=torch.float64)

    # With 2 finite + 4 non-finite contributors, finite peers never see NaN/Inf.
    out = leave_one_out_targets(
        {
            "a": a,
            "b": b,
            "nan": bad_nan,
            "pinf": bad_pos_inf,
            "ninf": bad_neg_inf,
            "ovf": bad_f64_overflow,
        },
        ["a", "b", "nan", "late"],
    )
    assert out["a"] is not None and torch.allclose(out["a"], b)
    assert out["b"] is not None and torch.allclose(out["b"], a)
    assert out["nan"] is not None and torch.allclose(out["nan"], torch.full((2, 3), 4.0))
    assert out["late"] is not None and torch.allclose(out["late"], torch.full((2, 3), 4.0))
    assert all(t is not None and bool(torch.isfinite(t).all()) for t in out.values())

    # Only 1 finite contributor left: that contributor has no finite peer -> None;
    # poisoned/late recipients can still learn from the lone healthy contributor.
    one = leave_one_out_targets({"a": a, "nan": bad_nan}, ["a", "nan", "late"])
    assert one["a"] is None
    assert one["nan"] is not None and torch.allclose(one["nan"], a)
    assert one["late"] is not None and torch.allclose(one["late"], a)

    # Zero finite contributors: every recipient receives None.
    none = leave_one_out_targets({"nan": bad_nan, "pinf": bad_pos_inf}, ["nan", "pinf"])
    assert none == {"nan": None, "pinf": None}


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_run_round_skips_non_finite_uploads_without_poisoning_peers(bad_val: float):
    rows, classes = 4, 3
    leader = CodistillLeader(
        0,
        ["a", "b", "bad"],
        probe_rows=rows,
        num_classes=classes,
        gap_s=3600,
        target_codec="fp16",
        host="127.0.0.1",
    ).start()
    a = CodistillWorker("a", "127.0.0.1", leader.port).start()
    b = CodistillWorker("b", "127.0.0.1", leader.port).start()
    bad = CodistillWorker("bad", "127.0.0.1", leader.port).start()
    try:
        _wait(lambda: len(leader.conns) == 3, what="all 3 workers connected")
        la = torch.full((rows, classes), 1.5)
        lb = torch.full((rows, classes), -3.5)
        lbad = torch.full((rows, classes), 2.0)
        lbad[1, 1] = bad_val
        a.publish(la)
        b.publish(lb)
        bad.publish(lbad)

        st = leader.run_round(list(leader.conns.values()))
        assert st["fresh"] == ["a", "b"]
        assert st["ensemble"] == ["a", "b"]
        assert st["participants"] == ["a", "b", "bad"]
        assert "bad" not in leader.latest

        _wait(
            lambda: a.target_round == 1 and b.target_round == 1 and bad.target_round == 1,
            what="round 1 clean targets",
        )
        assert a.target() is not None and torch.allclose(a.target(), lb)
        assert b.target() is not None and torch.allclose(b.target(), la)
        assert bad.target() is not None and torch.allclose(bad.target(), (la + lb) / 2)
    finally:
        a.close()
        b.close()
        bad.close()
        leader.close()


def test_run_round_single_finite_and_one_poisoned_gives_none_to_healthy():
    rows, classes = 4, 3
    leader = CodistillLeader(
        0,
        ["a", "bad"],
        probe_rows=rows,
        num_classes=classes,
        gap_s=3600,
        target_codec="fp16",
        host="127.0.0.1",
    ).start()
    a = CodistillWorker("a", "127.0.0.1", leader.port).start()
    bad = CodistillWorker("bad", "127.0.0.1", leader.port).start()
    try:
        _wait(lambda: len(leader.conns) == 2, what="both workers connected")
        la = torch.full((rows, classes), 2.0)
        lbad = torch.full((rows, classes), float("nan"))
        a.publish(la)
        bad.publish(lbad)

        st = leader.run_round(list(leader.conns.values()))
        assert st["fresh"] == ["a"]
        assert st["ensemble"] == ["a"]
        _wait(lambda: len(a.round_bytes) == 1 and bad.target_round == 1, what="round 1 done")
        assert a.target() is None
        assert bad.target() is not None and torch.allclose(bad.target(), la)
    finally:
        a.close()
        bad.close()
        leader.close()


@pytest.mark.parametrize(
    "payload",
    [
        b"null",
        b"[]",
        b"123",
        b'"just-a-string"',
        b"true",
        b'{"worker_id": ["unhashable"]}',
        b'{"worker_id": 42}',
        b"{not-valid-json",
    ],
)
def test_handshake_closes_socket_on_malformed_or_non_dict_json(payload: bytes):
    leader = CodistillLeader(0, ["a"], probe_rows=2, num_classes=2, gap_s=3600, host="127.0.0.1")
    srv_sock, cli_sock = socket.socketpair()
    srv_sock.settimeout(POLL_SLICE)
    cli_sock.settimeout(2.0)
    try:
        send_frame(cli_sock, FT_CD_HELLO, 0, payload)
        leader._handshake(srv_sock)
        # Server socket must be closed (no fd leak), and peer must observe EOF.
        assert srv_sock.fileno() == -1
        assert cli_sock.recv(16) == b""
        assert leader.conns == {}
    finally:
        shutclose(srv_sock)
        shutclose(cli_sock)


def test_handshake_closes_socket_when_leader_already_stopped():
    leader = CodistillLeader(0, ["a"], probe_rows=2, num_classes=2, gap_s=3600, host="127.0.0.1")
    leader.stop.set()
    srv_sock, cli_sock = socket.socketpair()
    srv_sock.settimeout(POLL_SLICE)
    cli_sock.settimeout(2.0)
    try:
        send_frame(cli_sock, FT_CD_HELLO, 0, b'{"worker_id": "a"}')
        leader._handshake(srv_sock)
        assert srv_sock.fileno() == -1
        assert leader.conns == {}
    finally:
        shutclose(srv_sock)
        shutclose(cli_sock)


def test_hung_workers_do_not_overshoot_round_timeout_and_never_leak_into_latest():
    rows, classes = 4, 3
    timeout_s = 0.2
    n_hung = 10
    leader = CodistillLeader(
        0,
        ["fast"] + [f"hung{i}" for i in range(n_hung)],
        probe_rows=rows,
        num_classes=classes,
        gap_s=3600,
        target_codec="fp16",
        round_timeout=timeout_s,
        host="127.0.0.1",
    )

    fast_srv, fast_cli = socket.socketpair()
    fast_srv.settimeout(POLL_SLICE)
    fast_cli.settimeout(2.0)
    fast_logits = torch.full((rows, classes), 4.0, dtype=torch.float16)
    fast_payload = fast_logits.contiguous().numpy().tobytes()
    fast_got_target = threading.Event()

    def fast_worker() -> None:
        ftype, rnd, _ = recv_frame(fast_cli, time.monotonic() + 2.0)
        assert ftype == FT_CD_ROUND_BEGIN
        send_frame(fast_cli, FT_CD_LOGITS, rnd, fast_payload)
        ftype2, rnd2, _ = recv_frame(fast_cli, time.monotonic() + 2.0)
        assert ftype2 == FT_CD_TARGET and rnd2 == rnd
        fast_got_target.set()

    hung_pairs = [socket.socketpair() for _ in range(n_hung)]
    for srv_s, cli_s in hung_pairs:
        srv_s.settimeout(POLL_SLICE)
        cli_s.settimeout(2.0)

    conns = [_CDConn("fast", fast_srv)] + [
        _CDConn(f"hung{i}", srv_s) for i, (srv_s, _) in enumerate(hung_pairs)
    ]
    for c in conns:
        leader.conns[c.worker_id] = c

    t_fast = threading.Thread(target=fast_worker, daemon=True)
    t_fast.start()
    try:
        t0 = time.monotonic()
        st = leader.run_round(conns)
        elapsed = time.monotonic() - t0

        # Old max(0.1, deadline - now) would take >= 0.2 + 9 * 0.1 = 1.1s for 10 hung peers.
        assert elapsed < timeout_s + 0.5, f"round overshot timeout: {elapsed:.3f}s"
        assert st["participants"] == ["fast"]
        assert st["fresh"] == ["fast"]
        assert list(st["bytes_up"]) == ["fast"]
        assert set(leader.latest) == {"fast"}
        assert set(leader.conns) == {"fast"}
        assert fast_got_target.wait(timeout=2.0)
        # All hung server sockets must have been closed by _drop.
        assert all(srv_s.fileno() == -1 for srv_s, _ in hung_pairs)
    finally:
        t_fast.join(timeout=2.0)
        shutclose(fast_srv)
        shutclose(fast_cli)
        for srv_s, cli_s in hung_pairs:
            shutclose(srv_s)
            shutclose(cli_s)


def test_late_gather_thread_cannot_leak_dropped_worker_into_latest(monkeypatch):
    """Even if a slow gather thread completes just after round_timeout expires,
    the dropped worker must never appear in leader.latest, fresh, or bytes_up."""
    rows, classes = 4, 3
    leader = CodistillLeader(
        0,
        ["fast", "late"],
        probe_rows=rows,
        num_classes=classes,
        gap_s=3600,
        target_codec="fp16",
        round_timeout=0.15,
        host="127.0.0.1",
    )
    fast_srv, fast_cli = socket.socketpair()
    late_srv, late_cli = socket.socketpair()
    for s in (fast_srv, fast_cli, late_srv, late_cli):
        s.settimeout(2.0)

    payload_fast = torch.full((rows, classes), 1.0, dtype=torch.float16).numpy().tobytes()
    payload_late = torch.full((rows, classes), 9.0, dtype=torch.float16).numpy().tobytes()
    late_done = threading.Event()

    orig_recv_frame = cd_mod.recv_frame

    def slow_recv_for_late(sock: socket.socket, deadline=None):
        if sock is late_srv:
            # Return a valid payload slightly AFTER the join deadline expires,
            # exercising the race window between join timeout and result write.
            time.sleep(0.25)
            late_done.set()
            return FT_CD_LOGITS, 1, payload_late
        return orig_recv_frame(sock, deadline)

    monkeypatch.setattr(cd_mod, "recv_frame", slow_recv_for_late)

    def fast_peer() -> None:
        _, rnd, _ = orig_recv_frame(fast_cli, time.monotonic() + 2.0)
        send_frame(fast_cli, FT_CD_LOGITS, rnd, payload_fast)
        orig_recv_frame(fast_cli, time.monotonic() + 2.0)

    t_fast = threading.Thread(target=fast_peer, daemon=True)
    t_fast.start()
    try:
        conns = [_CDConn("fast", fast_srv), _CDConn("late", late_srv)]
        st = leader.run_round(conns)
        assert late_done.wait(timeout=2.0)
        time.sleep(0.05)  # allow late gather thread to finish writing its private slot
        assert st["participants"] == ["fast"]
        assert st["fresh"] == ["fast"]
        assert "late" not in st["bytes_up"]
        assert "late" not in leader.latest
    finally:
        t_fast.join(timeout=2.0)
        shutclose(fast_srv)
        shutclose(fast_cli)
        shutclose(late_srv)
        shutclose(late_cli)


def test_parallel_target_fanout_and_isolated_send_failure(monkeypatch):
    """Target encoding and transmission fan out concurrently across live
    workers, and a send error on one worker drops only that worker."""
    rows, classes = 8, 8
    n_workers = 8
    wids = [f"w{i}" for i in range(n_workers)]
    leader = CodistillLeader(
        0,
        wids,
        probe_rows=rows,
        num_classes=classes,
        gap_s=3600,
        target_codec="int8",
        round_timeout=5.0,
        host="127.0.0.1",
    )

    pairs = [socket.socketpair() for _ in range(n_workers)]
    conns = []
    for wid, (srv_s, cli_s) in zip(wids, pairs):
        srv_s.settimeout(POLL_SLICE)
        cli_s.settimeout(3.0)
        c = _CDConn(wid, srv_s)
        conns.append(c)
        leader.conns[wid] = c

    sample = torch.ones((rows, classes), dtype=torch.float16).numpy().tobytes()
    stop_evt = threading.Event()
    received_targets: dict[str, int] = {}
    recv_lock = threading.Lock()

    def peer(wid: str, cli_s: socket.socket) -> None:
        while not stop_evt.is_set():
            try:
                ftype, rnd, _ = recv_frame(cli_s, time.monotonic() + 2.0)
            except WireDead:
                return
            if ftype == FT_CD_ROUND_BEGIN:
                send_frame(cli_s, FT_CD_LOGITS, rnd, sample)
                try:
                    ftype2, rnd2, _ = recv_frame(cli_s, time.monotonic() + 2.0)
                except WireDead:
                    return
                if ftype2 == FT_CD_TARGET and rnd2 == rnd:
                    with recv_lock:
                        received_targets[wid] = rnd2

    peer_threads = [
        threading.Thread(target=peer, args=(wid, cli_s), daemon=True)
        for wid, (_, cli_s) in zip(wids, pairs)
    ]
    for t in peer_threads:
        t.start()

    orig_send = cd_mod.send_frame
    state_lock = threading.Lock()
    in_flight = 0
    peak_in_flight = 0
    fail_sock: list[socket.socket] = []

    def instrumented_send(sock, ftype, rnd, payload=b""):
        nonlocal in_flight, peak_in_flight
        if ftype == FT_CD_TARGET:
            if fail_sock and sock is fail_sock[0]:
                raise WireDead("simulated send error")
            with state_lock:
                in_flight += 1
                if in_flight > peak_in_flight:
                    peak_in_flight = in_flight
            try:
                time.sleep(0.03)
                orig_send(sock, ftype, rnd, payload)
            finally:
                with state_lock:
                    in_flight -= 1
        else:
            orig_send(sock, ftype, rnd, payload)

    monkeypatch.setattr(cd_mod, "send_frame", instrumented_send)
    try:
        st1 = leader.run_round(conns)
        assert st1["participants"] == sorted(wids)
        assert peak_in_flight >= 2, f"expected concurrent target sends, peak={peak_in_flight}"
        _wait(lambda: len(received_targets) == n_workers, what="all 8 workers received targets")

        # Round 2: inject a send failure on w3; all other 7 must still succeed.
        fail_sock.append(conns[3].sock)
        st2 = leader.run_round(conns)
        assert "w3" not in st2["participants"]
        assert "w3" not in leader.conns
        assert len(st2["participants"]) == n_workers - 1
    finally:
        stop_evt.set()
        for srv_s, cli_s in pairs:
            shutclose(srv_s)
            shutclose(cli_s)
        for t in peer_threads:
            t.join(timeout=2.0)


def test_parallel_target_send_timeout_drops_only_stalled_worker(monkeypatch):
    rows, classes = 4, 3
    leader = CodistillLeader(
        0,
        ["ok", "stalled"],
        probe_rows=rows,
        num_classes=classes,
        gap_s=3600,
        target_codec="fp16",
        round_timeout=0.15,
        host="127.0.0.1",
    )
    ok_srv, ok_cli = socket.socketpair()
    st_srv, st_cli = socket.socketpair()
    for s in (ok_srv, ok_cli, st_srv, st_cli):
        s.settimeout(2.0)

    sample = torch.ones((rows, classes), dtype=torch.float16).numpy().tobytes()
    orig_send = cd_mod.send_frame
    release_stall = threading.Event()

    def stall_target_send(sock, ftype, rnd, payload=b""):
        if sock is st_srv and ftype == FT_CD_TARGET:
            release_stall.wait(timeout=2.0)
            return
        orig_send(sock, ftype, rnd, payload)

    monkeypatch.setattr(cd_mod, "send_frame", stall_target_send)

    def peer(cli_s: socket.socket, expect_target: bool) -> None:
        _, rnd, _ = recv_frame(cli_s, time.monotonic() + 2.0)
        send_frame(cli_s, FT_CD_LOGITS, rnd, sample)
        if expect_target:
            ftype, frnd, _ = recv_frame(cli_s, time.monotonic() + 2.0)
            assert ftype == FT_CD_TARGET and frnd == rnd

    t_ok = threading.Thread(target=peer, args=(ok_cli, True), daemon=True)
    t_st = threading.Thread(target=peer, args=(st_cli, False), daemon=True)
    t_ok.start()
    t_st.start()
    conns = [_CDConn("ok", ok_srv), _CDConn("stalled", st_srv)]
    for c in conns:
        leader.conns[c.worker_id] = c
    try:
        st = leader.run_round(conns)
        assert st["participants"] == ["ok"]
        assert "stalled" not in leader.conns
        assert st_srv.fileno() == -1
    finally:
        release_stall.set()
        t_ok.join(timeout=2.0)
        t_st.join(timeout=2.0)
        for s in (ok_srv, ok_cli, st_srv, st_cli):
            shutclose(s)


def test_worker_close_synchronizes_socket_during_reconnect_and_rounds():
    leader = CodistillLeader(
        0, ["a"], probe_rows=2, num_classes=2, gap_s=0.05, host="127.0.0.1"
    ).start()
    w = CodistillWorker("a", "127.0.0.1", leader.port, reconnect_s=0.05).start()
    try:
        w.publish(torch.ones(2, 2))
        _wait(lambda: len(w.round_bytes) >= 1, what="at least one round completed")
        # Force a drop on the leader side so the worker enters its reconnect path,
        # then close concurrently from the main thread.
        with leader.lock:
            conn = leader.conns.get("a")
        if conn is not None:
            leader._drop(conn, "forced drop")
        time.sleep(0.02)
        w.close()
        with w._lock:
            assert w._sock is None
        # Calling close() a second time must be a safe no-op.
        w.close()
    finally:
        leader.close()
