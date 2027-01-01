"""Federation service: codec, BN merge, wire protocol, and loopback e2e tests.

CPU-only; run with /opt/zk/bin/python -m pytest or inside the container with
the sakura-ml package installed.
"""

from __future__ import annotations

import os
import socket
import threading
import time

import pytest

torch = pytest.importorskip("torch")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from sakura.services.federation import Leader, FederationService  # noqa: E402
from sakura.services.federation.codec import (  # noqa: E402
    BUCKET,
    FlatState,
    anchor_hash16,
    apply_round_to_anchor,
    codec_decode,
    codec_encode,
    dequantize_int8,
    merge_bn_pooled,
    quantize_int8,
)
from sakura.services.federation.transport import (  # noqa: E402
    HDR,
    MAGIC,
    PROTO_VER,
    WireDead,
    recv_frame,
    shutclose,
)


# ------------------------------------------------------------------ helpers


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(32, 64),
            torch.nn.BatchNorm1d(64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 8),
        )

    def forward(self, x):
        return self.net(x)


def _worker_thread(wid, port, stop_evt, out, codec="int8", die_after=None, fed_kw=None):
    from sakura.runtime import SakuraRuntime
    from sakura.adapters.ddp import DDPAdapter

    torch.manual_seed(hash(wid) % 2**31)
    model = TinyNet()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loss_fn = torch.nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(hash(wid) % 1000)
    x = torch.randn(16, 32, generator=g)
    y = torch.randint(0, 8, (16,), generator=g)
    rt = SakuraRuntime()
    fed = FederationService("127.0.0.1", port, wid, 16, codec=codec, **(fed_kw or {}))
    rt.install(fed)
    adapter = DDPAdapter(rt, rank=0, world_size=3)
    t_die = time.monotonic() + die_after if die_after else None
    try:
        with rt:
            adapter.on_train_begin(model=model, optimizer=opt, train_loader=None)
            step = 0
            while not stop_evt.is_set():
                if t_die and time.monotonic() > t_die:
                    for s in [fed.ctl, *fed.data.values()]:
                        try:
                            s.close()
                        except OSError:
                            pass
                    out[wid] = {"died": True, "fed": fed}
                    return
                adapter.on_train_step_begin(model=model, batch=(x, y), step=step)
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                adapter.on_optimizer_step(optimizer=opt)
                opt.step()
                if step % 10 == 0:
                    adapter.on_epoch_end(
                        0,
                        model=model,
                        optimizer=opt,
                        metrics={"loss": float(loss.item())},
                    )
                step += 1
                time.sleep(0.002)
            out[wid] = {
                "loss": float(loss.item()),
                "fed": fed,
                "steps": step,
                "anchor": fed.anchor.clone(),
                "bn": fed._bn_anchor.clone(),
            }
    except Exception as e:  # noqa: BLE001
        out[wid] = {"error": repr(e)}


def _start_leader(leader, warmup_s=1.0, timeout=10.0) -> int:
    """Start ``leader.serve_forever`` in a daemon thread and return its port.

    Construct the Leader with ``port=0``: the kernel picks a free port at
    bind time and we read it back from the listening socket, so there is no
    bind-close-reuse race between parallel suites on one host.
    """
    threading.Thread(
        target=leader.serve_forever, kwargs={"warmup_s": warmup_s}, daemon=True
    ).start()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        srv = getattr(leader, "_srv", None)
        if srv is not None:
            return srv.getsockname()[1]
        time.sleep(0.01)
    raise RuntimeError("leader did not start listening")


def _run_e2e(codec="int8", n_rounds=3, die_one=False, shards=1, fed_kw=None,
             leader_kw=None, port=0):
    leader = Leader(
        model_fn=TinyNet,
        port=port,
        expected=["a", "b", "c"],
        codec=codec,
        gap_s=1.2,
        seed=42,
        max_rounds=n_rounds,
        shards=shards,
        **(leader_kw or {}),
    )
    port = _start_leader(leader, warmup_s=1.0)
    stop = threading.Event()
    out: dict = {}
    ths = []
    for wid in ["a", "b", "c"]:
        kw = {"die_after": 2.5} if (die_one and wid == "c") else {}
        t = threading.Thread(
            target=_worker_thread,
            args=(wid, port, stop, out),
            kwargs={"codec": codec, "fed_kw": fed_kw, **kw},
            daemon=True,
        )
        t.start()
        ths.append(t)
        time.sleep(0.1)
    t0 = time.monotonic()
    while leader.round < n_rounds and time.monotonic() - t0 < 60:
        time.sleep(0.25)
    leader.stop.set()
    stop.set()
    for t in ths:
        t.join(15)
    try:
        leader._srv.close()
    except Exception:
        pass
    return leader, out


# ------------------------------------------------------------------ codec


class TestCodec:
    def test_roundtrip_error_bounded(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(BUCKET * 7 + 123, generator=g) * 1e-3
        idx = torch.randperm(x.numel(), generator=g)[:50]
        x[idx] *= 300.0
        payload, ef, _ = quantize_int8(x, None)
        deq = dequantize_int8(payload, x.numel())
        assert float((x - deq).abs().max()) <= float(x.abs().max()) / 127 + 1e-6

    def test_ef_equals_residual(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(BUCKET * 7 + 123, generator=g) * 1e-3
        payload, ef, _ = quantize_int8(x, None)
        deq = dequantize_int8(payload, x.numel())
        assert torch.allclose(ef, x - deq, atol=1e-7)

    def test_ef_telescoping(self):
        g = torch.Generator().manual_seed(1)
        d = torch.randn(BUCKET * 3, generator=g) * 1e-2
        d[::997] *= 100
        applied = torch.zeros_like(d)
        ef_t = None
        for _ in range(30):
            p, ef_t, _ = quantize_int8(d, ef_t)
            applied += dequantize_int8(p, d.numel())
        err = float((applied - 30 * d).norm()) / float((30 * d).norm())
        assert err < 0.02, f"rel_err={err:.4f}"

    def test_fp32raw_lossless(self):
        g = torch.Generator().manual_seed(2)
        x = torch.randn(BUCKET * 2, generator=g)
        p, _, c = codec_encode(x, None, "fp32raw")
        assert torch.equal(codec_decode(p, x.numel(), "fp32raw"), x)
        assert c == 1.0

    def test_nonfinite_raises(self):
        g = torch.Generator().manual_seed(3)
        x = torch.randn(BUCKET, generator=g)
        x[5] = float("inf")
        with pytest.raises(FloatingPointError):
            quantize_int8(x, None)


# ------------------------------------------------------------------ BN merge


class TestBNMerge:
    def test_pooled_moment_math(self):
        import torch.nn as nn

        m = nn.Sequential(
            nn.Conv2d(3, 4, 1),
            nn.BatchNorm2d(4),
            nn.Conv2d(4, 2, 1),
            nn.BatchNorm2d(2),
        )
        fs = FlatState(m)
        assert fs.bn_numel == (4 + 4 + 2 + 2)
        var_mask = fs.bn_var_mask()
        mean_mask = ~var_mask

        v1 = torch.tensor([1.4] * 4 + [1.4] * 2)
        v2 = torch.tensor([0.2] * 4 + [0.2] * 2)
        m1 = torch.tensor([1.0] * 4 + [1.0] * 2)
        m2 = torch.tensor([-1.0] * 4 + [-1.0] * 2)

        def vec(mean, var):
            out = torch.empty(fs.bn_numel)
            out[mean_mask] = mean
            out[var_mask] = var
            return out

        merged = merge_bn_pooled(
            [vec(m1, v1), vec(m2, v2)], [0.5, 0.5], mean_mask, var_mask
        )
        exp_var = 0.5 * (1.4 + 1.0) + 0.5 * (0.2 + 1.0) - 0.0
        assert torch.allclose(merged[mean_mask], torch.zeros(6), atol=1e-6)
        assert torch.allclose(merged[var_mask], torch.full((6,), exp_var), atol=1e-5)
        assert bool((merged[var_mask] > 0).all())

    def test_extreme_skew_stays_positive(self):
        import torch.nn as nn

        m = nn.Sequential(nn.BatchNorm1d(6))
        fs = FlatState(m)
        var_mask = fs.bn_var_mask()
        mean_mask = ~var_mask

        def vec(mean_val, var_val):
            out = torch.empty(fs.bn_numel)
            out[mean_mask] = mean_val
            out[var_mask] = var_val
            return out

        merged = merge_bn_pooled(
            [vec(5.0, 1e-6), vec(-5.0, 1e-6)],
            [0.99, 0.01],
            mean_mask,
            var_mask,
        )
        assert bool((merged[var_mask] >= 1e-10).all())


# ------------------------------------------------------------------ wire


class TestWireProtocol:
    def test_partial_reads(self):
        a, b = socket.socketpair()
        a.settimeout(5)
        b.settimeout(5)
        payload = os.urandom(100_000)
        hdr_and_payload = HDR.pack(MAGIC, PROTO_VER, 5, 7, len(payload)) + payload

        def dribble():
            for i in range(0, len(hdr_and_payload), 1313):
                a.sendall(hdr_and_payload[i : i + 1313])
                time.sleep(0.0005)

        t = threading.Thread(target=dribble)
        t.start()
        ftype, rnd, got = recv_frame(b, time.monotonic() + 10)
        t.join()
        assert ftype == 5 and rnd == 7 and got == payload
        a.close()
        b.close()

    def test_bad_magic_raises(self):
        a, b = socket.socketpair()
        a.settimeout(5)
        b.settimeout(5)
        a.sendall(b"\x00" * 16)
        with pytest.raises(WireDead):
            recv_frame(b, time.monotonic() + 2)
        a.close()
        b.close()


# ------------------------------------------------------------------ anchor


class TestAnchor:
    def test_bit_identical_apply(self):
        g = torch.Generator().manual_seed(3)
        anchor_a = torch.randn(BUCKET * 2, generator=g)
        anchor_b = anchor_a.clone()
        delta = torch.randn(BUCKET * 2, generator=g) * 0.01
        payload, _, _ = quantize_int8(delta, None)
        ua = apply_round_to_anchor(anchor_a, payload, "int8")
        ub = apply_round_to_anchor(anchor_b, payload, "int8")
        assert torch.equal(anchor_a, anchor_b)
        assert torch.equal(ua, ub)


# ------------------------------------------------------------------ e2e


class TestE2EFp32raw:
    def test_rounds_complete_with_consensus(self):
        leader, out = _run_e2e(codec="fp32raw", n_rounds=3)
        assert leader.round >= 3
        assert all(r["consensus_ok"] for r in leader.stats)
        alive = [w for w in ("a", "b", "c") if "error" not in out.get(w, {})]
        assert len(alive) == 3
        hashes = {w: anchor_hash16(out[w]["anchor"], out[w]["bn"]).hex() for w in alive}
        lh = anchor_hash16(leader.anchor, leader.bn).hex()
        assert sum(h == lh for h in hashes.values()) >= 2


class TestE2EInt8:
    def test_rounds_complete_with_consensus(self):
        leader, out = _run_e2e(codec="int8", n_rounds=3)
        assert leader.round >= 3
        assert all(r["consensus_ok"] for r in leader.stats)
        alive = [w for w in ("a", "b", "c") if "error" not in out.get(w, {})]
        assert len(alive) == 3
        hashes = {w: anchor_hash16(out[w]["anchor"], out[w]["bn"]).hex() for w in alive}
        lh = anchor_hash16(leader.anchor, leader.bn).hex()
        assert sum(h == lh for h in hashes.values()) >= 2

    def test_worker_failover(self):
        leader, out = _run_e2e(codec="int8", n_rounds=3, die_one=True)
        assert leader.round >= 2
        later = [r for r in leader.stats if r["round"] >= 2]
        assert any(len(r["participants"]) == 2 for r in later)

    def test_streaming_shards(self):
        leader, out = _run_e2e(codec="int8", n_rounds=4, shards=3)
        assert leader.round >= 4
        assert all(r["consensus_ok"] for r in leader.stats)
        alive = [w for w in ("a", "b", "c") if "error" not in out.get(w, {})]
        assert len(alive) == 3
        hashes = {w: anchor_hash16(out[w]["anchor"], out[w]["bn"]).hex() for w in alive}
        lh = anchor_hash16(leader.anchor, leader.bn).hex()
        assert sum(h == lh for h in hashes.values()) >= 2


class TestE2EDelayedNesterov:
    """#90: the flat leader runs the buffered (Delayed) Nesterov outer step
    and keeps bit-identical consensus with its workers."""

    def test_rejects_bad_delay(self):
        with pytest.raises(ValueError):
            Leader(model_fn=TinyNet, port=0, expected=["a"],
                   outer_opt="delayed_nesterov", outer_delay=0)

    def test_rounds_complete_with_consensus(self):
        leader, out = _run_e2e(
            codec="int8", n_rounds=4,
            leader_kw={"outer_opt": "delayed_nesterov", "outer_lr": 0.7,
                       "outer_delay": 2},
        )
        assert leader.round >= 4
        assert all(r["consensus_ok"] for r in leader.stats)
        assert leader.outer_buf is not None and leader.outer_steps[0] >= 4
        assert torch.count_nonzero(leader.outer_m) > 0  # momentum refreshed
        alive = [w for w in ("a", "b", "c") if "error" not in out.get(w, {})]
        assert len(alive) == 3
        hashes = {w: anchor_hash16(out[w]["anchor"], out[w]["bn"]).hex() for w in alive}
        lh = anchor_hash16(leader.anchor, leader.bn).hex()
        assert sum(h == lh for h in hashes.values()) >= 2


class TestStreamingDiLoCo:
    """Issue #51: int4 on the streamed shard + bounded overlap staleness."""

    def test_int4_streaming_bounded_staleness(self):
        leader, out = _run_e2e(
            codec="int4", n_rounds=4, shards=3, fed_kw={"max_stale_steps": 3}
        )
        assert leader.round >= 4
        assert all(r["consensus_ok"] for r in leader.stats)
        alive = [w for w in ("a", "b", "c") if "error" not in out.get(w, {})]
        assert len(alive) == 3
        hashes = {w: anchor_hash16(out[w]["anchor"], out[w]["bn"]).hex() for w in alive}
        lh = anchor_hash16(leader.anchor, leader.bn).hex()
        assert sum(h == lh for h in hashes.values()) >= 2
        for w in alive:
            fed = out[w]["fed"]
            # worker-side error feedback is carried for int4, like int8
            assert fed.ef is not None and float(fed.ef.abs().sum()) > 0
            shards = {tuple(r["shard"]) for r in fed.records if "shard" in r}
            assert len(shards) >= 2  # round-robin over the shard slices

    def _svc(self, bound):
        return FederationService("127.0.0.1", 1, "w", 1, max_stale_steps=bound)

    def test_stale_bound_blocks_until_round_commits(self):
        svc = self._svc(2)
        svc._round_active.set()
        svc._snap_done.set()  # snapshot taken; round in flight
        svc.on_optimizer_step(None)
        svc.on_train_step_begin(None)  # 1 step since snapshot: no wait
        svc.on_optimizer_step(None)
        t = threading.Thread(target=svc.on_train_step_begin, args=(None,))
        t.start()
        t.join(0.3)
        assert t.is_alive()  # 2 steps since snapshot: bound reached
        svc._round_active.clear()  # round commits (apply done)
        t.join(2.0)
        assert not t.is_alive()

    def test_stale_bound_resets_at_snapshot(self):
        svc = self._svc(1)
        svc._steps_since_snap = 5
        svc._round_active.set()
        svc._snap_done.set()

        class _FS:
            bn_numel = 0

            def snapshot_params_to(self, _):
                pass

            def bn_vec(self):
                return torch.empty(0)

        svc.fs = _FS()
        svc.snap = torch.empty(0)
        svc._bn_snap = torch.empty(0)
        svc._snap_req.set()  # next round's snapshot is pending
        svc.on_train_step_begin(None)  # services the snapshot, resets, returns
        assert svc._steps_since_snap == 0

    def test_unbounded_overlap_never_waits(self):
        svc = self._svc(None)
        svc._round_active.set()
        svc._snap_done.set()
        for _ in range(50):
            svc.on_optimizer_step(None)
        t0 = time.monotonic()
        svc.on_train_step_begin(None)
        assert time.monotonic() - t0 < 0.1


class TestShutdown:
    def test_shutdown_withdraws_a_request_the_trainer_will_never_service(self):
        """A round that begins as the trainer stops posts a snapshot request.
        on_runtime_shutdown runs on the training thread, so nobody services
        it: the bg thread must give it up at once, not hold the shutdown for
        its whole join (a churn leave then blocked the fleet for 10 s)."""
        svc = FederationService("127.0.0.1", 1, "w", 1)
        raised = []

        def bg():
            try:
                svc._post(svc._snap_req, svc._snap_done, 60.0, "snapshot")
            except WireDead as e:
                raised.append(e)

        svc._thread = threading.Thread(target=bg, daemon=True)
        svc._thread.start()
        deadline = time.monotonic() + 10.0
        while not svc._snap_req.is_set() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert svc._snap_req.is_set()

        svc.on_runtime_shutdown(None)

        assert not svc._thread.is_alive(), "bg thread outlived the shutdown join"
        assert len(raised) == 1 and "snapshot" in str(raised[0])
        assert not svc._snap_req.is_set()  # withdrawn: no stale service later


class TestSampleWeightValidation:
    """P0: zero-sample rounds fall back to uniform weighting; NaN/negative
    n_samples are rejected and isolated to the faulty worker."""

    def test_gather_drops_nan_and_negative_n_samples(self):
        import json as _json
        from sakura.services.federation.transport import FT_UPLOAD_META, send_frame

        leader = Leader(model_fn=TinyNet, port=0, expected=["bad", "good"], codec="fp32raw")
        for bad_n in (float("nan"), float("inf"), -3.0):
            srv_ctl, cli_ctl = socket.socketpair()
            srv_d, cli_d = socket.socketpair()
            try:
                wc = leader.workers["bad"]
                wc.ctl = srv_ctl
                wc.data = {0: srv_d}
                wc.alive = True
                wc.gen += 1
                gen = wc.gen
                send_frame(
                    cli_ctl,
                    FT_UPLOAD_META,
                    1,
                    _json.dumps({"plen": 4, "n_samples": bad_n}).encode(),
                )
                out: dict = {}
                leader._gather_one(wc, gen, 1, out, time.monotonic() + 5.0)
                assert "bad" not in out
                assert wc.alive is False
            finally:
                for s in (srv_ctl, cli_ctl, srv_d, cli_d):
                    shutclose(s)

    def test_leader_round_uniform_fallback_on_zero_samples_and_rejects_nan(self):
        import json as _json
        from sakura.services.federation.transport import (
            FT_ACK_APPLIED,
            FT_BCAST_CHUNK,
            FT_BCAST_META,
            FT_ROUND_BEGIN,
            recv_blob,
            recv_ctl,
            send_frame,
        )

        leader = Leader(
            model_fn=TinyNet,
            port=0,
            expected=["a", "b"],
            codec="fp32raw",
        )
        n = leader.fs.numel
        delta_a = torch.full((n,), 0.02, dtype=torch.float32)
        delta_b = torch.full((n,), -0.01, dtype=torch.float32)
        pl_a, _, _ = codec_encode(delta_a, None, "fp32raw")
        pl_b, _, _ = codec_encode(delta_b, None, "fp32raw")
        bn_bytes = leader.bn.numpy().tobytes()

        socks = []
        stop = threading.Event()
        responders = []

        def _peer_loop(cli_ctl, cli_d):
            while not stop.is_set():
                try:
                    ft, rnd, pl = recv_ctl(cli_ctl, time.monotonic() + 0.5)
                    if ft == FT_ROUND_BEGIN:
                        ft2, rnd2, bpl = recv_ctl(cli_ctl, time.monotonic() + 5.0)
                        assert ft2 == FT_BCAST_META and rnd2 == rnd
                        bmeta = _json.loads(bpl)
                        buf = bytearray(bmeta["plen"])
                        recv_blob(cli_d, FT_BCAST_CHUNK, rnd, bmeta["plen"], buf)
                        ft3, _, _ = recv_ctl(cli_ctl, time.monotonic() + 5.0)
                        assert ft3 == FT_BCAST_META
                        send_frame(
                            cli_ctl,
                            FT_ACK_APPLIED,
                            rnd,
                            _json.dumps(
                                {"hash16": anchor_hash16(leader.anchor, leader.bn).hex()}
                            ).encode(),
                        )
                except WireDead:
                    if stop.is_set():
                        return
                    # Dropped worker ("b" in Case 2) has its socket closed by leader
                    return

        try:
            for wid in ("a", "b"):
                srv_ctl, cli_ctl = socket.socketpair()
                srv_d, cli_d = socket.socketpair()
                socks.extend([srv_ctl, cli_ctl, srv_d, cli_d])
                wc = leader.workers[wid]
                wc.ctl = srv_ctl
                wc.data = {0: srv_d}
                wc.alive = True
                t = threading.Thread(target=_peer_loop, args=(cli_ctl, cli_d), daemon=True)
                t.start()
                responders.append(t)

            # Case 1: all workers report n_samples=0 -> uniform 0.5 weights, no ZeroDivisionError
            def gather_zero(wc, gen, rnd, out, deadline):
                pl = pl_a if wc.worker_id == "a" else pl_b
                out[wc.worker_id] = ({"plen": len(pl), "n_samples": 0}, pl, bn_bytes)

            leader._gather_one = gather_zero  # type: ignore[method-assign]
            rec1 = leader.run_round()
            assert rec1 is not None
            assert rec1["weights"] == {"a": 0.5, "b": 0.5}
            assert rec1["consensus_ok"] is True

            # Case 2: worker b injects n_samples=NaN -> dropped; worker a (16 samples) commits alone
            def gather_nan(wc, gen, rnd, out, deadline):
                if wc.worker_id == "a":
                    out["a"] = ({"plen": len(pl_a), "n_samples": 16}, pl_a, bn_bytes)
                else:
                    out["b"] = ({"plen": len(pl_b), "n_samples": float("nan")}, pl_b, bn_bytes)

            leader._gather_one = gather_nan  # type: ignore[method-assign]
            rec2 = leader.run_round()
            assert rec2 is not None
            assert rec2["participants"] == ["a"]
            assert rec2["weights"] == {"a": 1.0}
            assert leader.workers["b"].alive is False
        finally:
            stop.set()
            for t in responders:
                t.join(2.0)
            for s in socks:
                shutclose(s)


def test_federation_service_sharded_apply_uses_slice_without_zeroing():
    model_ref = TinyNet()
    model_svc = TinyNet()
    model_svc.load_state_dict(model_ref.state_dict())

    svc = FederationService("127.0.0.1", 1, "w", 16)
    svc.fs = FlatState(model_svc)
    fs_ref = FlatState(model_ref)
    n = svc.fs.numel
    lo, hi = 17, n // 2 + 5
    svc.apply_vec = torch.full((n,), float("nan"), dtype=torch.float32)
    slice_delta = torch.randn(hi - lo, dtype=torch.float32) * 0.05
    svc.apply_vec[lo:hi].copy_(slice_delta)
    svc._apply_slice = (lo, hi)
    svc._bn_pending = None
    svc._apply_req.set()
    svc._service_round_requests()
    assert svc._apply_done.is_set()

    full_delta = torch.zeros(n, dtype=torch.float32)
    full_delta[lo:hi].copy_(slice_delta)
    fs_ref.add_params_from(full_delta)
    for p_ref, p_svc in zip(fs_ref.params, svc.fs.params):
        assert torch.equal(p_ref, p_svc)


class TestLeaderHardening:
    """P0/P1 federation leader & region security, staging, and concurrency guards."""

    def test_leader_and_region_torch_load_use_weights_only(self, tmp_path, monkeypatch):
        from sakura.services.federation.region import RegionAggregator

        persist_l = tmp_path / "leader.pt"
        persist_r = tmp_path / "region.pt"

        l0 = Leader(model_fn=TinyNet, port=0, expected=["a"], codec="int8", persist_path=str(persist_l))
        l0._persist(1, str(persist_l))

        r0 = RegionAggregator(
            model_fn=TinyNet, port=0, expected=["a"], region="r1",
            root_host="127.0.0.1", root_port=1, persist_path=str(persist_r),
        )
        r0._persist_tiers()

        seen_kwargs: list[dict] = []
        real_load = torch.load

        def spy_load(*args, **kwargs):
            seen_kwargs.append(dict(kwargs))
            return real_load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", spy_load)
        l1 = Leader(model_fn=TinyNet, port=0, expected=["a"], codec="int8", persist_path=str(persist_l))
        r1 = RegionAggregator(
            model_fn=TinyNet, port=0, expected=["a"], region="r1",
            root_host="127.0.0.1", root_port=1, persist_path=str(persist_r),
        )
        assert l1.round == 1
        assert r1.restored_from == (0, -1)
        assert len(seen_kwargs) == 2
        assert all(kw.get("weights_only") is True for kw in seen_kwargs)

    def test_nonfinite_and_wrong_size_bn_dropped_per_worker(self):
        import json as _json
        from sakura.services.federation.transport import (
            FT_ACK_APPLIED,
            FT_BCAST_CHUNK,
            FT_BCAST_META,
            FT_ROUND_BEGIN,
            recv_blob,
            recv_ctl,
            send_frame,
        )

        leader = Leader(model_fn=TinyNet, port=0, expected=["a", "b"], codec="fp32raw")
        n = leader.fs.numel
        pl_a, _, _ = codec_encode(torch.full((n,), 0.01, dtype=torch.float32), None, "fp32raw")
        pl_b, _, _ = codec_encode(torch.full((n,), -0.01, dtype=torch.float32), None, "fp32raw")
        good_bn = leader.bn.numpy().tobytes()
        nan_bn_t = leader.bn.clone()
        nan_bn_t[0] = float("nan")
        nan_bn = nan_bn_t.numpy().tobytes()

        socks = []
        stop = threading.Event()
        responders = []

        def _peer_loop(cli_ctl, cli_d):
            while not stop.is_set():
                try:
                    ft, rnd, _ = recv_ctl(cli_ctl, time.monotonic() + 0.5)
                    if ft == FT_ROUND_BEGIN:
                        ft2, rnd2, bpl = recv_ctl(cli_ctl, time.monotonic() + 5.0)
                        assert ft2 == FT_BCAST_META and rnd2 == rnd
                        bmeta = _json.loads(bpl)
                        buf = bytearray(bmeta["plen"])
                        recv_blob(cli_d, FT_BCAST_CHUNK, rnd, bmeta["plen"], buf)
                        ft3, _, _ = recv_ctl(cli_ctl, time.monotonic() + 5.0)
                        assert ft3 == FT_BCAST_META
                        send_frame(
                            cli_ctl,
                            FT_ACK_APPLIED,
                            rnd,
                            _json.dumps(
                                {"hash16": anchor_hash16(leader.anchor, leader.bn).hex()}
                            ).encode(),
                        )
                except WireDead:
                    return

        try:
            for wid in ("a", "b"):
                srv_ctl, cli_ctl = socket.socketpair()
                srv_d, cli_d = socket.socketpair()
                socks.extend([srv_ctl, cli_ctl, srv_d, cli_d])
                wc = leader.workers[wid]
                wc.ctl = srv_ctl
                wc.data = {0: srv_d}
                wc.alive = True
                t = threading.Thread(target=_peer_loop, args=(cli_ctl, cli_d), daemon=True)
                t.start()
                responders.append(t)

            # Worker b sends NaN BN; worker a commits alone and leader.bn stays finite.
            def gather_nan_bn(wc, gen, rnd, out, deadline):
                if wc.worker_id == "a":
                    out["a"] = ({"plen": len(pl_a), "n_samples": 16}, pl_a, good_bn)
                else:
                    out["b"] = ({"plen": len(pl_b), "n_samples": 16}, pl_b, nan_bn)

            leader._gather_one = gather_nan_bn  # type: ignore[method-assign]
            rec = leader.run_round()
            assert rec is not None
            assert rec["participants"] == ["a"]
            assert leader.workers["b"].alive is False
            assert bool(torch.isfinite(leader.bn).all())

            # Re-attach worker b with truncated BN sideband -> dropped per-worker too.
            srv_ctl2, cli_ctl2 = socket.socketpair()
            srv_d2, cli_d2 = socket.socketpair()
            socks.extend([srv_ctl2, cli_ctl2, srv_d2, cli_d2])
            wb = leader.workers["b"]
            wb.ctl = srv_ctl2
            wb.data = {0: srv_d2}
            wb.alive = True
            wb.gen += 1

            def gather_short_bn(wc, gen, rnd, out, deadline):
                if wc.worker_id == "a":
                    out["a"] = ({"plen": len(pl_a), "n_samples": 16}, pl_a, good_bn)
                else:
                    out["b"] = ({"plen": len(pl_b), "n_samples": 16}, pl_b, good_bn[:-4])

            leader._gather_one = gather_short_bn  # type: ignore[method-assign]
            rec2 = leader.run_round()
            assert rec2 is not None
            assert rec2["participants"] == ["a"]
            assert leader.workers["b"].alive is False
        finally:
            stop.set()
            for t in responders:
                t.join(2.0)
            for s in socks:
                shutclose(s)

    def test_aborted_round_never_mutates_outer_optimizer_or_ef_state(self, monkeypatch):
        from sakura.services.federation import leader as leader_mod

        leader = Leader(
            model_fn=TinyNet, port=0, expected=["a"], codec="int8",
            outer_opt="delayed_nesterov", outer_delay=2,
        )
        leader.outer_m.fill_(0.25)
        leader.outer_buf.fill_(0.5)
        leader.ef_bcast.fill_(0.1)
        leader.outer_steps = {0: 3}

        m_before = leader.outer_m.clone()
        buf_before = leader.outer_buf.clone()
        ef_before = leader.ef_bcast.clone()
        steps_before = dict(leader.outer_steps)
        anchor_before = leader.anchor.clone()
        bn_before = leader.bn.clone()

        srv_ctl, cli_ctl = socket.socketpair()
        srv_d, cli_d = socket.socketpair()
        try:
            wc = leader.workers["a"]
            wc.ctl = srv_ctl
            wc.data = {0: srv_d}
            wc.alive = True
            pl, _, _ = codec_encode(torch.full((leader.fs.numel,), 0.02), None, "int8")
            bn_bytes = leader.bn.numpy().tobytes()
            leader._gather_one = lambda w, g, r, out, dl: out.__setitem__(  # type: ignore[method-assign]
                w.worker_id, ({"plen": len(pl), "n_samples": 8}, pl, bn_bytes)
            )
            # Fail after outer_step, during broadcast codec_encode
            monkeypatch.setattr(
                leader_mod,
                "codec_encode",
                lambda *_a, **_k: (_ for _ in ()).throw(FloatingPointError("injected encode failure")),
            )
            rec = leader.run_round()
            assert rec is None
            assert leader.round == 0
            assert torch.equal(leader.outer_m, m_before)
            assert torch.equal(leader.outer_buf, buf_before)
            assert torch.equal(leader.ef_bcast, ef_before)
            assert leader.outer_steps == steps_before
            assert torch.equal(leader.anchor, anchor_before)
            assert torch.equal(leader.bn, bn_before)
        finally:
            for s in (srv_ctl, cli_ctl, srv_d, cli_d):
                shutclose(s)

    def test_broadcast_concurrent_drop_never_raises_zero_division(self):
        leader = Leader(model_fn=TinyNet, port=0, expected=["a"], codec="fp32raw")
        pl, _, _ = codec_encode(torch.full((leader.fs.numel,), 0.01), None, "fp32raw")
        bn_bytes = leader.bn.numpy().tobytes()
        srv_ctl, cli_ctl = socket.socketpair()
        srv_d, cli_d = socket.socketpair()
        try:
            wc = leader.workers["a"]
            wc.ctl = srv_ctl
            wc.data = {0: srv_d}
            wc.alive = True
            leader._gather_one = lambda w, g, r, out, dl: out.__setitem__(  # type: ignore[method-assign]
                w.worker_id, ({"plen": len(pl), "n_samples": 8}, pl, bn_bytes)
            )
            orig_send = wc.send
            from sakura.services.federation.transport import FT_BCAST_META

            def drop_on_bcast_meta(ftype, rnd, payload=b""):
                orig_send(ftype, rnd, payload)
                if ftype == FT_BCAST_META:
                    leader._drop(wc)  # clears wc.data = {} & bumps wc.gen mid-broadcast

            wc.send = drop_on_bcast_meta  # type: ignore[method-assign]
            rec = leader.run_round()
            assert rec is not None
            assert leader.round == 1
            assert wc.alive is False
        finally:
            for s in (srv_ctl, cli_ctl, srv_d, cli_d):
                shutclose(s)

    def test_handshake_rejects_malformed_hello_and_closes_socket(self):
        import json as _json
        from sakura.services.federation.transport import FT_HELLO, send_frame

        leader = Leader(model_fn=TinyNet, port=0, expected=["a"], codec="fp32raw")
        bad_payloads = [
            b"[1, 2, 3]",  # non-object JSON -> TypeError
            _json.dumps({"worker_id": "a", "role": "ctl", "last_committed": "nope", "anchor_hash16": "00" * 16}).encode(),
            _json.dumps({"worker_id": "a", "role": "ctl", "last_committed": 0, "anchor_hash16": "not-hex!"}).encode(),
            _json.dumps({"worker_id": "a", "role": "ctl", "last_committed": 0, "anchor_hash16": 12345}).encode(),
        ]
        for raw in bad_payloads:
            srv, cli = socket.socketpair()
            try:
                send_frame(cli, FT_HELLO, 0, raw)
                leader._handshake(srv, ("127.0.0.1", 0))
                assert srv.fileno() == -1
                assert leader.workers["a"].syncing is False
            finally:
                shutclose(srv)
                shutclose(cli)
