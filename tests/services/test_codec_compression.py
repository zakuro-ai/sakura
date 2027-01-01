"""TDD for e8: magnitude compression codecs (int4, bucket-local top-k) with
error feedback. Loads the REAL shipping federation modules as a synthetic
`fed` package so we do not need the Rust `sakura_wire` native built."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

_BASE = pathlib.Path(__file__).resolve().parents[2] / "sakura/services/federation"


def _codec():
    if "fed.codec" in sys.modules:
        return sys.modules["fed.codec"]
    pkg = types.ModuleType("fed")
    pkg.__path__ = [str(_BASE)]
    sys.modules["fed"] = pkg
    spec = importlib.util.spec_from_file_location("fed.codec", _BASE / "codec.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["fed.codec"] = m
    spec.loader.exec_module(m)
    return m


def _heavy_delta(seed: int = 0):
    """Gaussian bulk + sparse heavy outliers — the realistic delta shape the
    int8 test in experiments/test_fed_local.py also uses."""
    c = _codec()
    n = c.BUCKET * 7 + 123
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=g) * 1e-3
    idx = torch.randperm(n, generator=g)[:50]
    x[idx] *= 300.0
    return x


def test_int8_baseline_roundtrip_through_harness():
    """Sanity: the existing int8 codec still works through our synthetic loader."""
    c = _codec()
    x = _heavy_delta()
    payload, ef, contraction = c.codec_encode(x, None, "int8")
    deq = c.codec_decode(payload, x.numel(), "int8")
    assert torch.allclose(ef, x - deq, atol=1e-7)
    assert 0.0 < contraction <= 1.0
    ratio = (x.numel() * 4) / len(payload)
    assert 3.5 < ratio < 4.1, ratio  # int8 ≈ 4× vs fp32


def test_int4_roundtrip_ef_and_ratio():
    c = _codec()
    x = _heavy_delta()
    payload, ef, contraction = c.codec_encode(x, None, "int4")
    deq = c.codec_decode(payload, x.numel(), "int4")
    assert deq.numel() == x.numel()
    assert 0.0 < contraction <= 1.0
    # error feedback must equal the true residual (telescoping correctness)
    assert torch.allclose(ef, x - deq, atol=1e-6)
    # int4 packs 2 values/byte -> ~8× vs fp32
    ratio = (x.numel() * 4) / len(payload)
    assert ratio > 7.0, ratio


def _telescope_err(kind: str, K: int) -> float:
    """K rounds of a constant true delta d through EF; return the relative
    cumulative bias ‖Σ deqᵢ − K·d‖ / ‖K·d‖. The EF identity is exact:
    Σ deqᵢ = K·d − ef_K, so this error must decay ~1/K."""
    c = _codec()
    g = torch.Generator().manual_seed(1)
    d = torch.randn(c.BUCKET * 3, generator=g) * 1e-2
    d[::997] *= 100
    applied = torch.zeros_like(d)
    ef = None
    for _ in range(K):
        payload, ef, _ = c.codec_encode(d.clone(), ef, kind)
        applied += c.codec_decode(payload, d.numel(), kind)
    return float((applied - K * d).norm()) / float((K * d).norm())


def test_topk_keeps_largest_per_bucket():
    """Bucket-local top-k must preserve exactly the k largest-magnitude
    entries in each 4096-bucket (and zero the rest)."""
    c = _codec()
    g = torch.Generator().manual_seed(3)
    x = torch.zeros(c.BUCKET)
    perm = torch.randperm(c.BUCKET, generator=g)
    x[perm] = torch.arange(1, c.BUCKET + 1, dtype=torch.float32)  # distinct |x|
    density = 0.1
    k = -(-c.BUCKET * 10 // 100)  # ceil(0.1*BUCKET) = 410
    payload, ef, _ = c.codec_encode(x, None, f"topk:{density}")
    deq = c.codec_decode(payload, x.numel(), "topk")
    kept = set((deq != 0).nonzero().flatten().tolist())
    true_topk = set(torch.topk(x.abs(), k).indices.tolist())
    assert kept == true_topk
    assert torch.allclose(ef, x - deq, atol=1e-5)  # EF = full residual (DGC)


def test_topk_compression_ratio_scales_with_density():
    c = _codec()
    x = _heavy_delta()
    p10, _, _ = c.codec_encode(x, None, "topk:0.1")
    p01, _, _ = c.codec_encode(x, None, "topk:0.01")
    r10 = (x.numel() * 4) / len(p10)
    r01 = (x.numel() * 4) / len(p01)
    assert r10 > 10.0, r10  # ~13× at 10% density
    assert r01 > 40.0, r01  # ~100×+ at 1% density
    assert r01 > r10


def test_topk_ef_telescopes_and_decays_like_one_over_k():
    """DGC property: dropped-and-accumulated mass is eventually applied, so the
    cumulative update is unbiased and its error decays ~1/K."""
    err30 = _telescope_err("topk:0.1", 30)
    err120 = _telescope_err("topk:0.1", 120)
    assert err30 < 0.15, err30
    assert err120 < err30 * 0.6, (err30, err120)


def test_int4_ef_telescopes_and_decays_like_one_over_k():
    """EF makes int4 unbiased over rounds: cumulative bias is bounded and
    shrinks ~1/K (the residual ef_K is ~constant while K·d grows linearly).
    int4 is ~18× coarser than int8, so the constant is larger — what matters
    is the decay, which is the proof EF is carrying the residual correctly."""
    err30 = _telescope_err("int4", 30)
    err120 = _telescope_err("int4", 120)
    assert err30 < 0.10, err30
    assert err120 < err30 * 0.6, (err30, err120)  # ~1/K decay (4× longer ⇒ <0.6×)


# --- SparseLoCo (#88): int2 and topk2 ---------------------------------------


def test_int2_roundtrip_ef_and_ratio():
    c = _codec()
    x = _heavy_delta()
    payload, ef, contraction = c.codec_encode(x, None, "int2")
    deq = c.codec_decode(payload, x.numel(), "int2")
    assert deq.numel() == x.numel()
    assert 0.0 < contraction <= 1.0
    assert torch.allclose(ef, x - deq, atol=1e-6)  # EF = true residual
    # symmetric ternary levels {-1, 0, +1}·scale per bucket
    nb = -(-x.numel() // c.BUCKET)
    scale = torch.frombuffer(bytearray(payload[: nb * 4]), dtype=torch.float32)
    pad = (-x.numel()) % c.BUCKET
    levels = torch.nn.functional.pad(deq, (0, pad)).view(nb, c.BUCKET) / scale[:, None]
    assert set(levels.unique().tolist()) <= {-1.0, 0.0, 1.0}
    # int2 packs 4 values/byte -> ~16× vs fp32
    ratio = (x.numel() * 4) / len(payload)
    assert ratio > 14.0, ratio


def test_int2_crumb_packing_is_exact():
    """Every level, at every crumb position and across a partial last bucket,
    survives pack/unpack bit-exactly."""
    c = _codec()
    n = c.BUCKET + 5
    x = torch.tensor([-1.0, 0.0, 1.0, 0.0, 1.0, -1.0, -1.0] * (n // 7 + 1))[:n]
    payload, ef, _ = c.codec_encode(x, None, "int2")
    deq = c.codec_decode(payload, n, "int2")
    assert torch.equal(deq, x)
    assert float(ef.abs().max()) == 0.0


def test_int2_ef_telescopes_and_decays_like_one_over_k():
    """Ternary levels are coarse (measured err30≈0.26, err120≈0.085,
    err480≈0.023), so the constant is ~4× int4's; the 1/K decay is the proof
    EF carries the residual."""
    err30 = _telescope_err("int2", 30)
    err120 = _telescope_err("int2", 120)
    assert err30 < 0.35, err30
    assert err120 < err30 * 0.6, (err30, err120)


def test_topk2_keeps_largest_per_bucket_and_ef_is_full_residual():
    c = _codec()
    g = torch.Generator().manual_seed(3)
    x = torch.zeros(c.BUCKET * 2 + 17)
    perm = torch.randperm(x.numel(), generator=g)
    x[perm] = torch.arange(1, x.numel() + 1, dtype=torch.float32)
    x[::2] *= -1
    payload, ef, contraction = c.codec_encode(x, None, "topk2:0.02")
    deq = c.codec_decode(payload, x.numel(), "topk2:0.02")
    assert deq.numel() == x.numel()
    assert 0.0 < contraction <= 1.0
    assert torch.allclose(ef, x - deq, atol=1e-4)  # dropped + quant residual
    k = -(-c.BUCKET * 2 // 100)  # ceil(0.02*BUCKET) = 82
    xp = torch.nn.functional.pad(x, (0, (-x.numel()) % c.BUCKET)).view(-1, c.BUCKET)
    dp = torch.nn.functional.pad(deq, (0, (-x.numel()) % c.BUCKET)).view(-1, c.BUCKET)
    for xb, db in zip(xp, dp):
        top = set(torch.topk(xb.abs(), k).indices.tolist())
        kept = set((db != 0).nonzero().flatten().tolist())
        assert kept <= top  # only top-k positions may be transmitted
        assert kept  # the bucket max always survives 2-bit rounding
        # kept values are ±scale with the sign of the original entry
        nz = db != 0
        assert torch.equal(torch.sign(db[nz]), torch.sign(xb[nz]))
        assert torch.allclose(db[nz].abs(), xb.abs().max().expand(int(nz.sum())))


def test_topk2_bytes_per_round_at_2pct_at_least_4x_below_int8():
    """Acceptance (#88): topk2 at density 0.02 ships >=4x fewer bytes/round
    than int8 (it is ~20x)."""
    c = _codec()
    x = _heavy_delta()
    p8, _, _ = c.codec_encode(x, None, "int8")
    p2, _, _ = c.codec_encode(x, None, "topk2:0.02")
    assert len(p8) >= 4 * len(p2), (len(p8), len(p2))
    # and strictly smaller than the int8-valued topk at the same density
    pk, _, _ = c.codec_encode(x, None, "topk:0.02")
    assert len(p2) < len(pk)


def test_topk2_default_density_is_sparseloco_regime():
    c = _codec()
    x = _heavy_delta()
    p_default, _, _ = c.codec_encode(x, None, "topk2")
    p_explicit, _, _ = c.codec_encode(x, None, f"topk2:{c.TOPK2_DENSITY}")
    assert p_default == p_explicit
    assert 0.01 <= c.TOPK2_DENSITY <= 0.03


def test_topk2_ef_telescopes_and_decays_like_one_over_k():
    err30 = _telescope_err("topk2:0.02", 30)
    err120 = _telescope_err("topk2:0.02", 120)
    assert err30 < 0.35, err30  # measured ≈0.26
    assert err120 < err30 * 0.6, (err30, err120)


@pytest.mark.parametrize("kind", ["int2", "topk2", "topk2:0.03"])
def test_new_kinds_dispatch_and_are_lossy(kind):
    c = _codec()
    assert c.is_lossy(kind)
    x = _heavy_delta()
    payload, ef, _ = c.codec_encode(x, None, kind)
    assert torch.allclose(c.codec_decode(payload, x.numel(), kind), x - ef, atol=1e-5)


@pytest.mark.parametrize("kind", ["int3", "topk3:0.1", "int8:0.5", "topk2:0", "topk2:1.5"])
def test_unknown_or_malformed_kind_rejected(kind):
    c = _codec()
    with pytest.raises(ValueError):
        c.codec_encode(torch.zeros(8), None, kind)


def test_fp32raw_not_lossy():
    assert not _codec().is_lossy("fp32raw")


def test_empty_tensor_codec_roundtrip():
    c = _codec()
    empty = torch.empty(0, dtype=torch.float32)
    for kind in ("int8", "int4", "int2", "topk", "topk2", "fp32raw"):
        payload, ef_out, contraction = c.codec_encode(empty, None, kind)
        deq = c.codec_decode(payload, 0, kind)
        assert deq.numel() == 0
        assert ef_out.numel() == 0
        assert contraction == 1.0


def test_native_dispatch_requires_zero_copy_buf_entrypoints(monkeypatch):
    """List-only native entrypoints must be bypassed for vectorized PyTorch;
    zero-copy *_buf entrypoints must receive contiguous fp32 NumPy arrays."""
    import numpy as np

    c = _codec()
    x = torch.randn(c.BUCKET + 17, dtype=torch.float32)
    ef = torch.randn(c.BUCKET + 17, dtype=torch.float32)

    class _ListOnlyNative:
        def quantize_int8(self, *_args):
            raise AssertionError("slow list-based native quantize_int8 must not be called")

        def dequantize_int8(self, *_args):
            raise AssertionError("slow list-based native dequantize_int8 must not be called")

    monkeypatch.setattr(c, "_native_federation", lambda: _ListOnlyNative())
    payload, ef_out, _ = c.quantize_int8(x, ef)
    deq = c.dequantize_int8(payload, x.numel())
    assert torch.allclose(deq + ef_out, x + ef, atol=1e-6)

    seen = []
    n_buckets = (x.numel() + c.BUCKET - 1) // c.BUCKET
    valid_payload = b"\x00" * (n_buckets * (4 + c.BUCKET))

    class _BufNative:
        def quantize_int8_buf(self, x_arr, ef_arr):
            assert isinstance(x_arr, np.ndarray) and x_arr.dtype == np.float32
            assert isinstance(ef_arr, np.ndarray) and ef_arr.dtype == np.float32
            assert x_arr.flags.c_contiguous and ef_arr.flags.c_contiguous
            seen.append("enc")
            return valid_payload, np.ones_like(x_arr), 0.75

        def dequantize_int8_buf(self, buf, numel):
            assert isinstance(buf, bytes) and numel == x.numel()
            seen.append("dec")
            return np.full(numel, 2.5, dtype=np.float32)

    monkeypatch.setattr(c, "_native_federation", lambda: _BufNative())
    p, ef_buf, ctr = c.quantize_int8(x, ef)
    out = c.dequantize_int8(p, x.numel())
    assert seen == ["enc", "dec"]
    assert p == valid_payload and ctr == 0.75
    assert torch.equal(ef_buf, torch.ones_like(x))
    assert torch.equal(out, torch.full_like(x, 2.5))


def test_merge_bn_pooled_zero_nan_and_negative_weights_fallback():
    c = _codec()
    mean_mask = torch.tensor([True, True, False, False])
    var_mask = ~mean_mask
    v1 = torch.tensor([1.0, 3.0, 0.5, 1.5])
    v2 = torch.tensor([3.0, 5.0, 1.5, 2.5])

    expected = c.merge_bn_pooled([v1, v2], [0.5, 0.5], mean_mask, var_mask)
    for bad_ws in ([0.0, 0.0], [float("nan"), 1.0], [-1.0, 2.0], []):
        got = c.merge_bn_pooled([v1, v2], bad_ws, mean_mask, var_mask)
        assert torch.allclose(got, expected, atol=1e-6), bad_ws


def test_add_params_slice_matches_add_params_from_across_arbitrary_splits():
    """add_params_slice must be bit-for-bit identical to add_params_from across
    arbitrary shard boundaries, including mid-tensor splits and channels_last."""
    c = _codec()

    def make_model(channels_last=False):
        torch.manual_seed(11)
        m = torch.nn.Sequential(
            torch.nn.Conv2d(3, 5, 3),
            torch.nn.BatchNorm2d(5),
            torch.nn.Flatten(),
            torch.nn.Linear(5, 7),
        )
        if channels_last:
            m[0] = m[0].to(memory_format=torch.channels_last)
        return m

    for channels_last in (False, True):
        m_ref = make_model(channels_last=channels_last)
        m_slc = make_model(channels_last=channels_last)
        fs_ref = c.FlatState(m_ref)
        fs_slc = c.FlatState(m_slc)
        n = fs_ref.numel
        g = torch.Generator().manual_seed(19)
        flat = torch.randn(n, generator=g, dtype=torch.float32) * 0.1

        # Full update via add_params_from vs arbitrary jagged splits (mid-tensor!)
        fs_ref.add_params_from(flat)
        cuts = sorted(
            {0, 1, 3, fs_slc.offsets[2] + 17, fs_slc.offsets[4] + 2, n - 3, n}
        )
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            # Poison outside [lo:hi] with NaNs to prove add_params_slice never reads it
            poisoned = torch.full((n,), float("nan"), dtype=torch.float32)
            poisoned[lo:hi].copy_(flat[lo:hi])
            fs_slc.add_params_slice(poisoned, lo, hi)
        # Empty slice must be a no-op
        fs_slc.add_params_slice(torch.full((n,), float("nan")), 5, 5)

        for p_ref, p_slc in zip(fs_ref.params, fs_slc.params):
            assert torch.equal(p_ref, p_slc)
            assert p_ref.stride() == p_slc.stride()

    # Single partial slice equivalence against masked add_params_from
    m_ref = make_model()
    m_slc = make_model()
    fs_ref = c.FlatState(m_ref)
    fs_slc = c.FlatState(m_slc)
    n = fs_ref.numel
    lo, hi = 3, fs_ref.offsets[2] + 17
    flat = torch.randn(n, dtype=torch.float32)
    masked = torch.zeros(n, dtype=torch.float32)
    masked[lo:hi].copy_(flat[lo:hi])
    fs_ref.add_params_from(masked)
    fs_slc.add_params_slice(flat, lo, hi)
    for p_ref, p_slc in zip(fs_ref.params, fs_slc.params):
        assert torch.equal(p_ref, p_slc)

    with pytest.raises(ValueError):
        fs_slc.add_params_slice(flat, -1, 4)
    with pytest.raises(ValueError):
        fs_slc.add_params_slice(flat, 4, 2)
    with pytest.raises(ValueError):
        fs_slc.add_params_slice(flat, 0, n + 1)
    with pytest.raises(ValueError):
        fs_slc.add_params_slice(torch.zeros(n - 1), 0, 1)


def test_flat_state_deduplicates_tied_weights_and_bn_bufs():
    """Tied weights (e.g. GPT-2 wte/lm_head) must appear once in FlatState so
    add_params_from and add_params_slice never double-update them."""
    c = _codec()

    class TiedLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = torch.nn.Embedding(32, 8)
            self.proj = torch.nn.Linear(8, 8, bias=False)
            self.lm_head = torch.nn.Linear(8, 32, bias=False)
            self.lm_head.weight = self.wte.weight
            self.bn1 = torch.nn.BatchNorm1d(8)
            self.bn2 = self.bn1

    m = TiedLM()
    fs = c.FlatState(m)
    unique_params = list(m.parameters())
    assert len(fs.params) == len(unique_params)
    assert fs.numel == sum(p.numel() for p in unique_params)
    # Preserves first sorted state_dict key ("lm_head.weight" < "wte.weight")
    assert "lm_head.weight" in fs.param_keys
    assert "wte.weight" not in fs.param_keys
    # Shared BN buffers also deduplicated (only bn1.*, not bn2.*)
    assert fs.bn_numel == 16
    assert all(k.startswith("bn1.") for k in fs.bn_keys)

    before = m.wte.weight.detach().clone()
    delta = torch.ones(fs.numel, dtype=torch.float32)
    fs.add_params_from(delta)
    assert torch.allclose(m.wte.weight.detach() - before, torch.ones_like(before))

    # Same 1x guarantee across arbitrary sharded slices
    before2 = m.wte.weight.detach().clone()
    for rnd in range(1, 5):
        lo, hi = c.shard_bounds(rnd, fs.numel, 4)
        fs.add_params_slice(delta, lo, hi)
    assert torch.allclose(m.wte.weight.detach() - before2, torch.ones_like(before2))


def test_shard_bounds_clamps_lo_and_validates_inputs():
    c = _codec()
    bounds = [c.shard_bounds(r, numel=5, shards=4) for r in range(1, 5)]
    assert bounds == [(0, 2), (2, 4), (4, 5), (5, 5)]
    assert all(0 <= lo <= hi <= 5 for lo, hi in bounds)
    assert c.shard_bounds(1, numel=0, shards=4) == (0, 0)
    for bad_shards in (0, -2, True, False):
        with pytest.raises(ValueError, match="shards"):
            c.shard_bounds(1, numel=10, shards=bad_shards)
    for bad_numel in (-1, -100, True, False):
        with pytest.raises(ValueError, match="numel"):
            c.shard_bounds(1, numel=bad_numel, shards=2)


def test_dequantize_validates_wire_lengths_and_topk_bounds(monkeypatch):
    import numpy as np

    c = _codec()
    monkeypatch.setattr(c, "_native_federation", lambda: None)

    x = torch.randn(100, dtype=torch.float32)
    for kind in ("int8", "int4", "int2", "topk", "topk2", "fp32raw"):
        payload, _, _ = c.codec_encode(x, None, kind)
        # Truncated and oversized payloads must be rejected
        with pytest.raises(ValueError):
            c.codec_decode(payload[:-1], x.numel(), kind)
        with pytest.raises(ValueError):
            c.codec_decode(payload + b"\x00", x.numel(), kind)
        with pytest.raises(ValueError):
            c.codec_decode(payload, -1, kind)
        with pytest.raises(ValueError):
            c.codec_decode(b"\x01\x02\x03\x04\x05", 0, kind)

    # topk / topk2: k out of [1, BUCKET] and idx >= BUCKET must be rejected
    for kind in ("topk", "topk2"):
        with pytest.raises(ValueError, match="short"):
            c.codec_decode(b"\x01\x02", 10, kind)
        for bad_k in (0, c.BUCKET + 1):
            bad_hdr = np.uint32(bad_k).tobytes() + b"\x00" * 64
            with pytest.raises(ValueError, match="out of range"):
                c.codec_decode(bad_hdr, 10, kind)
        # Craft exact-length payload with k=1 and out-of-range index == BUCKET
        scale = np.ones(1, dtype=np.float32).tobytes()
        bad_idx = np.array([c.BUCKET], dtype=np.uint16).tobytes()
        val_bytes = np.array([1], dtype=np.int8).tobytes() if kind == "topk" else b"\x01"
        crafted = np.uint32(1).tobytes() + scale + bad_idx + val_bytes
        with pytest.raises(ValueError, match="index out of range"):
            c.codec_decode(crafted, 10, kind)


def test_merge_bn_pooled_rejects_nonfinite_and_mismatched_shapes():
    c = _codec()
    mean_mask = torch.tensor([True, False])
    var_mask = ~mean_mask
    good = torch.tensor([1.0, 0.5])
    for bad in (
        torch.tensor([float("nan"), 0.5]),
        torch.tensor([1.0, float("inf")]),
        torch.tensor([1e30, 1.0]),  # m*m overflows to inf in second moment
    ):
        with pytest.raises(FloatingPointError):
            c.merge_bn_pooled([good, bad], [0.5, 0.5], mean_mask, var_mask)
    with pytest.raises(ValueError, match="shape"):
        c.merge_bn_pooled([good, torch.tensor([1.0, 0.5, 0.5])], [0.5, 0.5], mean_mask, var_mask)
