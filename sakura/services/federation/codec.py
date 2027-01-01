"""Codec, FlatState, and anchor utilities for sakura federation."""

from __future__ import annotations

import hashlib
import importlib
import math
import os
from bisect import bisect_right
from typing import Any, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import torch

BUCKET = 4096
TOPK_DENSITY = 0.1  # default kept fraction per bucket for the "topk" codec
TOPK2_DENSITY = 0.02  # default for "topk2" (SparseLoCo regime: 1-3%)
# Base codec kinds; "topk" and "topk2" also accept a ":<density>" suffix.
CODEC_KINDS = ("int8", "int4", "int2", "topk", "topk2", "fp32raw")


def _native_federation() -> Any:
    """Return optional compiled federation kernels when installed."""
    try:
        mod = importlib.import_module("zak_core_rs")
    except ImportError:
        if os.environ.get("SAKURA_REQUIRE_NATIVE", "").strip().lower() in ("1", "true", "yes"):
            raise RuntimeError(
                "SAKURA_REQUIRE_NATIVE is set but zak_core_rs is not installed"
            ) from None
        return None
    fed = getattr(mod, "federation", None)
    if fed is not None:
        # Enforce the compiled extension's runtime lease even when zero-copy
        # buffer entrypoints are absent and compute falls back to PyTorch.
        lease_fn = getattr(mod, "lease_status", None)
        if callable(lease_fn) and not lease_fn(refresh=False).get("active"):
            q_fn = getattr(fed, "quantize_int8", None)
            if callable(q_fn):
                q_fn([], None)
    return fed


def _to_f32_numpy(t: torch.Tensor) -> npt.NDArray[np.float32]:
    arr: npt.NDArray[np.float32] = (
        t.detach().cpu().to(torch.float32).reshape(-1).contiguous().numpy()
    )
    return arr


def _from_f32_buf(buf: Any) -> torch.Tensor:
    if isinstance(buf, torch.Tensor):
        return buf.detach().cpu().to(torch.float32).reshape(-1).contiguous()
    if isinstance(buf, (bytes, bytearray, memoryview)):
        if len(buf) == 0:
            return torch.empty(0, dtype=torch.float32)
        arr = np.frombuffer(buf, dtype=np.float32)
    else:
        arr = np.ascontiguousarray(buf, dtype=np.float32)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.from_numpy(arr)


def _try_native_quantize(
    fn_name: str, x: torch.Tensor, ef: Optional[torch.Tensor], *extra: Any
) -> Optional[Tuple[bytes, torch.Tensor, float]]:
    native = _native_federation()
    buf_fn = getattr(native, fn_name, None) if native is not None else None
    if not callable(buf_fn):
        return None
    x_arr = _to_f32_numpy(x)
    ef_arr = _to_f32_numpy(ef) if ef is not None else None
    payload, ef_out, contraction = buf_fn(x_arr, ef_arr, *extra)
    return bytes(payload), _from_f32_buf(ef_out), float(contraction)


def _try_native_dequantize(
    fn_name: str, payload: bytes, numel: int
) -> Optional[torch.Tensor]:
    native = _native_federation()
    buf_fn = getattr(native, fn_name, None) if native is not None else None
    if not callable(buf_fn):
        return None
    out = buf_fn(bytes(payload), int(numel))
    return _from_f32_buf(out)


def quantize_int8(
    x: torch.Tensor, ef: Optional[torch.Tensor]
) -> Tuple[bytes, torch.Tensor, float]:
    """Bucketed symmetric int8 with error feedback.

    x: fp32 CPU flat delta. ef: residual carried from the previous round
    (same shape) or None. Returns (payload, new_ef, contraction δ̂).
    payload = n_buckets fp32 scales || int8 data (padded to bucket multiple).
    """
    res = _try_native_quantize("quantize_int8_buf", x, ef)
    if res is not None:
        return res
    if ef is not None:
        x = x + ef
    if not torch.isfinite(x).all():
        raise FloatingPointError("non-finite delta entering quantizer")
    n = x.numel()
    pad = (-n) % BUCKET
    xp = torch.nn.functional.pad(x, (0, pad)) if pad else x
    b = xp.view(-1, BUCKET)
    scale = b.abs().amax(dim=1).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(b / scale[:, None]), -127, 127).to(torch.int8)
    deq = q.float() * scale[:, None]
    ef_new = (b - deq).reshape(-1)[:n].contiguous()
    xn = float(x.norm()) or 1e-30
    contraction = 1.0 - float(ef_new.norm()) ** 2 / xn**2
    payload = scale.numpy().tobytes() + q.numpy().tobytes()
    return payload, ef_new, contraction


def dequantize_int8(payload: bytes, numel: int) -> torch.Tensor:
    if numel < 0:
        raise ValueError(f"int8 numel must be >= 0, got {numel}")
    if numel == 0:
        if len(payload) != 0:
            raise ValueError(f"int8 payload size {len(payload)} != expected 0 for numel=0")
        return torch.empty(0, dtype=torch.float32)
    n_buckets = (numel + BUCKET - 1) // BUCKET
    sbytes = n_buckets * 4
    expected = sbytes + n_buckets * BUCKET
    if len(payload) != expected:
        raise ValueError(
            f"int8 payload size {len(payload)} != expected {expected} for numel={numel}"
        )
    res = _try_native_dequantize("dequantize_int8_buf", payload, numel)
    if res is not None:
        return res
    scale = torch.frombuffer(bytearray(payload[:sbytes]), dtype=torch.float32)
    q = torch.frombuffer(bytearray(payload[sbytes:]), dtype=torch.int8).view(
        n_buckets, BUCKET
    )
    # Two separate elementwise ops on CPU — the bit-identity contract.
    deq = q.to(torch.float32)
    deq = deq.mul_(scale[:, None])
    return deq.reshape(-1)[:numel].contiguous()


def quantize_int4(
    x: torch.Tensor, ef: Optional[torch.Tensor]
) -> Tuple[bytes, torch.Tensor, float]:
    """Bucketed symmetric int4 (nibble-packed, 2 values/byte) with error
    feedback — same contract as quantize_int8 but ~8× vs fp32. Levels are
    [-7, 7]; payload = n_buckets fp32 scales || packed nibbles."""
    res = _try_native_quantize("quantize_int4_buf", x, ef)
    if res is not None:
        return res
    if ef is not None:
        x = x + ef
    if not torch.isfinite(x).all():
        raise FloatingPointError("non-finite delta entering quantizer")
    n = x.numel()
    pad = (-n) % BUCKET
    xp = torch.nn.functional.pad(x, (0, pad)) if pad else x
    b = xp.view(-1, BUCKET)
    scale = b.abs().amax(dim=1).clamp_min(1e-12) / 7.0
    q = torch.clamp(torch.round(b / scale[:, None]), -7, 7).to(torch.int8)
    deq = q.float() * scale[:, None]
    ef_new = (b - deq).reshape(-1)[:n].contiguous()
    xn = float(x.norm()) or 1e-30
    contraction = 1.0 - float(ef_new.norm()) ** 2 / xn**2
    qf = (q.reshape(-1).numpy().astype(np.uint8)) & 0x0F  # low nibble (two's-comp)
    packed = (qf[0::2] | (qf[1::2] << 4)).astype(np.uint8)  # BUCKET even -> exact
    payload = scale.numpy().tobytes() + packed.tobytes()
    return payload, ef_new, contraction


def dequantize_int4(payload: bytes, numel: int) -> torch.Tensor:
    if numel < 0:
        raise ValueError(f"int4 numel must be >= 0, got {numel}")
    if numel == 0:
        if len(payload) != 0:
            raise ValueError(f"int4 payload size {len(payload)} != expected 0 for numel=0")
        return torch.empty(0, dtype=torch.float32)
    n_buckets = (numel + BUCKET - 1) // BUCKET
    sbytes = n_buckets * 4
    expected = sbytes + n_buckets * (BUCKET // 2)
    if len(payload) != expected:
        raise ValueError(
            f"int4 payload size {len(payload)} != expected {expected} for numel={numel}"
        )
    res = _try_native_dequantize("dequantize_int4_buf", payload, numel)
    if res is not None:
        return res
    scale = torch.frombuffer(bytearray(payload[:sbytes]), dtype=torch.float32)
    packed = np.frombuffer(payload, dtype=np.uint8, offset=sbytes)
    u = np.empty(packed.size * 2, dtype=np.uint8)
    u[0::2] = packed & 0x0F
    u[1::2] = packed >> 4
    u ^= 0x08
    q = u.view(np.int8)
    q -= 8  # nibble two's-complement -> signed [-8, 7]
    deq = torch.from_numpy(q).view(n_buckets, BUCKET).to(torch.float32)
    deq = deq.mul_(scale[:, None])
    return deq.reshape(-1)[:numel].contiguous()


def _pack_crumbs(q: torch.Tensor) -> bytes:
    """Pack signed 2-bit values (two's-complement crumbs, 4 per byte, value i
    in bits 2·(i mod 4)). Pads with zeros to a multiple of 4."""
    u = q.reshape(-1).numpy().astype(np.uint8) & 0x03
    pad = (-u.size) % 4
    if pad:
        u = np.concatenate([u, np.zeros(pad, dtype=np.uint8)])
    packed = u[0::4] | (u[1::4] << 2) | (u[2::4] << 4) | (u[3::4] << 6)
    return packed.astype(np.uint8).tobytes()


def _unpack_crumbs(buf: "bytes | bytearray", count: int) -> npt.NDArray[np.int8]:
    packed = np.frombuffer(buf, dtype=np.uint8)
    u: npt.NDArray[np.uint8] = np.empty(packed.size * 4, dtype=np.uint8)
    u[0::4] = packed & 0x03
    u[1::4] = (packed >> 2) & 0x03
    u[2::4] = (packed >> 4) & 0x03
    u[3::4] = packed >> 6
    u = u[:count]
    u ^= 0x02
    q = u.view(np.int8)
    q -= 2  # crumb two's-complement -> signed [-2, 1]
    return q


def quantize_int2(
    x: torch.Tensor, ef: Optional[torch.Tensor]
) -> Tuple[bytes, torch.Tensor, float]:
    """Bucketed symmetric int2 (crumb-packed, 4 values/byte) with error
    feedback — same contract as quantize_int8/int4, ~16× vs fp32. Levels are
    the symmetric ternary set {-1, 0, +1}·scale with scale = bucket amax
    (the -2 code is unused, like -8 for int4), so every element's error is
    ≤ its magnitude and contraction stays in (0, 1].
    payload = n_buckets fp32 scales || packed crumbs."""
    res = _try_native_quantize("quantize_int2_buf", x, ef)
    if res is not None:
        return res
    if ef is not None:
        x = x + ef
    if not torch.isfinite(x).all():
        raise FloatingPointError("non-finite delta entering quantizer")
    n = x.numel()
    pad = (-n) % BUCKET
    xp = torch.nn.functional.pad(x, (0, pad)) if pad else x
    b = xp.view(-1, BUCKET)
    scale = b.abs().amax(dim=1).clamp_min(1e-12)
    q = torch.clamp(torch.round(b / scale[:, None]), -1, 1).to(torch.int8)
    deq = q.float() * scale[:, None]
    ef_new = (b - deq).reshape(-1)[:n].contiguous()
    xn = float(x.norm()) or 1e-30
    contraction = 1.0 - float(ef_new.norm()) ** 2 / xn**2
    payload = scale.numpy().tobytes() + _pack_crumbs(q)  # BUCKET % 4 == 0
    return payload, ef_new, contraction


def dequantize_int2(payload: bytes, numel: int) -> torch.Tensor:
    if numel < 0:
        raise ValueError(f"int2 numel must be >= 0, got {numel}")
    if numel == 0:
        if len(payload) != 0:
            raise ValueError(f"int2 payload size {len(payload)} != expected 0 for numel=0")
        return torch.empty(0, dtype=torch.float32)
    n_buckets = (numel + BUCKET - 1) // BUCKET
    sbytes = n_buckets * 4
    expected = sbytes + n_buckets * (BUCKET // 4)
    if len(payload) != expected:
        raise ValueError(
            f"int2 payload size {len(payload)} != expected {expected} for numel={numel}"
        )
    res = _try_native_dequantize("dequantize_int2_buf", payload, numel)
    if res is not None:
        return res
    scale = torch.frombuffer(bytearray(payload[:sbytes]), dtype=torch.float32)
    q = _unpack_crumbs(payload[sbytes:], n_buckets * BUCKET)
    deq = torch.from_numpy(q).view(n_buckets, BUCKET).to(torch.float32)
    deq = deq.mul_(scale[:, None])
    return deq.reshape(-1)[:numel].contiguous()


def _topk_k(density: float) -> int:
    return max(1, math.ceil(density * BUCKET))


def quantize_topk(
    x: torch.Tensor, ef: Optional[torch.Tensor], density: float
) -> Tuple[bytes, torch.Tensor, float]:
    """Bucket-local top-k magnitude sparsification + int8 values, with full
    error feedback (the dropped + quantization residual is carried forward —
    Deep Gradient Compression). Indices are position-in-bucket (uint16, since
    BUCKET=4096 < 2^16), keeping the all-gather local to a bucket.
    payload = uint32 k || nb fp32 scales || nb·k uint16 indices || nb·k int8 vals."""
    res = _try_native_quantize("quantize_topk_buf", x, ef, float(density))
    if res is not None:
        return res
    if ef is not None:
        x = x + ef
    if not torch.isfinite(x).all():
        raise FloatingPointError("non-finite delta entering quantizer")
    n = x.numel()
    pad = (-n) % BUCKET
    xp = torch.nn.functional.pad(x, (0, pad)) if pad else x
    b = xp.view(-1, BUCKET)
    k = _topk_k(density)
    idx = torch.topk(b.abs(), k, dim=1).indices  # (nb, k) positions in bucket
    gathered = torch.gather(b, 1, idx)
    scale = gathered.abs().amax(dim=1).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(gathered / scale[:, None]), -127, 127).to(torch.int8)
    deq_sparse = torch.zeros_like(b)
    deq_sparse.scatter_(1, idx, q.float() * scale[:, None])
    ef_new = (b - deq_sparse).reshape(-1)[:n].contiguous()
    xn = float(x.norm()) or 1e-30
    contraction = 1.0 - float(ef_new.norm()) ** 2 / xn**2
    payload = (
        np.uint32(k).tobytes()
        + scale.numpy().tobytes()
        + idx.to(torch.int32).numpy().astype(np.uint16).tobytes()
        + q.numpy().tobytes()
    )
    return payload, ef_new, contraction


def dequantize_topk(payload: bytes, numel: int) -> torch.Tensor:
    if numel < 0:
        raise ValueError(f"topk numel must be >= 0, got {numel}")
    if numel == 0:
        if len(payload) == 0:
            return torch.empty(0, dtype=torch.float32)
        if len(payload) != 4:
            raise ValueError(
                f"topk payload size {len(payload)} != expected 0 or 4 for numel=0"
            )
        k0 = int(np.frombuffer(bytearray(payload[:4]), dtype=np.uint32)[0])
        if not 1 <= k0 <= BUCKET:
            raise ValueError(f"topk k={k0} out of range [1, {BUCKET}]")
        return torch.empty(0, dtype=torch.float32)
    if len(payload) < 4:
        raise ValueError(f"topk payload too short ({len(payload)} bytes)")
    k = int(np.frombuffer(bytearray(payload[:4]), dtype=np.uint32)[0])
    if not 1 <= k <= BUCKET:
        raise ValueError(f"topk k={k} out of range [1, {BUCKET}]")
    nb = (numel + BUCKET - 1) // BUCKET
    expected = 4 + nb * 4 + nb * k * 2 + nb * k
    if len(payload) != expected:
        raise ValueError(
            f"topk payload size {len(payload)} != expected {expected} for numel={numel}, k={k}"
        )
    off = 4 + nb * 4
    idx = np.frombuffer(
        bytearray(payload[off : off + nb * k * 2]), dtype=np.uint16
    ).reshape(nb, k)
    if not bool((idx < BUCKET).all()):
        raise ValueError(f"topk index out of range [0, {BUCKET})")
    res = _try_native_dequantize("dequantize_topk_buf", payload, numel)
    if res is not None:
        return res
    scale = torch.frombuffer(bytearray(payload[4:off]), dtype=torch.float32)
    off += nb * k * 2
    q = np.frombuffer(bytearray(payload[off : off + nb * k]), dtype=np.int8).reshape(nb, k)
    deq = torch.zeros(nb, BUCKET, dtype=torch.float32)
    vals = torch.from_numpy(q.astype(np.float32)) * scale[:, None]
    deq.scatter_(1, torch.from_numpy(idx.astype(np.int64)), vals)
    return deq.reshape(-1)[:numel].contiguous()


def quantize_topk2(
    x: torch.Tensor, ef: Optional[torch.Tensor], density: float
) -> Tuple[bytes, torch.Tensor, float]:
    """SparseLoCo-style codec (arXiv 2508.15706): bucket-local top-k magnitude
    sparsification composed with an int2 payload of the kept values, with full
    error feedback (dropped mass + 2-bit quantization residual carried
    forward). Kept values use the same symmetric ternary levels as
    quantize_int2, scaled by the per-bucket amax of the kept values.
    payload = uint32 k || nb fp32 scales || nb·k uint16 indices
              || ceil(nb·k/4) bytes of packed crumbs."""
    res = _try_native_quantize("quantize_topk2_buf", x, ef, float(density))
    if res is not None:
        return res
    if ef is not None:
        x = x + ef
    if not torch.isfinite(x).all():
        raise FloatingPointError("non-finite delta entering quantizer")
    n = x.numel()
    pad = (-n) % BUCKET
    xp = torch.nn.functional.pad(x, (0, pad)) if pad else x
    b = xp.view(-1, BUCKET)
    k = _topk_k(density)
    idx = torch.topk(b.abs(), k, dim=1).indices  # (nb, k) positions in bucket
    gathered = torch.gather(b, 1, idx)
    scale = gathered.abs().amax(dim=1).clamp_min(1e-12)
    q = torch.clamp(torch.round(gathered / scale[:, None]), -1, 1).to(torch.int8)
    deq_sparse = torch.zeros_like(b)
    deq_sparse.scatter_(1, idx, q.float() * scale[:, None])
    ef_new = (b - deq_sparse).reshape(-1)[:n].contiguous()
    xn = float(x.norm()) or 1e-30
    contraction = 1.0 - float(ef_new.norm()) ** 2 / xn**2
    payload = (
        np.uint32(k).tobytes()
        + scale.numpy().tobytes()
        + idx.to(torch.int32).numpy().astype(np.uint16).tobytes()
        + _pack_crumbs(q)
    )
    return payload, ef_new, contraction


def dequantize_topk2(payload: bytes, numel: int) -> torch.Tensor:
    if numel < 0:
        raise ValueError(f"topk2 numel must be >= 0, got {numel}")
    if numel == 0:
        if len(payload) == 0:
            return torch.empty(0, dtype=torch.float32)
        if len(payload) != 4:
            raise ValueError(
                f"topk2 payload size {len(payload)} != expected 0 or 4 for numel=0"
            )
        k0 = int(np.frombuffer(bytearray(payload[:4]), dtype=np.uint32)[0])
        if not 1 <= k0 <= BUCKET:
            raise ValueError(f"topk2 k={k0} out of range [1, {BUCKET}]")
        return torch.empty(0, dtype=torch.float32)
    if len(payload) < 4:
        raise ValueError(f"topk2 payload too short ({len(payload)} bytes)")
    k = int(np.frombuffer(bytearray(payload[:4]), dtype=np.uint32)[0])
    if not 1 <= k <= BUCKET:
        raise ValueError(f"topk2 k={k} out of range [1, {BUCKET}]")
    nb = (numel + BUCKET - 1) // BUCKET
    crumb_bytes = (nb * k + 3) // 4
    expected = 4 + nb * 4 + nb * k * 2 + crumb_bytes
    if len(payload) != expected:
        raise ValueError(
            f"topk2 payload size {len(payload)} != expected {expected} for numel={numel}, k={k}"
        )
    off = 4 + nb * 4
    idx = np.frombuffer(
        bytearray(payload[off : off + nb * k * 2]), dtype=np.uint16
    ).reshape(nb, k)
    if not bool((idx < BUCKET).all()):
        raise ValueError(f"topk2 index out of range [0, {BUCKET})")
    res = _try_native_dequantize("dequantize_topk2_buf", payload, numel)
    if res is not None:
        return res
    scale = torch.frombuffer(bytearray(payload[4:off]), dtype=torch.float32)
    off += nb * k * 2
    q = _unpack_crumbs(payload[off:], nb * k).reshape(nb, k)
    deq = torch.zeros(nb, BUCKET, dtype=torch.float32)
    vals = torch.from_numpy(q.astype(np.float32)) * scale[:, None]
    deq.scatter_(1, torch.from_numpy(idx.astype(np.int64)), vals)
    return deq.reshape(-1)[:numel].contiguous()


def _codec_base(kind: str) -> str:
    """Base kind of a codec string ("topk2:0.02" -> "topk2"); raises on an
    unknown kind so a typo cannot silently select another codec."""
    base = kind.split(":", 1)[0]
    if base not in CODEC_KINDS or (":" in kind and base not in ("topk", "topk2")):
        raise ValueError(f"unknown codec {kind!r}; expected one of {CODEC_KINDS}")
    return base


def _topk_density(kind: str) -> float:
    base = _codec_base(kind)
    if ":" not in kind:
        return TOPK2_DENSITY if base == "topk2" else TOPK_DENSITY
    density = float(kind.split(":", 1)[1])
    if not 0.0 < density <= 1.0:
        raise ValueError(f"codec density must be in (0, 1], got {kind!r}")
    return density


def is_lossy(kind: str) -> bool:
    """True for codecs that need (dual-side) error feedback."""
    return _codec_base(kind) != "fp32raw"


def codec_encode(
    x: torch.Tensor, ef: Optional[torch.Tensor], kind: str
) -> Tuple[bytes, torch.Tensor, float]:
    base = _codec_base(kind)
    if base == "int8":
        return quantize_int8(x, ef)
    if base == "int4":
        return quantize_int4(x, ef)
    if base == "int2":
        return quantize_int2(x, ef)
    if base == "topk":
        return quantize_topk(x, ef, _topk_density(kind))
    if base == "topk2":
        return quantize_topk2(x, ef, _topk_density(kind))
    if base == "fp32raw":  # lossless reference rung; EF stays zero
        if not torch.isfinite(x).all():
            raise FloatingPointError("non-finite delta")
        return x.numpy().tobytes(), torch.zeros_like(x), 1.0
    raise ValueError(kind)


def codec_decode(payload: bytes, numel: int, kind: str) -> torch.Tensor:
    base = _codec_base(kind)
    if base == "int8":
        return dequantize_int8(payload, numel)
    if base == "int4":
        return dequantize_int4(payload, numel)
    if base == "int2":
        return dequantize_int2(payload, numel)
    if base == "topk":
        return dequantize_topk(payload, numel)
    if base == "topk2":
        return dequantize_topk2(payload, numel)
    if base == "fp32raw":
        if numel < 0:
            raise ValueError(f"fp32raw numel must be >= 0, got {numel}")
        expected = numel * 4
        if len(payload) != expected:
            raise ValueError(
                f"fp32raw payload size {len(payload)} != expected {expected} for numel={numel}"
            )
        if numel == 0:
            return torch.empty(0, dtype=torch.float32)
        return torch.frombuffer(bytearray(payload), dtype=torch.float32).clone()
    raise ValueError(kind)


class FlatState:
    """Canonical flat views of a model: float params (sorted state_dict keys)
    on the quantized path; BN running_mean/var as a raw fp32 sideband;
    num_batches_tracked excluded entirely."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        sd = model.state_dict(keep_vars=True)
        pkeys, bkeys = [], []
        seen_params: set[int] = set()
        seen_bns: set[int] = set()
        for k in sorted(sd.keys()):
            v = sd[k]
            if k.endswith("num_batches_tracked"):
                continue
            if isinstance(v, torch.nn.Parameter):
                if v.dtype.is_floating_point and id(v) not in seen_params:
                    seen_params.add(id(v))
                    pkeys.append(k)
            elif k.endswith(("running_mean", "running_var")):
                if id(v) not in seen_bns:
                    seen_bns.add(id(v))
                    bkeys.append(k)
        self.param_keys, self.bn_keys = pkeys, bkeys
        self.params = [sd[k] for k in pkeys]
        self.bn_bufs = [sd[k] for k in bkeys]
        self.offsets = []
        self._param_ends = []
        off = 0
        for p in self.params:
            self.offsets.append(off)
            off += p.numel()
            self._param_ends.append(off)
        self.numel = off
        self.bn_offsets = []
        boff = 0
        for b in self.bn_bufs:
            self.bn_offsets.append(boff)
            boff += b.numel()
        self.bn_numel = boff
        self.device = self.params[0].device if self.params else torch.device("cpu")
        self._gpu_stage: Optional[torch.Tensor] = None

    # --- training-thread ops (touch live GPU tensors) ---
    def snapshot_params_to(self, flat_cpu: torch.Tensor) -> None:
        for p, off in zip(self.params, self.offsets):
            flat_cpu[off : off + p.numel()].copy_(
                p.detach().reshape(-1), non_blocking=True
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def add_params_from(self, flat_cpu: torch.Tensor) -> None:
        """θ += flat (one H2D then per-param add_; preserves memory format)."""
        with torch.no_grad():
            if self.device.type == "cuda":
                if self._gpu_stage is None or self._gpu_stage.numel() < self.numel:
                    self._gpu_stage = torch.empty(
                        self.numel, dtype=torch.float32, device=self.device
                    )
                stage = self._gpu_stage[: self.numel]
                stage.copy_(flat_cpu, non_blocking=True)
                src = stage
            else:
                src = flat_cpu
            for p, off in zip(self.params, self.offsets):
                p.add_(src[off : off + p.numel()].view(p.shape))
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

    def add_params_slice(self, flat_cpu: torch.Tensor, lo: int, hi: int) -> None:
        """θ[lo:hi] += flat[lo:hi], staging and updating only overlapping tensors."""
        if lo < 0 or hi < lo or hi > self.numel:
            raise ValueError(f"slice [{lo}, {hi}) out of bounds for numel={self.numel}")
        if flat_cpu.numel() != self.numel:
            raise ValueError(
                f"flat_cpu length {flat_cpu.numel()} != model numel {self.numel}"
            )
        span = hi - lo
        if span == 0:
            return
        start = bisect_right(self._param_ends, lo)
        with torch.no_grad():
            if self.device.type == "cuda":
                if self._gpu_stage is None or self._gpu_stage.numel() < span:
                    self._gpu_stage = torch.empty(
                        span, dtype=torch.float32, device=self.device
                    )
                stage = self._gpu_stage[:span]
                stage.copy_(flat_cpu[lo:hi], non_blocking=True)
                src = stage
            else:
                src = flat_cpu[lo:hi]
            for i in range(start, len(self.params)):
                off = self.offsets[i]
                if off >= hi:
                    break
                p = self.params[i]
                end = self._param_ends[i]
                ov_lo = max(off, lo)
                ov_hi = min(end, hi)
                if ov_lo >= ov_hi:
                    continue
                delta = src[ov_lo - lo : ov_hi - lo]
                if ov_lo == off and ov_hi == end:
                    p.add_(delta.view(p.shape))
                elif p.is_contiguous():
                    p.view(-1)[ov_lo - off : ov_hi - off].add_(delta)
                else:
                    buf = torch.zeros(end - off, dtype=src.dtype, device=p.device)
                    buf[ov_lo - off : ov_hi - off].copy_(delta)
                    p.add_(buf.view(p.shape))
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

    def set_params_from(self, flat_cpu: torch.Tensor) -> None:
        with torch.no_grad():
            for p, off in zip(self.params, self.offsets):
                p.copy_(flat_cpu[off : off + p.numel()].view(p.shape))

    def bn_vec(self) -> torch.Tensor:
        out = torch.empty(self.bn_numel, dtype=torch.float32)
        for b, off in zip(self.bn_bufs, self.bn_offsets):
            out[off : off + b.numel()].copy_(b.detach().reshape(-1))
        return out

    def set_bn_from(self, vec: torch.Tensor) -> None:
        with torch.no_grad():
            for b, off in zip(self.bn_bufs, self.bn_offsets):
                b.copy_(vec[off : off + b.numel()].view(b.shape).to(b.device))

    def bn_var_mask(self) -> torch.Tensor:
        m = torch.zeros(self.bn_numel, dtype=torch.bool)
        for k, b, off in zip(self.bn_keys, self.bn_bufs, self.bn_offsets):
            if k.endswith("running_var"):
                m[off : off + b.numel()] = True
        return m


def merge_bn_pooled(
    bn_vecs: List[torch.Tensor],
    weights: List[float],
    mean_mask: torch.Tensor,
    var_mask: torch.Tensor,
) -> torch.Tensor:
    """Pooled-moment merge: m̄=Σwᵢmᵢ ; v̄=Σwᵢ(vᵢ+mᵢ²)−m̄², clamped ≥1e-10."""
    if not bn_vecs:
        raise ValueError("merge_bn_pooled requires at least one BN vector")
    ref_shape = bn_vecs[0].shape
    for idx_v, vec in enumerate(bn_vecs):
        if vec.shape != ref_shape:
            raise ValueError(
                f"merge_bn_pooled: vector {idx_v} shape {tuple(vec.shape)} != {tuple(ref_shape)}"
            )
        if not torch.isfinite(vec).all():
            raise FloatingPointError(f"non-finite BN statistics in vector {idx_v}")
    W = sum(weights)
    if (
        not weights
        or len(weights) != len(bn_vecs)
        or not math.isfinite(W)
        or W <= 0
        or any(not math.isfinite(w) or w < 0 for w in weights)
    ):
        weights = [1.0 / len(bn_vecs)] * len(bn_vecs)
    else:
        weights = [w / W for w in weights]
    mbar = torch.zeros(int(mean_mask.sum()))
    second = torch.zeros_like(mbar)
    for vec, w in zip(bn_vecs, weights):
        m = vec[mean_mask]
        v = vec[var_mask]
        mbar += w * m
        second += w * (v + m * m)
    vbar = (second - mbar * mbar).clamp_min_(1e-10)
    if not (torch.isfinite(mbar).all() and torch.isfinite(vbar).all()):
        raise FloatingPointError("non-finite merged BN statistics")
    out = torch.empty_like(bn_vecs[0])
    out[mean_mask] = mbar
    out[var_mask] = vbar
    return out


def f32_from(buf: "bytes | bytearray") -> torch.Tensor:
    """Decode a float32 byte payload; empty-safe.

    ``torch.frombuffer`` raises on zero-length buffers, but a model with no
    BatchNorm layers (any pure transformer) legitimately produces an empty
    BN vector - the wire still carries the (empty) frame.
    """
    if not buf:
        return torch.empty(0, dtype=torch.float32)
    return torch.frombuffer(bytearray(buf), dtype=torch.float32)


def anchor_hash16(params_flat: torch.Tensor, bn_flat: torch.Tensor) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(params_flat.numpy().tobytes())
    h.update(bn_flat.numpy().tobytes())
    return h.digest()


def apply_round_to_anchor(
    anchor: torch.Tensor,
    payload: bytes,
    kind: str,
    lo: int = 0,
    hi: Optional[int] = None,
) -> torch.Tensor:
    """THE shared anchor mutation: identical bytes -> identical CPU fp32 ops on
    every node (leader included). Returns the dequantized update vector.
    [lo, hi) selects the shard slice for streaming partial sync; the default
    is the full vector."""
    hi = anchor.numel() if hi is None else hi
    upd = codec_decode(payload, hi - lo, kind)
    anchor[lo:hi].add_(upd)
    return upd


def shard_bounds(rnd: int, numel: int, shards: int) -> Tuple[int, int]:
    """Round r syncs shard (r-1) mod K of the flat param vector."""
    if isinstance(shards, bool) or shards < 1:
        raise ValueError(f"shards must be >= 1, got {shards!r}")
    if isinstance(numel, bool) or numel < 0:
        raise ValueError(f"numel must be >= 0, got {numel!r}")
    per = -(-numel // shards)
    s = (rnd - 1) % shards
    lo = min(numel, s * per)
    return lo, min(numel, lo + per)
