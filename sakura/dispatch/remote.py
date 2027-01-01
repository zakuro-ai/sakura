"""RemoteDispatcher — Python wrapper over sakura_wire.Dispatcher.

Talks to an *already-running* sakura-worker at a known quic:// URI with a
known self-signed cert.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import cloudpickle  # type: ignore[import-untyped]
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zak_core_rs import sakura_wire as _native

from sakura.dispatch import result_codec, signing
from sakura.dispatch.base import Dispatcher, Future, Result

HANDLER_EXEC_CLOUDPICKLED = 0x0001


class _WireFuture(Future):
    """Wraps a sakura_wire.Future and decodes the worker's result payload.

    `wire_result.aux` came back over the wire from the worker, i.e. from a
    network peer. It is an HMAC-signed envelope (see `sakura.dispatch.signing`)
    whose payload is, by default, in the typed result codec
    (`sakura.dispatch.result_codec`), which never unpickles. Only a payload
    tagged `PICKLE_MAGIC` (a return value the typed codec cannot represent) is
    unpickled, through `signing.safe_loads` (signature verified first), and
    only when `allow_pickle_results` is true; otherwise it is refused. The
    envelope must be a result bound to this call's request nonce, fresh and
    not seen before (replay protection, sakura#139).
    """

    def __init__(
        self,
        native_future: "_native.Future",
        *,
        request_nonce: bytes,
        hmac_key: Optional[bytes] = None,
        allow_pickle_results: bool = True,
    ):
        self._fut = native_future
        self._request_nonce = request_nonce
        self._hmac_key = hmac_key
        self._allow_pickle_results = allow_pickle_results
        self._outcome: Optional[Result] = None
        self._error: Optional[Exception] = None

    def result(self, timeout: Optional[float] = None) -> Result:
        # The result envelope is single-use (replay cache), so decode it once
        # and hand the same outcome (value or error) to later calls.
        if self._outcome is None and self._error is None:
            wire_result = self._fut.result(timeout=timeout)
            try:
                self._outcome = self._decode(wire_result)
            except Exception as exc:
                self._error = exc
        if self._error is not None:
            raise self._error
        assert self._outcome is not None
        return self._outcome

    def _decode(self, wire_result: Any) -> Result:
        # Bound to this call's request nonce: a result captured from another
        # call (or replayed) is refused (sakura#139).
        verified = signing.verify_envelope(
            wire_result.aux,
            key=self._hmac_key,
            kind=signing.KIND_RESULT,
            bound_to=self._request_nonce,
        )
        payload = verified.payload
        magic = payload[: len(result_codec.TYPED_MAGIC)]
        if magic == result_codec.TYPED_MAGIC:
            # Raises RemoteExecutionError if the callable raised on the worker.
            value = result_codec.decode(payload)
        elif magic == result_codec.PICKLE_MAGIC:
            if not self._allow_pickle_results:
                raise result_codec.ResultCodecError(
                    "worker returned a cloudpickled result but this dispatcher was "
                    "built with allow_pickle_results=False; return a value the typed "
                    "result codec supports (see sakura.dispatch.result_codec)"
                )
            value = signing.safe_loads(verified, prefix=result_codec.PICKLE_MAGIC)
        else:
            raise result_codec.ResultCodecError(
                "unknown result format from worker (worker and dispatcher must run "
                "the same sakura version)"
            )
        return Result(value=value, elapsed_us=wire_result.elapsed_us)

    def done(self) -> bool:
        return bool(self._fut.done())

    def cancel(self) -> bool:
        return bool(self._fut.cancel())


_WIRE_DTYPES: dict[np.dtype[Any], int] = {
    np.dtype(np.float32): 0,
    np.dtype(np.float16): 1,
    np.dtype(np.int64): 10,
    np.dtype(np.int32): 11,
    np.dtype(np.uint8): 12,
    np.dtype(np.bool_): 13,
}
_U32_MAX = 0xFFFF_FFFF


def _wire_dtype_id(arr: np.ndarray[Any, np.dtype[Any]]) -> Optional[int]:
    """Wire dtype ID for a plain, native-endian numpy array, or None if it
    cannot be represented losslessly in sakura-wire's tensor codec."""
    if type(arr) is not np.ndarray or not arr.dtype.isnative:
        return None
    dtype_id = _WIRE_DTYPES.get(arr.dtype)
    if dtype_id is None:
        return None
    if any(int(d) < 0 or int(d) > _U32_MAX for d in arr.shape):
        return None
    return dtype_id


def _array_to_tensor_dict(arr: np.ndarray[Any, np.dtype[Any]]) -> dict[str, Any]:
    """Pack a numpy array into the tensor-dict shape sakura-wire expects.

    Raises ``ValueError`` for dtypes or shapes the wire tensor codec does not
    support natively instead of silently downgrading them to ``uint8``.
    """
    dtype_id = _wire_dtype_id(arr)
    if dtype_id is None:
        raise ValueError(
            f"unsupported wire tensor array (dtype={arr.dtype!r}, shape={arr.shape!r}); "
            "supported native dtypes: float32, float16, int64, int32, uint8, bool"
        )
    return {
        "shape": [int(d) for d in arr.shape],
        "dtype_id": dtype_id,
        "device_id": 0,  # CPU
        "data": arr.tobytes(order="C"),
    }


class RemoteDispatcher(Dispatcher):
    """Connect to a running sakura-worker at `uri` (quic://host:port)."""

    def __init__(
        self,
        *,
        uri: str,
        cert_der: bytes,
        server_name: str = "localhost",
        hmac_key: Optional[bytes] = None,
        allow_pickle_results: bool = True,
        flow_control: Optional["_native.FlowControl"] = None,
    ):
        """`flow_control` is an optional `sakura.wire.FlowControl` sizing this
        client's QUIC windows (SAK-0010); None keeps quinn's defaults. Windows
        are per endpoint: configure the worker too (`sakura-worker --rtt-ms
        --bandwidth-bytes-per-s`)."""
        if not uri.startswith("quic://"):
            raise ValueError(f"RemoteDispatcher requires quic:// URI, got: {uri}")
        self._uri = uri
        # HMAC key shared with the worker at the other end of `uri`, used to
        # sign/verify aux payloads before cloudpickle ever touches them. If
        # None, falls back to the SAKURA_WIRE_HMAC_KEY env var at call time
        # (see sakura.dispatch.signing).
        self._hmac_key = hmac_key
        # Results arrive in the typed (non-pickle) codec. A value it cannot
        # represent comes back as signed cloudpickle; False refuses those, so
        # this process never unpickles anything a worker sends (SAK-0016).
        self._allow_pickle_results = allow_pickle_results
        # Lazy import: native wire loads on first dispatcher construction so
        # `import sakura` works without the compiled extension installed.
        from sakura.wire._native import load_native

        _native = load_native()
        tls = _native.TlsConfig(cert_der, server_name)
        self._dispatcher = _native.Dispatcher(uri, tls, flow_control=flow_control)

    def submit(
        self,
        callable: Callable[..., Any],
        *args: Any,
        timeout_ms: Optional[int] = None,
        **kwargs: Any,
    ) -> Future:
        """Cloudpickle the callable + non-tensor args; ship wire-supported
        numpy arrays as raw tensor bytes while preserving exact dtype, 0-D
        shape, and original positional argument order."""
        tensor_args: list[np.ndarray[Any, np.dtype[Any]]] = []
        non_tensor_args: list[Any] = []
        arg_order: list[bool] = []
        for a in args:
            if isinstance(a, np.ndarray) and _wire_dtype_id(a) is not None:
                tensor_args.append(a)
                arg_order.append(True)
            else:
                non_tensor_args.append(a)
                arg_order.append(False)
        spec = {
            "fn": callable,
            "args": tuple(non_tensor_args),
            "kwargs": kwargs,
            "arg_order": tuple(arg_order),
        }
        aux = signing.sign(cloudpickle.dumps(spec), key=self._hmac_key)
        tensor_dicts = [_array_to_tensor_dict(a) for a in tensor_args]
        native_fut = self._dispatcher.submit(
            HANDLER_EXEC_CLOUDPICKLED, tensor_dicts, aux, timeout_ms
        )
        return _WireFuture(
            native_fut,
            request_nonce=signing.nonce_of(aux),
            hmac_key=self._hmac_key,
            allow_pickle_results=self._allow_pickle_results,
        )

    def shutdown(self, *, timeout_s: float = 30.0) -> None:
        # The native Dispatcher manages its own connection lifecycle.
        pass

    def stats(self) -> dict[str, Any]:
        return {"kind": "remote", "uri": self._uri}


__all__ = ["RemoteDispatcher"]
