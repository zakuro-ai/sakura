"""RemoteDispatcher: connects to an existing sakura-worker via quic://."""
from __future__ import annotations

import sys

import pytest

from sakura.wire._native import load_native

try:
    sakura_wire = load_native()
except ImportError:
    pytest.skip("zak-core-rs>=0.5.0 (sakura_wire) not installed", allow_module_level=True)

from sakura.dispatch.remote import RemoteDispatcher
from sakura.dispatch.spawn import spawn_worker


def _square(x):
    return int(x.sum()) ** 2


def test_remote_dispatcher_round_trips_a_callable():
    """Spin up a worker via the supervisor, point a RemoteDispatcher at it, run a callable."""
    import numpy as np

    from sakura.dispatch.signing import KEY_ENV_VAR

    hmac_key = b"\x01" * 32
    sup = sakura_wire.WorkerSupervisor(shutdown_timeout_s=5.0)
    try:
        uri, cert = spawn_worker(
            sup,
            cmd=[sys.executable, "-m", "sakura.worker", "--listen", "quic://127.0.0.1:0"],
            env={KEY_ENV_VAR: hmac_key.hex()},
        )
        d = RemoteDispatcher(uri=uri, cert_der=cert, server_name="localhost", hmac_key=hmac_key)
        try:
            fut = d.submit(_square, np.array([1, 2, 3, 4], dtype=np.int64))
            result = fut.result(timeout=5.0)
            assert result.value == (1 + 2 + 3 + 4) ** 2
        finally:
            d.shutdown()
    finally:
        sup.shutdown()


def test_remote_dispatcher_rejects_non_quic_uri():
    with pytest.raises(ValueError, match="quic://"):
        RemoteDispatcher(uri="http://localhost:8080", cert_der=b"", server_name="localhost")


def _raise_value_error(x):
    raise ValueError(f"bad input {int(x.sum())}")


class _Opaque:
    def __init__(self, v):
        self.v = v


def _make_opaque():
    return _Opaque(3)


def test_remote_dispatcher_typed_results_errors_and_pickle_opt_out():
    """SAK-0016 end to end over the real QUIC worker: typed results decode,
    a raised exception comes back as RemoteExecutionError (instead of the
    connection dropping), and allow_pickle_results=False refuses the signed
    cloudpickle fallback while the default accepts it."""
    import numpy as np

    from sakura.dispatch.result_codec import RemoteExecutionError, ResultCodecError
    from sakura.dispatch.signing import KEY_ENV_VAR

    hmac_key = b"\x02" * 32
    sup = sakura_wire.WorkerSupervisor(shutdown_timeout_s=5.0)
    try:
        uri, cert = spawn_worker(
            sup,
            cmd=[sys.executable, "-m", "sakura.worker", "--listen", "quic://127.0.0.1:0"],
            env={KEY_ENV_VAR: hmac_key.hex()},
        )
        strict = RemoteDispatcher(uri=uri, cert_der=cert, hmac_key=hmac_key,
                                  allow_pickle_results=False)
        arr = np.array([1.0, 2.0], dtype=np.float32)
        value = strict.submit(lambda a: {"sum": float(a.sum()), "x2": a * 2}, arr).result(timeout=5.0).value
        assert value["sum"] == 3.0
        np.testing.assert_array_equal(value["x2"], arr * 2)

        with pytest.raises(RemoteExecutionError, match="ValueError: bad input 3"):
            strict.submit(_raise_value_error, arr).result(timeout=5.0)

        with pytest.raises(ResultCodecError, match="allow_pickle_results=False"):
            strict.submit(_make_opaque).result(timeout=5.0)

        lenient = RemoteDispatcher(uri=uri, cert_der=cert, hmac_key=hmac_key)
        assert lenient.submit(_make_opaque).result(timeout=5.0).value.v == 3
    finally:
        sup.shutdown()


def _describe_args(*args):
    out = []
    for a in args:
        if hasattr(a, "dtype") and hasattr(a, "shape"):
            out.append(("ndarray", str(a.dtype), tuple(a.shape), a.tolist()))
        else:
            out.append(("scalar", type(a).__name__, a))
    return out


def test_remote_dispatcher_preserves_dtypes_zero_d_and_positional_arg_order():
    """Verify float64/int8/big-endian arrays are not silently mangled to uint8,
    0-D scalar arrays keep shape=(), and mixed (scalar, array, ...) args keep
    their exact positional order across the real QUIC wire."""
    import numpy as np

    from sakura.dispatch.remote import _array_to_tensor_dict
    from sakura.dispatch.signing import KEY_ENV_VAR

    # Direct packing refuses unsupported wire dtypes instead of silently falling back to U8.
    for bad in (np.array([1.0, 2.0], dtype=np.float64), np.array([-1, 2], dtype=np.int8), np.array([1.0], dtype=">f4")):
        with pytest.raises(ValueError, match="unsupported wire tensor"):
            _array_to_tensor_dict(bad)

    hmac_key = b"\x03" * 32
    sup = sakura_wire.WorkerSupervisor(shutdown_timeout_s=5.0)
    try:
        uri, cert = spawn_worker(
            sup,
            cmd=[sys.executable, "-m", "sakura.worker", "--listen", "quic://127.0.0.1:0"],
            env={KEY_ENV_VAR: hmac_key.hex()},
        )
        d = RemoteDispatcher(uri=uri, cert_der=cert, hmac_key=hmac_key, allow_pickle_results=False)
        arr_f32 = np.array([[1.5, 2.5]], dtype=np.float32)
        arr_f64 = np.array([1e-12, 3.141592653589793], dtype=np.float64)
        arr_i8 = np.array([-128, -1, 127], dtype=np.int8)
        arr_0d = np.array(7.25, dtype=np.float32)
        arr_be = np.array([1.0, 2.0], dtype=">f4")

        got = d.submit(_describe_args, "lead", arr_f32, 42, arr_f64, arr_0d, arr_i8, arr_be, "tail").result(timeout=5.0).value
        assert got == [
            ("scalar", "str", "lead"),
            ("ndarray", "float32", (1, 2), [[1.5, 2.5]]),
            ("scalar", "int", 42),
            ("ndarray", "float64", (2,), [1e-12, 3.141592653589793]),
            ("ndarray", "float32", (), 7.25),
            ("ndarray", "int8", (3,), [-128, -1, 127]),
            ("ndarray", ">f4", (2,), [1.0, 2.0]),
            ("scalar", "str", "tail"),
        ]
    finally:
        sup.shutdown()
