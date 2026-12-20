# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT

"""Validated host arrays and exact-length Python bytes."""

import builtins
import gc
import zlib

import numpy as np
import pytest

from cuda_zlib import (CodecError, compress_zlib, compress_zlib_bytes,
                       compress_zlib_host, decompress_zlib_bytes, decompress_zlib_host)


@pytest.fixture(scope="module")
def cuda_device():
    jax = pytest.importorskip("jax")
    try:
        devices = jax.local_devices(backend="gpu")
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not devices or "cuda" not in devices[0].client.platform_version.lower():
        pytest.skip("JAX CUDA backend unavailable")
    return devices[0]


@pytest.fixture
def forbid_cpu_inflation(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("CUDA host decoding attempted CPU zlib inflation")

    monkeypatch.setattr(zlib, "decompress", forbidden)
    monkeypatch.setattr(zlib, "decompressobj", forbidden)


def _raw(size):
    block = bytes(range(251))
    return (block * ((size + len(block) - 1) // len(block)))[:size]


def _input(payload, resident, device):
    if resident:
        import jax
        return jax.device_put(np.frombuffer(payload, dtype=np.uint8), device)
    return payload


@pytest.mark.parametrize("resident", [False, True], ids=["bytes", "resident"])
@pytest.mark.parametrize("size,chunk", [(0, 32768), (513, 256), (1048576, 65535)])
def test_host_encoding_matches_exact_device_stream(cuda_device, monkeypatch, resident, size, chunk):
    raw = _raw(size)
    data = _input(raw, resident, cuda_device)
    expected = np.asarray(compress_zlib(data, cuda_device, chunk_bytes=chunk))
    for name in ("compress", "compressobj"):
        monkeypatch.setattr(zlib, name, lambda *a, **kw: pytest.fail("CPU compression"))
    stream = compress_zlib_bytes(data, cuda_device, chunk_bytes=chunk)
    assert type(stream) is bytes and stream == expected.tobytes()
    result = compress_zlib_host(data, cuda_device, chunk_bytes=chunk)
    assert isinstance(result, np.ndarray) and result.dtype == np.uint8
    assert result.flags.c_contiguous and not result.flags.writeable
    np.testing.assert_array_equal(result, expected)
    view = memoryview(result)
    del result
    gc.collect()
    assert zlib.decompress(compress_zlib_host(b"another stream", cuda_device)) == b"another stream"
    assert view.readonly and view == memoryview(expected)
    assert zlib.decompress(view) == raw


@pytest.mark.parametrize("encode", [compress_zlib_host, compress_zlib_bytes])
def test_host_encoding_rejects_invalid_inputs(encode):
    with pytest.raises(ValueError, match="chunk_bytes"):
        encode(b"", chunk_bytes=255)
    with pytest.raises(TypeError, match="bytes"):
        encode("text")


@pytest.mark.parametrize("resident", [False, True], ids=["bytes", "resident"])
@pytest.mark.parametrize("size", [0, 1, 65536, 65537])
def test_bytes_encoding_with_chunk_index(cuda_device, size, resident):
    raw = np.random.default_rng(29).bytes(size)
    stream = compress_zlib_bytes(raw, cuda_device, chunk_bytes=4096)
    data = _input(raw, resident, cuda_device)
    encoded, index = compress_zlib_bytes(data, cuda_device, chunk_bytes=4096, return_index=True)
    expected, offsets = compress_zlib(raw, cuda_device, chunk_bytes=4096, return_index=True)
    assert type(encoded) is bytes and stream == encoded == np.asarray(expected).tobytes()
    assert index.devices() == {cuda_device}
    assert index.dtype == np.uint32 and index.is_ready()
    np.testing.assert_array_equal(index, offsets)
    assert zlib.decompress(stream) == raw
    assert decompress_zlib_bytes(stream, size, cuda_device, index=index) == raw


def test_native_index_outlives_workspace(cuda_device, monkeypatch):
    from cuda_zlib import _codec, _ffi, trim_workspace_pool, workspace_pool_stats

    if _ffi.bytes_indexed_encoder(cuda_device) is None:
        pytest.skip("CPython development headers unavailable")
    raw = np.random.default_rng(31).bytes(16 << 20) + _raw((16 << 20) + 1)
    expected, offsets = compress_zlib(raw, cuda_device, return_index=True)
    monkeypatch.setattr(_codec, "compress_zlib_padded",
                        lambda *a, **kw: pytest.fail("indexed bytes used JAX encoding"))
    stream, index = compress_zlib_bytes(raw, cuda_device, return_index=True)
    assert workspace_pool_stats(cuda_device)["used_bytes"] == 0
    other, other_index = compress_zlib_bytes(raw[::-1], cuda_device, return_index=True)
    trim_workspace_pool(cuda_device)
    assert stream == np.asarray(expected).tobytes()
    np.testing.assert_array_equal(index, offsets)
    assert decompress_zlib_bytes(stream, len(raw), cuda_device, index=index) == raw
    assert decompress_zlib_bytes(other, len(raw), cuda_device, index=other_index) == raw[::-1]


def test_native_index_requires_writable_exact_buffer(cuda_device):
    from cuda_zlib import _ffi

    encode = _ffi.bytes_indexed_encoder(cuda_device)
    if encode is None:
        pytest.skip("CPython development headers unavailable")
    ordinal = int(cuda_device.local_hardware_id)
    for n in (11, 13):
        scratch = bytearray(n)
        with pytest.raises(ValueError, match="chunk index extent"):
            encode(ordinal, b"test", 256, scratch)
        scratch.extend(b"x")  # The buffer export must have been released.
    with pytest.raises(BufferError):
        encode(ordinal, b"test", 256, bytes(12))
    with pytest.raises(BufferError):
        encode(ordinal, b"test", 256, memoryview(bytearray(24))[::2])


def test_bytes_encoding_without_python_headers(cuda_device, monkeypatch):
    from cuda_zlib import _ffi

    monkeypatch.setattr(_ffi, "bytes_encoder", lambda device: None)
    monkeypatch.setattr(_ffi, "bytes_indexed_encoder", lambda device: None)
    monkeypatch.setattr(_ffi, "bytes_download", lambda device: None)
    raw = _raw(65537)
    stream = compress_zlib_bytes(raw, cuda_device)
    assert type(stream) is bytes
    assert stream == np.asarray(compress_zlib(raw, cuda_device)).tobytes()
    indexed, offsets = compress_zlib_bytes(raw, cuda_device, return_index=True)
    assert indexed == stream
    assert decompress_zlib_bytes(indexed, len(raw), cuda_device, index=offsets) == raw


def test_bytes_encoding_status_and_bounds(monkeypatch):
    from types import SimpleNamespace
    from cuda_zlib import _codec, _ffi

    with pytest.raises(TypeError, match="return_index"):
        compress_zlib_bytes(b"", return_index=1)
    monkeypatch.setattr(_codec, "_select_device", lambda d: SimpleNamespace(local_hardware_id=0))
    monkeypatch.setattr(_ffi, "bytes_encoder", lambda d: lambda *args: 22)
    monkeypatch.setattr(_ffi, "bytes_indexed_encoder", lambda d: lambda *args: 22)
    with pytest.raises(CodecError, match="CUDA compression"):
        compress_zlib_bytes(b"test")
    with pytest.raises(CodecError, match="CUDA compression"):
        compress_zlib_bytes(b"test", return_index=True)
    monkeypatch.setattr(_ffi, "bytes_encoder", lambda d: None)
    for length in (0, 7, 12):
        metadata = np.array([length, 0], dtype=np.uint32)
        monkeypatch.setattr(_codec, "compress_zlib_padded",
                            lambda *a, **kw: (np.empty(11, np.uint8), metadata))
        with pytest.raises(CodecError, match="invalid stream length"):
            compress_zlib_bytes(b"")


@pytest.mark.parametrize("size,chunk", [
    ((32 << 20) - 1, 32768), (32 << 20, 32768), ((32 << 20) + 1, 32768),
    ((26 << 20) + 17, 3137), ((16 << 20) + 257, 16384),
])
def test_bytes_encoding_across_upload_ranges(cuda_device, size, chunk):
    from cuda_zlib import _ffi, workspace_pool_stats

    # Mix stored and compressed chunks across the boundaries, including a
    # final grid containing only a single byte and a non-aligned chunk size.
    raw = np.random.default_rng(30).bytes(size // 2) + _raw(size - size // 2)
    workspace_pool_stats(cuda_device, reset_peak=True)
    stream = compress_zlib_bytes(raw, cuda_device, chunk_bytes=chunk)
    stats = workspace_pool_stats(cuda_device)
    assert stats["used_bytes"] == 0
    if _ffi.bytes_encoder(cuda_device) is not None and size >= 32 << 20:
        # Full-size token storage alone would add four bytes per input byte.
        assert 0 < stats["peak_used_bytes"] < 6 * size
    expected = compress_zlib(raw, cuda_device, chunk_bytes=chunk)
    assert stream == np.asarray(expected).tobytes()
    assert zlib.decompress(stream) == raw


@pytest.mark.parametrize("size", [12 << 20, 32 << 20])
def test_bytes_encoding_concurrent_transfers(cuda_device, size):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from cuda_zlib import trim_workspace_pool, workspace_pool_stats

    # Incompressible data exercises both staging directions and a partial tail.
    rng = np.random.default_rng(29)
    raws = [rng.bytes(size + i) for i in (0, 17)]
    first = compress_zlib_bytes(raws[0], cuda_device)
    gate = Barrier(3)

    def encode(raw):
        gate.wait(timeout=30)
        return compress_zlib_bytes(raw, cuda_device)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(encode, raw) for raw in raws]
        gate.wait(timeout=30)
        trim_workspace_pool(cuda_device)
        for future, raw in zip(results, raws):
            assert zlib.decompress(future.result()) == raw
    assert workspace_pool_stats(cuda_device)["used_bytes"] == 0
    trim_workspace_pool(cuda_device)
    assert first == results[0].result()


def test_concurrent_indexed_bytes_with_trim(cuda_device):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from cuda_zlib import _ffi, trim_workspace_pool, workspace_pool_stats

    if not _ffi.bytes_indexed_encoder(cuda_device) or not _ffi.bytes_decoder(cuda_device):
        pytest.skip("native bytes transfers require CPython headers")

    # Mix stored and compressed chunks so both directions use staging and
    # the indexed decoder can start downloading before the last range.
    rng = np.random.default_rng(32)
    raws = [rng.bytes(16 << 20) + bytes((16 << 20) + i) for i in range(8)]
    gate = Barrier(len(raws) + 1, timeout=30)

    def round_trip(raw):
        gate.wait()
        stream, index = compress_zlib_bytes(raw, cuda_device, return_index=True)
        gate.wait()
        return decompress_zlib_bytes(stream, len(raw), cuda_device, index=index)

    trim_workspace_pool(cuda_device)
    with ThreadPoolExecutor(max_workers=len(raws)) as pool:
        futures = [pool.submit(round_trip, raw) for raw in raws]
        for _ in range(2):
            gate.wait()
            trim_workspace_pool(cuda_device)
        for future, raw in zip(futures, raws):
            assert future.result() == raw
    assert workspace_pool_stats(cuda_device)["used_bytes"] == 0
    trim_workspace_pool(cuda_device)


def test_host_encoding_checks_status_before_download(monkeypatch):
    from cuda_zlib import _codec

    def failed(*args, **kwargs):
        return None, np.array([0, 1], dtype=np.uint32)

    monkeypatch.setattr(_codec, "compress_zlib_padded", failed)
    with pytest.raises(CodecError, match="CUDA compression"):
        compress_zlib_host(b"test")


@pytest.mark.parametrize("payload,expected,error", [
    (b"", 0, CodecError),
    (b"\x78\x00" + b"\x00" * 8, 0, CodecError),
    (b"", -1, ValueError),
    (b"", True, ValueError),
])
def test_host_rejects_invalid_input_before_loading_jax(
    monkeypatch, payload, expected, error,
):
    actual_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] == "jax":
            pytest.fail("invalid host input loaded the optional GPU backend")
        return actual_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(error):
        decompress_zlib_host(payload, expected)


@pytest.mark.parametrize("resident", [False, True], ids=["bytes", "resident"])
@pytest.mark.parametrize("size", [0, 65537, 1048576])
def test_host_array_is_completed_readonly_and_byte_exact(
    cuda_device, forbid_cpu_inflation, resident, size,
):
    raw = _raw(size)
    payload = _input(zlib.compress(raw), resident, cuda_device)
    result = decompress_zlib_host(payload, size, cuda_device)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.uint8
    assert result.shape == (size,)
    assert result.flags.c_contiguous
    assert not result.flags.writeable
    assert memoryview(result).readonly
    assert memoryview(result) == memoryview(raw)


@pytest.mark.parametrize("resident", [False, True], ids=["bytes", "resident"])
@pytest.mark.parametrize("change", ["block-type", "truncated", "checksum",
                                   "short-output", "long-output"])
def test_host_decode_rejects_corruption_and_wrong_extent_then_recovers(
    cuda_device, forbid_cpu_inflation, resident, change,
):
    raw = _raw(65537)
    valid = zlib.compress(raw)
    payload, expected = valid, len(raw)
    if change == "block-type":
        payload = valid[:2] + bytes(((valid[2] & ~6) | 6,)) + valid[3:]
    elif change == "truncated":
        payload = valid[:-6] + valid[-4:]
    elif change == "checksum":
        payload = valid[:-1] + bytes((valid[-1] ^ 1,))
    elif change == "short-output":
        expected -= 1
    else:
        expected += 1
    match = "Adler32 mismatch" if change == "checksum" else None
    with pytest.raises(CodecError, match=match):
        decompress_zlib_host(_input(payload, resident, cuda_device), expected,
                             cuda_device)
    recovered = decompress_zlib_host(_input(valid, resident, cuda_device),
                                     len(raw), cuda_device)
    assert memoryview(recovered) == memoryview(raw)


def test_host_memoryview_survives_gc_and_subsequent_decode(
    cuda_device, forbid_cpu_inflation,
):
    raw = _raw(1048576)
    result = decompress_zlib_host(zlib.compress(raw), len(raw), cuda_device)
    view = memoryview(result)
    del result
    gc.collect()
    second_raw = b"different output and extent" * 4096
    second = decompress_zlib_host(zlib.compress(second_raw), len(second_raw),
                                 cuda_device)
    assert memoryview(second) == memoryview(second_raw)
    del second
    gc.collect()
    assert view.readonly
    assert view == memoryview(raw)


@pytest.mark.parametrize("size", [0, 1, 257, 1 << 20, (4 << 20) + 17])
@pytest.mark.parametrize("resident", [False, True])
def test_python_bytes(cuda_device, forbid_cpu_inflation, size, resident):
    raw = _raw(size)
    stream = _input(zlib.compress(raw), resident, cuda_device)
    result = decompress_zlib_bytes(stream, size, cuda_device)
    assert type(result) is bytes and result == raw
    other = bytes([143]) * size
    assert decompress_zlib_bytes(zlib.compress(other), size, cuda_device) == other
    assert result == raw


def test_bytes_download_fallback_and_checksum(cuda_device, monkeypatch):
    from cuda_zlib import _ffi
    raw = _raw(65537)
    stream = zlib.compress(raw)
    invalid = stream[:-1] + bytes([stream[-1] ^ 1])
    with pytest.raises(CodecError, match="Adler32 mismatch"):
        decompress_zlib_bytes(invalid, len(raw), cuda_device)
    monkeypatch.setattr(_ffi, "bytes_decoder", lambda device: None)
    assert decompress_zlib_bytes(stream, len(raw), cuda_device) == raw
    monkeypatch.setattr(_ffi, "bytes_download", lambda device: None)
    assert decompress_zlib_bytes(stream, len(raw), cuda_device) == raw


@pytest.mark.parametrize("size", [(12 << 20) - 1, 12 << 20, (13 << 20) + 7])
def test_bytes_upload_boundaries(cuda_device, forbid_cpu_inflation, size):
    # Stored zlib blocks have a five-byte header per block. Build the exact
    # requested compressed size on both sides of the upload threshold.
    from test_decode import _stored, _wrap
    from cuda_zlib import trim_workspace_pool, workspace_pool_stats

    blocks, tail = divmod(size - 6, 65540)
    assert tail > 5
    raw = _raw(65535 * blocks + tail - 5)
    body = b"".join(_stored(raw[i:i + 65535], final=i + 65535 >= len(raw))
                    for i in range(0, len(raw), 65535))
    stream = _wrap(body, raw)
    assert len(stream) == size
    assert decompress_zlib_bytes(stream, len(raw), cuda_device) == raw
    damaged = stream[:-1] + bytes([stream[-1] ^ 1])
    with pytest.raises(CodecError, match="Adler32 mismatch"):
        decompress_zlib_bytes(damaged, len(raw), cuda_device)
    assert workspace_pool_stats(cuda_device)["used_bytes"] == 0
    trim_workspace_pool(cuda_device)
    assert decompress_zlib_bytes(stream, len(raw), cuda_device) == raw


@pytest.mark.parametrize("tail", [-1, 0, 1])
@pytest.mark.parametrize("resident", [False, True])
def test_bytes_download_last_slot(cuda_device, forbid_cpu_inflation, tail, resident):
    # Fourteen full groups of five 480 KiB copies, or a partial slot on
    # either side. Both native and JAX-backed decodes use this download.
    raw = _raw(70 * (480 << 10) + tail)
    stream = _input(zlib.compress(raw, 0), resident, cuda_device)
    result = decompress_zlib_bytes(stream, len(raw), cuda_device)
    assert type(result) is bytes and result == raw


def test_large_bytes_reuse_and_trim(cuda_device, forbid_cpu_inflation):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from cuda_zlib import trim_workspace_pool

    # Different data in each 1 MiB span and a final partial span.
    size = (32 << 20) + 17
    original = _raw(size)
    raws = [original, original[::-1]]
    streams = [zlib.compress(raw, 0) for raw in raws]
    first = decompress_zlib_bytes(streams[0], size, cuda_device)
    gate = Barrier(3)

    def decode(i):
        gate.wait(timeout=30)
        return decompress_zlib_bytes(streams[i], size, cuda_device)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(decode, i) for i in range(2)]
        gate.wait(timeout=30)
        trim_workspace_pool(cuda_device)
        for future, raw in zip(results, raws):
            result = future.result()
            assert type(result) is bytes and result == raw

    trim_workspace_pool(cuda_device)
    assert decompress_zlib_bytes(streams[1], size, cuda_device) == raws[1]
    assert first == raws[0]


def test_bytes_threads_keep_output_alive(cuda_device):
    from concurrent.futures import ThreadPoolExecutor
    raws = [_raw(65537) + bytes([i]) for i in range(8)]

    def decode(raw):
        return decompress_zlib_bytes(zlib.compress(raw), len(raw), cuda_device)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(decode, raws)) == raws
