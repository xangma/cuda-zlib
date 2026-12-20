# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Checked independent chunks with device-resident metadata."""
import random
import zlib

import numpy as np
import pytest

import cuda_zlib as codec
from test_decode import _stored, _wrap, cuda_device
from test_regressions import _FIXED, _Writer, _literals, _match


def _put(values):
    import jax
    return jax.device_put(np.asarray(values, dtype=np.uint32), jax.devices("gpu")[0])


@pytest.mark.parametrize("size,chunk", [
    (0, 256), (1, 256), (256, 256), (257, 256), (1023, 257), (65535, 65535),
    (65536, 32768), (65537, 32768), (100000, 32767), (200003, 65535),
    (128 * 1023, 1023), (128 * 1023 + 1, 1023),
])
@pytest.mark.parametrize("kind", ["uniform", "stored", "counter", "float"])
def test_indexed_exact_roundtrip(cuda_device, size, chunk, kind):
    if kind == "uniform":
        data = b"$" * size
    elif kind == "stored":
        data = random.Random(size).randbytes(size)
    elif kind == "counter":
        data = np.arange((size + 3) // 4, dtype="<u4").tobytes()[:size]
    else:
        data = np.random.default_rng(size).normal(size=(size + 3) // 4).astype("<f4").tobytes()[:size]
    encoded, index = codec.compress_zlib(data, cuda_device, chunk_bytes=chunk, return_index=True)
    exact = np.asarray(encoded).tobytes()
    host, offsets = codec.compress_zlib_bytes(data, cuda_device, chunk_bytes=chunk,
                                             return_index=True)
    assert type(host) is bytes and host == exact
    np.testing.assert_array_equal(offsets, index)
    assert exact == np.asarray(codec.compress_zlib(data, cuda_device, chunk_bytes=chunk)).tobytes()
    assert zlib.decompress(exact) == data
    entries = np.asarray(index).tolist()
    assert entries[:3] == [len(exact), 0, chunk]
    assert len(entries) == 2 + max(1, (size + chunk - 1) // chunk)
    boundaries = [2, *entries[3:], len(exact) - 4]
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        assert start < end
        decoder = zlib.decompressobj(-15)
        assert decoder.decompress(exact[start:end]) == data[i * chunk:(i + 1) * chunk]
        assert decoder.eof == (i + 2 == len(boundaries))
    assert codec.decompress_zlib_bytes(exact, size, cuda_device, index=index) == data
    actual = codec.decompress_zlib(encoded, size, cuda_device, index=index)
    assert np.asarray(actual).tobytes() == data


def test_compiled_padded_with_mixed_blocks(cuda_device):
    import jax
    from cuda_zlib import jax as api
    device = jax.devices("gpu")[cuda_device]
    data = random.Random(89).randbytes(32768) + bytes(32768) + b"short final chunk"

    @jax.jit
    def roundtrip(raw):
        encoded, index = api.compress_zlib_padded(raw, device=device, return_index=True)
        output, status = api.decompress_zlib_checked(encoded, len(data), device=device, index=index)
        return index, output, status

    index, output, status = roundtrip(jax.device_put(np.frombuffer(data, np.uint8), device))
    assert np.asarray(index)[1] == 0
    assert np.asarray(status).tolist() == [0, 0]
    assert np.asarray(output).tobytes() == data


@pytest.mark.parametrize("field,value", [
    (0, 0), (0, 7), (0, 0xffffffff), (1, 1), (2, 0), (2, 65536), (2, 256),
    (3, 0), (3, 1), (3, 2), (3, 3), (3, 0xffffffff), (4, 0), (4, 0xffffffff),
])
def test_bad_index(cuda_device, field, value):
    raw = b"check all offsets" * 5000
    encoded, index = codec.compress_zlib(raw, cuda_device, return_index=True)
    bad = np.asarray(index).copy()
    bad[field] = value
    _, status = codec.decompress_zlib_checked(encoded, len(raw), cuda_device, index=_put(bad))
    assert np.asarray(status)[0] != 0
    with pytest.raises(codec.CodecError):
        codec.decompress_zlib(encoded, len(raw), cuda_device, index=_put(bad))
    with pytest.raises(codec.CodecError):
        codec.decompress_zlib_bytes(np.asarray(encoded).tobytes(), len(raw), cuda_device,
                                    index=_put(bad))


def test_stored_mixed_and_wrapper_errors(cuda_device):
    raw = random.Random(88).randbytes(32768) + bytes(65536)
    encoded, index = codec.compress_zlib(raw, cuda_device, return_index=True)
    stream = np.asarray(encoded).tobytes()
    for pos in (0, 2, 3, 5, int(index[3]), int(index[4]) - 1, int(index[4]), -1):
        bad = bytearray(stream)
        bad[pos] ^= 1
        with pytest.raises(codec.CodecError):
            codec.decompress_zlib(bytes(bad), len(raw), cuda_device, index=index)
    for n in (0, len(raw) - 1, len(raw) + 1):
        with pytest.raises(codec.CodecError):
            codec.decompress_zlib(stream, n, cuda_device, index=index)
    assert np.asarray(codec.decompress_zlib(stream, len(raw), cuda_device, index=index)).tobytes() == raw


def test_only_zero_padding_is_accepted(cuda_device):
    raw = b"abcd" * 20000
    padded, index = codec.compress_zlib_padded(raw, cuda_device, return_index=True)
    assert len(padded) > int(index[0])
    assert codec.decompress_zlib_bytes(np.asarray(padded).tobytes(), len(raw),
                                       cuda_device, index=index) == raw
    changed = padded.at[-1].set(1)
    with pytest.raises(codec.CodecError):
        codec.decompress_zlib_bytes(np.asarray(changed).tobytes(), len(raw),
                                    cuda_device, index=index)
    _, status = codec.decompress_zlib_checked(changed, len(raw), cuda_device, index=index)
    assert int(status[0]) != 0


@pytest.mark.parametrize("ranges", [2, 3, 4])
def test_large_indexed_bytes_validates_each_range(cuda_device, ranges):
    # An odd chunk count and a partial tail. The zero-filled middle puts
    # several range boundaries inside a single upload on the four-way path.
    if ranges == 3:
        # A larger, nearly uncompressed stream uses wider grids.
        raw = np.arange(48 << 20, dtype="<u2").tobytes() + b"partial tail"
    else:
        size = ranges * (4 << 20)
        half = random.Random(18).randbytes(size) + bytes(size)
        raw = half + half[::-1] + b"partial tail"
    padded, index = codec.compress_zlib_padded(raw, cuda_device, return_index=True)
    offsets = np.asarray(index)
    stream = np.asarray(padded).tobytes()
    exact = stream[:int(offsets[0])]
    assert (12 << 20) < len(exact) < len(stream)
    assert zlib.decompress(exact) == raw
    assert codec.decompress_zlib_bytes(stream, len(raw), cuda_device, index=index) == raw

    step = (len(offsets) - 2) // ranges
    for i in range(1, ranges):
        split = 2 + i * step
        end = int(offsets[split])
        for field, value in ((split, 0), (split, 0xffffffff), (split - 1, end + 1),
                             (split + 1, end)):
            bad = offsets.copy()
            bad[field] = value
            with pytest.raises(codec.CodecError):
                codec.decompress_zlib_bytes(exact, len(raw), cuda_device, index=_put(bad))

    damaged = exact[:-1] + bytes([exact[-1] ^ 1])
    with pytest.raises(codec.CodecError, match="Adler32 mismatch"):
        codec.decompress_zlib_bytes(damaged, len(raw), cuda_device, index=index)
    result = codec.decompress_zlib_bytes(exact, len(raw), cuda_device, index=index)
    assert type(result) is bytes and result == raw


def test_indexed_host_output(cuda_device):
    raw = b"host output" * 7000
    stream, index = codec.compress_zlib(raw, cuda_device, return_index=True)
    assert codec.decompress_zlib_bytes(stream, len(raw), cuda_device, index=index) == raw
    assert codec.decompress_zlib_host(stream, len(raw), cuda_device, index=index).tobytes() == raw


@pytest.mark.parametrize("length", [3, 100, 258])
def test_indexed_dependent_matches(cuda_device, length):
    # 95 literals put the first long distance in lane 31. Its length
    # extension starts the next group. Exercise both replay widths and buffers.
    raw = bytearray(range(95))
    writer = _Writer()
    writer.put(3, 3)
    _literals(writer, raw)
    _match(writer, raw, length, 65)
    for _ in range(40):
        for distance in (1, 2, 64, 65):
            _match(writer, raw, length, distance)
    writer.put(*_FIXED[256])
    stream = _wrap(writer.finish(), raw)
    assert zlib.decompress(stream) == raw
    index = _put([len(stream), 0, 65535])
    assert codec.decompress_zlib_bytes(stream, len(raw), cuda_device, index=index) == raw


def test_indexed_maximum_distance(cuda_device):
    raw = bytearray(range(128))
    writer = _Writer()
    writer.put(3, 3)
    _literals(writer, raw)
    while len(raw) < 32768:
        _match(writer, raw, 128, 128)
    _match(writer, raw, 258, 32768)
    writer.put(*_FIXED[256])
    stream = _wrap(writer.finish(), raw)
    assert zlib.decompress(stream) == raw
    index = _put([len(stream), 0, 65535])
    assert codec.decompress_zlib_bytes(stream, len(raw), cuda_device, index=index) == raw


def test_no_cross_chunk_history_even_with_valid_adler(cuda_device):
    # A legal Deflate stream with a match referring to the preceding block
    # must fail if presented as two independent chunks.
    raw = bytearray(b"r" * 256)
    writer = _Writer()
    writer.aligned(_stored(raw, final=False))
    writer.put(3, 3)
    _match(writer, raw, 256, 1)
    writer.put(*_FIXED[256])
    stream = _wrap(writer.finish(), raw)
    assert zlib.decompress(stream) == raw
    with pytest.raises(codec.CodecError):
        codec.decompress_zlib(stream, len(raw), cuda_device,
                              index=_put([len(stream), 0, 256, 263]))


def test_index_type_and_size_errors(cuda_device):
    with pytest.raises(TypeError, match="return_index"):
        codec.compress_zlib_padded(b"", cuda_device, return_index=1)
    for value in (np.zeros(3, np.uint32), _put([0, 0]), _put([[1, 2, 3]]),
                  _put([0, 1, 2]).astype(np.uint8)):
        with pytest.raises(TypeError, match="index"):
            codec.decompress_zlib_checked(zlib.compress(b""), 0, cuda_device, index=value)


def test_peak_workspace_excludes_cached_allocations(cuda_device):
    data = b"sample" * 20000
    stream, index = codec.compress_zlib(data, cuda_device, return_index=True)
    codec.workspace_pool_stats(cuda_device, reset_peak=True)
    result = codec.decompress_zlib(stream, len(data), cuda_device, index=index)
    assert np.asarray(result).tobytes() == data
    stats = codec.workspace_pool_stats(cuda_device, reset_peak=True)
    # One 16-bit slot per output byte plus per-chunk and checksum scratch.
    assert 0 < stats["peak_used_bytes"] <= len(data) * 2 + 4096
    assert stats["used_bytes"] == 0
    assert codec.workspace_pool_stats(cuda_device)["peak_used_bytes"] == 0
