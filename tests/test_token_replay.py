# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Dynamic token replay, history checks and bounded scratch fallbacks."""

import random
import zlib

import numpy as np
import pytest

from test_decode import (
    _assert_bytes, _codes, _dynamic_header, _header, _limited_checked_decoder,
    _stored, _wrap, cuda_device,
)
from test_regressions import (
    _Writer, _literals, _match, _match_block_header, _no_cpu_codec,
)


def _stream(counts, *, dense=False, short_history=False):
    # The first match needs the entire 32 KiB window. Shortening the stored
    # prefix by one byte leaves the token stream intact but makes it invalid.
    history = bytes(range(256)) * 128
    writer = _Writer()
    writer.aligned(_stored(history[int(short_history):], final=False))
    output = bytearray(history)
    for index, count in enumerate(counts):
        ll, dd = _match_block_header(writer, "dynamic", final=index + 1 == len(counts))
        if not count:
            writer.put(*ll[256])
            continue
        _match(writer, output, 258, 32768, ll, dd)
        for i in range(1, count):
            if dense:
                _match(writer, output, 43, 7, ll, dd)
            elif i < 2048:
                # A long chain of references within and across warp groups.
                _match(writer, output, 3, 1, ll, dd)
            elif i % 32 in (0, 1, 31):
                # Straddle a published group and repeat a short seed.
                _match(writer, output, 9, 5, ll, dd)
            else:
                value = bytes([(i + index) & 255])
                _literals(writer, value, ll)
                output.extend(value)
        writer.put(*ll[256])
    raw = bytes(output[int(short_history):])
    return _wrap(writer.finish(), raw), raw


# An empty second dynamic block forces the narrow slot size. A single
# block gets a wide slot. Also exercise the pipeline and slot exhaustion.
_CASES = [
    ((16383, 0), False), ((16384, 0), False), ((16385, 0), False),
    ((32767,), False), ((32768,), False), ((32769,), False),
    ((8193,), True), ((31, 32, 33, 65, 1, 1024), False),
]


@pytest.mark.parametrize("counts,dense", _CASES)
def test_replay_fixture(counts, dense):
    stream, raw = _stream(counts, dense=dense)
    assert zlib.decompress(stream) == raw
    if dense:
        assert 4 * (len(stream) - 6) <= len(raw) < 64 * (len(stream) - 6)
    short, _ = _stream(counts, dense=dense, short_history=True)
    with pytest.raises(zlib.error):
        zlib.decompress(short)


@pytest.mark.parametrize("counts,dense", _CASES)
def test_checked_replay_limits_and_recovery(counts, dense, cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, raw = _stream(counts, dense=dense)
    short, shorter = _stream(counts, dense=dense, short_history=True)
    window = _header(cmf=0x08) + stream[2:]
    corrupt = stream[:-1] + bytes([stream[-1] ^ 1])
    # The tight block bound would give the original emitter only one
    # refinement round, insufficient for unresolved intra-block chains.
    decode = _limited_checked_decoder(device, len(raw), blocks=len(counts) + 1)
    missing = _limited_checked_decoder(device, len(shorter), blocks=len(counts) + 1)

    def resident(data):
        return jax.device_put(np.frombuffer(data, dtype=np.uint8), device)

    with _no_cpu_codec(monkeypatch):
        queued = [decode(resident(stream)), decode(resident(window)),
                  missing(resident(short)), decode(resident(corrupt)),
                  decode(resident(stream))]
        for (result, status), expected in zip(jax.block_until_ready(queued), [0, 6, 6, 21, 0]):
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)


def _straddling_stream():
    # Distinct history bytes expose a lost high bit in the distance.
    output = bytearray(random.Random(731).randbytes(32768))
    writer = _Writer()
    writer.aligned(_stored(output, final=False))
    # Full trees with 9/6-bit primary hits and 10/7-bit fallback codes.
    lengths = [8] * 227 + [9] * 27 + [10] * 2 + [9] * 30
    distances = [4] * 5 + [5] * 20 + [6] + [7] * 2 + [6] * 2
    code_lengths = [3 if i in (0, 4, 5, 6, 7, 8, 9, 10) else 0 for i in range(19)]
    writer.fields(_dynamic_header(286, 30, code_lengths))
    codes = _codes(code_lengths)
    writer.fields(codes[n] for n in lengths + distances)
    ll, dd = _codes(lengths), _codes(distances)

    # Place a 9 + 5 + 6 + 13 bit match at bit 31 of a sliding window.
    start = writer.bits & ~7
    while (writer.bits - start) % 32 != 31:
        writer.put(*ll[252])
        output.append(252)
    before = writer.bits
    _match(writer, output, 257, 32768, ll, dd)
    assert writer.bits - before == 33
    for _ in range(128):
        _match(writer, output, 257, 24577, ll, dd)
        _match(writer, output, 9, 16384, ll, dd)  # Seven-bit distance.
        writer.put(*ll[255])  # Ten-bit literal.
        output.append(255)
    writer.put(*ll[256])
    return _wrap(writer.finish(), output), bytes(output)


def test_straddling_stream_oracle():
    stream, raw = _straddling_stream()
    assert zlib.decompress(stream) == raw
    with pytest.raises(zlib.error):
        zlib.decompress(stream[:-5] + stream[-4:])


def test_checked_replay_straddling_match(cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, raw = _straddling_stream()
    decode = _limited_checked_decoder(device, len(raw), blocks=2)
    truncated = stream[:-5] + stream[-4:]
    restricted = _header(cmf=0x68) + stream[2:]
    with _no_cpu_codec(monkeypatch):
        for data, expected in [(stream, 0), (truncated, 1), (restricted, 6), (stream, 0)]:
            result, status = decode(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)
