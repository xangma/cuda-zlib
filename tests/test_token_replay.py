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


def _sparse_stream(middle_matches):
    rng = random.Random(836)
    output = bytearray(rng.randbytes(32768))
    writer = _Writer()
    writer.aligned(_stored(output, final=False))
    # On a 16 KiB block each length-three match saves two tokens.
    # 256 matches land on the sparse cutoff. One more in the middle
    # block forces a dense pass over the whole stream.
    for index, count in enumerate((255, middle_matches, 256)):
        ll, dd = _match_block_header(writer, "dynamic", final=index == 2)
        _match(writer, output, 3, 32768, ll, dd)
        for _ in range(count - 1):
            _match(writer, output, 3, 3, ll, dd)
        tail = rng.randbytes(16384 - 3 * count)
        _literals(writer, tail, ll)
        output.extend(tail)
        writer.put(*ll[256])
    return _wrap(writer.finish(), output), bytes(output)


@pytest.mark.parametrize("middle_matches", [256, 257])
def test_sparse_stream_oracle(middle_matches):
    stream, raw = _sparse_stream(middle_matches)
    assert zlib.decompress(stream) == raw


def _cooperative_stream(mixed):
    output = bytearray(random.Random(437).randbytes(512))
    writer = _Writer()
    writer.aligned(_stored(output, final=False))
    ll, dd = _match_block_header(writer, "dynamic", final=not mixed)
    # Vary the period independently of the length. Cover partial, full
    # and repeated 16-byte copies, plus seeds across group boundaries.
    lengths = (3, 15, 16, 17, 31, 32, 33, 258)
    distances = (1, 3, 7, 15, 16, 17, 31, 32, 33, 257, 511)
    for index in range(32 * 32 + 14):
        if index % 31 == 0:
            writer.put(*ll[index % 256])
            output.append(index % 256)
        else:
            _match(writer, output, lengths[index % len(lengths)],
                   distances[index % len(distances)], ll, dd)
    # Only the last match violates a 16 KiB window. It occupies lane
    # group 14 of a partial batch.
    _match(writer, output, 17, 32768, ll, dd)
    writer.put(*ll[256])
    if mixed:
        # A short final block routes the chain through emit_blocks.
        ll, _ = _match_block_header(writer, "dynamic")
        _literals(writer, b"end", ll)
        output.extend(b"end")
        writer.put(*ll[256])
    return _wrap(writer.finish(), output), bytes(output)


@pytest.mark.parametrize("mixed", [False, True])
def test_cooperative_stream_oracle(mixed):
    stream, raw = _cooperative_stream(mixed)
    assert zlib.decompress(stream) == raw
    assert 4 * (len(stream) - 6) <= len(raw) < 64 * (len(stream) - 6)


def _marked_history(size):
    output = bytearray(random.Random(907).randbytes(8192))
    writer = _Writer()
    writer.aligned(_stored(output, final=False))
    # The stored prefix and first dynamic block total 128 KiB. Each
    # subsequent block adds 64 KiB. A short final block puts the mean
    # just below the cutoff without changing any earlier link.
    blocks = (size - 1) // 65536
    for block in range(blocks - 1):
        source = len(output) - 16384 if block else 0
        ll, dd = _match_block_header(writer, "dynamic", final=False)
        # The first 64 seeds straddle bitmap words. Later blocks point
        # to links, so missing a target would leave an unresolved offset.
        for i in range(256 if block else 480):
            seed = source + (i % 6 + 1) * 1024 - 1
            distance = len(output) - seed if i < 64 else 16384
            _match(writer, output, 254 if i % 2 else 258, distance, ll, dd)
        writer.put(*ll[256])
    # This block has no replay ticket. Keep it in one 2 KiB tile so
    # segmenting it cannot change the average block size.
    tile_bits = 2048 * 8
    tile = writer.bits // tile_bits
    ll, dd = _match_block_header(writer, "fixed")
    matches, tail = divmod(size - len(output), 258)
    for i in range(matches):
        _match(writer, output, 258, 32768 if i % 4 == 0 else 1, ll, dd)
    _literals(writer, bytes(tail), ll)
    output.extend(bytes(tail))
    writer.put(*ll[256])
    assert (writer.bits - 1) // tile_bits == tile
    return _wrap(writer.finish(), output), bytes(output)


_MARKED_SIZES = [(8 << 20) + delta for delta in (-1, 0, 65535, 65536)]


@pytest.mark.parametrize("size", _MARKED_SIZES)
def test_marked_history_oracle(size):
    stream, raw = _marked_history(size)
    assert len(raw) == size
    assert 4 * (len(stream) - 6) <= len(raw) < 64 * (len(stream) - 6)
    assert zlib.decompress(stream) == raw
    with pytest.raises(zlib.error):
        zlib.decompress(stream[:-1] + bytes([stream[-1] ^ 1]))


@pytest.mark.parametrize("make_stream,parameter", [
    (_sparse_stream, 256), (_sparse_stream, 257),
    (_cooperative_stream, False), (_cooperative_stream, True),
    *((_marked_history, size) for size in _MARKED_SIZES),
])
def test_checked_replay_sparse_and_mixed(make_stream, parameter, cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, raw = make_stream(parameter)
    blocks = 129 if make_stream is _marked_history else 4
    decode = _limited_checked_decoder(device, len(raw), blocks=blocks)
    restricted = _header(cmf=0x68) + stream[2:]
    corrupt = stream[:-1] + bytes([stream[-1] ^ 1])
    with _no_cpu_codec(monkeypatch):
        for data, expected in [(stream, 0), (restricted, 6), (corrupt, 21), (stream, 0)]:
            result, status = decode(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)


def _match_runs(phase, last_distance=4):
    output = bytearray(bytes(range(256)) * 32)
    writer = _Writer()
    writer.aligned(_stored(output, final=False))
    ll, dd = _match_block_header(writer, "dynamic")
    # Start with a seed from the preceding block. Change the stride and
    # literal position independently, then interrupt a run with a match
    # of a different distance. End with a partial group.
    for i in range(384 * 32 + 27):
        group, lane = divmod(i, 32)
        length = (3, 7, 7, 3)[group // 3 % 4]
        # Longer matches also put the folded seed beyond the 256-byte window.
        if group % 32 == 31:
            length = 18
        match_lane = phase ^ (group // 6 % 2)
        if lane % 2 == match_lane:
            distance = 1 if group % 12 == 7 and lane // 2 == 7 else length + 1
            _match(writer, output, length, distance, ll, dd)
        elif group % 12 == 10 and lane in (10, 11):
            # Identical matches on either side now point to different
            # bytes. Comparing token values alone would merge them.
            _match(writer, output, 3, 11, ll, dd)
        else:
            writer.put(*ll[i & 255])
            output.append(i & 255)
    _match(writer, output, 3, last_distance, ll, dd)
    writer.put(*ll[256])
    return _header(cmf=0x08) + _wrap(writer.finish(), output)[2:], bytes(output)


@pytest.mark.parametrize("phase", [0, 1])
def test_match_run_oracle(phase):
    stream, raw = _match_runs(phase)
    assert 16384 <= len(raw) < 4 * (len(stream) - 6)
    assert zlib.decompress(stream) == raw


@pytest.mark.parametrize("phase", [0, 1])
def test_checked_replay_match_runs(phase, cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, raw = _match_runs(phase)
    invalid, _ = _match_runs(phase, last_distance=257)
    decode = _limited_checked_decoder(device, len(raw), blocks=2)
    with _no_cpu_codec(monkeypatch):
        for data, expected in [(stream, 0), (invalid, 6), (stream, 0)]:
            result, status = decode(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)


@pytest.mark.parametrize("length", [4, 8])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_checked_replay_copy_threshold(length, delta, cuda_device, monkeypatch):
    import jax

    # A high-expansion chain with a block too small for queued parsing.
    # Cross the grid and cooperative-copy cutoffs by one output byte.
    writer = _Writer()
    lengths = [0] * 256 + [3] * 8  # EOB and lengths 3 through 9.
    distances = [0, 0, 0, 1]
    widths = [1, 2, 0, 2] + [0] * 15
    writer.fields(_dynamic_header(len(lengths), len(distances), widths))
    codes = _codes(widths)
    writer.fields(codes[w] for w in lengths + distances)
    ll, dd = _codes(lengths), _codes(distances)
    seed = b"abcd"
    raw = bytearray(seed)
    for _ in range(24576 // length - 1):
        _match(writer, raw, length, 4, ll, dd)
    _match(writer, raw, length + delta, 4, ll, dd)
    writer.put(*ll[256])
    body = writer.finish()
    stream = _wrap(_stored(seed, final=False) + body, raw)
    missing = _wrap(_stored(seed[1:], final=False) + body, raw[1:])
    assert 4 * (len(stream) - 6) <= len(raw) < 32768
    assert zlib.decompress(stream) == raw
    with pytest.raises(zlib.error):
        zlib.decompress(missing)
    device = jax.devices("gpu")[cuda_device]
    decode = _limited_checked_decoder(device, len(raw), blocks=2)
    short = _limited_checked_decoder(device, len(raw) - 1, blocks=2)
    with _no_cpu_codec(monkeypatch):
        for fn, data, expected in [(decode, stream, 0), (short, missing, 6), (decode, stream, 0)]:
            result, status = fn(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)


@pytest.mark.parametrize("width", [2, 4, 8])
@pytest.mark.parametrize("size", [49152, 65536, (8 << 20) + 3])
def test_checked_replay_counters(width, size, cuda_device, monkeypatch):
    import cuda_zlib

    # Cover short streams as well as many blocks ending mid-counter.
    raw = np.arange(size // width + 1, dtype=f"<u{width}").tobytes()[:size]
    stream = zlib.compress(raw, 6)
    with _no_cpu_codec(monkeypatch):
        result, status = cuda_zlib.decompress_zlib_checked(stream, len(raw), cuda_device)
        np.testing.assert_array_equal(np.asarray(status), [0, 0])
        _assert_bytes(result, raw, cuda_device)


@pytest.mark.parametrize("tail", range(4))
def test_checked_replay_float32(tail, cuda_device, monkeypatch):
    import cuda_zlib

    # Variable-width literals and occasional matches give each lane a
    # different starting alignment. Also vary the last group's length.
    rng = np.random.default_rng(20261008)
    raw = rng.standard_normal(32768).astype("<f4").tobytes() + bytes(tail)
    own = cuda_zlib.compress_zlib(raw, cuda_device)
    stream = zlib.compress(raw, 6)
    with _no_cpu_codec(monkeypatch):
        for payload in (stream, own):
            result, status = cuda_zlib.decompress_zlib_checked(payload, len(raw), cuda_device)
            np.testing.assert_array_equal(np.asarray(status), [0, 0])
            _assert_bytes(result, raw, cuda_device)


def _literal_pairs(count, irregular=False):
    # Complete tree with short and nine-bit literals, a ten-bit escape,
    # and an eleven-bit end marker and length-three match.
    lengths = [5] * 4 + [6] * 28 + [9] * 223 + [10, 11, 11]
    widths = [4] * 16 + [0] * 3
    writer = _Writer()
    writer.fields(_dynamic_header(len(lengths), 1, widths))
    codes = _codes(widths)
    writer.fields(codes[w] for w in lengths + [1])
    ll, dd = _codes(lengths), _codes([1])
    prefix = b"history" * 128
    output = bytearray(prefix)
    for i in range(count):
        if i in (63, 128, 4097):
            _match(writer, output, 3, 1, ll, dd)
            continue
        if irregular:
            # Change the pair width every time to force the tile fallback.
            value = (4, 32, 0, 5)[i % 4]
        elif i % 509 == 62:
            value = 255
        elif i % 2:
            value = 32 + i % 223
        else:
            value = 4 if (i // 97) % 2 else 1
        writer.put(*ll[value])
        output.append(value)
    writer.put(*ll[256])
    body = _stored(prefix, final=False) + writer.finish()
    return _wrap(body, output), bytes(output)


@pytest.mark.parametrize("count,irregular", [
    (16383, False), (16384, False), (16385, False), (16383, True),
])
def test_checked_replay_literal_pairs(count, irregular, cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, raw = _literal_pairs(count, irregular)
    truncated = stream[:-5] + stream[-4:]
    assert zlib.decompress(stream) == raw
    with pytest.raises(zlib.error):
        zlib.decompress(truncated)
    decode = _limited_checked_decoder(device, len(raw), blocks=2)
    with _no_cpu_codec(monkeypatch):
        for data, expected in [(truncated, 1), (stream, 0)]:
            result, status = decode(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)


def _counter_pairs(length, code, count):
    # Literal 255 and EOB need ten bits. The other literals take nine.
    literals = [9] * 255 + [10, 10] + [0] * (length - 3) + [1]
    distances = [0] * 7
    other = 0 if code == 5 else 6
    distances[code] = distances[other] = 1
    widths = [2 if i in (0, 1, 9, 10) else 0 for i in range(19)]
    writer = _Writer()
    writer.fields(_dynamic_header(len(literals), len(distances), widths))
    codes = _codes(widths)
    writer.fields(codes[w] for w in literals + distances)
    ll, dd = _codes(literals), _codes(distances)
    prefix = bytes(range(12))
    output = bytearray(prefix)
    for i in range(count):
        # Interrupt runs with a longer literal and the other distance code.
        # Vary both values of the distance extra bit within each warp.
        value = 255 if i % 257 == 31 else i % 255
        writer.put(*ll[value])
        output.append(value)
        distance = 4 if code == 3 else 5 + 2 * (code - 4) + (i & 1)
        if i % 193 == 32:
            distance = 1 if other == 0 else 9
        _match(writer, output, length, distance, ll, dd)
    writer.put(*ll[256])
    body = writer.finish()
    return (_wrap(_stored(prefix, final=False) + body, output),
            _wrap(body, output[len(prefix):]), bytes(output))


@pytest.mark.parametrize("length,code,count", [(3, 3, 8191), (10, 4, 8192), (7, 5, 8193)])
def test_checked_replay_counter_pairs(length, code, count, cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, missing, raw = _counter_pairs(length, code, count)
    truncated = stream[:-7] + stream[-4:]
    assert zlib.decompress(stream) == raw
    for bad in (missing, truncated):
        with pytest.raises(zlib.error):
            zlib.decompress(bad)
    decode = _limited_checked_decoder(device, len(raw), blocks=2)
    short = _limited_checked_decoder(device, len(raw) - 12, blocks=2)
    with _no_cpu_codec(monkeypatch):
        for fn, data, expected in [(decode, stream, 0), (short, missing, 6),
                                   (decode, truncated, 1), (decode, stream, 0)]:
            result, status = fn(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)


def _paired_stream(length, distance):
    # Each tree has a one-bit zero code. Length 11 and distance 5
    # need extra bits and must bypass the two-bit shortcut.
    literals = [0] * (258 + length - 3)
    literals[65], literals[66], literals[256], literals[-1] = 2, 3, 3, 1
    distances = [0] * 6
    distances[distance - 1] = distances[5] = 1
    widths = [2] * 4 + [0] * 15
    writer = _Writer()
    output = bytearray(range(256))
    writer.aligned(_stored(output, final=False))
    writer.fields(_dynamic_header(len(literals), len(distances), widths))
    codes = _codes(widths)
    writer.fields(codes[w] for w in literals + distances)
    ll, dd = _codes(literals), _codes(distances)
    # Vary bit alignment and interleave matches using the other distance.
    for i in range(8192):
        value = 65 + (i % 3 != 0)
        writer.put(*ll[value])
        output.append(value)
        _match(writer, output, length, 7 if i % 37 == 0 else distance, ll, dd)
    writer.put(*ll[256])
    return _wrap(writer.finish(), output), bytes(output)


@pytest.mark.parametrize("length,distance", [(3, 4), (10, 1), (11, 4), (3, 5)])
def test_checked_replay_two_bit_pairs(length, distance, cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, raw = _paired_stream(length, distance)
    assert zlib.decompress(stream) == raw
    decode = _limited_checked_decoder(device, len(raw), blocks=2)
    with _no_cpu_codec(monkeypatch):
        result, status = decode(jax.device_put(np.frombuffer(stream, np.uint8), device))
        np.testing.assert_array_equal(np.asarray(status), [0, 0])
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


def _tile_stream(width, count):
    # The stored prefix makes the output large enough for one replay slot.
    # Give the dynamic block a usable distance tree even though all its
    # tokens are literals, so it can take the parallel parser.
    rng = random.Random(812)
    prefix = rng.randbytes(12288)
    writer = _Writer()
    writer.aligned(_stored(prefix, final=False))
    if width == 6:
        # Nearly uniform codes. Occasionally change width in the middle of
        # a warp, then restart from the end of the longer token.
        lengths = [6] * 62 + [7] * 3 + [0] * 191 + [7]
        body = bytes(62 if i % 47 == 19 else i % 62 for i in range(count))
    elif width == 7:
        # Keep a quarter of the code space at a different width to exercise
        # the speculative parser. Even shifted runs of zero decode at 7 bits.
        lengths = [7] * 95 + [8] * 64 + [0] * 97 + [7]
        body = bytes(count)
    elif width == 8:
        lengths = [7] * 32 + [8] * 191 + [0] * 33 + [8]
        body = bytes(rng.randrange(32, 223) for _ in range(count))
    else:
        # Complete tree with codes both inside and beyond the primary table.
        assert width == 15
        lengths = list(range(1, 16)) + [0] * 241 + [15]
        body = bytes(rng.randrange(15) for _ in range(count))
    code_lengths = [4] * 16 + [0] * 3
    writer.fields(_dynamic_header(257, 1, code_lengths))
    codes = _codes(code_lengths)
    writer.fields(codes[n] for n in lengths + [1])
    literals = _codes(lengths)
    _literals(writer, body, literals)
    writer.put(*literals[256])
    return _wrap(writer.finish(), prefix + body), prefix + body


_TILE_CASES = [
    # Eight-bit codes put EOB immediately before, at or after a full warp.
    (8, 8191), (8, 8192), (8, 8193),
    # Seven-bit codes never align at lane one's speculative start. Only
    # lane zero advances, 293 literals per wave. The second case must retry.
    (7, 9000), (7, 12000), (6, 12000), (15, 10000),
]


@pytest.mark.parametrize("width,count", _TILE_CASES)
def test_tile_stream_oracle(width, count):
    stream, raw = _tile_stream(width, count)
    assert zlib.decompress(stream) == raw
    with pytest.raises(zlib.error):
        zlib.decompress(stream[:-5] + stream[-4:])


@pytest.mark.parametrize("width,count", _TILE_CASES)
def test_checked_replay_tile_boundaries(width, count, cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, raw = _tile_stream(width, count)
    decode = _limited_checked_decoder(device, len(raw), blocks=2)
    truncated = stream[:-5] + stream[-4:]
    with _no_cpu_codec(monkeypatch):
        for data, expected in [(stream, 0), (truncated, 1), (stream, 0)]:
            result, status = decode(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)


# The last block can end just before, on or beyond a descriptor warp.
_CHAIN_CASES = [(31, "plain"), (32, "plain"), (33, "plain"),
                (32, "dense"), (33, "dense"), (33, "fixed"), (65, "stored")]


def _chain_stream(blocks, kind):
    writer = _Writer()
    output = bytearray()
    if kind == "stored":
        # More than a warp of valid final blocks inside a stored block.
        # None of their sizes or BFINAL bits belong to the real chain.
        embedded = _Writer()
        ll, _ = _match_block_header(embedded, "dynamic")
        embedded.put(*ll[256])
        output.extend(embedded.finish() * 35)
        writer.aligned(_stored(output, final=False))
        blocks -= 1
    for i in range(blocks):
        # The fixed tail requires a retry after a full warp of valid starts.
        last = i + 1 == blocks
        encoding = "fixed" if last and kind == "fixed" else "dynamic"
        ll, dd = _match_block_header(writer, encoding, final=last)
        if i % 5 or last:
            writer.put(*ll[i])
            output.append(i)
            if kind == "dense":
                for _ in range(4):
                    _match(writer, output, 258, 1, ll, dd)
        writer.put(*ll[256])
    return _wrap(writer.finish(), output), bytes(output)


@pytest.mark.parametrize("blocks,kind", _CHAIN_CASES)
def test_chain_stream_oracle(blocks, kind):
    stream, raw = _chain_stream(blocks, kind)
    assert (len(raw) >= 4 * (len(stream) - 6)) == (kind == "dense")
    assert zlib.decompress(stream) == raw


@pytest.mark.parametrize("blocks,kind", _CHAIN_CASES)
def test_checked_chain_boundaries(blocks, kind, cuda_device, monkeypatch):
    import jax

    device = jax.devices("gpu")[cuda_device]
    stream, raw = _chain_stream(blocks, kind)
    decode = _limited_checked_decoder(device, len(raw), blocks=blocks)
    limited = _limited_checked_decoder(device, len(raw), blocks=blocks - 1)
    extra = stream[:-4] + b"\x00" + stream[-4:]
    with _no_cpu_codec(monkeypatch):
        for fn, data, expected in [(limited, stream, 9), (decode, extra, 12),
                                   (decode, stream, 0)]:
            result, status = fn(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)


def _aligned_chunks(dense):
    writer = _Writer()
    raw = bytearray()
    gaps = []
    for i in range(34):
        last = i == 33
        ll, dd = _match_block_header(writer, "dynamic", final=last)
        # The second literal has a nine-bit code. Vary its count so the
        # stored header visits all eight bit offsets before a warp boundary.
        literals = b"a" * (1 if dense else 2048) + b"\xff" * (i % 8)
        _literals(writer, literals, ll)
        raw.extend(literals)
        if dense:
            for _ in range(8):
                _match(writer, raw, 258, 1, ll, dd)
        writer.put(*ll[256])
        if not last:
            gaps.append(writer.bits)
            writer.put(0, 3)
            padding = -writer.width % 8
            writer.put((1 << padding) - 1, padding)
            writer.aligned(b"\0\0\xff\xff")
    return _wrap(writer.finish(), raw), bytes(raw), gaps


@pytest.mark.parametrize("dense", [False, True])
def test_aligned_chunk_separators(dense, cuda_device, monkeypatch):
    import jax

    stream, raw, gaps = _aligned_chunks(dense)
    assert {pos % 8 for pos in gaps} == set(range(8))
    assert (len(raw) >= 4 * (len(stream) - 6)) == dense
    assert zlib.decompress(stream) == raw
    device = jax.devices("gpu")[cuda_device]
    blocks = 2 * len(gaps) + 1
    decode = _limited_checked_decoder(device, len(raw), blocks=blocks)
    short = _limited_checked_decoder(device, len(raw), blocks=blocks - 1)
    start = gaps[31]  # Between two groups of 32 candidate descriptors.
    final = bytearray(stream)
    final[2 + start // 8] ^= 1 << (start % 8)
    damaged = bytearray(stream)
    damaged[2 + (start + 10) // 8 + 2] ^= 1  # Invalid NLEN.
    with _no_cpu_codec(monkeypatch):
        for fn, data, expected in [(short, stream, 9), (decode, damaged, 4),
                                   (decode, final, 11), (decode, stream, 0)]:
            result, status = fn(jax.device_put(np.frombuffer(data, np.uint8), device))
            np.testing.assert_array_equal(np.asarray(status), [expected, 0])
            if not expected:
                _assert_bytes(result, raw, device)
