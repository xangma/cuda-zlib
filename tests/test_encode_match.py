# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Encoded-byte compatibility at cooperative-match boundaries and collisions."""
import hashlib
import random
import zlib

import numpy as np
import pytest

import cuda_zlib as codec
from test_decode import cuda_device


def check_scalar_and_batch(raw, expected, device, chunk_bytes=32768):
    stream = np.asarray(codec.compress_zlib(raw, device, chunk_bytes=chunk_bytes)).tobytes()
    assert hashlib.sha256(stream).hexdigest() == expected
    assert zlib.decompress(stream) == raw
    # Include empty and short ragged siblings in the shared encoder call.
    inputs = (raw, b"", raw[:260])
    streams = codec.compress_zlib_batch_host(inputs, device, chunk_bytes=chunk_bytes)
    assert streams[0] == stream
    assert tuple(zlib.decompress(value) for value in streams) == inputs


@pytest.mark.parametrize("matched,expected", [
    (3, "b77ec108683faa391a8a9c4ddf50f3478e739ba88fd04ad5e1f47ea2ed124a19"),
    (31, "e1a9a576f16f711f6aea64033ad8add6728afca60a387e0b7302d9e6b4315ccb"),
    (32, "6bdbf9d2f7025895ca0c13fc005c25efa238cce0038752186cd5a0ab93bc2917"),
    (33, "492f272f34bc5b68251c5e86fdd264b7b88e7e14eee968037389de25bd7b9a70"),
    (34, "1cfa9186b059302c6845b623c3e11d4d34b9d36a805b1f5f20ae93b73ba1c195"),
    (35, "ab0cd9154e547425874b0c62a0b850b2068d314824a09cb9e95195bec7bfb7b0"),
    (36, "da585920dc1dc844be010f2b095397d0530b168bdd144c6a24b320cd71c83907"),
    (63, "e3eda6aaa34853dead5be24ed2ed9eccf7f4f9c0c8efa0dc7d28807bd83c5e61"),
    (64, "d5f9bdd7015a855830af962f058bb268df07b0e0c3121b226e9a83c1e2c71706"),
    (65, "bbc7fb6350a4748a75ce4ba9c9184e04efff9c73b36db37bd2a54e2a94a5c361"),
    (257, "df92f5406db058bcfd3f7b0192c20179e8b71b328b87965be52c18e0c9c52a0d"),
    (258, "d6b68b7c07a4da781b004f281488769881a46a2698e541352550eb9aa1dc5687"),
])
def test_encoder_match_boundaries(cuda_device, matched, expected):
    # Frozen pre-vectorization streams; the zero tail forces compressed mode
    # so errors in the earlier match cannot be hidden by stored-block fallback.
    unit = random.Random(811).randbytes(258)
    raw = (unit + b"\xff\x00" + unit[:matched] + b"\x01" +
           random.Random(813).randbytes(37) + bytes(4096))
    check_scalar_and_batch(raw, expected, cuda_device)


@pytest.mark.parametrize("alphabet,expected", [
    (2, "035f6f9dbce0dd5029396b0054150852140837d46e5d8aa41360c0e284fd5dab"),
    (4, "172e8a68fd558f87f6b96534e4a6dab945a1ff99e7538a87cabb0f2266fcb34c"),
    (16, "3371492b6ec5c4e13d1445d802bcc94f47bb433620c1b9aae2c0626530e44728"),
])
def test_encoder_dictionary_collisions(cuda_device, alphabet, expected):
    raw = np.random.default_rng(811).integers(
        0, alphabet, 4096, dtype=np.uint8).tobytes()
    check_scalar_and_batch(raw, expected, cuda_device)


@pytest.mark.parametrize("chunk_bytes,size,expected", [
    (32768, 65536, "6218bf0bc545ea8dc54e48391e96aa676dea3504c9554300fe32d8df09c6d2e7"),
    (257, 8195, "311bb58e074e0de13f79a684445ba58af20430ef8043482694087ba21be633df"),
    (65535, 65535, "e458b7eb13c89f9e6fccf4e15ec5d5ee35da3ca5cb98380894fe6022846386d9"),
])
def test_greedy_short_match_tiles(cuda_device, chunk_bytes, size, expected):
    # Frozen at 0347ab3. Counters generate overlapping three-byte candidates.
    # Odd chunks shift the starts across tile boundaries and leave short tails.
    raw = np.arange(16384, dtype="<u4").tobytes()[:size]
    check_scalar_and_batch(raw, expected, cuda_device, chunk_bytes)


@pytest.mark.parametrize("size,chunk_bytes,expected", [
    (255, 32768, "92b4f717b9907b0815b725df313950679e9ebcefe183fec00de306ec0afd6ab1"),
    (256, 32768, "87f6f6948ffdd59241287ee1cd7c5a61c614d1cd83c731a9efe849d045bb5776"),
    (259, 32768, "c3df22c2f934a577cd609f43276e0b2a8cdf8837b8233894ff97c11a810b3815"),
    (260, 32768, "625cf8986fb065f69372e700da255518177251a80409c923b5dda681a4c604f9"),
    (261, 32768, "7eda806d3df3fbc3188857fc985370c90c8cc9bb1620ff78d3bbc80045ea2da5"),
    (262, 32768, "85bc2d49cf3118d5cad6b12757be1ec1cf127be7bdf1ec3dbf9a01068a78255c"),
    (65535, 65535, "0a64da3f167a253473ad4fae7d01352b85b1fe2e093004d1c05b6994d30d53a3"),
    (65539, 32768, "104d2db0625385676b53c9eb12334b4340b6c75f5dee3b664a0f8e7c46a260ad"),
])
def test_uniform_chunks(cuda_device, size, chunk_bytes, expected):
    # Frozen at 4eb43e0. Exercise zero to three trailing bytes after a
    # full match, plus a nearly uniform input with an interior mismatch.
    raw = b"\xbe" * size
    inputs = (raw, bytes(size), raw[:133] + b"!" + raw[134:])
    streams = codec.compress_zlib_batch_host(inputs, cuda_device, chunk_bytes=chunk_bytes)
    assert hashlib.sha256(b"".join(streams)).hexdigest() == expected
    assert tuple(map(zlib.decompress, streams)) == inputs


# Digests below come from the scalar literal scan and bit writer at b8e5e46.
def test_same_tile_hash_predecessors(cuda_device):
    # "abc" and "zmH" both hash to slot 2017. A different triple must
    # displace the older match, even when both are in the current tile.
    raw = b"abc0zmH1abc2abc3zmH4zmH5abcdefgabc6abc7" + bytes(1024)
    check_scalar_and_batch(
        raw, "43560a9a94a3c19369bd5acad57e463a113b774f4aa9c281ab6d7ab97e9dad84",
        cuda_device)


def test_overlapping_match_dictionary_tail(cuda_device):
    raw = bytearray()
    for period in (1, 2, 3, 4, 5, 7, 13, 31, 32, 33, 47, 128, 255):
        seed = bytes(range(1, period + 1))
        raw += (seed * 300)[:period + 258] + b"\x00" + seed[-2:] + b"\x00" + seed
    check_scalar_and_batch(
        bytes(raw), "6d5fedbf9c56bc49a5c67d4aebf1e1d8799e71bed09ddf47a382330e432ccf3d",
        cuda_device)


def test_full_window_and_high_dictionary_positions(cuda_device):
    seed = random.Random(1729).randbytes(127)
    raw = (seed + bytes(32768 - len(seed)) + seed + bytes(32000) +
           b"abc0zmH1abc2abc3" * 32).ljust(65535, b"Y")
    check_scalar_and_batch(
        raw, "23ad0bba42762cf72bbceb5e9cb66dc655ec0d63ab3ac6e1118268b4d1b22485",
        cuda_device, chunk_bytes=65535)


def test_warp_packing_tails_and_length_codes(cuda_device):
    # Vary the end-of-block lane across a full warp of dynamic codes, then
    # exercise every match length through 258 with fixed codes.
    dynamic = tuple(bytes(range(n)) + bytes(5000) for n in range(1, 34))
    fixed = tuple(b"A" * n + b"x" for n in range(1, 264))
    for inputs, expected in (
        (dynamic, "767737cd32e959c07133bf714ed500eefa0f014b542cc740cf13ff6728fc10a7"),
        (fixed, "b50443981460d48b487732f4ce979a49b7682dcbbcbb6a46431b39999c3dfcd9"),
    ):
        streams = codec.compress_zlib_batch_host(inputs, cuda_device)
        assert hashlib.sha256(b"".join(streams)).hexdigest() == expected
        assert tuple(map(zlib.decompress, streams)) == inputs
