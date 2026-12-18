# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Check speculative tree validation directly, including rejected headers."""

import ctypes
import shutil
import subprocess

import pytest

from cuda_zlib._decode_kernels import CUDA_SOURCE
from test_decode import _bits, _codes, _dynamic_header, _dynamic_literal_fields


@pytest.fixture(scope="module")
def validate(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("a C++ compiler is required")
    directory = tmp_path_factory.mktemp("validator")
    path = directory / "validate.cpp"
    parser = CUDA_SOURCE.split("// Each scan thread loads", 1)[0]
    start = CUDA_SOURCE.index("__device__ __noinline__ bool dynamic_valid(")
    validator = CUDA_SOURCE[start:CUDA_SOURCE.index("struct BlockInfo", start)]
    path.write_text("#define __device__\n#define __forceinline__ inline\n#define __noinline__\n"
                    + parser + validator + r'''
extern "C" int check(const u8* data, u32 bytes, u32 start) {
    BitReader r = {data, u64(bytes) * 8, start + 3, 0};
    DecodeTables t;
    bool full = dynamic_tables(r, t.ll, t.dd, t.cl) == 0;
    return full == dynamic_valid(data, bytes, start) ? int(full) : -1;
}
''')
    library = directory / "validate.so"
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-O2",
                    str(path), "-o", str(library)], check=True)
    check = ctypes.CDLL(str(library)).check
    check.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint]
    check.restype = ctypes.c_int
    return check


def test_dynamic_validation_matches_tree_builder(validate):
    lengths = [0] * 19
    lengths[0] = lengths[1] = lengths[2] = lengths[16] = 2
    code = _codes(lengths)
    header = _dynamic_header(257, 2, lengths)
    # Repeat the length at literal 255 across EOB and both distance codes.
    split = header + [code[0]] * 255 + [code[1], code[16], (0, 2)]
    single = header + [code[0]] * 256 + [code[1]]
    cases = [
        (split, True),
        (split[:-1] + [(1, 2)], False),  # repeat overrun
        (single + [code[0], code[0]], True),  # empty distance tree
        (single + [code[1], code[0]], True),
        (single + [code[2], code[2]], False),  # incomplete distance tree
        (single[:-1] + [code[2], code[0], code[0]], False),
        (header + [code[1]] * 2 + [code[0]] * 257, False),  # absent EOB
        (header + [code[16], (0, 2)], False),
        (_dynamic_literal_fields(b"", long_codes=True), True),
    ]
    for fields, expected in cases:
        for offset in range(8):
            buf = _bits([(0, offset)] + fields)
            assert validate(buf, len(buf), offset) == expected
            for n in range(len(buf)):
                assert validate(buf, n, offset) != -1
            for bit in range(offset + 3, len(buf) * 8):
                changed = bytearray(buf)
                changed[bit // 8] ^= 1 << (bit % 8)
                assert validate(bytes(changed), len(buf), offset) != -1
