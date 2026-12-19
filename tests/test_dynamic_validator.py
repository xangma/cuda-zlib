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
def helpers(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("a C++ compiler is required")
    directory = tmp_path_factory.mktemp("validator")
    path = directory / "validate.cpp"
    parser = CUDA_SOURCE.split("struct BlockInfo", 1)[0]
    path.write_text("#define __device__\n#define __forceinline__ inline\n#define __noinline__\n"
                    + parser + r'''
extern "C" u32 offsets(u32 word) { return dynamic_offsets(word); }
extern "C" bool lengths(u64 low, u32 high, u32 bit, u32 available) {
    return valid_code_lengths(low, high, bit, available);
}
extern "C" bool check_codes(const u8* lengths) {
    Huffman<19, 7> cl;
    if (cl.build(lengths, 19, 0, 0, 7, false)) return false;
    LengthCodes codes;
    codes.init(cl);
    for (u32 prefix = 0; prefix < 128; ++prefix) {
        const u8 input = u8(prefix);
        BitReader r = {&input, 7, 0, 0};
        const int expected = cl.decode(r);
        u32 width;
        const u32 actual = codes.decode(prefix, cl, width);
        if (r.error || actual != u32(expected) || width != r.pos) return false;
    }
    return true;
}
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
    lib = ctypes.CDLL(str(library))
    lib.check.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint]
    lib.check.restype = ctypes.c_int
    lib.offsets.argtypes = [ctypes.c_uint]
    lib.offsets.restype = ctypes.c_uint
    lib.lengths.argtypes = [ctypes.c_uint64, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
    lib.lengths.restype = ctypes.c_bool
    lib.check_codes.argtypes = [ctypes.c_char_p]
    lib.check_codes.restype = ctypes.c_bool
    return lib


def test_parallel_header_mask_matches_individual_fields(helpers):
    # The last HLIT bit for offset seven is bit fourteen.
    for word in range(1 << 15):
        expected = sum(1 << i for i in range(8)
                       if (word >> (i + 1)) & 3 == 2 and (word >> (i + 3)) & 31 <= 29)
        assert helpers.offsets(word) == expected


def test_code_length_sum_ignores_payload_and_rejects_short_tails(helpers):
    for bit in range(8):
        for count in range(4, 20):
            for last in range(8):
                # Two length-one codes form a complete tree, with the last
                # entry potentially in the high word or a partial triple.
                end = bit + 17 + 3 * count
                fields = [(0, bit + 13), (count - 4, 4), (1, 3),
                          (0, 3 * (count - 2)), (last, 3), (127, 7)]
                window = int.from_bytes(_bits(fields), "little")
                args = window & ((1 << 64) - 1), window >> 64, bit
                assert helpers.lengths(*args, end) == (last == 1)
                assert not helpers.lengths(*args, end - 1)


def test_all_code_lengths_across_word_boundary(helpers):
    # This complete tree uses each nonzero length. Rotate it through all
    # 19 positions, then change each field to break completeness.
    lengths = [1, 2, 3, 4, 5, 6, 7, 7] + [0] * 11
    for bit in range(8):
        end = bit + 17 + 3 * len(lengths)
        for _ in range(len(lengths)):
            fields = [(0, bit + 13), (15, 4)] + [(n, 3) for n in lengths]
            window = int.from_bytes(_bits(fields), "little")
            for i in range(-1, len(lengths)):
                value = window if i < 0 else window ^ (1 << (bit + 17 + 3 * i))
                assert helpers.lengths(value & ((1 << 64) - 1), value >> 64,
                                       bit, end) == (i < 0)
            lengths = lengths[1:] + lengths[:1]


def test_packed_ranges_match_scalar_decoder(helpers):
    # Enumerate every complete code-length histogram. At each depth, each
    # unused slot splits into two slots at the next depth.
    def histograms(depth, slots, leaves):
        if len(leaves) + slots > 19:
            return
        yield leaves + [depth] * slots
        if depth < 7:
            for used in range(slots):
                yield from histograms(depth + 1, 2 * (slots - used),
                                      leaves + [depth] * used)

    for leaves in histograms(1, 2, []):
        widths = bytes(reversed(leaves)).ljust(19, b"\0")
        assert helpers.check_codes(widths), leaves


def test_dynamic_validation_matches_tree_builder(helpers):
    validate = helpers.check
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
    # Make the two lengths used by the payload the deepest leaves of a
    # complete seven-bit tree. Exercise a short final code at EOF as well.
    for widths in ([7, 7, 6, 5, 4, 3, 2, 1], [7, 1, 7, 6, 5, 4, 3, 2]):
        lengths = widths + [0] * 11
        code = _codes(lengths)
        fields = _dynamic_header(257, 1, lengths)
        fields += [code[0]] * 256 + [code[1], code[1]]
        cases.append((fields, True))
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
