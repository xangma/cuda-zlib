# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT

"""Bounded GPU discovery and reconstruction of original raw Deflate streams.

The decoder parallelizes independent Deflate blocks and fixed-code tiles.
Fresh fixed summaries are requested only when the exact boundary chain needs
them. No host-generated block index, CPU inflation, or transcoding is used. The caller
compiles ``CUDA_SOURCE`` into a native JAX FFI library, sorts candidate metadata on
device, resolves backward roots on device, and verifies the original checksum.

Bit offsets use uint64; counts, output offsets, sizes and roots use uint32.
Output must be smaller than 2**31 bytes. Emission accepts the zlib header's
declared window size (raw Deflate uses 32768). A root is an earlier output index or
``0x80000000 | literal``. Emission never reads another block's root workspace.
Independent indexed chunks use 16-bit replay slots and write bytes directly.
They require no root buffers or refinement passes.

Initialize discover's count to zero; allocate starts[max_candidates]. A returned
count greater than capacity is an error, and must not be passed to other kernels.
Optional discovery gates must remain immutable during each kernel launch; null
gates retain raw Deflate discovery without framing validation.
All sorted candidate columns must use the same permutation. Empty blocks are
supported; block capacity is independent of output length. Speculative errors
are local; only errors on the exact boundary chain invalidate the stream.

``discover`` maps threads to bytes. ``describe_candidates`` and ``emit_blocks``
use shared tables per CTA. Dynamic candidates with replay storage can split
token parsing across a warp, accepting only exact, contiguous token ranges.
Replay uses one warp for ordinary streams and ``32 * REPLAY_LANES`` threads
for dense copies on high-expansion streams. ``emit_blocks`` owns accepted
blocks or fixed segments of at most
1 MiB decoded output. ``emit_blocks_warp`` owns larger ones, with lane zero
parsing and all lanes expanding long matches. Both emitters run with disjoint
output and status writes. ``fixed_summaries`` uses
32 threads per tile. ``emit_stored`` uses cooperative CTAs and follows both
emitters without clearing block statuses.
Counts and status gates stay on device. Grid stride supports bounded static
grids. ``select_chain`` uses one warp on the first pass and one thread for
fixed-block retries.
"""

STATUS_MESSAGES = {
    0: "success",
    1: "truncated Deflate payload",
    2: "reserved Deflate block type",
    3: "invalid Huffman tree",
    4: "invalid or reserved Huffman symbol",
    5: "invalid code-length repeat",
    6: "invalid backward distance or history",
    7: "decoded output exceeds the declared bound",
    9: "Deflate block workspace capacity exceeded",
    10: "dynamic block boundary was not discovered",
    11: "final decoded size differs from the declared size",
    12: "block endpoint or payload extent mismatch",
    13: "fixed-block tile summaries required",
}

FIXED_TILE_BYTES = 2048
FIXED_ENTRY_COUNT = 32
WARP_MIN_OUTPUT_BYTES = 1 << 20

KERNEL_NAMES = (
    "discover", "scan_prefixes", "validate_prefixes", "describe_candidates", "fixed_summaries", "select_chain",
    "emit_blocks", "emit_blocks_warp", "emit_stored",
)

CUDA_SOURCE = r'''
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

const u32 WARP_MIN_OUTPUT_BYTES = 1u << 20;

struct BitReader {
    const u8* data;
    u64 bits;
    u64 pos;
    u32 error;
    u64 cache;
    u32 cached;

    __device__ __forceinline__ u32 peek(u32 n) {
        // Requests are at most 16 bits. cached counts only bits proven within
        // [pos, bits), so this fast path preserves the slow path's bounds.
        if (!error && cached && n <= cached)
            return u32(cache) & ((1u << n) - 1);
        if (error || pos > bits || n > bits - pos) {
            error = 1;
            return 0;
        }
        if (!n) return 0;

        const u64 remaining = bits - pos;
        const u32 skip = u32(pos & 7);
        const u64 byte = pos >> 3;
        const u32 full_window_bits = 64 - skip;
        // Full windows retain 57..64 bits. Near EOF, read only real bytes.
        const u32 bytes = remaining >= full_window_bits ? 8u :
            u32((remaining + skip + 7) / 8);
        u64 word = 0;
        // Byte assembly is safe for arbitrary pointer alignment. No rounded-
        // down address or speculative read outside the payload is used.
        #pragma unroll
        for (u32 j = 0; j < 8; ++j)
            if (j < bytes) word |= u64(data[byte + j]) << (8 * j);
        cache = word >> skip;
        cached = remaining < full_window_bits ? u32(remaining) :
            full_window_bits;
        return u32(cache) & ((1u << n) - 1);
    }

    __device__ __forceinline__ void drop(u32 n) {
        cache >>= n;
        cached -= n;
        pos += n;
    }

    __device__ __forceinline__ u32 take(u32 n) {
        u32 value = peek(n);
        if (!error) drop(n);
        return value;
    }

    __device__ __forceinline__ void seek(u64 next) {
        pos = next;
        cache = 0;
        cached = 0;
    }
};

__device__ u32 reverse_code(u32 code, u32 length) {
#ifdef __CUDA_ARCH__
    return __brev(code) >> (32 - length);
#else
    code = ((code & 0x55555555u) << 1) | ((code >> 1) & 0x55555555u);
    code = ((code & 0x33333333u) << 2) | ((code >> 2) & 0x33333333u);
    code = ((code & 0x0f0f0f0fu) << 4) | ((code >> 4) & 0x0f0f0f0fu);
    code = ((code & 0x00ff00ffu) << 8) | ((code >> 8) & 0x00ff00ffu);
    code = (code << 16) | (code >> 16);
    return code >> (32 - length);
#endif
}

template<int N, int PrimaryBits> struct Huffman {
    u16 count[16];
    u16 symbols[N];
    // Packed length/symbol, zero for a longer code or an invalid prefix.
    u16 primary[1 << PrimaryBits];
    u32 maximum;
    u32 lookup;

    __device__ u32 build(const u8* lens, u32 n, u32 empty_ok,
                         u32 single_ok, u32 limit, bool make_lookup = true) {
        for (u32 i = 0; i < 16; ++i) count[i] = 0;
        maximum = 0;
        lookup = 0;
        if (n > N) return 3;
        for (u32 i = 0; i < n; ++i) {
            if (lens[i] > limit) return 3;
            ++count[lens[i]];
            if (lens[i] > maximum) maximum = lens[i];
        }
        if (!maximum) return empty_ok ? 0 : 3;
        int left = 1;
        for (u32 i = 1; i <= limit; ++i) {
            left = (left << 1) - count[i];
            if (left < 0) return 3;
        }
        if (left && !(single_ok && maximum == 1 && count[1] == 1))
            return 3;
        u16 offset[16];
        offset[1] = 0;
        for (u32 i = 1; i < 15; ++i)
            offset[i + 1] = offset[i] + count[i];
        for (u32 i = 0; i < n; ++i)
            if (lens[i]) symbols[offset[lens[i]]++] = u16(i);
        if (make_lookup) {
            for (u32 i = 0; i < (1u << PrimaryBits); ++i) primary[i] = 0;
            u32 code = 0, index = 0;
            for (u32 len = 1; len <= PrimaryBits; ++len) {
                for (u32 j = 0; j < count[len]; ++j) {
                    u32 reversed = reverse_code(code + j, len);
                    u16 entry = u16((len << 9) | symbols[index + j]);
                    for (u32 k = reversed; k < (1u << PrimaryBits);
                         k += 1u << len) primary[k] = entry;
                }
                index += count[len];
                code = (code + count[len]) << 1;
            }
            lookup = 1;
        }
        return 0;
    }

    __device__ __forceinline__ int decode(BitReader& r) const {
        if (lookup && !r.error && r.pos <= r.bits &&
            PrimaryBits <= r.bits - r.pos) {
            u16 entry = primary[r.peek(PrimaryBits)];
            if (entry) {
                r.drop(entry >> 9);
                return entry & 511;
            }
        }
        u32 code = 0, first = 0, index = 0;
        for (u32 len = 1; len <= maximum; ++len) {
            code |= r.take(1);
            if (r.error) return -1;
            if (code < first + count[len])
                return int(symbols[index + code - first]);
            index += count[len];
            first = (first + count[len]) << 1;
            code <<= 1;
        }
        r.error = 4;
        return -1;
    }

    __device__ __forceinline__ int decode_cached(
        BitReader& r, u32 maximum, u32 lookup) const {
        if (lookup && !r.error && r.pos <= r.bits &&
            PrimaryBits <= r.bits - r.pos) {
            u16 entry = primary[r.peek(PrimaryBits)];
            if (entry) {
                r.drop(entry >> 9);
                return entry & 511;
            }
        }
        u32 code = 0, first = 0, index = 0;
        for (u32 len = 1; len <= maximum; ++len) {
            code |= r.take(1);
            if (r.error) return -1;
            if (code < first + count[len])
                return int(symbols[index + code - first]);
            index += count[len];
            first = (first + count[len]) << 1;
            code <<= 1;
        }
        r.error = 4;
        return -1;
    }
};

struct DecodeTables {
    Huffman<288, 9> ll;
    Huffman<32, 6> dd;
    Huffman<19, 7> cl;
};

__device__ __forceinline__ u32 dynamic_header(
    BitReader& r, Huffman<19, 7>& cl, u32& nl, u32& nd, bool make_lookup) {
    nl = r.take(5) + 257;
    nd = r.take(5) + 1;
    u32 nc = r.take(4) + 4;
    if (r.error) return r.error;
    if (nl > 286) return 3;
    const u8 order[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
    u8 clens[19] = {0};
    for (u32 i = 0; i < nc; ++i) clens[order[i]] = u8(r.take(3));
    if (r.error) return r.error;
    return cl.build(clens, 19, 0, 0, 7, make_lookup);
}

// Lengths form one sequence across the literal/distance boundary. Repeat
// 16 keeps the previous value, including after a run of zeros.
template<class Reader>
__device__ __forceinline__ u32 length_repeat(
    Reader& r, int symbol, u32 i, u32 total, u32& value, u32& repeat) {
    if (symbol == 16) {
        if (!i) return 5;
        repeat = r.take(2) + 3;
    } else if (symbol == 17) {
        value = 0;
        repeat = r.take(3) + 3;
    } else if (symbol == 18) {
        value = 0;
        repeat = r.take(7) + 11;
    } else {
        return 4;
    }
    if (r.error) return r.error;
    return repeat > total - i ? 5 : 0;
}

__device__ u32 dynamic_tables(BitReader& r, Huffman<288, 9>& ll,
                              Huffman<32, 6>& dd, Huffman<19, 7>& cl) {
    u32 nl, nd;
    u32 err = dynamic_header(r, cl, nl, nd, true);
    if (err) return err;
    u8 lens[320];
    u32 i = 0;
    while (i < nl + nd) {
        int symbol = cl.decode(r);
        if (r.error) return r.error;
        if (symbol < 16) {
            lens[i++] = u8(symbol);
            continue;
        }
        u32 value = i ? lens[i - 1] : 0, repeat;
        err = length_repeat(r, symbol, i, nl + nd, value, repeat);
        if (err) return err;
        for (u32 j = 0; j < repeat; ++j) lens[i++] = u8(value);
    }
    if (!lens[256]) return 3;
    err = ll.build(lens, nl, 0, 1, 15);
    if (err) return err;
    // A literal-only dynamic block may declare no usable distance codes.
    return dd.build(lens + nl, nd, 1, 1, 15);
}

__device__ u32 fixed_tables(Huffman<288, 9>& ll, Huffman<32, 6>& dd) {
    u8 lens[288];
    for (u32 i = 0; i < 288; ++i)
        lens[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
    u32 err = ll.build(lens, 288, 0, 1, 15);
    for (u32 i = 0; i < 32; ++i) lens[i] = 5;
    return err ? err : dd.build(lens, 32, 0, 1, 15);
}

// Each scan thread loads one bounded bit window for eight possible starts.
// Test all eight BTYPE and HLIT fields at once. A dynamic block has
// bits 0,1 at offsets +1,+2 and HLIT 30/31 has ones at +4 through +7.
__device__ __forceinline__ u32 dynamic_offsets(u32 word) {
    u32 dynamic = ~(word >> 1) & (word >> 2);
    u32 pairs = (word >> 4) & (word >> 5);
    return dynamic & ~(pairs & (pairs >> 2)) & 255u;
}

__device__ __forceinline__ u32 length_count(u32 mask) {
#ifdef __CUDA_ARCH__
    return __popc(mask);
#else
    return __builtin_popcount(mask);
#endif
}

__device__ __forceinline__ bool valid_code_lengths(
    u64 low, u32 high, u32 bit, u32 available_bits) {
    u32 nc = u32((low >> (bit + 13)) & 15u) + 4;
    if (bit + 17 + 3 * nc > available_bits) return false;
    // At most 19 three-bit lengths fit in one word after the header.
    u64 lengths = (low >> (bit + 17)) | (u64(high) << (47 - bit));
    // Count each nonzero length across all 19 triples in parallel. A
    // length L occupies 128 >> L slots in the complete code-length tree.
    lengths &= (u64(1) << (3 * nc)) - 1;
    // Fold the last nine triples into the gaps between the first ten.
    // Each plane now fits in one 32-bit population count.
    constexpr u32 triples = 0x09249249u;
    const u32 lo = u32(lengths), hi = u32(lengths >> 29);
    const u32 a = (lo & triples) | (hi & (triples << 1));
    const u32 b = ((lo >> 1) & triples) | ((hi >> 1) & (triples << 1));
    const u32 c = ((lo >> 2) & triples) | ((hi >> 2) & (triples << 1));
    const u32 kraft = 64 * length_count( a & ~b & ~c)
                    + 32 * length_count(~a &  b & ~c)
                    + 16 * length_count( a &  b & ~c)
                    +  8 * length_count(~a & ~b &  c)
                    +  4 * length_count( a & ~b &  c)
                    +  2 * length_count(~a &  b &  c)
                    +      length_count( a &  b &  c);
    return kraft == 128;
}

// Exclusive end of each canonical range and the offset from code to
// symbol index. Unsigned addition cancels the subtracted first code.
template<int Limit> struct CanonicalRanges {
    u32 end[Limit + 1], offset[Limit + 1];

    template<int N, int B>
    __device__ __forceinline__ void init(const Huffman<N, B>& tree) {
        u32 first = 0, index = 0;
        #pragma unroll
        for (int n = 1; n <= Limit; ++n) {
            offset[n] = index - first;
            end[n] = first + tree.count[n];
            index += tree.count[n];
            first = end[n] << 1;
        }
    }
};

// The code-length alphabet has a complete tree with at most seven bits.
// Compare one reversed prefix against the ranges in registers, avoiding
// a 128-entry lookup table for each speculative header.
struct LengthCodes {
    u32 bias[2], offsets[2];

    __device__ __forceinline__ void init(const Huffman<19, 7>& cl) {
        CanonicalRanges<7> ranges;
        ranges.init(cl);
        bias[0] = bias[1] = offsets[0] = offsets[1] = 0;
        #pragma unroll
        for (u32 j = 0; j < 7; ++j) {
            const u32 shift = 8 * (j & 3);
            const u32 end = ranges.end[j + 1] << (6 - j);
            bias[j / 4] |= (128 - end) << shift;
            offsets[j / 4] |= (ranges.offset[j + 1] & 255) << shift;
        }
    }

    __device__ __forceinline__ u32 decode(
        u32 window, const Huffman<19, 7>& cl, u32& width) const {
        // Each byte's high bit flags code >= end. A seven-bit code plus
        // a bias of at most 128 cannot carry into the next byte. The last
        // end is 128 and the unused byte has zero bias, so rank is 0..6.
        const u32 code = reverse_code(window, 7);
        const u32 packed = code * 0x01010101u;
        const u32 rank = length_count((packed + bias[0]) & 0x80808080u) +
                         length_count((packed + bias[1]) & 0x80808080u);
        width = rank + 1;
#ifdef __CUDA_ARCH__
        const u32 offset = __byte_perm(offsets[0], offsets[1], rank);
#else
        const u32 offset = offsets[rank / 4] >> (8 * (rank & 3));
#endif
        // Only the low byte matters. The final symbol index is 0..18.
        return cl.symbols[(offset + (code >> (7 - width))) & 255];
    }
};

// Each code and its repeat count consume at most 14 bits together.
// A refill adds at most 16 bits to at most 13 unconsumed bits.
struct LengthWindow {
    u32 word, available, error;

    __device__ __forceinline__ void refill(const u8* data, u32& byte, u32 bytes) {
        if (available >= 14) return;
        if (bytes - byte >= 2) {
            word |= (u32(data[byte]) | (u32(data[byte + 1]) << 8)) << available;
            byte += 2;
            available += 16;
        } else if (byte < bytes) {
            word |= u32(data[byte++]) << available;
            available += 8;
        }
    }

    __device__ __forceinline__ u32 take(u32 n) {
        if (n > available) {
            error = 1;
            return 0;
        }
        const u32 value = word & ((1u << n) - 1);
        word >>= n;
        available -= n;
        return value;
    }
};

__device__ __noinline__ bool dynamic_valid(const u8* data, u32 bytes,
                                         u64 start) {
    BitReader r = {data, u64(bytes) * 8, start + 3, 0};
    Huffman<19, 7> cl;
    u32 nl, nd;
    if (dynamic_header(r, cl, nl, nd, false)) return false;
    LengthCodes codes;
    codes.init(cl);
    u32 byte = u32(r.pos >> 3);
    if (byte == bytes) return false;
    const u32 skip = u32(r.pos & 7);
    LengthWindow window = {u32(data[byte++]) >> skip, 8 - skip, 0};

    // A length L consumes 2^(15-L) slots in a complete tree. Count runs
    // directly so speculative headers need neither expanded lengths nor
    // literal/distance symbol tables. Carry any split run into the next tree.
    constexpr u32 full = 1u << 15;
    u32 i = 0, value = 0, repeat = 0;
    for (u32 tree = 0; tree < 2; ++tree) {
        const u32 end = tree ? nl + nd : nl;
        u32 slots = 0, used = 0;
        while (i < end) {
            if (!repeat) {
                window.refill(data, byte, bytes);
                u32 width;
                const u32 symbol = codes.decode(window.word, cl, width);
                window.take(width);
                if (window.error) return false;
                if (symbol < 16) {
                    value = symbol;
                    repeat = 1;
                } else if (length_repeat(window, symbol, i, nl + nd, value, repeat)) {
                    return false;
                }
            }
            u32 n = repeat < end - i ? repeat : end - i;
            if (value) {
                slots += n * (full >> value);
                if (slots > full) return false;
                used += n;
            } else if (i <= 256 && i + n > 256) {
                return false;  // Missing end-of-block symbol.
            }
            i += n;
            repeat -= n;
        }
        // Match Huffman::build's single one-bit code and empty distance cases.
        if (slots != full && !(used == 1 && slots == full / 2) &&
            !(tree && !used)) return false;
    }
    return true;
}

struct BlockInfo {
    u64 end;
    u32 size;
    u32 final;
    u32 status;
    u32 external;
};

// A fixed token spans at most 32 bits. After crossing a tile boundary, its
// next token therefore starts within the next tile's first 32 positions.
// Summaries follow adjacent fixed blocks too, avoiding a serial partial-tile
// parse at every original block boundary. The first EOB is retained separately
// because a speculative tile entry does not know its current block's BFINAL.
struct FixedSummary {
    u64 end;
    u64 first_end;
    u32 size;
    u32 first_size;
    u32 flags;
    u32 status;
};
const u64 FIXED_SEGMENT = u64(1) << 63;
const u64 FIXED_FINAL = u64(1) << 62;
const u64 FIXED_POSITION = FIXED_FINAL - 1;

__device__ __forceinline__ int fixed_token(
    BitReader& r, const DecodeTables& tables, u32& size, u32& distance,
    u32 window_bytes = 32768) {
    int symbol = tables.ll.decode(r);
    size = 0;
    distance = 0;
    if (r.error || symbol == 256) return symbol;
    if (symbol < 256) { size = 1; return symbol; }
    if (symbol < 257 || symbol > 285) { r.error = 4; return symbol; }
    const u16 length_base[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,
        59,67,83,99,115,131,163,195,227,258};
    const u8 length_extra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
    const u16 distance_base[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,
        513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
    const u8 distance_extra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
    u32 index = u32(symbol - 257);
    size = length_base[index] + r.take(length_extra[index]);
    if (r.error) return symbol;
    int ds = tables.dd.decode(r);
    if (r.error) return symbol;
    if (ds < 0 || ds > 29) { r.error = 4; return symbol; }
    distance = distance_base[ds] + r.take(distance_extra[ds]);
    if (!r.error && (!distance || distance > window_bytes)) r.error = 6;
    return symbol;
}

// In some dynamic blocks both length 258 (symbol 285, no extra bits)
// and distance one (symbol 0) have one-bit codes. The length bit can
// be 0 or 1. Distance zero in the Huffman alphabet sorts first.
__device__ __forceinline__ u32 cached_repeats(
    BitReader& r, const DecodeTables& tables, u32 available, u64 end) {
    const u32 bit = u32(r.cache) & 1u;
    if (!tables.ll.lookup || !tables.dd.lookup ||
        tables.ll.primary[bit] != ((1u << 9) | 285u) ||
        tables.dd.primary[0] != (1u << 9)) return 0;
    // Count complete pairs up to the first differing bit. The sentinel
    // caps the run at 30 more matches so it fits the 8192-byte emitter.
    const u64 different = r.cache ^ (bit ? 0x5555555555555555ull : 0);
    u32 count = (__ffsll(different | (1ull << 60)) - 1) / 2;
    if (count > r.cached / 2) count = r.cached / 2;
    if (count * 258 > available || r.pos + count * 2 > end) return 0;
    r.drop(count * 2);
    return count;
}

// Across a full run of two-bit matches the seed stays the same. Look
// ahead through at most four windows so a warp can expand up to 121
// tokens per seed read. A different code remains for normal decoding.
__device__ __forceinline__ u32 repeat_windows(
    BitReader& r, const DecodeTables& tables, u32 available, u64 end) {
    u32 total = cached_repeats(r, tables, available, end);
    if (!total) return 0;
    #pragma unroll 1
    for (u32 i = 1; i < 4 && r.pos + 2 <= end; ++i) {
        r.peek(2);
        const u32 more = cached_repeats(r, tables, available - 258 * total, end);
        if (!more) break;
        total += more;
    }
    return total;
}

__device__ __forceinline__ u32 extend_repeat_run(
    BitReader& r, const DecodeTables& tables, u32 length, u32 available,
    u32 window_bytes, u64 end) {
    // Consecutive distance-one matches share the same preceding seed. Keep
    // runs bounded, and leave every other token (including errors/EOB) for
    // the ordinary parser so its checks and failure precedence are preserved.
    const u32 repeats = repeat_windows(r, tables, available - length, end);
    if (repeats) return length + 258 * repeats;
    while (length < 8192 && r.pos < end) {
        const BitReader saved = r;
        u32 next_length, next_distance;
        const int symbol = fixed_token(r, tables, next_length, next_distance,
                                       window_bytes);
        if (r.error || symbol == 256 || next_distance != 1 || r.pos > end ||
            next_length > available - length || next_length > 8192 - length) {
            r = saved;
            break;
        }
        length += next_length;
    }
    return length;
}

__device__ FixedSummary scan_fixed_region(
    BitReader& r, u64 tile_end, const DecodeTables& tables) {
    FixedSummary info = {r.pos, ~u64(0), 0, 0, 0, 0};
    u32 ended = 0, final = 2, kind = 0;
    while (r.pos < tile_end && !r.error) {
        u32 size, distance;
        int symbol = fixed_token(r, tables, size, distance);
        if (r.error) break;
        if (symbol != 256) { info.size += size; continue; }
        if (info.first_end == ~u64(0)) {
            info.first_end = r.pos;
            info.first_size = info.size;
        }
        ++ended;
        if (final == 1) { kind = 2; break; }
        // Leave a header to the exact chain when its type is not fixed or
        // when its start lies at/beyond the tile boundary.
        if (r.pos >= tile_end) { kind = 1; break; }
        u64 header = r.pos;
        u32 next_final = r.take(1), type = r.take(2);
        if (r.error) break;
        if (type != 1) { r.seek(header); kind = 1; break; }
        final = next_final;
    }
    info.end = r.pos;
    info.flags = kind | (final << 2) | (ended << 4);
    info.status = r.error;
    return info;
}

// Overlapping DEFLATE matches repeat the distance-byte seed preceding the
// match. Read only that seed so emission never depends on its own stores.
__device__ __forceinline__ void emit_match_roots(
    u32* roots, u32 prefix, u32 begin, u32 distance, u32 length) {
    u32 first = begin - distance;
    if (distance == 1) {
        u32 value = first < prefix ? first : roots[first];
        for (u32 j = 0; j < length; ++j) roots[begin + j] = value;
    } else if (length == 3 && distance >= 3) {
        // Independent seed reads can overlap before publishing this short match.
        const u32 a = first < prefix ? first : roots[first];
        const u32 b = first + 1 < prefix ? first + 1 : roots[first + 1];
        const u32 c = first + 2 < prefix ? first + 2 : roots[first + 2];
        roots[begin] = a;
        roots[begin + 1] = b;
        roots[begin + 2] = c;
    } else if (length >= 4 && distance >= length) {
        // All seeds precede this match. Read independent roots before stores
        // so their memory latency can overlap, including prefix straddles.
        // Cover a partial tail with a full group ending at the match
        // boundary. Repeated stores copy the same immutable seed values.
        u32 j = 0;
        for (; j + 8 <= length; j += 8) {
            const u32 source = first + j;
            const u32 a = source < prefix ? source : roots[source];
            const u32 b = source + 1 < prefix ? source + 1 : roots[source + 1];
            const u32 c = source + 2 < prefix ? source + 2 : roots[source + 2];
            const u32 d = source + 3 < prefix ? source + 3 : roots[source + 3];
            const u32 e = source + 4 < prefix ? source + 4 : roots[source + 4];
            const u32 f = source + 5 < prefix ? source + 5 : roots[source + 5];
            const u32 g = source + 6 < prefix ? source + 6 : roots[source + 6];
            const u32 h = source + 7 < prefix ? source + 7 : roots[source + 7];
            roots[begin + j] = a;
            roots[begin + j + 1] = b;
            roots[begin + j + 2] = c;
            roots[begin + j + 3] = d;
            roots[begin + j + 4] = e;
            roots[begin + j + 5] = f;
            roots[begin + j + 6] = g;
            roots[begin + j + 7] = h;
        }
        for (; j < length; j += 4) {
            const u32 offset = j + 4 <= length ? j : length - 4;
            const u32 source = first + offset;
            const u32 a = source < prefix ? source : roots[source];
            const u32 b = source + 1 < prefix ? source + 1 : roots[source + 1];
            const u32 c = source + 2 < prefix ? source + 2 : roots[source + 2];
            const u32 d = source + 3 < prefix ? source + 3 : roots[source + 3];
            roots[begin + offset] = a;
            roots[begin + offset + 1] = b;
            roots[begin + offset + 2] = c;
            roots[begin + offset + 3] = d;
        }
    } else {
        u32 source = first;
        for (u32 j = 0; j < length; ++j) {
            roots[begin + j] = source < prefix ? source : roots[source];
            if (++source == begin) source = first;
        }
    }
}

__device__ BlockInfo emit_fixed_segment(
    const u8* data, u32 bytes, u64 start, u64 end, u32 limit, u32 prefix,
    u32* roots, DecodeTables& tables, u32 window_bytes, u32 final) {
    BitReader r = {data, u64(bytes) * 8, start, 0};
    BlockInfo result = {start, 0, 0, fixed_tables(tables.ll, tables.dd), 0};
    if (result.status) return result;
    while (r.pos < end && !r.error) {
        u32 size, distance;
        int symbol = fixed_token(r, tables, size, distance, window_bytes);
        if (r.error) break;
        if (symbol == 256) {
            if (r.pos == end) break;
            if (final) { r.error = 12; break; }
            final = r.take(1);
            u32 type = r.take(2);
            if (!r.error && type != 1) r.error = 12;
            continue;
        }
        if (size > limit - result.size) { r.error = 7; break; }
        if (!distance) roots[prefix + result.size] = 0x80000000u | u32(symbol);
        else {
            if (distance > prefix + result.size) { r.error = 6; break; }
            if (distance > result.size) result.external = 1;
            emit_match_roots(roots, prefix, prefix + result.size,
                             distance, size);
        }
        result.size += size;
    }
    result.end = r.pos;
    result.status = r.error;
    if (!result.status && r.pos != end) result.status = 12;
    return result;
}

__device__ __forceinline__ void emit_warp_match(
    u32* roots, u32 prefix, u32 begin, u32 distance, u32 length, u32 mask) {
    u32 lane = threadIdx.x, first = begin - distance;
    if (distance == 1) {
        u32 value = 0;
        if (!lane) value = first < prefix ? first : roots[first];
        value = __shfl_sync(mask, value, 0);
        // Align the middle to 16 bytes, retaining bounded scalar ends.
        u32 head = (4 - (begin & 3u)) & 3u;
        if (head > length) head = length;
        if (lane < head) roots[begin + lane] = value;
        const u32 vectors = (length - head) / 4;
        uint4* aligned = reinterpret_cast<uint4*>(roots + begin + head);
        const uint4 repeated = {value, value, value, value};
        for (u32 j = lane; j < vectors; j += 32) aligned[j] = repeated;
        const u32 tail = head + vectors * 4;
        if (lane < length - tail) roots[begin + tail + lane] = value;
    } else {
        // Compute modulo only once per lane, then advance within the seed.
        // Every source precedes begin, even when length exceeds distance.
        u32 source = first + lane % distance, stride = 32 % distance;
        for (u32 j = lane; j < length; j += 32) {
            roots[begin + j] = source < prefix ? source : roots[source];
            source += stride;
            if (source >= begin) source -= distance;
        }
    }
}

__device__ __noinline__ BlockInfo emit_warp_block(
    const u8* data, u32 bytes, u64 start, u64 end, u32 limit, u32 prefix,
    u32* roots, DecodeTables& tables, u32 window_bytes, bool segment,
    u32 final) {
    const u32 mask = blockDim.x >= 32 ? 0xffffffffu : (1u << blockDim.x) - 1u;
    const u32 lane = threadIdx.x;
    BitReader r = {data, u64(bytes) * 8, start, 0};
    BlockInfo result = {start, 0, 0, 0, 0};
    if (!lane) {
        u32 type = 1;
        if (!segment) {
            result.final = r.take(1);
            type = r.take(2);
        }
        if (!r.error) {
            if (type == 3) r.error = 2;
            else if (type == 0) r.error = 12;  // Handled by emit_stored.
            else r.error = type == 1 ? fixed_tables(tables.ll, tables.dd) :
                dynamic_tables(r, tables.ll, tables.dd, tables.cl);
        }
    }
    while (true) {
        u32 length = 0, distance = 0, begin = 0;
        if (!lane) {
            // Literals and short matches remain serial: only a long match
            // or termination makes the other lanes rendezvous with the parser.
            while (!r.error && (!segment || r.pos < end)) {
                u32 size, token_distance;
                int symbol = fixed_token(r, tables, size, token_distance,
                                         segment ? window_bytes : 32768);
                if (r.error) break;
                if (symbol == 256) {
                    if (!segment || r.pos == end) break;
                    if (final) { r.error = 12; break; }
                    final = r.take(1);
                    u32 type = r.take(2);
                    if (!r.error && type != 1) r.error = 12;
                    continue;
                }
                if (size > limit - result.size) { r.error = 7; break; }
                if (!token_distance) {
                    roots[prefix + result.size] = 0x80000000u | u32(symbol);
                } else {
                    if (token_distance > window_bytes ||
                        token_distance > prefix + result.size) {
                        r.error = 6; break;
                    }
                    if (token_distance > result.size) result.external = 1;
                    if (size >= 32 && blockDim.x >= 32) {
                        length = token_distance == 1 ? extend_repeat_run(
                            r, tables, size, limit - result.size, window_bytes,
                            segment ? end : r.bits) : size;
                        distance = token_distance;
                        begin = prefix + result.size;
                        result.size += length;
                        break;
                    }
                    emit_match_roots(roots, prefix, prefix + result.size,
                                     token_distance, size);
                }
                result.size += size;
            }
        }
        length = __shfl_sync(mask, length, 0);
        if (!length) break;  // Includes every parser error and EOB.
        distance = __shfl_sync(mask, distance, 0);
        begin = __shfl_sync(mask, begin, 0);
        // Shuffles alone do not order memory. Publish the parser's literal
        // and short-match roots before seed reads, and finish this match
        // before the next token can consume any of its roots.
        __syncwarp(mask);
        emit_warp_match(roots, prefix, begin, distance, length, mask);
        __syncwarp(mask);
    }
    if (!lane) {
        result.end = r.pos;
        result.status = r.error;
        if (!result.status && r.pos != end) result.status = 12;
    }
    return result;
}

// A slot of 16384 tokens usually covers a standard zlib block. Double
// the width when all dynamic candidates fit, including for cuda-zlib's
// 32 KiB chunks. Exhausting a slot or the pool falls back to reparsing.
constexpr u32 REPLAY_TOKENS = 16384;
struct Replay {
    u32* words;              // Alternate roots, free until refinement.
    u32* next;
    u32 slots;
    u64* entries;            // Reuse unsorted keys for (offset << 32) | count.
    const u64* starts;
    const u32* candidates;
    const u32* dynamic_count;
    u32* groups;             // One bit per 32 output bytes in the sort scratch.
    u32 target_limit;        // Maximum block count for marking dense seeds.

    // Match the first exact candidate, just as in select_chain. Zero also
    // covers stored blocks, fixed segments, empty blocks and cache misses.
    __device__ u64 lookup(u64 start) const {
        if (!slots) return 0;
        u32 lo = 0, hi = *candidates;
        while (lo < hi) {
            u32 mid = lo + (hi - lo) / 2;
            if (starts[mid] < start) lo = mid + 1;
            else hi = mid;
        }
        return lo < *candidates && starts[lo] == start ? entries[lo] : 0;
    }
};

// Non-replay emitters use bit zero for unresolved history.
constexpr u32 SPARSE_REFERENCES = 2u;
constexpr u32 REPLAY_LANES = 16;
constexpr u32 DENSE_BYTES_PER_TOKEN = 8;

// A match seed covers at most 258 bytes, touching up to 10 groups
// in one or two bitmap words.
__device__ __forceinline__ void mark_seed(u32* groups, u32 begin, u32 length) {
    const u32 first = begin >> 5, last = (begin + length - 1) >> 5;
    const u32 bits = (2u << (last - first)) - 1u;
    atomicOr(groups + (first >> 5), bits << (first & 31));
    if ((last >> 5) != (first >> 5))
        atomicOr(groups + (last >> 5), bits >> (32 - (first & 31)));
}

// Indexed chunks reserve one 16-bit slot per output byte. Literals and
// matches at distances 1..64 use one slot. Longer distances use two, less
// than the minimum match length. The extension has a distinct tag so a
// group can start on either half, including across a vector store.
//   0..255: literal                  256..511: length extension
//   512..: (distance+1, length-3)    bit 15 set: distance-1, then extension
__device__ __forceinline__ u32 token_slots(u32 token) {
    return 1 + ((token >> 16) > 64);
}

__device__ __forceinline__ u32 pack_token(u32 token) {
    const u32 d = token >> 16;
    if (!d) return token;
    const u32 len = (token & 65535u) - 3;
    if (d <= 64) return ((d + 1) << 8) | len;
    return ((256 + len) << 16) | 0x8000u | (d - 1);
}

__device__ __forceinline__ u32 store_token(u16* p, u32 token) {
    const u32 packed = pack_token(token);
    p[0] = packed;
    if (packed >> 16) p[1] = packed >> 16;
    return token_slots(token);
}

__device__ __forceinline__ u32 load_token(const u16* p) {
    const u32 x = *p;
    if (x >= 32768) return (((x & 32767u) + 1) << 16) | (p[1] - 256 + 3);
    if (x >= 512) return (((x >> 8) - 1) << 16) | ((x & 255) + 3);
    return min(x, 256u);  // 256 skips the length extension.
}

__device__ __forceinline__ u32 load_token(const u32* p) { return *p; }

__device__ __forceinline__ u32 store_token(u32* p, u32 token) {
    *p = token;
    return 1;
}

// Sample the first group before choosing a replay loop. Equal matches
// form a chain only if the second refers to the start of the first.
template <class Slot>
__device__ __forceinline__ bool has_match_runs(const Slot* tokens) {
    const u32 token = load_token(tokens + threadIdx.x);
    const u32 between = __shfl_up_sync(0xffffffffu, token, 1);
    const u32 prior = __shfl_up_sync(0xffffffffu, token, 2);
    const u32 gap = (between >> 16) ? (between & 65535u) : 1;
    const bool repeat = threadIdx.x >= 2 && token == prior &&
                        (token >> 16) == (token & 65535u) + gap;
    return __popc(__ballot_sync(0xffffffffu, repeat)) >= 8;
}

// Sixteen alternating literals and identical matches of length D-1 at
// distance D repeat the same D-1 roots. Each lane keeps one root across
// groups and writes successive rows of 32 adjacent output positions.
struct ReplayRun {
    u32 key = 0, root = 0;

    // Zero consumed bytes leaves the entire group for the ordinary scan.
    template <class Word>
    __device__ __forceinline__ u32 emit(u32 token, u32 base, u32 prefix, u32 end,
        u32 window, Word* roots, u32* groups, bool& external) {
        constexpr u32 mask = 0xffffffffu;
        const u32 lane = threadIdx.x;
        const u32 matches = __ballot_sync(mask, token >> 16);
        if (matches != 0xaaaaaaaau && matches != 0x55555555u) return 0;
        // Phase is one if a match comes first and the literal comes last.
        const u32 phase = matches & 1;
        const u32 match = __shfl_sync(mask, token, phase ^ 1u);
        const u32 stride = match >> 16;
        const u32 first = base + 1 - phase;
        if ((stride != 4 && stride != 8) || (match & 65535u) + 1 != stride ||
            stride > window || stride > first || base + 16 * stride > end ||
            !__all_sync(mask, token < 256 || token == match)) return 0;

        const u32 offset = lane & (stride - 1);
        const bool literal = offset == (phase ? stride - 1 : 0);
        if (key != stride + phase) {
            // Only completed groups of this block can supply roots directly.
            // Leave earlier bytes as links and mark their shared seed once.
            if (!literal) {
                const u32 source = base + offset - stride;
                root = source < prefix ? source : roots[source];
            }
            if (first - stride < prefix) {
                external = true;
                if (!lane && groups) mark_seed(groups, first - stride, stride - 1);
            }
            key = stride + phase;
        }
        const u32 shift = stride == 4 ? 2 : 3;
        for (u32 j = lane; j < 16 * stride; j += 32) {
            const u32 byte = __shfl_sync(mask, token, 2 * (j >> shift) + phase);
            const u32 tag = sizeof(Word) == 1 ? 0 : 0x80000000u;
            roots[base + j] = literal ? tag | byte : root;
        }
        __syncwarp(mask);
        return 16 * stride;
    }
};

// Only completed bytes in this chunk can supply a match. Publish every
// token whose seed is ready, then advance to the first blocked token.
// Its seed ends at or before its start, so each round makes progress.
// All warps in a wide CTA scan the same group and take the same barriers.
template <u32 Width>
__device__ __forceinline__ void emit_indexed_group(
    u8* output, u32 ready, u32 begin, u32 length, u32 distance, u32 token) {
    constexpr u32 mask = 0xffffffffu;
    bool pending = length != 0;
    while (true) {
        const bool wait = pending && distance && begin - distance + min(distance, length) > ready;
        const u32 blocked = __ballot_sync(mask, wait);
        u32 dst = begin, n = pending && !wait ? length : 0, d = distance;
        u32 value = token;
        if constexpr (Width > 1) {
            const u32 owner = threadIdx.x / Width;
            dst = __shfl_sync(mask, dst, owner);
            n = __shfl_sync(mask, n, owner);
            value = __shfl_sync(mask, value, owner);
            d = value >> 16;
        }
        const u32 rank = threadIdx.x % Width;
        if (n && !d) {
            if (!rank) output[dst] = value;
        } else if (n) {
            // Overlapping copies repeat only the seed preceding the match.
            u32 src = dst - d + (rank < d ? rank : rank % d);
            const u32 step = Width <= d ? Width : Width % d;
            for (u32 j = rank; j < n; j += Width) {
                output[dst + j] = output[src];
                src += step;
                if (src >= dst) src -= d;
            }
        }
        if constexpr (Width > 1) __syncthreads();
        else __syncwarp(mask);
        if (!blocked) break;
        pending = wait;
        ready = __shfl_sync(mask, begin, __ffs(blocked) - 1);
    }
}

// Only complete, successfully described dynamic blocks have entries.
// Replay validates the actual prefix and declared window, both unknown to
// the speculative parser. A token holds a literal or (distance << 16)|length.
template <u32 Width, bool Mark, bool Fold = false, class Slot, class Word>
__device__ __noinline__ void replay_tokens(
    const Slot* tokens, u32 count, u32 prefix, u32 size, u32 window,
    Word* roots, u32* status, u32 blocks, u32* groups, bool sparse) {
    constexpr bool Independent = sizeof(Slot) == sizeof(u16);
    static_assert(Independent == (sizeof(Word) == sizeof(u8)));
    constexpr u32 mask = 0xffffffffu;
    const u32 lane = threadIdx.x & 31u;
    u32 base = prefix;
    ReplayRun run;
    bool external = false;
    for (u32 t = 0; t < count; t += 32) {
        // Each warp scans the same 32 slots. All warps see the same
        // distances and extents, so an error exits the entire CTA together.
        const bool valid = t + lane < count;
        if constexpr (Independent && Width == 1 && !Fold) {
            const u32 literal = valid ? tokens[t + lane] : 0;
            if (t + 32 <= count && __all_sync(mask, literal < 256) && base + 32 <= prefix + size) {
                roots[base + lane] = literal;
                __syncwarp(mask);
                base += 32;
                continue;
            }
        }
        u32 token = valid ? load_token(tokens + t + lane) : 0;
        u32 distance = token >> 16;
        u32 length = !valid || (Independent && token == 256) ? 0 :
                     distance ? token & 65535u : 1;
        if constexpr (Fold) {
            static_assert(Width == 1);
            if (t + 32 <= count) {
                const u32 bytes = run.emit(token, base, prefix, prefix + size,
                                           window, roots, groups, external);
                if (bytes) {
                    base += bytes;
                    continue;
                }
            }
            run.key = 0;
        }
        u32 scan = length;
        #pragma unroll
        for (u32 step = 1; step < 32; step *= 2) {
            const u32 lower = __shfl_up_sync(mask, scan, step);
            if (lane >= step) scan += lower;
        }
        u32 begin = base + scan - length;
        const u32 end = base + __shfl_sync(mask, scan, 31);
        // Indexed replay receives a chunk-local buffer and a zero prefix,
        // so the same distance test also enforces independent history.
        if (__any_sync(mask, distance > window || distance > begin) || end > prefix + size) {
            if (!threadIdx.x) {
                status[0] = end > prefix + size ? 12 : 6;
                status[blocks] = 0;
            }
            return;
        }
        bool head = true;
        if constexpr (Fold) {
            // Check original distances above. A match starting at the
            // source of an identical later match must end before it.
            // Both can copy the first match's seed, even when that
            // shortcut is longer than the advertised window.
            const u32 prior = __shfl_up_sync(mask, token, 2);
            const u32 pos = __shfl_up_sync(mask, begin, 2);
            const u32 source = begin - distance;
            head = lane < 2 || !distance || token != prior || source != pos;
            // Each parity has a head in the first two lanes. Ballot
            // only within this group, including a partial final group.
            const u32 heads = __ballot_sync(mask, head);
            const u32 parity = (lane & 1) ? 0xaaaaaaaau : 0x55555555u;
            const u32 through = mask >> (31 - lane);
            const u32 first = 31 - __clz(heads & through & parity);
            distance = begin - __shfl_sync(mask, source, first);
        }
        if constexpr (Independent) {
            emit_indexed_group<Width>(roots, base, begin, length, distance, token);
            base = end;
            continue;
        }
        if (distance) {
            const u32 seed = begin - distance;
            const u32 span = min(distance, length);
            const bool link = seed < prefix || seed + span > base;
            external |= link;
            // A copied root from an earlier group is a literal or a link
            // whose target was already marked. Only new links need bits.
            // Each warp sees the same tokens, so the first warp suffices.
            if (Mark && groups && link && head && threadIdx.x < 32)
                mark_seed(groups, seed, span);
        }
        if constexpr (Width > 1) {
            // Give each token adjacent lanes for coalesced writes. Keep
            // the group boundary so all earlier roots remain available.
            const u32 owner = threadIdx.x / Width;
            begin = __shfl_sync(mask, begin, owner);
            token = __shfl_sync(mask, token, owner);
            length = __shfl_sync(mask, length, owner);
            distance = token >> 16;
        }
        const u32 rank = threadIdx.x % Width;
        if (!distance) {
            if (!rank && length) roots[begin] = 0x80000000u | token;
        } else if constexpr (Width == 1) {
            u32 source = begin - distance;
            for (u32 j = 0; j < length; ++j) {
                roots[begin + j] = source >= prefix && source < base ? roots[source] : source;
                if (++source == begin) source -= distance;
            }
        } else {
            // Overlapping matches repeat the seed preceding this token.
            // Reduce rank and stride once so each step wraps at most once.
            u32 source = begin - distance + (rank < distance ? rank : rank % distance);
            const u32 step = Width <= distance ? Width : Width % distance;
            for (u32 j = rank; j < length; j += Width) {
                roots[begin + j] = source >= prefix && source < base ? roots[source] : source;
                source += step;
                if (source >= begin) source -= distance;
            }
        }
        // Only completed groups in the same block can be read directly.
        // All other roots remain backward indices for refinement.
        if constexpr (Width > 1) __syncthreads();
        else __syncwarp(mask);
        base = end;
    }
    external = __any_sync(mask, external);
    if (!threadIdx.x) {
        status[0] = base == prefix + size ? 0 : 12;
        status[blocks] = external ? (sparse ? SPARSE_REFERENCES : 1u) : 0u;
    }
}

// Dispatch once per block to keep the ordinary token loop free of
// bitmap checks. Each match saves at least two tokens, so size - count
// below 1/32 of the output bounds the matched fraction at 3/64.
template <u32 Width>
__device__ __forceinline__ void emit_replay(
    const Replay& replay, u64 ticket, u32 prefix, u32 size, u32 window,
    u32* roots, u32* status, u32 blocks) {
    const u32* tokens = replay.words + (ticket >> 32);
    const u32 count = u32(ticket);
    const bool sparse = blocks <= replay.target_limit || size - count <= size / 32;
    if constexpr (Width == 1) {
        if (!sparse && count >= 32 && has_match_runs(tokens)) {
            replay_tokens<1, true, true>(tokens, count, prefix, size, window,
                roots, status, blocks, replay.groups, replay.groups != nullptr);
            return;
        }
    }
    if (replay.groups && sparse)
        replay_tokens<Width, true>(tokens, count, prefix, size, window,
            roots, status, blocks, replay.groups, true);
    else
        replay_tokens<Width, false>(tokens, count, prefix, size, window,
            roots, status, blocks, nullptr, sparse);
}

// The DEFLATE body and the first code in a block can both be unaligned.
__device__ __forceinline__ u32 replay_word(const u8* p) {
    return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
}

// A one-bit zero code in each tree can describe a complete match in
// two bits when neither symbol needs extra bits. Other blocks use the
// ordinary primary-table loop without testing for pairs per literal.
__device__ __forceinline__ u32 short_match_token(const DecodeTables& tables) {
    if (!tables.dd.lookup) return 0;
    const u32 ll = tables.ll.primary[0], dd = tables.dd.primary[0];
    if ((ll >> 9) != 1 || (dd >> 9) != 1) return 0;
    const u32 index = (ll & 511u) - 257u, distance = (dd & 511u) + 1u;
    if (index >= 8 || distance > 4) return 0;
    return (distance << 16) | (index + 3);
}

// Record complete dynamic tokens while both codes fit their primary tables.
// Leave the first miss, end marker or short tail for the checked parser.
template <bool Pairs, class Slot>
__device__ __forceinline__ void record_primary(
    BitReader& r, const DecodeTables& tables, Slot* tokens, u32 capacity,
    u32& count, u32& produced, u32 limit, u32 pair = 0) {
    // A dynamic block can have an empty distance tree. Its primary table
    // is uninitialized. The literal/length table always contains EOB.
    if (!tables.dd.lookup) return;
    const u8* input = r.data + (r.pos >> 3);
    u64 remaining = (r.bits >> 3) - (r.pos >> 3);
    u32 used = u32(r.pos & 7);
    // Each token consumes at least one bit and produces at most 258 bytes.
    // Reserve the worst case for 32 starting positions before each group.
    constexpr u32 reserve = sizeof(Slot) == 2 ? 64 : 32;
    if (remaining < 16 || capacity - count < reserve || limit - produced < 32 * 258)
        return;
    u32 lo = replay_word(input);
    u32 hi = replay_word(input + 4);
    u32 next = replay_word(input + 8);
    do {
        const u32 ahead = replay_word(input + 12);
        const u64 window = lo | (u64(hi) << 32);
        while (used < 32) {
            const u32 bits = __funnelshift_r(lo, hi, used);
            const u32 entry = tables.ll.primary[bits & 511u];
            const u32 symbol = entry & 511u;
            if (!entry || symbol == 256) break;
            u32 n = entry >> 9;
            u32 token = symbol, length = 1;
            if (symbol > 256) {
                // A validated dynamic tree ends at symbol 285 or earlier.
                const u32 i = symbol - 257;
                if (i < 8) {
                    length = i + 3;
                } else if (i == 28) {
                    length = 258;
                } else {
                    const u32 extra = (i >> 2) - 1;
                    length = 3 + ((4 + (i & 3)) << extra)
                               + ((bits >> n) & ((1u << extra) - 1));
                    n += extra;
                }
                const u32 d = tables.dd.primary[(bits >> n) & 63u];
                const u32 j = d & 511u;
                if (!d || j > 29) break;
                n += d >> 9;
                u32 distance = j + 1;
                if (j >= 4) {
                    // A hit can span 33 bits (9 + 5 + 6 + 13). Read the
                    // distance extras from the full window even at bit 31.
                    const u32 extra = (j >> 1) - 1;
                    distance = 1 + ((2 + (j & 1)) << extra)
                                 + (u32(window >> (used + n)) & ((1u << extra) - 1));
                    n += extra;
                }
                token = (distance << 16) | length;
            } else if constexpr (Pairs) {
                // The second token must start in this 32-bit group too.
                if (used + n < 32 && ((bits >> n) & 3u) == 0) {
                    tokens[count++] = symbol;
                    ++produced;
                    token = pair;
                    length = pair & 65535u;
                    n += 2;
                }
            }
            count += store_token(tokens + count, token);
            produced += length;
            used += n;
        }
        if (used < 32) break;
        lo = hi;
        hi = next;
        next = ahead;
        input += 4;
        remaining -= 4;
        used -= 32;
    } while (remaining >= 16 && capacity - count >= reserve && limit - produced >= 32 * 258);
    r.seek(u64(input - r.data) * 8 + used);
}

// Metadata token counts use external; emission retains its history flag.
template <bool Emit, bool Count = false, int Caller = 0, bool Record = false,
          bool CheckPairs = false, class Slot = u32>
__device__ __noinline__ BlockInfo parse_block(const u8* data, u32 bytes,
                                            u64 start, u32 limit,
                                            u32 prefix, u32* roots,
                                            DecodeTables& tables,
                                            u32 window_bytes = 32768,
                                            u32 fixed_budget = 0,
                                            Slot* tokens = nullptr,
                                            u32 capacity = 0) {
    static_assert(!Record || Count, "recording requires token counts");
    static_assert(!Emit || !Count, "token count is metadata only");
    BitReader r = {data, u64(bytes) * 8, start, 0};
    BlockInfo result = {start, 0, 0, 0, 0};
    result.final = r.take(1);
    u32 type = r.take(2);
    if (r.error) { result.status = r.error; return result; }
    if (type == 3) { result.status = 2; return result; }
    u32 produced = 0;
    if (type == 0) {
        r.seek((r.pos + 7) & ~u64(7));
        u32 n = r.take(16), complement = r.take(16);
        if (r.error) { result.status = r.error; return result; }
        if ((n ^ complement) != 65535) {
            result.status = 4;
            return result;
        }
        if (n > limit) { result.status = 7; return result; }
        if (r.pos > r.bits || u64(n) * 8 > r.bits - r.pos) {
            result.status = 1;
            return result;
        }
        if constexpr (Emit)
            for (u32 j = 0; j < n; ++j)
                roots[prefix + j] = 0x80000000u | data[(r.pos >> 3) + j];
        produced = n;
        if constexpr (Count) result.external = n;
        r.seek(r.pos + u64(n) * 8);
    } else {
        Huffman<288, 9>& ll = tables.ll;
        Huffman<32, 6>& dd = tables.dd;
        u32 err = type == 1 ? fixed_tables(ll, dd) :
                             dynamic_tables(r, ll, dd, tables.cl);
        if (err) { result.status = err; return result; }
        const u32 ll_maximum = ll.maximum, ll_lookup = ll.lookup;
        const u32 dd_maximum = dd.maximum, dd_lookup = dd.lookup;
        const u32 pair = CheckPairs && type == 2 ? short_match_token(tables) : 0;
        while (!r.error) {
            if constexpr (!Emit) {
                if (type == 1 && fixed_budget &&
                    (produced >= fixed_budget || r.pos - start >= u64(fixed_budget) * 8)) {
                    r.error = 13;
                    break;
                }
            }
            if constexpr (Record) {
                // Replay checks the declared window and available history.
                if (type == 2 && window_bytes == 32768 && result.external < capacity) {
                    if (pair)
                        record_primary<true>(r, tables, tokens, capacity,
                                             result.external, produced, limit, pair);
                    else
                        record_primary<false>(r, tables, tokens, capacity,
                                              result.external, produced, limit);
                }
            }
            int symbol = ll.decode_cached(r, ll_maximum, ll_lookup);
            if (r.error) break;
            while (symbol < 256) {
                if (produced >= limit) { r.error = 7; break; }
                if constexpr (Emit)
                    roots[prefix + produced] = 0x80000000u | u32(symbol);
                if constexpr (Record) {
                    if (result.external < capacity) tokens[result.external] = u32(symbol);
                }
                if constexpr (Count) ++result.external;
                ++produced;
                // A dynamic literal/length tree always has a primary table.
                // Follow cached successors without rechecking input bounds.
                // Fixed summaries must recheck their budget at each token.
                if (type != 2 || r.cached < 9) break;
                const u32 entry = ll.primary[u32(r.cache) & 511u];
                if (!entry) break;
                r.drop(entry >> 9);
                symbol = int(entry & 511u);
            }
            if (symbol < 256) continue;
            if (symbol == 256) break;
            if (symbol < 257 || symbol > 285) { r.error = 4; break; }
            u32 index = u32(symbol - 257);
            const u32 length_extra = index < 8 || index == 28 ? 0 : (index >> 2) - 1;
            const u32 length_base = index < 8 ? index + 3 : index == 28 ? 258 :
                3 + ((4 + (index & 3)) << length_extra);
            u32 length = length_base + r.take(length_extra);
            if (r.error) break;
            int distance_symbol = dd.decode_cached(r, dd_maximum, dd_lookup);
            if (r.error) break;
            if (distance_symbol < 0 || distance_symbol > 29) {
                r.error = 4;
                break;
            }
            const u32 distance_index = u32(distance_symbol);
            const u32 distance_extra = distance_index < 4 ? 0 : (distance_index >> 1) - 1;
            const u32 distance_base = distance_index < 4 ? distance_index + 1 :
                1 + ((2 + (distance_index & 1)) << distance_extra);
            u32 distance = distance_base + r.take(distance_extra);
            if (r.error) break;
            if (length > limit - produced) { r.error = 7; break; }
            if (!distance || distance > window_bytes) { r.error = 6; break; }
            // Speculative metadata cannot know preceding-block history.
            // Emission has the accepted chain's absolute output prefix.
            if constexpr (Emit) {
                if (distance > prefix + produced) { r.error = 6; break; }
                if (distance > produced) result.external = 1;
                emit_match_roots(roots, prefix, prefix + produced,
                                 distance, length);
            }
            if constexpr (Record) {
                const u32 token = (distance << 16) | length;
                const u32 slots = sizeof(Slot) == 2 ? token_slots(token) : 1;
                if (result.external + slots <= capacity)
                    store_token(tokens + result.external, token);
                result.external += slots;
            } else if constexpr (Count) ++result.external;
            produced += length;
            if constexpr (!Emit) {
                if (type == 2 && length == 258 && distance == 1) {
                    const u32 repeats = repeat_windows(r, tables, limit - produced, r.bits);
                    produced += 258 * repeats;
                    if constexpr (Record) {
                        if (result.external + repeats <= capacity)
                            for (u32 k = 0; k < repeats; ++k)
                                store_token(tokens + result.external + k, (1u << 16) | 258u);
                    }
                    if constexpr (Count) result.external += repeats;
                }
            }
        }
    }
    result.end = r.pos;
    result.size = produced;
    result.status = r.error;
    return result;
}


// Parser and writer occupy distinct warps in the same CTA.
// Slots are owned exclusively by their producer or consumer between atomics.
constexpr u32 PIPELINE_TOKENS = 32;
struct PipelineToken { u32 begin, length, code; };
using PipelineAtomic = cuda::atomic_ref<u32, cuda::thread_scope_block>;
static_assert(sizeof(u32) == 4, "pipeline atomics require 32-bit u32");
struct PipelineSlot {
    alignas(4) u32 state;
    u32 count, terminal;
    BlockInfo result;
    PipelineToken tokens[PIPELINE_TOKENS];
};
struct PipelineQueue { PipelineSlot slots[2]; };

struct PipelineProducer {
    PipelineQueue& queue;
    u32 index, count;

    __device__ explicit PipelineProducer(PipelineQueue& q)
        : queue(q), index(0), count(0) {
        wait_free();
    }

    __device__ void wait_free() {
        PipelineAtomic state(queue.slots[index].state);
        while (state.load(cuda::std::memory_order_acquire) != 0) {}
    }

    __device__ void publish(u32 terminal, const BlockInfo& result) {
        PipelineSlot& slot = queue.slots[index];
        slot.count = count;
        slot.terminal = terminal;
        slot.result = result;
        PipelineAtomic(slot.state).store(1, cuda::std::memory_order_release);
    }

    __device__ void push(u32 begin, u32 length, u32 code) {
        queue.slots[index].tokens[count++] = {begin, length, code};
        if (count == PIPELINE_TOKENS) {
            const BlockInfo unused = {};
            publish(0, unused);
            index ^= 1;
            count = 0;
            wait_free();
        }
    }

    __device__ void finish(const BlockInfo& result) {
        // Even an empty final batch terminates the consumer after exact fills.
        publish(1, result);
    }
};

__device__ __forceinline__ void pipeline_emit_match_roots(
    u32* roots, u32 prefix, u32 begin, u32 distance, u32 length,
    u32 lane, u32 mask) {
    const u32 first = begin - distance;
    if (distance >= length) {
        // A non-overlapping match has one independent source per output.
        // Keep external indices intact for refinement across block boundaries.
        for (u32 j = lane; j < length; j += 32) {
            const u32 source = first + j;
            roots[begin + j] = source < prefix ? source : roots[source];
        }
    } else if (distance == 1) {
        u32 value = 0;
        if (!lane) value = first < prefix ? first : roots[first];
        value = __shfl_sync(mask, value, 0);
        for (u32 j = lane; j < length; j += 32) roots[begin + j] = value;
    } else {
        // All sources precede begin, including overlapping matches. Preserve
        // external prefix indices instead of reading another CTA's roots.
        u32 source = first + lane % distance, stride = 32 % distance;
        for (u32 j = lane; j < length; j += 32) {
            roots[begin + j] = source < prefix ? source : roots[source];
            source += stride;
            if (source >= begin) source -= distance;
        }
    }
}

__device__ __noinline__ BlockInfo pipeline_consume(
    PipelineQueue& queue, u32 prefix, u32* roots) {
    const u32 lane = threadIdx.x & 31u, mask = 0xffffffffu;
    u32 index = 0, cursor = 0, count = 0;
    bool held = false;
    BlockInfo result = {};
    while (true) {
        u32 begin = 0, length = 0, distance = 0;
        if (!lane) {
            // Keep literals/short copies serial. Other lanes rendezvous only
            // for long matches or terminal, rather than for every token.
            while (true) {
                PipelineSlot& slot = queue.slots[index];
                PipelineAtomic state(slot.state);
                if (!held) {
                    while (state.load(cuda::std::memory_order_acquire) != 1) {}
                    count = slot.count;
                    cursor = 0;
                    held = true;
                }
                while (cursor < count) {
                    const PipelineToken token = slot.tokens[cursor++];
                    if (token.code & 0x80000000u) roots[token.begin] = token.code;
                    else if (token.length < 8)
                        emit_match_roots(roots, prefix, token.begin,
                                         token.code, token.length);
                    else {
                        begin = token.begin;
                        length = token.length;
                        distance = token.code;
                        break;
                    }
                }
                if (length) break;
                const u32 terminal = slot.terminal;
                result = slot.result;
                // All cooperative stores completed at the preceding syncwarp;
                // only this leader ever reads slot fields. No read follows FREE.
                state.store(0, cuda::std::memory_order_release);
                held = false;
                index ^= 1;
                if (terminal) break;
            }
        }
        length = __shfl_sync(mask, length, 0);
        if (!length) return result;  // Uniform terminal, including parser errors.
        begin = __shfl_sync(mask, begin, 0);
        distance = __shfl_sync(mask, distance, 0);
        // Publish leader-written literals/short copies before seed loads, then
        // finish this match before the next token may read any of its roots.
        __syncwarp(mask);
        pipeline_emit_match_roots(roots, prefix, begin, distance, length, lane, mask);
        __syncwarp(mask);
    }
}

__device__ __noinline__ BlockInfo pipeline_parse_block(const u8* data, u32 bytes,
                                            u64 start, u32 limit,
                                            u32 prefix, PipelineProducer& producer,
                                            DecodeTables& tables,
                                            u32 window_bytes = 32768) {
    BitReader r = {data, u64(bytes) * 8, start, 0};
    BlockInfo result = {start, 0, 0, 0, 0};
    result.final = r.take(1);
    u32 type = r.take(2);
    if (r.error) { result.status = r.error; return result; }
    if (type == 3) { result.status = 2; return result; }
    u32 produced = 0;
    if (type == 0) {
        r.seek((r.pos + 7) & ~u64(7));
        u32 n = r.take(16), complement = r.take(16);
        if (r.error) { result.status = r.error; return result; }
        if ((n ^ complement) != 65535) {
            result.status = 4;
            return result;
        }
        if (n > limit) { result.status = 7; return result; }
        if (r.pos > r.bits || u64(n) * 8 > r.bits - r.pos) {
            result.status = 1;
            return result;
        }
        for (u32 j = 0; j < n; ++j)
            producer.push(prefix + j, 1, 0x80000000u | data[(r.pos >> 3) + j]);
        produced = n;
        r.seek(r.pos + u64(n) * 8);
    } else {
        Huffman<288, 9>& ll = tables.ll;
        Huffman<32, 6>& dd = tables.dd;
        u32 err = type == 1 ? fixed_tables(ll, dd) :
                             dynamic_tables(r, ll, dd, tables.cl);
        if (err) { result.status = err; return result; }
        const u32 ll_maximum = ll.maximum, ll_lookup = ll.lookup;
        const u32 dd_maximum = dd.maximum, dd_lookup = dd.lookup;
        while (!r.error) {
            int symbol = ll.decode_cached(r, ll_maximum, ll_lookup);
            if (r.error) break;
            if (symbol == 256) break;
            if (symbol < 256) {
                if (produced >= limit) { r.error = 7; break; }
                producer.push(prefix + produced, 1, 0x80000000u | u32(symbol));
                ++produced;
                continue;
            }
            if (symbol < 257 || symbol > 285) { r.error = 4; break; }
            u32 index = u32(symbol - 257);
            const u32 length_extra = index < 8 || index == 28 ? 0 : (index >> 2) - 1;
            const u32 length_base = index < 8 ? index + 3 : index == 28 ? 258 :
                3 + ((4 + (index & 3)) << length_extra);
            u32 length = length_base + r.take(length_extra);
            if (r.error) break;
            int distance_symbol = dd.decode_cached(r, dd_maximum, dd_lookup);
            if (r.error) break;
            if (distance_symbol < 0 || distance_symbol > 29) {
                r.error = 4;
                break;
            }
            const u32 distance_index = u32(distance_symbol);
            const u32 distance_extra = distance_index < 4 ? 0 : (distance_index >> 1) - 1;
            const u32 distance_base = distance_index < 4 ? distance_index + 1 :
                1 + ((2 + (distance_index & 1)) << distance_extra);
            u32 distance = distance_base + r.take(distance_extra);
            if (r.error) break;
            if (length > limit - produced) { r.error = 7; break; }
            if (!distance || distance > window_bytes) { r.error = 6; break; }
            // Speculative metadata cannot know preceding-block history.
            // Emission has the accepted chain's absolute output prefix.
            {
                if (distance > prefix + produced) { r.error = 6; break; }
                if (distance > produced) result.external = 1;
                producer.push(prefix + produced, length, distance);
            }
            produced += length;
        }
    }
    result.end = r.pos;
    result.size = produced;
    result.status = r.error;
    return result;
}

// Eight header positions need at most 81 bits. Use aligned loads only
// when all four words, including the rounded-down start, fit in the body.
__device__ __forceinline__ void scan_window(
    const u8* data, u32 byte, u32 available, u64& low, u32& high) {
    if (byte >= 3 && available >= 16) {
        const u8* p = data + byte;
        const u32 offset = u32(reinterpret_cast<uintptr_t>(p)) & 3u;
        const u32* words = reinterpret_cast<const u32*>(p - offset);
        low = __funnelshift_r(words[0], words[1], offset * 8) |
              (u64(__funnelshift_r(words[1], words[2], offset * 8)) << 32);
        high = __funnelshift_r(words[2], words[3], offset * 8);
        return;
    }
    low = high = 0;
    #pragma unroll
    for (u32 j = 0; j < 8; ++j)
        if (j < available) low |= u64(data[byte + j]) << (8 * j);
    #pragma unroll
    for (u32 j = 0; j < 3; ++j)
        if (j + 8 < available) high |= u32(data[byte + j + 8]) << (8 * j);
}

extern "C" __global__ void discover(const u8* data, u32 input_bytes,
                                    u64* starts, u32* count,
                                    u32 max_candidates,
                                    const u32* enabled = nullptr) {
    if (enabled && !*enabled) return;
    u64 stride = u64(blockDim.x) * gridDim.x;
    for (u64 byte = u64(blockIdx.x) * blockDim.x + threadIdx.x;
         byte < input_bytes; byte += stride) {
        const u64 available_bytes = input_bytes - byte;
        u64 low;
        u32 high;
        scan_window(data, byte, available_bytes, low, high);
        // A stored block has aligned LEN/NLEN fields and a cheaply validated
        // endpoint. Seed a following fixed header there instead of forcing
        // the exact-chain selector to decode its entire token body serially.
        // These remain speculative starts: embedded LEN/NLEN words cannot
        // change the accepted chain, and full token/history checks still run.
        if (byte && available_bytes >= 5) {
            u32 n = u32(low) & 65535u;
            u32 complement = u32(low >> 16) & 65535u;
            if ((n ^ complement) == 65535u &&
                u64(n) + 4 < available_bytes) {
                u32 before = u32(data[byte - 1]) << 8;
                if (byte >= 2) before |= u32(data[byte - 2]);
                bool possible_stored = false;
                // Alignment after the three-bit header permits eight starts.
                for (u32 gap = 3; gap <= 10; ++gap)
                    if (byte * 8 >= gap &&
                        ((before >> (17 - gap)) & 3u) == 0)
                        possible_stored = true;
                u64 endpoint = byte + 4 + n;
                if (possible_stored && ((data[endpoint] >> 1) & 3u) == 1) {
                    u32 slot = atomicAdd(count, 1u);
                    if (slot < max_candidates) starts[slot] = endpoint * 8;
                }
            }
        }
        u32 offsets = dynamic_offsets(u32(low));
        if (!byte) offsets |= 1u;  // Always seed the first block.
        for (; offsets; offsets &= offsets - 1u) {
            u32 bit = __ffs(offsets) - 1;
            u64 start = byte * 8 + bit;
            bool valid = start == 0 ||
                (valid_code_lengths(low, high, bit, available_bytes * 8) &&
                 dynamic_valid(data, input_bytes, start));
            if (valid) {
                u32 slot = atomicAdd(count, 1u);
                if (slot < max_candidates) starts[slot] = start;
            }
        }
    }
}

// Large inputs scan with a lightweight kernel. Only prefix matches allocate
// the Huffman validator's per-thread stack in the following kernel.
extern "C" __global__ void scan_prefixes(const u8* data, u32 input_bytes,
    u64* starts, u32* count, u32 max_candidates,
    u64* prefixes, u32* prefix_count, u32 prefix_capacity,
    const u32* frame_status = nullptr) {
    if (frame_status && *frame_status) return;
    // The body is bounded to 2^28 bytes and the launch stride to 2^21.
    // Only packed (byte << 8) entries require widening before the shift.
    const u32 stride = blockDim.x * gridDim.x;
    for (u32 byte = blockIdx.x * blockDim.x + threadIdx.x;
         byte < input_bytes; byte += stride) {
        const u32 available_bytes = input_bytes - byte;
        u64 low;
        u32 high;
        scan_window(data, byte, available_bytes, low, high);
        // A stored block has aligned LEN/NLEN fields and a cheaply validated
        // endpoint. Seed a following fixed header there instead of forcing
        // the exact-chain selector to decode its entire token body serially.
        // These remain speculative starts: embedded LEN/NLEN words cannot
        // change the accepted chain, and full token/history checks still run.
        if (byte && available_bytes >= 5) {
            u32 n = u32(low) & 65535u;
            u32 complement = u32(low >> 16) & 65535u;
            if ((n ^ complement) == 65535u &&
                n + 4 < available_bytes) {
                u32 before = u32(data[byte - 1]) << 8;
                if (byte >= 2) before |= u32(data[byte - 2]);
                bool possible_stored = false;
                // Alignment after the three-bit header permits eight starts.
                for (u32 gap = 3; gap <= 10; ++gap)
                    if (byte * 8 >= gap &&
                        ((before >> (17 - gap)) & 3u) == 0)
                        possible_stored = true;
                u32 endpoint = byte + 4 + n;
                if (possible_stored && ((data[endpoint] >> 1) & 3u) == 1) {
                    u32 slot = atomicAdd(count, 1u);
                    if (slot < max_candidates) starts[slot] = endpoint * 8;
                }
            }
        }
        u32 mask = 0;
        u32 offsets = dynamic_offsets(u32(low));
        if (!byte) offsets &= ~1u;
        for (; offsets; offsets &= offsets - 1u) {
            u32 bit = __ffs(offsets) - 1;
            if (valid_code_lengths(low, high, bit, available_bytes * 8)) mask |= 1u << bit;
        }
        if (!byte) {
            u32 slot = atomicAdd(count, 1u);
            if (slot < max_candidates) starts[slot] = 0;
        }
        if (mask) {
            u32 slot = atomicAdd(prefix_count, 1u);
            if (slot < prefix_capacity) prefixes[slot] = (u64(byte) << 8) | mask;
        }
    }
}

extern "C" __global__ void validate_prefixes(const u8* data, u32 input_bytes,
    u64* starts, u32* count, u32 max_candidates,
    const u64* prefixes, const u32* prefix_count, u32 prefix_capacity,
    const u32* frame_status = nullptr) {
    if (frame_status && *frame_status) return;
    if (*prefix_count > prefix_capacity) return;
    u64 stride = u64(blockDim.x) * gridDim.x;
    for (u64 i = u64(blockIdx.x) * blockDim.x + threadIdx.x;
         i < *prefix_count; i += stride) {
        u64 entry = prefixes[i];
        u64 byte = entry >> 8;
        u32 mask = u32(entry) & 255u;
        while (mask) {
            u32 bit = __ffs(mask) - 1;
            mask &= mask - 1;
            u64 start = byte * 8 + bit;
            if (dynamic_valid(data, input_bytes, start)) {
                u32 slot = atomicAdd(count, 1u);
                if (slot < max_candidates) starts[slot] = start;
            }
        }
    }
}

// All lanes reuse the same validated trees and primary tables.
struct ReplayCodes : CanonicalRanges<15> {
    template<int N, int B>
    __device__ __forceinline__ u32 lookup(const Huffman<N, B>& tree, u32 bits) const {
        const u32 entry = tree.primary[bits & ((1u << B) - 1)];
        if (entry) return entry;
        const u32 reversed = __brev(bits);
        #pragma unroll
        for (int n = B + 1; n <= 15; ++n) {
            const u32 code = reversed >> (32 - n);
            if (code < end[n])
                return (n << 9) | tree.symbols[code + offset[n]];
        }
        return 0;
    }
};

struct ReplayTrees {
    ReplayCodes ll, dd;
};

// The first pass only needs token widths and the end marker. Zero asks
// the checked parser to handle an invalid prefix or a token over 32 bits.
// When counting packed slots, length is the slot count. The second pass
// recovers the actual output length from the same token.
template <bool Emit, bool CountSlots = false>
__device__ __forceinline__ u32 replay_token(
    const DecodeTables& tables, const ReplayTrees& trees, u32 bits,
    u32& token, u32& length) {
    const u32 entry = trees.ll.lookup(tables.ll, bits);
    u32 n = entry >> 9;
    token = entry & 511u;
    length = 1;
    if (token <= 256) return n;

    // The validated literal/length alphabet ends at symbol 285 or earlier.
    const u32 i = token - 257;
    const u32 length_extra = i < 8 || i == 28 ? 0 : (i >> 2) - 1;
    if constexpr (Emit) {
        length = i < 8 ? i + 3 : i == 28 ? 258 :
            3 + ((4 + (i & 3)) << length_extra)
            + ((bits >> n) & ((1u << length_extra) - 1));
    }
    n += length_extra;
    const u32 distance = trees.dd.lookup(tables.dd, bits >> n);
    const u32 j = distance & 511u;
    if (!distance || j > 29) return 0;
    n += distance >> 9;
    const u32 distance_extra = j < 4 ? 0 : (j >> 1) - 1;
    if (n + distance_extra > 32) return 0;
    if constexpr (Emit) {
        const u32 d = j < 4 ? j + 1 :
            1 + ((2 + (j & 1)) << distance_extra)
            + ((bits >> n) & ((1u << distance_extra) - 1));
        token = (d << 16) | length;
    } else if constexpr (CountSlots) {
        // Distance symbol 12 starts at 65.
        length = 1 + (j >= 12);
    }
    return n + distance_extra;
}

// Sliding aligned loads, with one word of lookahead. Only the final word
// can be partial. The caller checks consumption against the real bit limit.
struct ReplayWindow {
    const u8* data;
    u32 bytes, alignment, base, lo, hi, ahead;

    __device__ __forceinline__ u32 word(u32 i) const {
        if (i + 4 <= bytes) return *reinterpret_cast<const u32*>(data + i);
        u32 value = 0;
        #pragma unroll
        for (u32 j = 0; j < 3; ++j)
            if (i + j < bytes) value |= u32(data[i + j]) << (8 * j);
        return value;
    }

    __device__ __forceinline__ void start(u32 pos) {
        // Every start follows a dynamic header of at least 29 bits, so
        // rounding down to a word cannot reach before the DEFLATE body.
        alignment = (u32(reinterpret_cast<uintptr_t>(data)) & 3u) * 8;
        base = ((pos + alignment) & ~31u) - alignment;
        lo = word(base >> 3);
        hi = word((base >> 3) + 4);
        ahead = word((base >> 3) + 8);
    }

    __device__ __forceinline__ u32 at(u32 pos) {
        // Each step consumes at most one word.
        if (pos >= base + 32) {
            base += 32;
            lo = hi;
            hi = ahead;
            ahead = word((base >> 3) + 8);
        }
        return __funnelshift_r(lo, hi, pos + alignment);
    }
};

__device__ __forceinline__ u32 replay_warp_sum(u32 value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, value);
#else
    for (int step = 16; step; step /= 2)
        value += __shfl_xor_sync(0xffffffffu, value, step);
    return value;
#endif
}

// An empty result requests a serial retry. Until a complete block is
// accepted, all writes are private to this candidate's replay slot.
template <class Slot>
__device__ __noinline__ BlockInfo describe_dynamic_warp(
    const u8* data, u32 bytes, u32 start, u32 limit, Slot* tokens, u32 capacity,
    DecodeTables& tables, ReplayTrees& trees) {
    constexpr bool compact = sizeof(Slot) == sizeof(u16);
    constexpr u32 mask = 0xffffffffu, tile = 2048;
    const u32 lane = threadIdx.x, bits = bytes * 8;
    const u32 overlap = limit >= 2 * bytes ? 1536 : 768;
    BitReader r = {data, bits, start, 0};
    const u32 final = r.take(1);
    r.take(2);
    u32 error = 0;
    if (!lane) {
        error = dynamic_tables(r, tables.ll, tables.dd, tables.cl);
        if (!error) {
            trees.ll.init(tables.ll);
            trees.dd.init(tables.dd);
        }
    }
    __syncwarp(mask);
    // An empty distance tree has no initialized primary table.
    if (__shfl_sync(mask, error, 0) || !tables.dd.lookup) return {};

    // The 256 MiB input bound leaves room for speculative positions in u32.
    u32 cursor = __shfl_sync(mask, u32(r.pos), 0);
    u32 count = 0, total = 0;

    // A one-bit length can leave most of the other half of the code
    // space to nine-bit literals. Predict a literal and a short match per
    // lane. If both one-bit distances cover 1..8, try the larger one.
    const u32 ll = tables.ll.primary[0], one = tables.dd.primary[1];
    const u32 distance_bit = (one >> 9) == 1 && (one & 511u) <= 5;
    const u32 dd = tables.dd.primary[distance_bit];
    const u32 index = (ll & 511u) - 257, code = dd & 511u;
    const bool matches = (ll >> 9) == 1 && index < 8 && (dd >> 9) == 1 &&
                         code <= 5 && tables.ll.count[9] >= 224;
    // Try two literals when short codes and nine-bit codes each cover
    // at least 3/8 of the code space. Start with six plus nine bits.
    const bool literals = tables.ll.count[9] >= 192 &&
                          2u * tables.ll.count[5] + tables.ll.count[6] >= 24;
    if (matches || literals) {
        // Distance symbols 4 and 5 encode 5..6 and 7..8 with one extra bit.
        const u32 extra = code >= 4;
        const u32 base = code < 4 ? code + 1 : 5 + 2 * (code - 4);
        u32 stride = matches ? 9 + 2 + extra : 15;
        const u32 length = index + 3;
        for (u32 step = 0; step < 2048 && cursor < bits; ++step) {
            const u32 pos = cursor + lane * stride;
            ReplayWindow window = {data, bytes};
            window.start(pos);
            const u32 word = window.at(pos);
            const u32 entry = tables.ll.primary[word & 511u];
            const u32 symbol = entry & 511u;
            u32 second, width;
            bool pair;
            if (matches) {
                // The first bit after the literal must be the zero length code.
                const u32 distance = base + ((word >> 11) & extra);
                second = (distance << 16) | length;
                width = stride;
                pair = (entry >> 9) == 9 && symbol < 256 &&
                       ((word >> 9) & 3u) == 2 * distance_bit;
            } else {
                const u32 b = tables.ll.primary[(word >> (entry >> 9)) & 511u];
                second = b & 511u;
                width = (entry >> 9) + (b >> 9);
                pair = entry && b && symbol < 256 && second < 256;
            }
            // A changed width invalidates all later starts. Padding can
            // never complete either code.
            pair = pair && pos + width <= bits;
            const u32 stop = __ballot_sync(mask, !pair || width != stride);
            const u32 pairs = stop ? __ffs(stop) - 1 : 32;
            if (count + 2 * pairs > capacity) return {};
            if (lane < pairs) {
                tokens[count + 2 * lane] = symbol;
                store_token(tokens + count + 2 * lane + 1, second);
            }
            total += pairs * (matches ? length + 1 : 2);
            count += 2 * pairs;
            cursor += stride * pairs;
            // After 32 attempts, switch to the general parser at this
            // exact boundary if we averaged fewer than eight tokens.
            if (literals && step == 31 && count < 256) break;
            if (stop) {
                if (literals && __shfl_sync(mask, u32(pair), pairs)) {
                    stride = __shfl_sync(mask, width, pairs);
                    continue;
                }
                // The first miss is still at an exact boundary. Consume one
                // ordinary token and restart at its actual end.
                const u32 next = __shfl_sync(mask, word, pairs);
                u32 token, size;
                const u32 n = replay_token<true>(tables, trees, next, token, size);
                cursor += n;
                if (!n || cursor > bits) return {};
                if (token == 256) {
                    if (total > limit) return {};
                    return {cursor, total, final, 0, count};
                }
                const u32 slots = compact ? token_slots(token) : 1;
                if (count + slots > capacity) return {};
                if (!lane) store_token(tokens + count, token);
                count += slots;
                total += size;
            }
        }
        if (matches) return {};
    }

    // If one width covers at least 7/8 of the code space, speculative
    // starts can stay out of phase for the entire block.
    // Instead try one token per lane at the dominant width. The first
    // different width is still exact, but invalidates every later start.
    u32 width = 0;
    #pragma unroll
    for (u32 n = 5; n <= 8; ++n)
        if (tables.ll.count[n] >= (7u << (n - 3))) width = n;
    if (width) {
        // Bound retries on streams whose token mix differs from the tree.
        for (u32 step = 0; step < 2048 && cursor < bits; ++step) {
            const u32 pos = cursor + lane * width;
            ReplayWindow window = {data, bytes};
            window.start(pos);
            u32 token, length;
            const u32 n = replay_token<true>(tables, trees, window.at(pos), token, length);
            const bool invalid = !n || pos + n > bits;
            const u32 stop = __ballot_sync(mask, invalid || token == 256 || n != width);
            const u32 last = stop ? __ffs(stop) - 1 : 31;
            if (__shfl_sync(mask, u32(invalid), last)) return {};
            const bool done = __shfl_sync(mask, token, last) == 256;
            const u32 accepted = last + 1 - u32(done);
            if constexpr (compact) {
                const u32 extra = __ballot_sync(mask, lane < accepted && token_slots(token) > 1);
                if (count + accepted + __popc(extra) > capacity) return {};
                if (lane < accepted)
                    store_token(tokens + count + lane + __popc(extra & ((1u << lane) - 1)), token);
                count += __popc(extra);
            } else {
                if (count + accepted > capacity) return {};
                if (lane < accepted) tokens[count + lane] = token;
            }
            total += lane < accepted ? length : 0;
            count += accepted;
            cursor = __shfl_sync(mask, pos + n, last);
            if (done) {
                total = replay_warp_sum(total);
                if (total > limit) return {};
                return {cursor, total, final, 0, count};
            }
        }
        return {};
    }

    for (u32 wave = 0; wave < 32 && cursor < bits; ++wave) {
        // Lane zero always starts at an exact token boundary. Other lanes
        // start early to let their speculative parses converge.
        const u32 split = cursor + tile * lane;
        u32 pos = lane ? split - overlap : split;
        ReplayWindow window = {data, bytes};
        window.start(pos);
        u32 token, length;
        while (pos < split && pos < bits) {
            const u32 n = replay_token<false>(tables, trees, window.at(pos), token, length);
            pos += n ? n : 1;
        }
        const u32 first = pos;
        enum : u32 { MORE, EOB, RETRY };
        u32 num = 0, state = MORE;
        while (pos < split + tile) {
            if (pos >= bits) { state = RETRY; break; }
            const u32 n = replay_token<false, compact>(
                tables, trees, window.at(pos), token, length);
            pos += n;
            if (!n || pos > bits) { state = RETRY; break; }
            if (token == 256) { state = EOB; break; }
            num += compact ? length : 1;
        }

        // Accept only the contiguous prefix starting at cursor. A mismatch
        // excludes that lane. A terminal state excludes every later lane.
        const u32 previous = __shfl_up_sync(mask, pos, 1);
        u32 cut = __ballot_sync(mask, lane && previous != first);
        cut |= __ballot_sync(mask, state != MORE) << 1;
        const u32 last = cut ? __ffs(cut) - 2 : 31;
        state = __shfl_sync(mask, state, last);
        if (state == RETRY) return {};
        cursor = __shfl_sync(mask, pos, last);

        // Prefix counts give disjoint destinations. Decode the accepted
        // tokens again to avoid storing speculative output in shared memory.
        if (lane > last) num = 0;
        u32 sum = num;
        #pragma unroll
        for (u32 step = 1; step < 32; step *= 2) {
            const u32 below = __shfl_up_sync(mask, sum, step);
            if (lane >= step) sum += below;
        }
        const u32 next = count + __shfl_sync(mask, sum, 31);
        if (next > capacity) return {};
        const u32 offset = count + sum - num;
        u32 produced = 0;
        window.start(first);
        pos = first;
        // Each lane owns a separate span, often hundreds of words from
        // its neighbours. Pack aligned groups to reduce scattered stores.
        // A long distance can leave one length slot for the next group.
        u32 pending = 0;
        auto next_slot = [&]() -> u32 {
            if constexpr (compact) {
                if (pending) {
                    const u32 extra = pending;
                    pending = 0;
                    return extra;
                }
            }
            pos += replay_token<true>(tables, trees, window.at(pos), token, length);
            produced += length;
            if constexpr (compact) {
                const u32 packed = pack_token(token);
                pending = packed >> 16;
                return packed & 65535u;
            }
            return token;
        };
        Slot* dest = tokens + offset;
        u32 k = 0;
        for (; k < num && (uintptr_t(dest + k) & (4 * sizeof(Slot) - 1)); ++k)
            dest[k] = next_slot();
        for (; k + 4 <= num; k += 4) {
            u32 group[4];
            #pragma unroll
            for (u32 j = 0; j < 4; ++j) group[j] = next_slot();
            if constexpr (compact)
                *reinterpret_cast<ushort4*>(dest + k) =
                    make_ushort4(group[0], group[1], group[2], group[3]);
            else
                *reinterpret_cast<uint4*>(dest + k) =
                    make_uint4(group[0], group[1], group[2], group[3]);
        }
        for (; k < num; ++k) dest[k] = next_slot();
        total += replay_warp_sum(produced);
        if (total > limit) return {};
        count = next;
        if (state == EOB) return {cursor, total, final, 0, count};
    }
    return {};
}

template <int Caller = 0>
__device__ __forceinline__ void describe_candidates_impl(
    const u8* data, u32 input_bytes, const u64* starts,
    u32 expected_bytes, u64* ends, u32* sizes, u32* finals, u32* status,
    const u32* count_device, const u32* discovery_status,
    u32* token_counts, DecodeTables& tables, Replay replay, ReplayTrees* trees = nullptr) {
    if (*discovery_status) return;
    const bool parallel = replay.slots && blockDim.x == 32;
    if (!parallel && threadIdx.x) return;
    const u32 count = *count_device;
    const bool wide = replay.slots && *replay.dynamic_count <= replay.slots / 2;
    const u32 capacity = wide ? 2 * REPLAY_TOKENS : REPLAY_TOKENS;
    const u32 slots = wide ? replay.slots / 2 : replay.slots;
    for (u64 i = blockIdx.x; i < count; i += gridDim.x) {
        // Reserve only for dynamic blocks. Claiming slots individually
        // avoids scaling storage with the speculative candidate limit.
        u32 slot = ~0u;
        if (!threadIdx.x && replay.slots) {
            BitReader header = {data, u64(input_bytes) * 8, starts[i], 0};
            if ((header.take(3) >> 1) == 2) slot = atomicAdd(replay.next, 1u);
        }
        BlockInfo info = {};
        if (parallel) {
            slot = __shfl_sync(0xffffffffu, slot, 0);
            if (slot < slots) {
                info = describe_dynamic_warp(data, input_bytes, u32(starts[i]), expected_bytes,
                    replay.words + slot * capacity, capacity, tables, *trees);
                // Finish all reads and writes before lane zero can retry.
                __syncwarp();
            }
            if (threadIdx.x) continue;
        }
        u64 entry = 0;
        if (slot < slots) {
            const u32 offset = slot * capacity;
            if (!info.end) {
                // Keep the literal-heavy parser small. Expansion selects the
                // specialization, but only validated trees can enable pairs.
                if (expected_bytes >= 2u * input_bytes) {
                    info = parse_block<false, true, Caller, true, true>(
                        data, input_bytes, starts[i], expected_bytes, 0, nullptr,
                        tables, 32768, 65536, replay.words + offset, capacity);
                } else {
                    info = parse_block<false, true, Caller, true>(
                        data, input_bytes, starts[i], expected_bytes, 0, nullptr,
                        tables, 32768, 65536, replay.words + offset, capacity);
                }
            }
            if (!info.status && info.external && info.external <= capacity)
                entry = (u64(offset) << 32) | info.external;
        } else {
            info = parse_block<false, true, Caller>(
                data, input_bytes, starts[i], expected_bytes, 0, nullptr,
                tables, 32768, 65536);
        }
        if (replay.slots) replay.entries[i] = entry;
        ends[i] = info.end;
        sizes[i] = info.size;
        finals[i] = info.final;
        status[i] = info.status;
        if (token_counts) token_counts[i] = info.external;
    }
}

extern "C" __global__ void describe_candidates(
    const u8* data, u32 input_bytes, const u64* starts,
    u32 expected_bytes, u64* ends, u32* sizes, u32* finals, u32* status,
    const u32* count_device, const u32* discovery_status, Replay replay,
    u32* token_counts) {
    __shared__ DecodeTables tables;
    __shared__ ReplayTrees trees;
    describe_candidates_impl<>(data, input_bytes, starts, expected_bytes, ends, sizes, finals, status,
        count_device, discovery_status, token_counts, tables, replay, &trees);
}

extern "C" __global__ void describe_candidates_counted(
    const u8* data, u32 input_bytes, const u64* starts,
    u32 expected_bytes, u64* ends, u32* sizes, u32* finals, u32* status,
    const u32* count_device, const u32* discovery_status,
    u32* token_counts) {
    __shared__ DecodeTables tables;
    describe_candidates_impl<1>(data, input_bytes, starts, expected_bytes, ends, sizes, finals, status,
        count_device, discovery_status, token_counts, tables, Replay{});
}

extern "C" __global__ void fixed_summaries(
    const u8* data, u32 input_bytes, u32 tile_bytes, u64* ends, u32* sizes,
    u64* first_ends, u32* first_sizes, u32* flags, u32* status,
    const u32* chain_status = nullptr) {
    __shared__ DecodeTables tables;
    // The request is immutable during this launch; every lane skips together.
    if (chain_status && *chain_status != 13) return;
    if (!tile_bytes || blockDim.x != 32) return;
    if (!threadIdx.x) fixed_tables(tables.ll, tables.dd);
    __syncthreads();
    u64 bits = u64(input_bytes) * 8, tile_bits = u64(tile_bytes) * 8;
    u64 tiles = (u64(input_bytes) + tile_bytes - 1) / tile_bytes;
    for (u64 tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        u64 entry = tile * tile_bits + threadIdx.x;
        u64 tile_end = (tile + 1) * tile_bits;
        if (tile_end > bits) tile_end = bits;
        BitReader r = {data, bits, entry, entry >= bits ? 1u : 0u};
        FixedSummary info = scan_fixed_region(r, tile_end, tables);
        u64 i = tile * 32 + threadIdx.x;
        ends[i] = info.end;
        sizes[i] = info.size;
        first_ends[i] = info.first_end;
        first_sizes[i] = info.first_size;
        flags[i] = info.flags;
        status[i] = info.status;
    }
}

// Routing uses accepted compressed extents, including block headers.
// Medium repetitive blocks use cooperative history expansion.
__device__ __forceinline__ bool use_warp_emission(u32 size, u64 start, u64 end) {
    if (size > WARP_MIN_OUTPUT_BYTES) return true;
    if (size <= 65536) return false;
    const u64 begin = (start & FIXED_SEGMENT) ? (start & FIXED_POSITION) : start;
    return end > begin && (end - begin + 7) / 8 <= size / 64;
}

__device__ __forceinline__ bool use_pipeline_emission(u32 size, u64 start, u64 end, u32 tokens) {
    // Token density selects enough copy work to offset queue costs.
    // Accepted extents are bounded by input_bytes*8; promote before math.
    return !(start & FIXED_SEGMENT) && size >= 32768 && end > start &&
           u64(size) * 8 >= u64(4) * (end - start) &&
           tokens > 0 && u64(size) >= u64(DENSE_BYTES_PER_TOKEN) * tokens;
}

// Keep mixed workloads together. Blocks with long matches can share
// copy work across 16 warps. Short matches only need one warp.
enum : u32 { EMIT_SINGLE, EMIT_WIDE, EMIT_QUEUED };

enum : u32 { NEED_WIDE = 1, CAN_QUEUE = 2, NEED_FALLBACK = 4 };

__device__ __forceinline__ u32 emission_flags(
    u32 type, u32 size, u64 start, u64 end, u32 tokens) {
    if (!type || use_warp_emission(size, start, end)) return 0;
    // A literal followed by a seven-byte match averages four
    // bytes per token. Keep longer runs on the wide grid.
    u32 flags = tokens && size > 4ull * tokens ? NEED_WIDE : 0;
    return flags | (use_pipeline_emission(size, start, end, tokens)
                    ? CAN_QUEUE : NEED_FALLBACK);
}

__device__ __forceinline__ u32 emission_mode(u32 flags) {
    if ((flags & CAN_QUEUE) && !(flags & NEED_FALLBACK)) return EMIT_QUEUED;
    return flags & NEED_WIDE ? EMIT_WIDE : EMIT_SINGLE;
}

// A non-final empty stored block can realign the next compressed chunk.
// Check its entire extent, including the three header bits. Alignment
// padding is unspecified. A gap can start at any bit offset.
__device__ __forceinline__ bool empty_stored_gap(
    const u8* data, u64 bits, u64 begin, u64 end) {
    if (end > bits || begin >= end || end != ((begin + 10) & ~7ull) + 32)
        return false;
    const u32 i = u32(begin >> 3);
    const u32 header = (u32(data[i]) | (u32(data[i + 1]) << 8)) >> (begin & 7);
    const u8* len = data + (end >> 3) - 4;
    return !(header & 7u) && !len[0] && !len[1] &&
           len[2] == 255 && len[3] == 255;
}

// Accept only a contiguous prefix of exact descriptors. A mismatch inside
// a block is a speculative start, not a new boundary. A missing boundary
// or an error defers to the serial selector, including its retry protocol.
template <bool Count>
__device__ __forceinline__ bool select_chain_warp(
    const u8* data, u32 input_bytes, const u64* starts, const u64* ends,
    const u32* sizes, const u32* finals, const u32* status, u32 count,
    u32 expected_bytes, u64* block_starts, u64* block_ends,
    u32* output_prefix, u32* block_sizes, u32* block_count,
    u32 max_blocks, u32* chain_status, const u32* candidate_tokens,
    u32* block_tokens) {
    constexpr u32 mask = 0xffffffffu;
    const u32 lane = threadIdx.x;
    const u64 bits = u64(input_bytes) * 8;
    u64 next = 0;
    u32 output = 0, n = 0, empty = 0, flags = 0;
    for (u32 i = 0; i < count;) {
        const u32 j = i + lane;
        const bool live = j < count;
        const u64 start = live ? starts[j] : ~u64(0);
        const u64 end = live ? ends[j] : 0;
        const u32 size = live ? sizes[j] : 0;
        const u32 final = live ? finals[j] : 0;
        // Sorted starts below next form a prefix, including any duplicate
        // of an accepted start. Keep the first candidate at next.
        const u32 skipped = __ballot_sync(mask, start < next);
        if (skipped) {
            i += __popc(skipped);
            continue;
        }
        const u64 previous = __shfl_up_sync(mask, end, 1);
        const u64 boundary = lane ? previous : next;
        const bool gap = start != boundary;
        const bool bad = !live || (gap && !empty_stored_gap(data, bits, boundary, start)) ||
                         end <= start || end > bits || status[j];
        // Stop before the first bad boundary or just after BFINAL.
        const u32 stop = __ballot_sync(mask, bad) | (__ballot_sync(mask, final) << 1);
        const u32 take = stop ? __ffs(stop) - 1 : 32;
        if (!take) return false;
        // Empty separators consume a block slot but have no output, tokens
        // or history. Only count gaps leading to accepted descriptors.
        empty += __popc(__ballot_sync(mask, gap && lane < take));
        if (n + take + empty > max_blocks) return false;

        u64 sum = size;
        #pragma unroll
        for (u32 step = 1; step < 32; step *= 2) {
            const u64 lower = __shfl_up_sync(mask, sum, step);
            if (lane >= step) sum += lower;
        }
        const u64 total = __shfl_sync(mask, sum, take - 1);
        if (total > expected_bytes - output) return false;
        if (lane < take) {
            block_starts[n + lane] = start;
            block_ends[n + lane] = end;
            output_prefix[n + lane] = output + u32(sum) - size;
            block_sizes[n + lane] = size;
            if constexpr (Count) {
                BitReader header = {data, bits, start, 0};
                const u32 tokens = candidate_tokens[j];
                block_tokens[n + lane] = tokens;
                flags |= emission_flags(header.take(3) >> 1, size, start, end, tokens);
            }
        }
        i += take;
        n += take;
        next = __shfl_sync(mask, end, take - 1);
        output += u32(total);
        if (__shfl_sync(mask, final, take - 1)) {
            if (output != expected_bytes || (next + 7) / 8 != input_bytes) return false;
            if constexpr (Count) {
                #pragma unroll
                for (u32 step = 16; step; step >>= 1)
                    flags |= __shfl_xor_sync(mask, flags, step);
                if (!lane) block_tokens[max_blocks] = emission_mode(flags);
            }
            if (!lane) {
                *block_count = n;
                *chain_status = 0;
            }
            return true;
        }
    }
    return false;
}

template <bool Count = false, int Caller = 0>
__device__ __forceinline__ void select_chain_impl(
    const u8* data, u32 input_bytes, const u64* starts, const u64* ends,
    const u32* sizes, const u32* finals, const u32* status, u32 count,
    u32 expected_bytes, u64* block_starts, u64* block_ends,
    u32* output_prefix, u32* block_sizes, u32* block_count,
    u32 max_blocks, u32* chain_status, u32 tile_bytes,
    const u64* summary_ends, const u32* summary_sizes,
    const u64* summary_first_ends, const u32* summary_first_sizes,
    const u32* summary_flags, const u32* summary_status,
    const u32* count_device, const u32* discovery_status,
    const u32* retry_status,
    const u32* candidate_tokens, u32* block_tokens, DecodeTables& tables) {
    if (blockIdx.x) return;
    if (blockDim.x == 32 && !tile_bytes && !retry_status &&
        (!discovery_status || !*discovery_status) && expected_bytes < 0x80000000u) {
        if (select_chain_warp<Count>(
                data, input_bytes, starts, ends, sizes, finals, status,
                count_device ? *count_device : count, expected_bytes, block_starts,
                block_ends, output_prefix, block_sizes, block_count, max_blocks,
                chain_status, candidate_tokens, block_tokens)) return;
        // Finish speculative writes before lane zero rebuilds the chain.
        __syncwarp();
    }
    if (threadIdx.x) return;
    // A skipped retry must preserve the first chain's count and error. The
    // retry request may alias chain_status, so consume it before clearing.
    if (retry_status && *retry_status != 13) return;
    *block_count = 0;
    *chain_status = discovery_status ? *discovery_status : 0;
    if (*chain_status) return;
    if (count_device) count = *count_device;
    if (expected_bytes >= 0x80000000u) { *chain_status = 7; return; }
    u64 next = 0;
    u32 output = 0, n = 0, real_blocks = 0;
    u32 candidate = 0;
    u64 candidate_start = count ? starts[0] : ~u64(0);
    bool fixed_ready = false;
    u32 flags = 0;
    for (;;) {
        if (n >= max_blocks) { *chain_status = 9; return; }
        // Exact block ends advance monotonically through sorted candidates.
        // Adjacent entries need one load; skipped speculative starts retain
        // logarithmic lookup and select the first duplicate at the boundary.
        if (candidate_start < next) {
            ++candidate;
            candidate_start = candidate < count ? starts[candidate] : ~u64(0);
            if (candidate_start < next) {
                u32 lo = candidate + 1, hi = count;
                while (lo < hi) {
                    u32 mid = lo + (hi - lo) / 2;
                    if (starts[mid] < next) lo = mid + 1;
                    else hi = mid;
                }
                candidate = lo;
                candidate_start = candidate < count ? starts[candidate] : ~u64(0);
            }
        }
        BitReader header = {data, u64(input_bytes) * 8, next, 0};
        // A matching descriptor already checked the header. Only the
        // pipeline decision and the fixed retry still need its type.
        u32 final = 0, type = 0;
        if (Count || tile_bytes || candidate_start != next) {
            final = header.take(1);
            type = header.take(2);
            if (header.error) { *chain_status = header.error; return; }
            if (type == 3) { *chain_status = 2; return; }
        }
        if (type == 1 && tile_bytes) {
            if (!fixed_ready) {
                u32 err = fixed_tables(tables.ll, tables.dd);
                if (err) { *chain_status = err; return; }
                fixed_ready = true;
            }
            u64 cursor = header.pos, tile_bits = u64(tile_bytes) * 8;
            for (;;) {
                if (cursor >= u64(input_bytes) * 8) {
                    *chain_status = 1; return;
                }
                u64 tile = cursor / tile_bits, offset = cursor % tile_bits;
                FixedSummary info;
                if (offset < 32) {
                    u64 index = tile * 32 + offset;
                    info.end = summary_ends[index];
                    info.size = summary_sizes[index];
                    info.first_end = summary_first_ends[index];
                    info.first_size = summary_first_sizes[index];
                    info.flags = summary_flags[index];
                    info.status = summary_status[index];
                } else {
                    // Only a fixed region after a stored/dynamic boundary
                    // needs a partial head. Adjacent fixed headers were
                    // already followed by the parallel tile summary.
                    u64 tile_end = (tile + 1) * tile_bits;
                    if (tile_end > u64(input_bytes) * 8)
                        tile_end = u64(input_bytes) * 8;
                    BitReader r = {data, u64(input_bytes) * 8, cursor, 0};
                    info = scan_fixed_region(r, tile_end, tables);
                }
                u32 kind = info.flags & 3u, ended = info.flags >> 4;
                if (final && info.first_end != ~u64(0)) {
                    // Any speculative parsing after the first EOB is
                    // irrelevant when the actual incoming block is final.
                    info.end = info.first_end;
                    info.size = info.first_size;
                    info.status = 0;
                    kind = 2;
                    ended = 1;
                }
                if (info.status) { *chain_status = info.status; return; }
                if (info.end <= cursor || info.end > u64(input_bytes) * 8) {
                    *chain_status = 12; return;
                }
                if (info.size > expected_bytes - output) {
                    *chain_status = 7; return;
                }
                if (n >= max_blocks || ended > max_blocks - real_blocks) {
                    *chain_status = 9; return;
                }
                block_starts[n] = cursor | FIXED_SEGMENT |
                                  (final ? FIXED_FINAL : u64(0));
                block_ends[n] = info.end;
                output_prefix[n] = output;
                block_sizes[n] = info.size;
                if constexpr (Count) {
                    block_tokens[n] = 0;
                    if (!use_warp_emission(info.size, block_starts[n], info.end))
                        flags |= NEED_FALLBACK;
                }
                output += info.size;
                real_blocks += ended;
                ++n;
                cursor = info.end;
                if (kind == 2) {
                    if (output != expected_bytes) { *chain_status = 11; return; }
                    if ((cursor + 7) / 8 != input_bytes) {
                        *chain_status = 12; return;
                    }
                    *block_count = n;
                    if constexpr (Count)
                        block_tokens[max_blocks] = emission_mode(flags);
                    return;
                }
                if (kind == 1) { next = cursor; break; }
                u32 carried_final = (info.flags >> 2) & 3u;
                if (carried_final < 2) final = carried_final;
            }
            continue;
        }
        BlockInfo info;
        if (candidate < count && candidate_start == next) {
            info.end = ends[candidate];
            info.size = sizes[candidate];
            info.final = finals[candidate];
            info.status = status[candidate];
            if constexpr (Count) info.external = candidate_tokens[candidate];
        } else {
            // Request fresh summaries only on an undiscovered exact fixed
            // boundary, never because a speculative candidate was expensive.
            if (type == 1) { *chain_status = 13; return; }
            if (type == 2) { *chain_status = 10; return; }
            info = parse_block<false, Count, Caller>(data, input_bytes, next,
                               expected_bytes - output, 0, (u32*)0, tables);
        }
        if (info.status) { *chain_status = info.status; return; }
        if (info.end <= next || info.end > u64(input_bytes) * 8) {
            *chain_status = 12;
            return;
        }
        if (info.size > expected_bytes - output) { *chain_status = 7; return; }
        if (real_blocks >= max_blocks) { *chain_status = 9; return; }
        block_starts[n] = next;
        block_ends[n] = info.end;
        output_prefix[n] = output;
        block_sizes[n] = info.size;
        if constexpr (Count) {
            block_tokens[n] = info.external;
            flags |= emission_flags(type, info.size, next, info.end, info.external);
        }
        output += info.size;
        ++real_blocks;
        ++n;
        next = info.end;
        if (info.final) {
            if (output != expected_bytes) { *chain_status = 11; return; }
            // Final byte padding is unconstrained; extra payload bytes are not.
            if ((next + 7) / 8 != input_bytes) { *chain_status = 12; return; }
            *block_count = n;
            if constexpr (Count)
                block_tokens[max_blocks] = emission_mode(flags);
            return;
        }
    }
}

extern "C" __global__ void select_chain(
    const u8* data, u32 input_bytes, const u64* starts, const u64* ends,
    const u32* sizes, const u32* finals, const u32* status, u32 count,
    u32 expected_bytes, u64* block_starts, u64* block_ends,
    u32* output_prefix, u32* block_sizes, u32* block_count,
    u32 max_blocks, u32* chain_status, u32 tile_bytes,
    const u64* summary_ends, const u32* summary_sizes,
    const u64* summary_first_ends, const u32* summary_first_sizes,
    const u32* summary_flags, const u32* summary_status,
    const u32* count_device = nullptr, const u32* discovery_status = nullptr,
    const u32* retry_status = nullptr) {
    __shared__ DecodeTables tables;
    select_chain_impl<>(data, input_bytes, starts, ends, sizes, finals, status, count,
        expected_bytes, block_starts, block_ends, output_prefix, block_sizes,
        block_count, max_blocks, chain_status, tile_bytes, summary_ends, summary_sizes,
        summary_first_ends, summary_first_sizes, summary_flags, summary_status,
        count_device, discovery_status, retry_status, nullptr, nullptr, tables);
}

extern "C" __global__ void select_chain_counted(
    const u8* data, u32 input_bytes, const u64* starts, const u64* ends,
    const u32* sizes, const u32* finals, const u32* status, u32 count,
    u32 expected_bytes, u64* block_starts, u64* block_ends,
    u32* output_prefix, u32* block_sizes, u32* block_count,
    u32 max_blocks, u32* chain_status, u32 tile_bytes,
    const u64* summary_ends, const u32* summary_sizes,
    const u64* summary_first_ends, const u32* summary_first_sizes,
    const u32* summary_flags, const u32* summary_status,
    const u32* candidate_tokens, u32* block_tokens,
    const u32* count_device = nullptr, const u32* discovery_status = nullptr,
    const u32* retry_status = nullptr) {
    __shared__ DecodeTables tables;
    select_chain_impl<true>(data, input_bytes, starts, ends, sizes, finals, status, count,
        expected_bytes, block_starts, block_ends, output_prefix, block_sizes,
        block_count, max_blocks, chain_status, tile_bytes, summary_ends, summary_sizes,
        summary_first_ends, summary_first_sizes, summary_flags, summary_status,
        count_device, discovery_status, retry_status, candidate_tokens, block_tokens, tables);
}

extern "C" __global__ void emit_blocks(
    const u8* data, u32 input_bytes, const u64* block_starts,
    const u64* block_ends, const u32* output_prefix, const u32* block_sizes,
    u32 expected_bytes, u32* roots, u32* block_status,
    const u32* window_device, const u32* count_device,
    const u32* chain_status, Replay replay, const u32* route = nullptr) {
    __shared__ DecodeTables tables;
    if (*chain_status) return;
    if (route) {
        if (*route == EMIT_QUEUED) return;
        // Without replay storage there is only one serial fallback launch.
        if (replay.slots && (*route == EMIT_WIDE) != (blockDim.x > 32)) return;
    }
    const u32 count = *count_device;
    const u32 window_bytes = *window_device;
    for (u64 i = blockIdx.x; i < count; i += gridDim.x) {
        u32 prefix = output_prefix[i], size = block_sizes[i];
        if (use_warp_emission(size, block_starts[i], block_ends[i])) continue;
        const u64 ticket = replay.lookup(block_starts[i]);
        if (ticket) {
            // A short tail can disable queued emission for the entire
            // chain. Large matches in other blocks can still share copies.
            if (blockDim.x == 32 * REPLAY_LANES && size >= DENSE_BYTES_PER_TOKEN * u32(ticket)) {
                emit_replay<REPLAY_LANES>(replay, ticket, prefix, size,
                    window_bytes, roots, block_status + i, count);
            } else if (threadIdx.x < 32) {
                emit_replay<1>(replay, ticket, prefix, size,
                    window_bytes, roots, block_status + i, count);
            }
            continue;
        }
        if (threadIdx.x) continue;
        u32 err = 0, external = 0;
        if (!window_bytes || window_bytes > 32768) err = 6;
        else if (expected_bytes >= 0x80000000u ||
                 prefix > expected_bytes || size > expected_bytes - prefix)
            err = 7;
        else {
            u64 start = block_starts[i];
            if (start & FIXED_SEGMENT) {
                BlockInfo info = emit_fixed_segment(
                    data, input_bytes, start & FIXED_POSITION, block_ends[i],
                    size, prefix, roots, tables, window_bytes,
                    u32((start & FIXED_FINAL) != 0));
                err = info.status;
                external = info.external;
                if (!err && (info.end != block_ends[i] || info.size != size))
                    err = 12;
            } else {
                BitReader r = {data, u64(input_bytes) * 8, start, 0};
                r.take(1);
                u32 type = r.take(2);
                err = r.error;
                // Stored roots are filled by the following cooperative
                // kernel, keeping compressed CTAs at one resident warp.
                if (!err && type != 0) {
                    BlockInfo info = parse_block<true>(
                        data, input_bytes, start, size, prefix, roots,
                        tables, window_bytes);
                    err = info.status;
                    external = info.external;
                    if (!err && (info.end != block_ends[i] || info.size != size))
                        err = 12;
                }
            }
        }
        block_status[i] = err;
        // Separate planes preserve every error when another block requires
        // refinement. The parser flattened local history on this fallback path.
        block_status[count + i] = external;
    }
}

extern "C" __global__ void emit_blocks_pipeline(
    const u8* data, u32 input_bytes, const u64* block_starts,
    const u64* block_ends, const u32* output_prefix, const u32* block_sizes,
    u32 expected_bytes, u32* roots, u32* block_status,
    const u32* window_device, const u32* count_device,
    const u32* chain_status, const u32* block_tokens, const u32* route, Replay replay) {
    __shared__ DecodeTables tables;
    __shared__ PipelineQueue queue;
    __shared__ BlockInfo terminal_result;
    __shared__ u32 mode, error, external;
    // This gate and every routing decision are uniform across this CTA.
    if (*chain_status || *route != EMIT_QUEUED) return;
    const u32 count = *count_device;
    const u32 window_bytes = *window_device;
    for (u64 i = blockIdx.x; i < count; i += gridDim.x) {
        const u32 prefix = output_prefix[i], size = block_sizes[i];
        if (use_warp_emission(size, block_starts[i], block_ends[i]) ||
            !use_pipeline_emission(size, block_starts[i], block_ends[i], block_tokens[i])) {
            // Warp/stored kernels follow; both planes need an initial value.
            if (!threadIdx.x) {
                block_status[i] = 0;
                block_status[count + i] = 0;
            }
            continue;
        }
        const u64 ticket = replay.lookup(block_starts[i]);
        if (ticket) {
            emit_replay<REPLAY_LANES>(replay, ticket, prefix, size,
                window_bytes, roots, block_status + i, count);
            continue;
        }
        if (!threadIdx.x) {
            // The preceding iteration's final barrier completed every read.
            queue.slots[0].state = 0;
            queue.slots[1].state = 0;
            mode = error = external = 0;
            if (!window_bytes || window_bytes > 32768) error = 6;
            else if (expected_bytes >= 0x80000000u ||
                     prefix > expected_bytes || size > expected_bytes - prefix)
                error = 7;
            else {
                BitReader reader = {data, u64(input_bytes) * 8,
                                    block_starts[i], 0};
                reader.take(1);
                const u32 type = reader.take(2);
                error = reader.error;
                if (!error && type != 0) mode = 1;
            }
        }
        __syncthreads();
        if (mode) {
            if (!threadIdx.x) {
                PipelineProducer producer(queue);
                const BlockInfo result = pipeline_parse_block(
                    data, input_bytes, block_starts[i], size, prefix,
                    producer, tables, window_bytes);
                // Every parser exit, including a partial batch, reaches finish.
                producer.finish(result);
            } else if (threadIdx.x >= 32 && threadIdx.x < 64) {
                // Replay misses still use a single consumer warp.
                const BlockInfo result = pipeline_consume(queue, prefix, roots);
                if (threadIdx.x == 32) terminal_result = result;
            }
        }
        // All spare lanes also reach this rendezvous; no CTA barrier polls.
        __syncthreads();
        if (!threadIdx.x) {
            if (mode) {
                error = terminal_result.status;
                external = terminal_result.external;
                if (!error && (terminal_result.end != block_ends[i] ||
                               terminal_result.size != size)) error = 12;
            }
            block_status[i] = error;
            block_status[count + i] = external;
        }
        // Queue/table reuse cannot begin before consumer drain and status write.
        __syncthreads();
    }
}

extern "C" __global__ void emit_blocks_warp(
    const u8* data, u32 input_bytes, const u64* block_starts,
    const u64* block_ends, const u32* output_prefix, const u32* block_sizes,
    u32 expected_bytes, u32* roots, u32* block_status,
    const u32* window_device, const u32* count_device,
    const u32* chain_status) {
    __shared__ DecodeTables tables;
    if (*chain_status) return;
    if (threadIdx.x >= 32) return;
    const u32 count = *count_device;
    const u32 window_bytes = *window_device;
    for (u64 i = blockIdx.x; i < count; i += gridDim.x) {
        u32 prefix = output_prefix[i], size = block_sizes[i];
        if (!use_warp_emission(size, block_starts[i], block_ends[i])) continue;
        u32 err = 0, external = 0;
        if (!window_bytes || window_bytes > 32768) err = 6;
        else if (expected_bytes >= 0x80000000u ||
                 prefix > expected_bytes || size > expected_bytes - prefix)
            err = 7;
        else {
            u64 start = block_starts[i];
            if (start & FIXED_SEGMENT) {
                BlockInfo info = emit_warp_block(
                    data, input_bytes, start & FIXED_POSITION, block_ends[i],
                    size, prefix, roots, tables, window_bytes,
                    true, u32((start & FIXED_FINAL) != 0));
                if (!threadIdx.x) {
                    err = info.status;
                    external = info.external;
                    if (!err && (info.end != block_ends[i] || info.size != size))
                        err = 12;
                }
            } else {
                BitReader r = {data, u64(input_bytes) * 8, start, 0};
                r.take(1);
                u32 type = r.take(2);
                err = r.error;
                // Stored roots are filled by the following cooperative kernel.
                if (!err && type != 0) {
                    BlockInfo info = emit_warp_block(
                        data, input_bytes, start, block_ends[i], size, prefix,
                        roots, tables, window_bytes, false, 0);
                    if (!threadIdx.x) {
                        err = info.status;
                        external = info.external;
                        if (!err && (info.end != block_ends[i] || info.size != size))
                            err = 12;
                    }
                }
            }
        }
        if (!threadIdx.x) {
            block_status[i] = err;
            // Separate planes preserve every error when another block requires
            // refinement. Local history has already been flattened to literals.
            block_status[count + i] = external;
        }
    }
}

extern "C" __global__ void emit_stored(
    const u8* data, u32 input_bytes, const u64* block_starts,
    const u64* block_ends, const u32* output_prefix, const u32* block_sizes,
    u32 expected_bytes, u32* roots, u32* block_status,
    const u32* window_device, const u32* count_device,
    const u32* chain_status) {
    __shared__ u64 stored_payload;
    __shared__ u32 stored, err;
    if (*chain_status) return;
    const u32 count = *count_device;
    const u32 window_bytes = threadIdx.x ? 0 : *window_device;
    for (u64 i = blockIdx.x; i < count; i += gridDim.x) {
        u32 prefix = output_prefix[i], size = block_sizes[i];
        if (!threadIdx.x) {
            stored = 0;
            err = 0;
            u64 start = block_starts[i];
            if (!(start & FIXED_SEGMENT)) {
                BitReader r = {data, u64(input_bytes) * 8, start, 0};
                r.take(1);
                u32 type = r.take(2);
                if (!r.error && type == 0) {
                    stored = 1;
                    if (!window_bytes || window_bytes > 32768) err = 6;
                    else if (expected_bytes >= 0x80000000u ||
                             prefix > expected_bytes ||
                             size > expected_bytes - prefix) err = 7;
                    else {
                        r.seek((r.pos + 7) & ~u64(7));
                        u32 n = r.take(16), complement = r.take(16);
                        err = r.error;
                        if (!err && (n ^ complement) != 65535) err = 4;
                        if (!err && (r.pos > r.bits ||
                            u64(n) * 8 > r.bits - r.pos)) err = 1;
                        if (!err && (n != size ||
                            r.pos + u64(n) * 8 != block_ends[i])) err = 12;
                        if (!err) stored_payload = r.pos >> 3;
                    }
                    block_status[i] = err;
                }
            }
        }
        __syncthreads();
        if (stored && !err)
            for (u32 j = threadIdx.x; j < size; j += blockDim.x)
                roots[prefix + j] = 0x80000000u | data[stored_payload + j];
        // A grid-stride CTA must finish using the previous shared metadata.
        __syncthreads();
    }
}
'''
