# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT

"""Independent RFC 1951 encoder with bounded per-chunk Huffman trees.

Chunks have no shared history. A warp discovers candidate matches and packs
codes in parallel, preserving greedy token order. Complete stored, fixed and
dynamic extents determine the representation. Empty stored blocks align
nonfinal compressed chunks.
"""

KERNEL_NAMES = ("encode_chunks", "pack_chunks", "write_wrapper")
CUDA_SOURCE = r'''
typedef unsigned char enc_u8;
typedef unsigned short enc_u16;
typedef unsigned int enc_u32;
typedef unsigned long long enc_u64;

struct BitWriter {
  enc_u8* data;
  enc_u32 size, capacity, cache, bits, error;
  __device__ void byte(enc_u32 value) {
    if (size >= capacity) { error = 1; return; }
    data[size++] = (enc_u8)value;
  }
  __device__ void put(enc_u32 value, enc_u32 n) {
    cache |= value << bits;
    bits += n;
    while (bits >= 8) { byte(cache & 255u); cache >>= 8; bits -= 8; }
  }
  __device__ void align() {
    if (bits) { byte(cache & 255u); cache = 0; bits = 0; }
  }
};

struct TokenBits {
  enc_u64 code;
  enc_u32 bits;
  __device__ void put(enc_u32 value, enc_u32 n) {
    code |= (enc_u64)value << bits;
    bits += n;
  }
};
__device__ enc_u32 enc_reverse(enc_u32 x, enc_u32 n) {
  enc_u32 result = 0;
  for (enc_u32 i = 0; i < n; ++i) { result = (result << 1) | (x & 1u); x >>= 1; }
  return result;
}
__device__ void fixed_symbol(TokenBits& w, enc_u32 symbol) {
  enc_u32 code, bits;
  if (symbol <= 143) { code = 0x30u + symbol; bits = 8; }
  else if (symbol <= 255) { code = 0x190u + symbol - 144u; bits = 9; }
  else if (symbol <= 279) { code = symbol - 256u; bits = 7; }
  else { code = 0xc0u + symbol - 280u; bits = 8; }
  w.put(enc_reverse(code, bits), bits);
}
__device__ enc_u32 enc_hash(const enc_u8* data, enc_u32 pos) {
  enc_u32 value = (enc_u32)data[pos] | ((enc_u32)data[pos+1] << 8) |
                 ((enc_u32)data[pos+2] << 16);
  return (value * 2654435761u) >> 19; // 8192 slots, 16 KiB shared memory
}
__device__ __constant__ enc_u32 enc_lb[29] = {
  3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,
  115,131,163,195,227,258};
__device__ __constant__ enc_u32 enc_le[29] = {
  0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
__device__ __constant__ enc_u32 enc_db[30] = {
  1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
  1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
__device__ __constant__ enc_u32 enc_de[30] = {
  0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
__device__ __constant__ enc_u8 enc_cl_order[19] = {
  16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};

__device__ bool enc_less(enc_u32 a, enc_u32 b, const enc_u32* weight) {
  return weight[a] < weight[b] || (weight[a] == weight[b] && a < b);
}
__device__ void enc_heap_push(enc_u32 node, enc_u16* heap, enc_u32& count,
                              const enc_u32* weight) {
  enc_u32 i = count++;
  while (i) {
    enc_u32 p = (i - 1u) >> 1;
    if (!enc_less(node, heap[p], weight)) break;
    heap[i] = heap[p]; i = p;
  }
  heap[i] = (enc_u16)node;
}
__device__ void enc_heap_replace_root(enc_u32 node, enc_u16* heap, enc_u32 count,
                                     const enc_u32* weight) {
  enc_u32 i = 0;
  while (2u * i + 1u < count) {
    enc_u32 child = 2u * i + 1u;
    if (child + 1u < count && enc_less(heap[child+1u], heap[child], weight)) ++child;
    if (!enc_less(heap[child], node, weight)) break;
    heap[i] = heap[child]; i = child;
  }
  heap[i] = (enc_u16)node;
}
__device__ enc_u32 enc_heap_pop(enc_u16* heap, enc_u32& count,
                               const enc_u32* weight) {
  enc_u32 result = heap[0], node = heap[--count];
  if (count) enc_heap_replace_root(node, heap, count, weight);
  return result;
}

// The heap and warp builders produce the same parent links. A depth
// overflow requests another pass with flatter leaf weights.
__device__ bool enc_assign_codes(enc_u32 alphabet, enc_u32 limit,
                                enc_u8* lengths, enc_u16* codes,
                                const enc_u16* parent, enc_u32* weight) {
  bool overlong = false;
  // Internal weights are dead once the heap is consumed. Reuse that shared
  // scratch instead of spilling dynamically indexed automatic arrays.
  // Leaf weights [0, alphabet) still identify every participating symbol.
  enc_u32* count = weight + alphabet;
  enc_u32* first = count + 16;
  for (enc_u32 i = 0; i < 16u; ++i) count[i] = first[i] = 0;
  for (enc_u32 i = 0; i < alphabet; ++i) {
    if (!weight[i]) continue;
    enc_u32 node = i, depth = 0;
    while (parent[node] != 65535u) {
      node = parent[node];
      if (++depth > limit) { overlong = true; break; }
    }
    if (depth <= limit) { lengths[i] = (enc_u8)depth; ++count[depth]; }
  }
  if (overlong) return false;
  enc_u32 code = 0;
  for (enc_u32 bits = 1; bits <= limit; ++bits) {
    code = (code + count[bits-1u]) << 1; first[bits] = code;
  }
  for (enc_u32 i = 0; i < alphabet; ++i)
    if (lengths[i]) codes[i] = (enc_u16)enc_reverse(first[lengths[i]]++, lengths[i]);
  return true;
}

// Build complete prefix trees, then canonical bit-reversed codes. Positive
// frequency flattening bounds depth without an overflow repair that could
// oversubscribe a tree. By shift=16 all active leaves have equal weight; at
// most 286 leaves then need 9 bits. Actual frequencies remain unchanged for cost.
__device__ bool enc_tree(const enc_u32* freq, enc_u32 alphabet, enc_u32 limit,
                        enc_u8* lengths, enc_u16* codes, enc_u16* parent,
                        enc_u16* heap, enc_u32* weight) {
  for (enc_u32 shift = 0; shift <= 16u; ++shift) {
    enc_u32 heap_size = 0;
    for (enc_u32 i = 0; i < alphabet; ++i) {
      lengths[i] = 0; codes[i] = 0;
      weight[i] = freq[i] ? ((freq[i] + (1u << shift) - 1u) >> shift) : 0;
      if (weight[i]) enc_heap_push(i, heap, heap_size, weight);
    }
    // Empty distance alphabets and one-symbol alphabets get an unused dummy
    // leaf. This retains a complete tree, including for empty input.
    if (!heap_size) {
      weight[0] = 1; enc_heap_push(0, heap, heap_size, weight);
    }
    if (heap_size == 1u) {
      enc_u32 dummy = heap[0] ? 0u : 1u;
      weight[dummy] = 1; enc_heap_push(dummy, heap, heap_size, weight);
    }
    enc_u32 next = alphabet;
    while (heap_size > 1u) {
      enc_u32 a = enc_heap_pop(heap, heap_size, weight);
      enc_u32 b = heap[0];
      weight[next] = weight[a] + weight[b];
      parent[a] = (enc_u16)next; parent[b] = (enc_u16)next;
      // Replace the second minimum with its merged parent in one sift. The
      // strict (weight, node ID) ordering preserves every subsequent minimum.
      enc_heap_replace_root(next++, heap, heap_size, weight);
    }
    // Every participating non-root node received a parent during merging.
    parent[next - 1u] = 65535u;
    if (enc_assign_codes(alphabet, limit, lengths, codes, parent, weight)) return true;
  }
  return false;
}

__device__ enc_u8 enc_length_at(enc_u32 i, enc_u32 nll,
                              const enc_u8* ll, const enc_u8* dist) {
  return i < nll ? ll[i] : dist[i - nll];
}
__device__ enc_u32 enc_rle(enc_u32 nll, enc_u32 ndist, const enc_u8* ll,
                         const enc_u8* dist, enc_u8* symbols, enc_u8* extras,
                         enc_u32* freq) {
  enc_u32 i = 0, size = 0;
  while (i < nll + ndist) {
    enc_u32 value = enc_length_at(i, nll, ll, dist), run = 1;
    while (i + run < nll + ndist && enc_length_at(i+run, nll, ll, dist) == value) ++run;
    i += run;
    if (value) {
      symbols[size] = (enc_u8)value; extras[size++] = 0; ++freq[value]; --run;
      while (run >= 3u) {
        enc_u32 take = run < 6u ? run : 6u;
        symbols[size] = 16; extras[size++] = (enc_u8)(take-3u); ++freq[16]; run -= take;
      }
    } else {
      while (run >= 11u) {
        enc_u32 take = run < 138u ? run : 138u;
        symbols[size] = 18; extras[size++] = (enc_u8)(take-11u); ++freq[18]; run -= take;
      }
      if (run >= 3u) {
        symbols[size] = 17; extras[size++] = (enc_u8)(run-3u); ++freq[17]; run = 0;
      }
    }
    while (run) {
      symbols[size] = (enc_u8)value; extras[size++] = 0; ++freq[value]; --run;
    }
  }
  return size;
}

// Insert every three-byte prefix in this tile, including positions that
// the greedy parser skips inside matches. For each hash, the first lane
// sees the old dictionary entry, each subsequent lane sees its nearest
// predecessor in the tile, and only the last lane updates the dictionary.
// The 65535-byte chunk limit leaves room for 1-based positions in a u16.
__device__ __forceinline__ enc_u32 enc_insert_tile(
    const enc_u8* data, enc_u32 n, enc_u32 base, enc_u32 end, enc_u16* last) {
  const enc_u32 lane = threadIdx.x & 31u, pos = base + lane;
  const bool valid = pos < end && pos + 2u < n;
  const enc_u32 hash = valid ? enc_hash(data, pos) : 8192u;
  enc_u32 previous = valid ? last[hash] : 0;
#if __CUDA_ARCH__ >= 700
  const enc_u32 peers = __match_any_sync(0xffffffffu, hash);
#else
  // Match on all 13 hash bits and the invalid sentinel on pre-Volta GPUs.
  enc_u32 peers = 0xffffffffu;
  for (enc_u32 bit = 1; bit <= 8192u; bit <<= 1) {
    enc_u32 set = __ballot_sync(0xffffffffu, hash & bit);
    peers &= (hash & bit) ? set : ~set;
  }
#endif
  const enc_u32 lower = peers & ((1u << lane) - 1u);
  if (lower) previous = base + 32u - __clz(lower);
  __syncwarp();
  if (valid && lane == 31u - __clz(peers)) last[hash] = (enc_u16)(pos + 1u);
  __syncwarp();
  return valid ? previous : 0;
}

// After the initial unit-width codes, lengths have four codes per extra-bit
// count and distances have two. Length 258 has a dedicated code.
__device__ enc_u32 enc_match_token(
    enc_u32 match, enc_u32 distance, enc_u32* ll_freq, enc_u32* d_freq,
    enc_u32& extra_bits) {
  enc_u32 len = match - 3u, dist = distance - 1u;
  enc_u32 le = len < 8u ? 0u : 29u - __clz(len);
  enc_u32 de = dist < 4u ? 0u : 30u - __clz(dist);
  enc_u32 li = match == 258u ? 28u : 4u * le + (len >> le);
  enc_u32 di = 2u * de + (dist >> de);
  ++ll_freq[257u+li];
  ++d_freq[di];
  extra_bits += enc_le[li] + enc_de[di];
  return 0x80000000u | li | (di << 5) |
         ((match - enc_lb[li]) << 10) | ((distance - enc_db[di]) << 15);
}

// All threads take the same branch. A sample can only reject a chunk.
__device__ bool enc_uniform(const enc_u8* data, enc_u32 n) {
  // Sample across a word boundary to reject runs of distinct 32-bit values
  // even when their high bytes are all equal.
  if (n < 256u || data[0] != data[4] || data[0] != data[n-1u]) return false;
  enc_u32 different = 0;
  for (enc_u32 i = threadIdx.x; i < n; i += blockDim.x)
    different |= data[i] ^ data[0];
  return !__syncthreads_or(different);
}

// After the first literal the nearest predecessor is always one byte
// back. Emit the same greedy matches and frequencies without a dictionary.
__device__ enc_u32 enc_collect_uniform(
    enc_u8 byte, enc_u32 n, enc_u32* freq, enc_u32& extra_bits, enc_u32* tokens) {
  const enc_u32 full = (n - 1u) / 258u;
  const enc_u32 tail = (n - 1u) % 258u;
  for (enc_u32 i = threadIdx.x; i < full; i += 32u)
    tokens[1u+i] = 0x80000000u | 28u;  // Length 258, distance one.
  if (!threadIdx.x) {
    tokens[0] = byte;
    freq[byte] = freq[256] = 1u;
    freq[285] = freq[286] = full;
    if (tail >= 3u) {
      tokens[1u+full] = enc_match_token(tail, 1u, freq, freq+286, extra_bits);
    } else {
      freq[byte] += tail;
      for (enc_u32 i = 0; i < tail; ++i) tokens[1u+full+i] = byte;
    }
  }
  return 1u + full + (tail >= 3u ? 1u : tail);
}

// The first warp discovers candidate starts in parallel. Consume them in
// order, discarding starts covered by a longer match. A literal consumes one
// byte and a match at least three, so n token slots suffice.
__device__ enc_u32 enc_collect(
    const enc_u8* data, enc_u32 n, enc_u16* last,
    enc_u32* ll_freq, enc_u32* d_freq, enc_u32& extra_bits,
    enc_u32* tokens) {
  const enc_u32 lane = threadIdx.x & 31u;
  enc_u32 pos = 0, count = 0;
  while (pos < n) {
    const enc_u32 base = pos, p = base + lane;
    const enc_u32 end = min(base + 32u, n);
    const enc_u32 previous = enc_insert_tile(data, n, base, end, last);
    const enc_u32 prior = previous - 1u;
    bool candidate = false;
    if (previous && p - prior <= 32768u) {
      // Compare the whole hash key without dependent byte tests.
      candidate = ((data[prior] ^ data[p]) |
                   (data[prior+1u] ^ data[p+1u]) |
                   (data[prior+2u] ^ data[p+2u])) == 0;
    }
    enc_u32 candidates = __ballot_sync(0xffffffffu, candidate);
    if (!candidates) {
      if (p < end) {
        const enc_u32 literal = data[p];
        atomicAdd(ll_freq + literal, 1u);
        tokens[count + lane] = literal;
      }
      count += end - base;
      pos = end;
      continue;
    }
    // Three-byte matches can consume a whole tile in one pass. Retain
    // starts with no candidate in the preceding two bytes. If every
    // discarded start lies inside a retained match, this is exactly the
    // greedy order. Longer or cross-tile matches use the ordinary loop.
    if (__popc(candidates) > 1) {
      const enc_u32 starts = candidates & ~((candidates << 1) | (candidates << 2));
      const enc_u32 covered = (starts << 1) | (starts << 2);
      const bool take = (starts >> lane) & 1u;
      if (!(candidates & ~(starts | covered)) &&
          !__any_sync(0xffffffffu, take && (p + 3u > end ||
              (p + 3u < n && data[prior + 3u] == data[p + 3u])))) {
        if (p < end && !((covered >> lane) & 1u)) {
          enc_u32 token;
          if (take) {
            const enc_u32 dist = p - prior - 1u;
            const enc_u32 de = dist < 4u ? 0u : 30u - __clz(dist);
            const enc_u32 di = 2u * de + (dist >> de);
            atomicAdd(d_freq + di, 1u);
            atomicAdd(&extra_bits, de);
            token = 0x80000000u | (di << 5) | ((dist & ((1u << de) - 1u)) << 15);
          } else {
            token = data[p];
            atomicAdd(ll_freq + token, 1u);
          }
          tokens[count + __popc(~covered & ((1u << lane) - 1u))] = token;
        }
        if (!lane) ll_freq[257] += __popc(starts);
        __syncwarp();
        count += end - base - 2u * __popc(starts);
        pos = end;
        continue;
      }
    }
    while (pos < end) {
      const enc_u32 next = candidates ? base + __ffs(candidates) - 1u : end;
      if (p >= pos && p < next) {
        enc_u32 literal = data[p];
        atomicAdd(ll_freq + literal, 1u);
        tokens[count + (p - pos)] = literal;
      }
      count += next - pos;
      pos = next;
      if (!candidates) break;

      const enc_u32 earlier = __shfl_sync(0xffffffffu, prior, pos - base);
      const enc_u32 limit = min(258u, n - pos);
      enc_u32 match = limit;
      for (enc_u32 i = 3u; i < limit; i += 32u) {
        enc_u32 offset = i + lane;
        enc_u32 different = __ballot_sync(0xffffffffu, offset < limit &&
            data[earlier+offset] != data[pos+offset]);
        if (different) { match = i + __ffs(different) - 1u; break; }
      }
      const enc_u32 distance = pos - earlier;
      if (!lane)
        tokens[count] = enc_match_token(match, distance, ll_freq, d_freq, extra_bits);
      ++count;
      pos += match;
      if (pos >= end) {
        // In an overlapping match, each earlier triple repeats one
        // distance later. Insert only the last period plus the two
        // prefixes that can extend beyond the end of the match.
        const enc_u32 tail = max(end, pos - distance - 2u);
        for (enc_u32 i = tail; i < pos; i += 32u)
          enc_insert_tile(data, n, i, pos, last);
        break;
      }
      candidates &= 0xffffffffu << (pos - base);
    }
  }
  __syncwarp();
  if (!lane) ++ll_freq[256];
  return count;
}

// Pack one token per lane. A match needs at most 15 + 5 + 15 + 13 bits.
// The warp carries at most seven header or previous-tile bits, so 49
// shared words suffice for 32 tokens. Only complete bytes leave the tile.
__device__ void enc_emit(
    const enc_u32* tokens, enc_u32 count, BitWriter& w, bool dynamic,
    const enc_u8* ll_lengths, const enc_u16* ll_codes,
    const enc_u8* d_lengths, const enc_u16* d_codes) {
  constexpr enc_u32 word_count = (7u + 32u * 48u + 31u) / 32u;
  __shared__ enc_u32 words[word_count];
  const enc_u32 lane = threadIdx.x & 31u;
  w.size = __shfl_sync(0xffffffffu, w.size, 0);
  w.bits = __shfl_sync(0xffffffffu, w.bits, 0);
  w.cache = __shfl_sync(0xffffffffu, w.cache, 0);
  for (enc_u32 base = 0; base <= count; base += 32u) {
    enc_u32 i = base + lane;
    TokenBits t = {0, 0};
    if (i <= count) {
      enc_u32 token = i == count ? 256u : tokens[i];  // Include end-of-block.
      bool match = token & 0x80000000u;
      enc_u32 li = token & 31u, symbol = match ? 257u + li : token;
      if (dynamic) t.put(ll_codes[symbol], ll_lengths[symbol]);
      else fixed_symbol(t, symbol);
      if (match) {
        enc_u32 di = (token >> 5) & 31u;
        t.put((token >> 10) & 31u, enc_le[li]);
        t.put(dynamic ? d_codes[di] : enc_reverse(di, 5), dynamic ? d_lengths[di] : 5u);
        t.put((token >> 15) & 8191u, enc_de[di]);
      }
    }
    // An inclusive scan gives each lane its end position in the bitstream.
    enc_u32 prefix = t.bits;
    for (enc_u32 step = 1; step < 32u; step *= 2u) {
      enc_u32 add = __shfl_up_sync(0xffffffffu, prefix, step);
      if (lane >= step) prefix += add;
    }
    enc_u32 start = w.bits + prefix - t.bits;
    enc_u32 total = w.bits + __shfl_sync(0xffffffffu, prefix, 31);
    enc_u32 bytes = total >> 3;
    if (bytes > w.capacity - w.size) { w.error = 1; return; }

    words[lane] = lane ? 0 : w.cache;
    if (32u + lane < word_count) words[32u + lane] = 0;
    __syncwarp();
    // Adjacent codes can share words, but never share bits.
    if (t.bits) {
      enc_u32 word = start >> 5, shift = start & 31u;
      enc_u64 value = t.code << shift;
      atomicOr(words + word, (enc_u32)value);
      if (shift + t.bits > 32u) atomicOr(words + word + 1u, (enc_u32)(value >> 32));
      if (shift + t.bits > 64u) atomicOr(words + word + 2u, (enc_u32)(t.code >> (64u - shift)));
    }
    __syncwarp();
    const enc_u8* packed = reinterpret_cast<const enc_u8*>(words);
    for (enc_u32 j = lane; j < bytes; j += 32u) w.data[w.size + j] = packed[j];
    w.size += bytes;
    w.bits = total & 7u;
    w.cache = packed[bytes];
    __syncwarp();
  }
}

// All lanes in the first warp need the same cost for mode selection.
__device__ __forceinline__ enc_u32 enc_warp_sum(enc_u32 value) {
#if __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffffu, value);
#else
  for (enc_u32 step = 16; step; step >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, step);
  return value;
#endif
}

#if __CUDA_ARCH__ >= 800
// Count the depths in parallel, then allocate consecutive codes to equal
// lengths in symbol order. The tree's internal weights are free scratch.
template <enc_u32 Alphabet, enc_u32 Limit>
__device__ bool enc_warp_codes(const enc_u16* parent, enc_u32* weight,
                                  enc_u8* lengths, enc_u16* codes) {
  const enc_u32 lane = threadIdx.x;
  enc_u32* count = weight + Alphabet;
  enc_u32* first = count + 16;
  if (lane < 16u) count[lane] = 0;
  __syncwarp();
  bool overlong = false;
  for (enc_u32 i = lane; i < Alphabet; i += 32u) {
    if (!weight[i]) continue;
    enc_u32 node = i, depth = 0;
    while (parent[node] != 65535u) {
      node = parent[node];
      if (++depth > Limit) { overlong = true; break; }
    }
    if (depth <= Limit) {
      lengths[i] = (enc_u8)depth;
      atomicAdd(count + depth, 1u);
    }
  }
  __syncwarp();
  if (__any_sync(0xffffffffu, overlong)) return false;
  if (!lane) {
    enc_u32 code = 0;
    for (enc_u32 bits = 1; bits <= Limit; ++bits) {
      code = (code + count[bits-1u]) << 1;
      first[bits] = code;
    }
  }
  __syncwarp();
  for (enc_u32 base = 0; base < Alphabet; base += 32u) {
    enc_u32 i = base + lane;
    enc_u32 bits = i < Alphabet ? lengths[i] : 0;
    enc_u32 peers = __match_any_sync(0xffffffffu, bits);
    enc_u32 rank = __popc(peers & ((1u << lane) - 1u));
    enc_u32 code = 0;
    if (bits && !rank) {
      code = first[bits];
      first[bits] += __popc(peers);
    }
    code = __shfl_sync(0xffffffffu, code, __ffs(peers) - 1);
    if (bits) codes[i] = (enc_u16)(__brev(code + rank) >> (32u - bits));
    __syncwarp();
  }
  return true;
}
#endif

// The first warp holds nine slots per lane for literal/length symbols
// and one for either smaller tree. Each merge reuses one child slot.
template <enc_u32 Alphabet, enc_u32 Limit>
__device__ bool enc_warp_tree(const enc_u32* freq, enc_u8* lengths,
                                enc_u16* codes, enc_u16* parent,
                                enc_u16* heap, enc_u32* weight) {
  const enc_u32 lane = threadIdx.x;
  bool success = true;
#if __CUDA_ARCH__ >= 800
  enc_u32 active = 0;
  for (enc_u32 i = lane; i < Alphabet; i += 32u) active += freq[i] != 0;
  active = enc_warp_sum(active);
  if (active >= 2u) {
    constexpr enc_u32 empty = 0xffffffffu;
    for (enc_u32 shift = 0; shift <= 16u; ++shift) {
      // Node IDs fit in ten bits (max 570). The upper bits hold the
      // weight (max 65536), preserving the heap's (weight, ID) ordering.
      constexpr enc_u32 slots = (Alphabet + 31u) / 32u;
      enc_u32 keys[slots];
      #pragma unroll
      for (enc_u32 j = 0; j < slots; ++j) {
        enc_u32 i = 32u * j + lane;
        keys[j] = empty;
        if (i < Alphabet) {
          lengths[i] = 0; codes[i] = 0;
          enc_u32 w = (freq[i] + (1u << shift) - 1u) >> shift;
          weight[i] = w;
          if (w) keys[j] = (w << 10) | i;
        }
      }
      enc_u32 next = Alphabet;
      for (enc_u32 remaining = active; remaining > 1u; --remaining, ++next) {
        enc_u32 a = empty, b = empty;
        #pragma unroll
        for (enc_u32 j = 0; j < slots; ++j) a = min(a, keys[j]);
        a = __reduce_min_sync(0xffffffffu, a);
        #pragma unroll
        for (enc_u32 j = 0; j < slots; ++j)
          b = min(b, keys[j] == a ? empty : keys[j]);
        b = __reduce_min_sync(0xffffffffu, b);
        if (!lane) {
          parent[a & 1023u] = (enc_u16)next;
          parent[b & 1023u] = (enc_u16)next;
        }
        enc_u32 merged = ((a & ~1023u) + (b & ~1023u)) | next;
        #pragma unroll
        for (enc_u32 j = 0; j < slots; ++j)
          keys[j] = keys[j] == a ? merged : keys[j] == b ? empty : keys[j];
      }
      if (!lane) parent[next - 1u] = 65535u;
      __syncwarp();
      if (enc_warp_codes<Alphabet, Limit>(parent, weight, lengths, codes)) return true;
    }
    return false;
  }
#endif
  // The original builder handles a missing second leaf and pre-Ampere GPUs.
  if (!lane) success = enc_tree(freq, Alphabet, Limit, lengths, codes, parent, heap, weight);
  return __all_sync(0xffffffffu, success);
}

__device__ enc_u32 enc_extent(enc_u32 bits, bool final) {
  return final ? (bits+7u)/8u : (bits+3u+7u)/8u+4u;
}
__device__ __forceinline__ void encode_chunk(
    const enc_u8* input, enc_u32 total, enc_u32 chunk_bytes, enc_u32 chunks,
    enc_u32 chunk, enc_u32 slot_bytes, enc_u8* scratch, enc_u32* sizes,
    enc_u32* status, enc_u32* tokens) {
  __shared__ enc_u16 last[8192];
  __shared__ enc_u32 freq[335], weight[571];
  __shared__ enc_u16 codes[335], parent[571], heap[286];
  __shared__ enc_u8 lengths[335], rle_symbols[316], rle_extras[316];
  __shared__ enc_u32 extra_bits, nll, ndist, ncl, rle_size, mode;
  if (chunk >= chunks) return;
  enc_u32 start = chunk * chunk_bytes;
  enc_u32 n = total - start;
  if (n > chunk_bytes) n = chunk_bytes;
  const enc_u8* data = input + start;
  enc_u8* slot = scratch + (enc_u64)chunk * slot_bytes;
  bool final = chunk + 1u == chunks;
  const bool uniform = enc_uniform(data, n);
  if (!uniform)
    for (enc_u32 i = threadIdx.x; i < 8192u; i += blockDim.x) last[i] = 0;
  for (enc_u32 i = threadIdx.x; i < 335u; i += blockDim.x) {
    freq[i] = 0; lengths[i] = 0; codes[i] = 0;
  }
  __syncthreads();
  BitWriter w = {slot, 0, slot_bytes, 0, 0, 0};
  enc_u32 extent = n + 5u, token_count = 0;
  if (!threadIdx.x) {
    extra_bits = 0; mode = 0; status[chunk] = 0;
  }
  if (threadIdx.x < 32u) {
    token_count = uniform
        ? enc_collect_uniform(data[0], n, freq, extra_bits, tokens+start)
        : enc_collect(data, n, last, freq, freq+286, extra_bits, tokens+start);
    const enc_u32 lane = threadIdx.x;
    __syncwarp();  // Include the end-of-block frequency from lane zero.

    // Fixed symbols cost 8 bits except literals 144..255 (+1 bit) and
    // symbols 256..279 (-1 bit). The token count excludes end-of-block.
    enc_u32 plus = 0;
    for (enc_u32 i = 144u + lane; i < 256u; i += 32u) plus += freq[i];
    enc_u32 minus = lane < 24u ? freq[256u + lane] : 0;
    enc_u32 distances = enc_warp_sum(lane < 30u ? freq[286u + lane] : 0);
    enc_u32 fixed_bits = 3u + extra_bits + 8u * (token_count + 1u)
                       + enc_warp_sum(plus) - enc_warp_sum(minus) + 5u * distances;
    enc_u32 fixed_extent = enc_extent(fixed_bits, final);
    if (fixed_extent < extent) {
      extent = fixed_extent;
      if (!lane) mode = 1;
    }

    // Compare complete extents to preserve alignment and ties. Dynamic
    // coding needs at least 29 header bits and one bit per symbol.
    if (enc_extent(29u + extra_bits + token_count + 1u + distances, final) < extent) {
      bool trees = enc_warp_tree<286, 15>(freq, lengths, codes, parent, heap, weight);
      __syncwarp();
      enc_u32 cost = 0;
      for (enc_u32 i = lane; i < 286u; i += 32u) cost += freq[i] * lengths[i];
      enc_u32 ll_bits = enc_warp_sum(cost);
      // The actual literal/length cost can rule out the remaining trees.
      bool consider = enc_extent(29u + extra_bits + ll_bits + distances, final) < extent;
      if (trees && consider) {
        trees = enc_warp_tree<30, 15>(freq+286, lengths+286, codes+286, parent, heap, weight);
        __syncwarp();
        if (!lane) {
          nll = 286; ndist = 30;
          while (nll > 257u && !lengths[nll-1u]) --nll;
          while (ndist > 1u && !lengths[286u+ndist-1u]) --ndist;
          rle_size = enc_rle(nll, ndist, lengths, lengths+286, rle_symbols, rle_extras, freq+316);
        }
        __syncwarp();
        trees = trees && enc_warp_tree<19, 7>(freq+316, lengths+316, codes+316, parent, heap, weight);
        __syncwarp();
        if (!lane) {
          ncl = 19;
          while (ncl > 4u && !lengths[316u+enc_cl_order[ncl-1u]]) --ncl;
        }
      }
      if (!lane && !trees) { mode = 3; status[chunk] = 1; }
      if (trees && consider) {
        __syncwarp();
        cost = lane < 30u ? freq[286u + lane] * lengths[286u + lane] : 0;
        if (lane < 19u) {
          enc_u32 bits = lane == 16u ? 2u : lane == 17u ? 3u : lane == 18u ? 7u : 0u;
          cost += freq[316u + lane] * (lengths[316u + lane] + bits);
        }
        enc_u32 bits = 17u + 3u*ncl + extra_bits + ll_bits + enc_warp_sum(cost);
        enc_u32 dynamic_extent = enc_extent(bits, final);
        if (!lane && dynamic_extent < extent) { extent = dynamic_extent; mode = 2; }
      }
    }
  }
  __syncthreads();
  if (mode == 3u) return;
  if (!mode) {
    if (!threadIdx.x) {
      slot[0] = final ? 1u : 0u;
      slot[1] = (enc_u8)n; slot[2] = (enc_u8)(n >> 8);
      enc_u32 complement = n ^ 65535u;
      slot[3] = (enc_u8)complement; slot[4] = (enc_u8)(complement >> 8);
      sizes[chunk] = extent;
    }
    for (enc_u32 i = threadIdx.x; i < n; i += blockDim.x) slot[5u+i] = data[i];
    return;
  }
  if (threadIdx.x >= 32u) return;
  bool dynamic = mode == 2u;
  if (!threadIdx.x) {
    w.put((final ? 1u : 0u) | (dynamic ? 4u : 2u), 3);
    if (dynamic) {
      w.put(nll-257u, 5); w.put(ndist-1u, 5); w.put(ncl-4u, 4);
      for (enc_u32 i = 0; i < ncl; ++i) w.put(lengths[316u+enc_cl_order[i]], 3);
      for (enc_u32 i = 0; i < rle_size; ++i) {
        enc_u32 symbol = rle_symbols[i];
        w.put(codes[316u+symbol], lengths[316u+symbol]);
        if (symbol >= 16u) w.put(rle_extras[i], symbol == 16u ? 2u : symbol == 17u ? 3u : 7u);
      }
    }
  }
  enc_emit(tokens+start, token_count, w, dynamic, lengths, codes,
           lengths+286, codes+286);
  if (threadIdx.x) return;
  if (!final) {
    w.put(0, 3); // Nonfinal empty stored block realigns the next chunk.
    w.align();
    w.byte(0); w.byte(0); w.byte(255); w.byte(255);
  } else w.align();
  if (w.error) { status[chunk] = 1; return; }
  if (w.size != extent) { status[chunk] = 1; return; }
  sizes[chunk] = w.size;
  status[chunk] = w.error;
}
extern "C" __global__ void encode_chunks(
    const enc_u8* input, enc_u32 total, enc_u32 chunk_bytes, enc_u32 chunks,
    enc_u32 slot_bytes, enc_u8* scratch, enc_u32* sizes, enc_u32* status,
    enc_u32* tokens) {
  encode_chunk(input, total, chunk_bytes, chunks, blockIdx.x, slot_bytes,
               scratch, sizes, status, tokens);
}
extern "C" __global__ void pack_chunks(
    const enc_u8* scratch, enc_u32 slot_bytes, const enc_u32* sizes,
    const enc_u64* ends, enc_u8* output) {
  enc_u32 chunk = blockIdx.x;
  enc_u64 offset = chunk ? ends[chunk-1] : 0;
  for (enc_u32 i = threadIdx.x; i < sizes[chunk]; i += blockDim.x)
    output[2u + offset + i] = scratch[(enc_u64)chunk * slot_bytes + i];
}
extern "C" __global__ void write_wrapper(
    enc_u8* output, enc_u64 size, const enc_u32* checksum) {
  if (threadIdx.x || blockIdx.x) return;
  output[0] = 0x78; output[1] = 0x01; // 32 KiB window, FCHECK, no dictionary
  enc_u32 value = checksum[0];
  output[size-4] = (enc_u8)(value >> 24);
  output[size-3] = (enc_u8)(value >> 16);
  output[size-2] = (enc_u8)(value >> 8);
  output[size-1] = (enc_u8)value;
}
'''
