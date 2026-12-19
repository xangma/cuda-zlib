# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT

"""CUDA checksum and reference-resolution kernels."""

CUDA_SOURCE = r'''
// Fields used to gate later kernels are immutable during each launch. Pending
// and refine_status are scratch reductions, consumed by a separate finalizer.
struct DecodeState {
  unsigned int status;
  unsigned int active;
  unsigned int selector;
  unsigned int pending;
  unsigned int refine_status;
  unsigned int sparse;
};

template<bool Sparse>
__device__ __forceinline__ int walk_roots(
    unsigned int* first, unsigned int* second, unsigned int size,
    DecodeState* state, unsigned int hops, const unsigned int* groups) {
  using Root = cuda::atomic_ref<unsigned int, cuda::thread_scope_device>;
  using cuda::std::memory_order_relaxed;
  unsigned int* input = state->selector ? second : first;
  unsigned int* output = state->selector ? first : second;
  // The launch covers at most 2^22 threads and size is at most 2^28.
  const unsigned int stride = blockDim.x * gridDim.x;
  int unresolved = 0;
  for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += stride) {
    // When the bitmap is present, only resolve groups containing a
    // target. Every intermediate offset is itself a target, so skipping
    // the other groups preserves the progress bound of each pass.
    if (Sparse && groups && !(groups[i >> 10] & (1u << ((i >> 5) & 31))))
      continue;
    unsigned int upper = i;
    // Each position has one writer. Sparse walks update only links in
    // place. A relaxed device-wide load can see the old link or a shortcut
    // to the same literal. Both choices advance at least as far as the
    // previous pass guaranteed. No other data depends on the store.
    unsigned int value = Sparse ? Root(input[i]).load(memory_order_relaxed) : input[i];
    if (Sparse && (value & 0x80000000u)) continue;
    for (unsigned int step = 0; step < hops && value < upper; ++step) {
      upper = value;
      value = Sparse ? Root(input[value]).load(memory_order_relaxed) : input[value];
    }
    // Tagged literals are above every valid offset. An untagged link
    // must still decrease even when it is the last load of the pass.
    if (!(value & 0x80000000u)) {
      if (value >= upper) {
        atomicExch(&state->refine_status, 6u);
        continue;
      }
      unresolved = 1;
    }
    if (Sparse) Root(input[i]).store(value, memory_order_relaxed);
    else output[i] = value;
  }
  return unresolved;
}

extern "C" __global__ void refine_roots(
    unsigned int* first, unsigned int* second, unsigned int size,
    DecodeState* state, unsigned int hops, const unsigned int* groups) {
  // Both gates are stable for the whole launch. Never branch on the
  // error reduction before the collective vote.
  if (!state->active) return;
  const int unresolved = state->sparse
      ? walk_roots<true>(first, second, size, state, hops, groups)
      : walk_roots<false>(first, second, size, state, hops, groups);
  int block_pending = __syncthreads_or(unresolved);
  if (threadIdx.x == 0 && block_pending) atomicExch(&state->pending, 1u);
}
// Gather the returned bytes while making checksum partials, avoiding a
// separate gather launch and output read.
extern "C" __global__ void write_adler_parts(
    const unsigned int* first, const unsigned int* second,
    unsigned char* output, unsigned int size,
    unsigned long long* partial_a, unsigned long long* partial_b,
    const DecodeState* state, const unsigned char* input,
    const unsigned int* index, unsigned int chunks) {
  // Failed emission can leave roots or indexed output incomplete.
  if (state->status || state->active) return;
  const unsigned int* roots = state->selector ? second : first;
  const bool stored = index && index[0] == size + 5 * chunks + 6;
  __shared__ unsigned long long a[256], b[256];
  unsigned int i = blockIdx.x * 4096u + threadIdx.x;
  unsigned long long sa = 0, sb = 0;
  for (unsigned int j = 0; j < 16u; ++j, i += 256u) {
    if (i < size) {
      unsigned int value;
      if (stored) {
        // IndexedParse has validated every length, header and boundary.
        value = input[7 + i + 5 * (i / index[2])];
      } else if (index) {
        // Indexed replay has already written the final bytes.
        value = output[i];
      } else {
        value = roots[i];
        // Unmarked leaves need one final lookup. Their targets are now
        // tagged literals. Ordinary passes resolve every root directly.
        if (value < i) value = roots[value];
      }
      value &= 255;
      if (!index || stored) output[i] = (unsigned char)value;
      sa += value;
      sb += (unsigned long long)(size - i) * value;
    }
  }
  a[threadIdx.x] = sa; b[threadIdx.x] = sb;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (threadIdx.x < stride) {
      a[threadIdx.x] += a[threadIdx.x + stride];
      b[threadIdx.x] += b[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    partial_a[blockIdx.x] = a[0]; partial_b[blockIdx.x] = b[0];
  }
}
extern "C" __global__ void adler_parts(
    const unsigned char* data, unsigned int size,
    unsigned long long* partial_a, unsigned long long* partial_b,
    const unsigned int* parser_status = nullptr) {
  if (parser_status && *parser_status) return;
  __shared__ unsigned long long a[256], b[256];
  unsigned int i = blockIdx.x * 4096u + threadIdx.x;
  unsigned long long sa = 0, sb = 0;
  for (unsigned int j = 0; j < 16u; ++j, i += 256u) {
    if (i < size) {
      unsigned int value = data[i];
      sa += value;
      sb += (unsigned long long)(size - i) * value;
    }
  }
  a[threadIdx.x] = sa; b[threadIdx.x] = sb;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (threadIdx.x < stride) {
      a[threadIdx.x] += a[threadIdx.x + stride];
      b[threadIdx.x] += b[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    partial_a[blockIdx.x] = a[0]; partial_b[blockIdx.x] = b[0];
  }
}
extern "C" __global__ void adler_finish(
    const unsigned long long* partial_a,
    const unsigned long long* partial_b, unsigned int parts,
    unsigned int size, unsigned int* checksum, const DecodeState* state = nullptr,
    const unsigned int* parser_status = nullptr) {
  // Compression has no decode state. Failed decoding leaves partials unwritten.
  if (state && (state->status || state->active)) return;
  if (parser_status && *parser_status) return;
  __shared__ unsigned long long a[256], b[256];
  unsigned long long sa = 0, sb = 0;
  for (unsigned int i = threadIdx.x; i < parts; i += 256u) {
    sa += partial_a[i]; sb += partial_b[i];
  }
  a[threadIdx.x] = sa; b[threadIdx.x] = sb;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (threadIdx.x < stride) {
      a[threadIdx.x] += a[threadIdx.x + stride];
      b[threadIdx.x] += b[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    // size <= 2^28 keeps both unreduced 64-bit sums within range.
    unsigned int low = (unsigned int)((a[0] + 1u) % 65521u);
    unsigned int high = (unsigned int)((b[0] + size) % 65521u);
    *checksum = (high << 16) | low;
  }
}

'''
