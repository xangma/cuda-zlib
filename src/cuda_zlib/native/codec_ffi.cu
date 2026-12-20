// Copyright (c) 2026 xangma
// SPDX-License-Identifier: MIT

// The XLA handlers and synchronous CPython bytes API share CUDA kernels.
// Generated headers contain the unchanged CUDA_SOURCE strings.
#ifdef CUDA_ZLIB_PYTHON
#include <Python.h>
#include <atomic>
#include <condition_variable>
#include <cstring>

#include <memory>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cuda.h>
#include <dlfcn.h>
#if CUDA_VERSION < 12000
#error "CUDA byte codec workspace pools require CUDA toolkit 12.0 or newer"
#endif
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <xla/ffi/api/ffi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace encoder {
#include "encoder.cuh"
}
namespace decoder {
#include "decoder.cuh"
}
namespace checksum {
#include "postprocess.cuh"
}

namespace ffi = xla::ffi;

namespace {
using U8 = unsigned char;
using U32 = unsigned int;
using U64 = unsigned long long;
constexpr U32 kMaxBytes = 1u << 28;
constexpr U32 kMaxCandidates = 262144;
constexpr U32 kMaxBlocks = 262144;
constexpr U32 kFixedTileBytes = 2048;
// Internal queued-path gate; authenticated fast success owns the final result.
constexpr U32 kFastDecodeComplete = 0xffffffffu;
// Internal request for a fused decode. Never returned to the caller.
constexpr U32 kUseSmallDecoder = 0xfffffffeu;

// Deflate statuses 1..13 come directly from the existing decoder kernels.
// Compress metadata is [encoded extent, status]; decode is [status, 0].
enum Status : U32 {
  kTruncatedZlib = 14,
  kInvalidHeader = 15,
  kUnsupportedGzip = 16,
  kUnsupportedDictionary = 17,
  kCandidateOverflow = 18,
  kInitialBlockMissing = 19,
  kReferenceDepthExceeded = 20,
  kAdlerMismatch = 21,
  kCompressionOverflow = 22,
  kInvalidBounds = 23,
  kInvalidIndex = 24,
};

#include "batch_encode.cuh"
#include "batch_decode.cuh"

#define CUDA_TRY(expression)                     \
  do {                                           \
    cudaError_t error = (expression);             \
    if (error != cudaSuccess) return error;       \
  } while (false)

// Driver symbols are resolved from the real driver, never the toolkit stub.
// These process-lifetime objects deliberately make no CUDA calls at teardown.
struct Driver {
  decltype(&cuDevicePrimaryCtxRetain) retain_primary = nullptr;
  decltype(&cuDevicePrimaryCtxRelease) release_primary = nullptr;
  decltype(&cuDeviceGet) device_get = nullptr;
  decltype(&cuStreamGetCtx) stream_context = nullptr;
  decltype(&cuCtxGetCurrent) current_context = nullptr;
  decltype(&cuCtxGetDevice) context_device = nullptr;
  decltype(&cuCtxGetId) context_id = nullptr;
  decltype(&cuCtxPushCurrent) push_context = nullptr;
  decltype(&cuCtxPopCurrent) pop_context = nullptr;
  bool ready = false;

  Driver() {
    void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!handle) return;
#define LOAD_DRIVER(member, symbol) \
    member = reinterpret_cast<decltype(member)>(dlsym(handle, symbol))
    LOAD_DRIVER(retain_primary, "cuDevicePrimaryCtxRetain");
    LOAD_DRIVER(release_primary, "cuDevicePrimaryCtxRelease_v2");
    LOAD_DRIVER(device_get, "cuDeviceGet");
    LOAD_DRIVER(stream_context, "cuStreamGetCtx");
    LOAD_DRIVER(current_context, "cuCtxGetCurrent");
    LOAD_DRIVER(context_device, "cuCtxGetDevice");
    LOAD_DRIVER(context_id, "cuCtxGetId");
    LOAD_DRIVER(push_context, "cuCtxPushCurrent_v2");
    LOAD_DRIVER(pop_context, "cuCtxPopCurrent_v2");
#undef LOAD_DRIVER
    ready = stream_context && current_context && context_device && context_id &&
            push_context && pop_context;
  }
  static Driver& Get() {
    static Driver* driver = new Driver;
    return *driver;
  }
};

cudaError_t DriverError(CUresult result) {
  return result == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidResourceHandle;
}

class ScopedContext {
 public:
  cudaError_t Enter(CUcontext context) {
    Driver& driver = Driver::Get();
    if (!driver.ready) return cudaErrorInsufficientDriver;
    CUcontext current = nullptr;
    CUDA_TRY(DriverError(driver.current_context(&current)));
    if (current != context) {
      CUDA_TRY(DriverError(driver.push_context(context)));
      pushed_ = true;
    }
    return cudaSuccess;
  }
  ~ScopedContext() noexcept {
    if (pushed_) {
      CUcontext previous;
      Driver::Get().pop_context(&previous);
    }
  }
 private:
  bool pushed_ = false;
};

#ifdef CUDA_ZLIB_PYTHON
// Each worker gets a 1 MiB slice of the same pinned allocation for uploads
// and downloads. All workers join before the buffer can be reused or freed.
constexpr std::size_t kTransferChunk = 1u << 20;
constexpr int kTransferWorkers = 6;
constexpr std::size_t kTransferScratch = kTransferWorkers * kTransferChunk;

// Independent calls can upload, run the codec and download concurrently.
// Register each staging area lazily and lease it until all its workers join.
constexpr std::size_t kMaxTransferBuffers = 8;
struct TransferBuffer {
  std::mutex mutex;
  char* data = nullptr;
  bool registered = false;

  cudaError_t Allocate() {
#ifdef MADV_HUGEPAGE
    // An isolated mapping keeps registration and trimming independent of the
    // host allocator. Touch each large page before asking CUDA to pin it.
    void* pages = mmap(nullptr, kTransferScratch, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pages != MAP_FAILED) {
      madvise(pages, kTransferScratch, MADV_HUGEPAGE);
      for (std::size_t i = 0; i < kTransferScratch; i += 2u << 20)
        static_cast<char*>(pages)[i] = 0;
      cudaError_t error = cudaHostRegister(pages, kTransferScratch, cudaHostRegisterDefault);
      if (error == cudaSuccess) {
        data = static_cast<char*>(pages);
        registered = true;
        return cudaSuccess;
      }
      munmap(pages, kTransferScratch);
      if (error != cudaErrorNotSupported) return error;
      cudaGetLastError();
    }
#endif
    // Some CUDA platforms can allocate pinned memory but cannot register it.
    void* pinned = nullptr;
    CUDA_TRY(cudaMallocHost(&pinned, kTransferScratch));
    data = static_cast<char*>(pinned);
    return cudaSuccess;
  }

  cudaError_t Release() {
    if (registered) {
      CUDA_TRY(cudaHostUnregister(data));
      munmap(data, kTransferScratch);
      registered = false;
    } else {
      CUDA_TRY(cudaFreeHost(data));
    }
    data = nullptr;
    return cudaSuccess;
  }
};
using TransferBuffers = std::vector<TransferBuffer>;
#endif

struct Pool {
  CUcontext context;
  U64 context_id;
  int device;
  cudaMemPool_t handle;
#ifdef CUDA_ZLIB_PYTHON
  std::shared_ptr<TransferBuffers> transfers{};
#endif
};
struct PoolRegistry {
  std::mutex mutex;
  std::vector<Pool> pools;
  U64 retention = 1ull << 30;
};
PoolRegistry& Pools() {
  static PoolRegistry* registry = new PoolRegistry;
  return *registry;
}

cudaError_t GetPool(CUcontext context, cudaMemPool_t* result,
                    U64* context_id, int* device_id) {
  Driver& driver = Driver::Get();
  U64 id;
  int device;
  CUDA_TRY(DriverError(driver.context_id(context, &id)));
  CUDA_TRY(DriverError(driver.context_device(&device)));
  *context_id = id;
  *device_id = device;
  PoolRegistry& registry = Pools();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const Pool& pool : registry.pools) {
    if (pool.context_id == id && pool.device == device) {
      *result = pool.handle;
      return cudaSuccess;
    }
  }
  cudaMemPoolProps properties{};
  properties.allocType = cudaMemAllocationTypePinned;
  properties.handleTypes = cudaMemHandleTypeNone;
  properties.location.type = cudaMemLocationTypeDevice;
  properties.location.id = device;
  cudaMemPool_t handle;
  CUDA_TRY(cudaMemPoolCreate(&handle, &properties));
  cudaError_t error = cudaMemPoolSetAttribute(
      handle, cudaMemPoolAttrReleaseThreshold, &registry.retention);
  if (error != cudaSuccess) {
    cudaMemPoolDestroy(handle);
    return error;
  }
  try {
    Pool pool{context, id, device, handle};
#ifdef CUDA_ZLIB_PYTHON
    const auto count = std::min<U64>(kMaxTransferBuffers, registry.retention / kTransferScratch);
    pool.transfers = std::make_shared<TransferBuffers>(count);
#endif
    registry.pools.push_back(std::move(pool));
  } catch (...) {
    cudaMemPoolDestroy(handle);
    throw;
  }
  *result = handle;
  return cudaSuccess;
}

cudaError_t InspectPools(int device, U64* stats, bool trim, bool reset_peak = false) {
  std::vector<Pool> pools;
  {
    PoolRegistry& registry = Pools();
    std::lock_guard<std::mutex> lock(registry.mutex);
    stats[0] = registry.retention;
    stats[1] = stats[2] = stats[3] = stats[4] = 0;
    for (const Pool& pool : registry.pools)
      if (pool.device == device) pools.push_back(pool);
  }
  Driver& driver = Driver::Get();
  if (!pools.empty() && !driver.ready) return cudaErrorInsufficientDriver;
  for (const Pool& pool : pools) {
    U64 id;
    CUDA_TRY(DriverError(driver.context_id(pool.context, &id)));
    if (id != pool.context_id) return cudaErrorInvalidResourceHandle;
    ScopedContext context;
    CUDA_TRY(context.Enter(pool.context));
    if (trim) {
      CUDA_TRY(cudaMemPoolTrimTo(pool.handle, 0));
#ifdef CUDA_ZLIB_PYTHON
      for (auto& buffer : *pool.transfers) {
        std::unique_lock<std::mutex> lock(buffer.mutex, std::try_to_lock);
        if (lock && buffer.data) CUDA_TRY(buffer.Release());
      }
#endif
    }
    U64 reserved, used;
    CUDA_TRY(cudaMemPoolGetAttribute(
        pool.handle, cudaMemPoolAttrReservedMemCurrent, &reserved));
    CUDA_TRY(cudaMemPoolGetAttribute(
        pool.handle, cudaMemPoolAttrUsedMemCurrent, &used));
    U64 peak;
    CUDA_TRY(cudaMemPoolGetAttribute(pool.handle, cudaMemPoolAttrUsedMemHigh, &peak));
    if (reset_peak) {
      U64 zero = 0;
      CUDA_TRY(cudaMemPoolSetAttribute(pool.handle, cudaMemPoolAttrUsedMemHigh, &zero));
    }
    stats[4] += peak;
    stats[1] += reserved;
    stats[2] += used;
    ++stats[3];
  }
  return cudaSuccess;
}

// Every invocation owns its pointers; allocation reuse and dependencies are
// managed by CUDA. All frees follow the final use on the supplied stream.
class Workspace {
 public:
  explicit Workspace(cudaStream_t stream) : stream_(stream) {
    Driver& driver = Driver::Get();
    if (!driver.ready) {
      error_ = cudaErrorInsufficientDriver;
      return;
    }
    CUcontext context = nullptr;
    error_ = DriverError(driver.stream_context(
        reinterpret_cast<CUstream>(stream), &context));
    if (error_ == cudaSuccess) error_ = context_.Enter(context);
    if (error_ == cudaSuccess)
      error_ = GetPool(context, &pool_, &context_id_, &device_);
  }
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  ~Workspace() noexcept { Release(); }
  cudaError_t error() const { return error_; }
  U64 context_id() const { return context_id_; }
  int device() const { return device_; }

  template <typename T>
  cudaError_t Allocate(T** result, std::size_t elements) {
    if (remaining_) {
      const std::size_t bytes = (std::max<std::size_t>(1, elements) * sizeof(T) + 255) &
                                ~std::size_t(255);
      if (bytes <= remaining_) {
        *result = reinterpret_cast<T*>(next_);
        next_ += bytes;
        remaining_ -= bytes;
        return cudaSuccess;
      }
    }
    if (count_ == allocations_.size()) return cudaErrorMemoryAllocation;
    void* pointer = nullptr;
    CUDA_TRY(error_);
    CUDA_TRY(cudaMallocFromPoolAsync(
        &pointer, std::max<std::size_t>(1, elements) * sizeof(T), pool_, stream_));
    allocations_[count_++] = pointer;
    *result = static_cast<T*>(pointer);
    return cudaSuccess;
  }

  // Suballocate small decode buffers at the pool's alignment. Extra scratch
  // (including CUB storage that depends on the toolkit) can still use the pool.
  cudaError_t Reserve(std::size_t bytes) {
    CUDA_TRY(Allocate(&next_, bytes));
    remaining_ = bytes;
    return cudaSuccess;
  }

  cudaError_t Release() noexcept {
    cudaError_t first = cudaSuccess;
    while (count_) {
      cudaError_t error = cudaFreeAsync(allocations_[--count_], stream_);
      if (first == cudaSuccess) first = error;
    }
    return first;
  }

 private:
  cudaStream_t stream_;
  ScopedContext context_;
  cudaMemPool_t pool_ = nullptr;
  U64 context_id_ = 0;
  int device_ = -1;
  cudaError_t error_ = cudaSuccess;
  std::array<void*, 32> allocations_{};
  std::size_t count_ = 0;
  U8* next_ = nullptr;
  std::size_t remaining_ = 0;
};

template <ffi::DataType Type>
bool IsVector(const ffi::Buffer<Type>& buffer) {
  auto dimensions = buffer.dimensions();
  return dimensions.size() == 1 && dimensions[0] >= 0;
}

__global__ void SetMetadata(U32* metadata, U32 first, U32 second) {
  if (!blockIdx.x && !threadIdx.x) {
    metadata[0] = first;
    metadata[1] = second;
  }
}

cudaError_t SetStatus(cudaStream_t stream, U32* metadata, U32 status,
                      bool compression = false) {
  SetMetadata<<<1, 1, 0, stream>>>(metadata, compression ? 0u : status,
                                 compression ? status : 0u);
  return cudaGetLastError();
}

// Raw discovery counters never alias the finalized count or accepted chain.
// Framing and discovery results are immutable after their finalizers.
constexpr U32 kDynamicCountOffset = 2;  // Reused for Adler-32 after emission.
constexpr U32 kReplayCounterOffset = 3;
constexpr U32 kFramingOffset = 4;
constexpr U32 kCandidateCountOffset = 8;
constexpr U32 kBlockCountOffset = 9;
constexpr U32 kChainStatusOffset = 10;
constexpr U32 kDiscoveryStatusOffset = 11;
constexpr U32 kDiscoveryWords = 12;

__global__ void DecompressionFraming(const U8* input, U32 size, U32* framing,
                                    const U32* fast_metadata, bool parallel_small) {
  if (blockIdx.x || threadIdx.x) return;
  U32 error = 0, window = 0, wanted = 0;
  if (size < 8) error = kTruncatedZlib;
  else {
    const U32 cmf = input[0], flg = input[1];
    if (cmf == 0x1f && flg == 0x8b) error = kUnsupportedGzip;
    else if ((cmf & 15) != 8 || (cmf >> 4) > 7 ||
             (cmf * 256 + flg) % 31) error = kInvalidHeader;
    else if (flg & 32) error = kUnsupportedDictionary;
    else {
      window = 1u << ((cmf >> 4) + 8);
      wanted = (U32(input[size - 4]) << 24) | (U32(input[size - 3]) << 16) |
               (U32(input[size - 2]) << 8) | U32(input[size - 1]);
    }
  }
  if (!error && parallel_small) {
    // Even one dynamic block can use warp parsing. A final block with
    // HLIT=0 only has literals and EOB, so keep it on the fused decoder.
    const U32 first = input[2];
    const bool literal_only = (first & 1u) && (first >> 3) == 0;
    if ((first & 6u) != 4u || literal_only) error = kUseSmallDecoder;
  }
  const bool fast_complete = !error && fast_metadata && !fast_metadata[0];
  // Skip both split discovery and exact-chain parsing after fast success.
  // The final verifier checks fast_metadata before any queued-path status.
  framing[0] = fast_complete ? kFastDecodeComplete : error;
  framing[1] = window;
  framing[2] = wanted;
  // Fast status is finalized before this launch and immutable thereafter.
  framing[3] = !error && !fast_complete;
}

__global__ void ResetDenseDiscovery(U32* control, U32 prefix_capacity) {
  if (blockIdx.x || threadIdx.x) return;
  U32* framing = control + kFramingOffset;
  const U32 repeat = !framing[0] && control[1] > prefix_capacity;
  framing[3] = repeat;
  if (repeat) {
    // The completed validator skipped an overflowing prefix list. Discard all
    // speculative stored seeds before the gated full discovery replaces them.
    control[0] = 0;
    control[1] = 0;
  }
}

__global__ void FinalizeCandidates(U64* starts, U32 capacity, U32* control, const U8* data) {
  // Run after the final dense retry: initial filling would leave stale stored
  // seeds when that retry resets the raw count. All CUB input keys are written
  // even on error, and no descriptor ever receives the sentinel suffix.
  const U32 count = control[0], frame_error = control[kFramingOffset];
  const U32 error = frame_error ? frame_error :
      count > capacity ? U32(kCandidateOverflow) :
      !count ? U32(kInitialBlockMissing) : 0;
  if (!blockIdx.x && !threadIdx.x) {
    control[kCandidateCountOffset] = error ? 0 : count;
    control[kDiscoveryStatusOffset] = error;
  }
  const U64 stride = U64(blockDim.x) * gridDim.x;
  for (U64 i = U64(blockIdx.x) * blockDim.x + threadIdx.x;
       i < capacity; i += stride) {
    if (error || i >= count) {
      starts[i] = 0xffffffffULL;
    } else {
      // Discovery only seeds fixed and stored blocks at byte boundaries.
      // This count chooses a replay slot width, never chain membership.
      const U64 bit = starts[i];
      if ((bit & 7) || ((data[bit >> 3] >> 1) & 3) == 2)
        atomicAdd(control + kDynamicCountOffset, 1u);
    }
  }
}

cudaError_t ReadWords(cudaStream_t stream, const U32* device, U32* host,
                      std::size_t count) {
  CUDA_TRY(cudaMemcpyAsync(host, device, count * sizeof(U32),
                           cudaMemcpyDeviceToHost, stream));
  return cudaStreamSynchronize(stream);
}

// A bounded serial device scan avoids reading per-chunk sizes/status on host.
// No invalid or unwritten chunk size can reach packing after an encoder error.
__global__ void CompressionPrefix(const U32* sizes, const U32* status,
                                  U32 chunks, U32 slot_bytes, U64 capacity,
                                  U64* ends, U32* metadata, U32 chunk_bytes) {
  if (blockIdx.x || threadIdx.x) return;
  metadata[0] = 0;
  metadata[1] = 0;
  for (U32 i = 0; i < chunks; ++i) {
    if (status[i]) { metadata[1] = kCompressionOverflow; return; }
  }
  U64 total = 6;
  for (U32 i = 0; i < chunks; ++i) {
    if (sizes[i] > slot_bytes || total + sizes[i] > capacity) {
      metadata[1] = kCompressionOverflow;
      return;
    }
    total += sizes[i];
    ends[i] = total - 6;
    if (chunk_bytes && i + 1 < chunks) metadata[3 + i] = U32(total - 4);
  }
  if (chunk_bytes) metadata[2] = chunk_bytes;
  metadata[0] = U32(total);
}

__global__ void ChainStatus(const U32* block_count, const U32* chain_status,
                            U32 capacity, checksum::DecodeState* state) {
  if (blockIdx.x || threadIdx.x) return;
  U32 error = *chain_status;
  if (!error && !*block_count) error = kInitialBlockMissing;
  if (!error && *block_count > capacity) error = 9;
  state->status = error;
  state->active = 0;
  state->sparse = 0;
  state->selector = 0;
  state->pending = 0;
  state->refine_status = 0;
}

__global__ void EmissionStatus(const U32* input, const U32* block_count,
                               checksum::DecodeState* state, const U32* prefix,
                               U32* windows, U32 target_limit) {
  // Chain failure leaves accepted arrays, roots and emission planes unwritten.
  // status is immutable until the final lane below, so the barrier gate is
  // uniform and cannot erase a framing/discovery/chain error.
  if (state->status) return;
  __shared__ U32 errors[256], pending[256];
  const U32 blocks = *block_count;
  U32 error = 0, external = 0;
  for (U32 i = threadIdx.x; i < blocks; i += blockDim.x) {
    error = max(error, input[i]);
    U32 kind = input[blocks + i];
    // On high-expansion streams replay marks every seed. The remaining
    // emitters flatten local history, so their links can only target the
    // 32 KiB before the block. Use the same block count gate as replay
    // so an unmarked replay block can never be mistaken for this case.
    if (windows && blocks <= target_limit && kind == 1 && !input[i]) {
      const U32 end = prefix[i];
      const U32 start = end > 32768 ? end - 32768 : 0;
      const U32 words = (end + 1023) >> 10;
      for (U32 word = start >> 10; word < words; ++word)
        atomicExch(windows + word, ~0u);
      kind = decoder::SPARSE_REFERENCES;
    }
    external |= kind;
  }
  errors[threadIdx.x] = error;
  pending[threadIdx.x] = external;
  __syncthreads();
  for (U32 stride = 128; stride; stride >>= 1) {
    if (threadIdx.x < stride) {
      errors[threadIdx.x] = max(errors[threadIdx.x], errors[threadIdx.x + stride]);
      pending[threadIdx.x] |= pending[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    state->status = errors[0];
    state->active = !errors[0] && pending[0];
    // Any unmarked source of links requires the dense path.
    state->sparse = pending[0] == decoder::SPARSE_REFERENCES;
    state->selector = 0;
    state->pending = 0;
    state->refine_status = 0;
  }
}

// Limit dependent loads in the first pass. Later passes can follow
// longer walks because they read the shortcuts made by earlier passes.
constexpr U32 RefinementHops(U32 round) { return round ? 63u : 15u; }

// Each pass reads the initial root plus up to RefinementHops links. An
// unresolved root skips at least 16 original links after the first pass
// and at least 64 times as many with each further pass. Ordinary emission
// bounds the chain by the block count. Replay can leave intra-block links,
// so use the output size to bound the strictly decreasing offsets.
constexpr U32 RefinementRounds(U32 bound) {
  U32 rounds = 0, covered = 1;
  while (covered < bound) {
    covered *= 1 + RefinementHops(rounds);
    ++rounds;
  }
  return rounds;
}
static_assert(RefinementRounds(kMaxBytes) == 5);

__global__ void RefinementStatus(checksum::DecodeState* state, U32 last_round) {
  if (blockIdx.x || threadIdx.x || !state->active) return;
  if (state->refine_status) {
    state->status = state->refine_status;
    state->active = 0;
    return;
  }
  // Sparse passes keep the original plane. Only completed dense passes
  // publish a new snapshot. Skipped launches leave the selector alone.
  if (!state->sparse) state->selector ^= 1u;
  if (!state->pending) state->active = 0;
  else if (last_round) {
    state->status = kReferenceDepthExceeded;
    state->active = 0;
  }
  state->pending = 0;
  state->refine_status = 0;
}

__global__ void VerifyDecompression(const checksum::DecodeState* state,
                                    const U32* actual, const U32* wanted,
                                    U32* metadata,
                                    const U32* fast_metadata = nullptr) {
  if (blockIdx.x || threadIdx.x) return;
  if (fast_metadata && !fast_metadata[0]) {
    metadata[0] = 0;
    metadata[1] = 0;
    return;
  }
  U32 error = state->status;
  if (!error && state->active) error = kReferenceDepthExceeded;
  // Gather/checksum are skipped on prior failure, so actual may be unwritten.
  if (!error && *actual != *wanted) error = kAdlerMismatch;
  metadata[0] = error;
  metadata[1] = 0;
}

// Discard a failed fast parse's decoded prefix before the ordinary pipeline.
// Its finalized status is immutable for every thread in this launch.
__global__ void ClearFusedFailure(const U32* fast_metadata, U8* output, U32 size) {
  if (!fast_metadata || !fast_metadata[0]) return;
  const U64 stride = U64(blockDim.x) * gridDim.x;
  for (U64 i = U64(blockIdx.x) * blockDim.x + threadIdx.x;
       i < size; i += stride)
    output[i] = 0;
}

// A stored block starts at a byte boundary in an all-stored stream.
// The upper five header bits are padding, and need not be zero.
__device__ __forceinline__ bool StoredHeader(const U8* input, U32 end, U32 cursor,
                                             bool final, U32& size) {
  if (cursor > end || end - cursor < 5 || (input[cursor] & 7u) != U32(final))
    return false;
  size = U32(input[cursor + 1]) | (U32(input[cursor + 2]) << 8);
  const U32 complement = U32(input[cursor + 3]) | (U32(input[cursor + 4]) << 8);
  return (size ^ complement) == 65535 && size <= end - cursor - 5;
}

constexpr U32 kStoredGroup = 32;
// Both passes belong to the ProbeStoredBlocks stage in the Nsight reports.
template <U32 GroupSize>
__global__ void ProbeStoredBlocks(const U8* input, U32 input_size, U32 blocks,
                                  U32* payloads, U32* prefixes, U32* lengths) {
  // Predict one boundary per group assuming uniform blocks and a half-full
  // final block. Scanning only one block width keeps the read cost bounded.
  const U32 first = blockIdx.x * GroupSize, end = input_size - 4;
  __shared__ U32 start;
  if (!threadIdx.x) start = first ? end : 2;
  __syncthreads();
  if (first) {
    const U64 body = input_size - 6;
    const U32 left = 2 + U32(body * (2 * first - 1) / (2 * blocks - 1));
    const U32 right = 2 + U32(body * (2 * first + 1) / (2 * blocks - 1));
    for (U32 pos = left + threadIdx.x; pos < right; pos += blockDim.x) {
      U32 size;
      if (StoredHeader(input, end, pos, first + 1 == blocks, size))
        atomicMin(&start, pos);
    }
  }
  __syncthreads();
  if (threadIdx.x) return;
  U32 cursor = start;
  const U32 stop = min(blocks, first + GroupSize);
  for (U32 i = first; i < stop; ++i) {
    U32 size;
    if (cursor < 2 + 5 * i || !StoredHeader(input, end, cursor, i + 1 == blocks, size)) {
      payloads[first] = 0;  // No other descriptor in this group can be used.
      return;
    }
    payloads[i] = cursor + 5;
    prefixes[i] = cursor - 2 - 5 * i;
    lengths[i] = size;
    cursor += 5 + size;
  }
}

// Validate from the wrapper forward. A group is usable only if its first
// header is exactly where the preceding chain ended. A missed prediction
// or a convincing header inside literal bytes falls back to ordinary parsing.
template <bool Grouped>
__global__ void ProbeStoredBlocks(const U8* input, U32 input_size, U32 expected,
                                  U32 blocks, U32* payloads, U32* prefixes,
                                  U32* lengths, U32* metadata) {
  if (blockIdx.x || threadIdx.x) return;
  metadata[0] = 1;
  metadata[1] = 0;
  if (input_size < 8 || !blocks) return;
  const U32 cmf = input[0], flg = input[1];
  if ((cmf & 15) != 8 || (cmf >> 4) > 7 ||
      (cmf * 256 + flg) % 31 || (flg & 32)) return;
  const U32 end = input_size - 4;
  U32 cursor = 2, produced = 0;
  for (U32 i = 0; i < blocks; ++i) {
    if (Grouped && i % kStoredGroup == 0 && payloads[i] == cursor + 5) {
      i = min(blocks, i + kStoredGroup) - 1;
      cursor = payloads[i] + lengths[i];
      produced = prefixes[i] + lengths[i];
      if (produced > expected) return;
      continue;
    }
    if (cursor > end || end - cursor < 5) return;
    const U32 header = input[cursor];
    if ((header & 6) || bool(header & 1) != (i + 1 == blocks)) return;
    const U32 size = U32(input[cursor + 1]) | (U32(input[cursor + 2]) << 8);
    const U32 complement = U32(input[cursor + 3]) | (U32(input[cursor + 4]) << 8);
    if ((size ^ complement) != 65535 || size > expected - produced ||
        size > end - cursor - 5) return;
    payloads[i] = cursor + 5;
    prefixes[i] = produced;
    lengths[i] = size;
    cursor += 5 + size;
    produced += size;
  }
  if (cursor == end && produced == expected) metadata[0] = 0;
}

__global__ void CopyStoredBlocks(const U8* input, U8* output, U32 blocks,
                                 const U32* payloads, const U32* prefixes,
                                 const U32* lengths, const U32* metadata) {
  if (metadata[0]) return;
  for (U32 i = blockIdx.x; i < blocks; i += gridDim.x)
    for (U32 j = threadIdx.x; j < lengths[i]; j += blockDim.x)
      output[prefixes[i] + j] = input[payloads[i] + j];
}

// The parser finalized status before the parallel checksum launches. Failed
// output remains fully initialized, but its checksum must not replace that error.
__global__ void VerifyFusedChecksum(const U8* input, U32 input_size,
                                   const U32* actual, U32* metadata) {
  if (blockIdx.x || threadIdx.x) return;
  if (!metadata[0]) {
    const U32 wanted = (U32(input[input_size - 4]) << 24) |
                       (U32(input[input_size - 3]) << 16) |
                       (U32(input[input_size - 2]) << 8) |
                       U32(input[input_size - 1]);
    if (*actual != wanted) metadata[0] = kAdlerMismatch;
  }
  metadata[1] = 0;
}

static bool CompressionLayout(U64 size, std::int64_t chunk_bytes,
                              U32* chunks, U32* capacity) {
  if (size > kMaxBytes || chunk_bytes < 256 || chunk_bytes > 65535) return false;
  const U32 chunk = U32(chunk_bytes);
  *chunks = U32(std::max<U64>(1, (size + chunk - 1) / chunk));
  const U64 bound = size + U64(*chunks) * 5 + 6;
  if (2 * U64(*chunks) - 1 > kMaxBlocks || bound > kMaxBytes) return false;
  *capacity = U32(bound);
  return true;
}

template <typename Schedule = std::nullptr_t>
static cudaError_t EncodeChunks(cudaStream_t stream, const U8* input, U32 size,
                                U32 chunk, U32 chunks, U8* output, U32 capacity,
                                U32* result, bool indexed, Workspace& workspace,
                                std::array<U32, 2>* info = nullptr, U32 step = 0,
                                Schedule schedule = nullptr) {
  if (!step) step = chunks;
  const U32 slot_bytes = (chunk * 9 + 7) / 8 + 16;
  U8* scratch = nullptr;
  U32 *tokens = nullptr, *sizes = nullptr, *status = nullptr, *adler = nullptr;
  U64 *ends = nullptr, *partial_a = nullptr, *partial_b = nullptr;
  CUDA_TRY(workspace.Allocate(&scratch, std::size_t(chunks) * slot_bytes));
  // Each grid runs on the same stream, so only its token storage is live.
  CUDA_TRY(workspace.Allocate(&tokens, std::min(size, step * chunk)));
  CUDA_TRY(workspace.Allocate(&sizes, chunks));
  CUDA_TRY(workspace.Allocate(&status, chunks));
  auto launch = [&](U32 first) {
    // Preserve the full remaining extent so only the true last chunk sets BFINAL.
    const U32 offset = first * chunk;
    const U32 count = std::min(step, chunks - first);
    encoder::encode_chunks<<<count, 128, 0, stream>>>(
        input + offset, size - offset, chunk, chunks - first, slot_bytes,
        scratch + std::size_t(first) * slot_bytes, sizes + first, status + first, tokens);
    return cudaGetLastError();
  };
  if constexpr (std::is_same_v<Schedule, std::nullptr_t>) {
    CUDA_TRY(launch(0));
  } else {
    CUDA_TRY(schedule(launch));
  }
  if (size <= 65536) {
    SmallFinish<<<1, 256, 0, stream>>>(
        input, size, chunks, slot_bytes, scratch, sizes,
        status, output, capacity, result, indexed ? chunk : 0);
    CUDA_TRY(cudaGetLastError());
    // Keep the small JAX path asynchronous. Only host calls need the length now.
    return info ? ReadWords(stream, result, info->data(), info->size()) : cudaSuccess;
  }
  CUDA_TRY(workspace.Allocate(&ends, chunks));
  CompressionPrefix<<<1, 1, 0, stream>>>(sizes, status, chunks, slot_bytes,
                                         capacity, ends, result, indexed ? chunk : 0);
  CUDA_TRY(cudaGetLastError());
  std::array<U32, 2> host{};
  CUDA_TRY(ReadWords(stream, result, host.data(), host.size()));
  if (info) *info = host;
  if (host[1]) return cudaSuccess;
  encoder::pack_chunks<<<chunks, 256, 0, stream>>>(
      scratch, slot_bytes, sizes, ends, output);
  CUDA_TRY(cudaGetLastError());
  const U32 parts = U32(std::max<U64>(1, (size + 4095) / 4096));
  CUDA_TRY(workspace.Allocate(&partial_a, parts));
  CUDA_TRY(workspace.Allocate(&partial_b, parts));
  CUDA_TRY(workspace.Allocate(&adler, 1));
  checksum::adler_parts<<<parts, 256, 0, stream>>>(
      input, size, partial_a, partial_b);
  CUDA_TRY(cudaGetLastError());
  checksum::adler_finish<<<1, 256, 0, stream>>>(
      partial_a, partial_b, parts, size, adler);
  CUDA_TRY(cudaGetLastError());
  encoder::write_wrapper<<<1, 1, 0, stream>>>(
      output, U64(host[0]), adler);
  return cudaGetLastError();
}

cudaError_t Compress(cudaStream_t stream, std::int64_t chunk_bytes,
                      ffi::Buffer<ffi::U8> input,
                      ffi::ResultBuffer<ffi::U8> output,
                      ffi::ResultBuffer<ffi::U32> metadata,
                      Workspace& workspace) {
  U32* result = metadata->typed_data();
  if (!IsVector(*output) || output->element_count() > kMaxBytes)
    return SetStatus(stream, result, kInvalidBounds, true);
  const U64 capacity = U64(output->element_count());
  if (capacity) CUDA_TRY(cudaMemsetAsync(output->typed_data(), 0, capacity, stream));
  U32 chunks, bound;
  if (!IsVector(input) ||
      !CompressionLayout(input.element_count(), chunk_bytes, &chunks, &bound) ||
      capacity != bound)
    return SetStatus(stream, result, kInvalidBounds, true);
  const bool indexed = metadata->element_count() != 2;
  if (indexed && metadata->element_count() != chunks + 2)
    return SetStatus(stream, result, kInvalidBounds, true);
  return EncodeChunks(stream, input.typed_data(), U32(input.element_count()),
                      U32(chunk_bytes), chunks, output->typed_data(), bound,
                      result, indexed, workspace);
}

cudaError_t FinishDecode(cudaStream_t stream, Workspace& workspace,
                         U32 expected, U32* roots, U32* alternate, U32 rounds,
                         U32* groups, checksum::DecodeState* decode_state,
                         U8* output, U32* actual, const U32* wanted,
                         U32* result, const U32* fast_metadata = nullptr,
                         const U8* input = nullptr, const U32* index = nullptr,
                         U32 chunks = 0) {
  const U32 refine_grid = std::max<U32>(
      1, std::min<U32>(16384, (expected + 255) / 256));
  for (U32 round = 0; round < rounds; ++round) {
    checksum::refine_roots<<<refine_grid, 256, 0, stream>>>(
        roots, alternate, expected, decode_state, RefinementHops(round), groups);
    CUDA_TRY(cudaGetLastError());
    RefinementStatus<<<1, 1, 0, stream>>>(decode_state, round + 1 == rounds);
    CUDA_TRY(cudaGetLastError());
  }
  const U32 parts = std::max<U32>(1, (expected + 4095) / 4096);
  U64 *partial_a = nullptr, *partial_b = nullptr;
  CUDA_TRY(workspace.Allocate(&partial_a, parts));
  CUDA_TRY(workspace.Allocate(&partial_b, parts));
  checksum::write_adler_parts<<<parts, 256, 0, stream>>>(
      roots, alternate, output, expected, partial_a, partial_b,
      decode_state, input, index, chunks);
  CUDA_TRY(cudaGetLastError());
  checksum::adler_finish<<<1, 256, 0, stream>>>(
      partial_a, partial_b, parts, expected, actual, decode_state);
  CUDA_TRY(cudaGetLastError());
  VerifyDecompression<<<1, 1, 0, stream>>>(
      decode_state, actual, wanted, result, fast_metadata);
  return cudaGetLastError();
}

// BEGIN SMALL SHARED CONFIGURATION
// This library owns SmallSharedDecodeSpecialized's attribute configuration. Workspace has
// entered the XLA stream context and reuses GetPool's unique context ID/device.
// Cache entries are per loaded codec module and per context; a recreated context
// receives a new ID, even when CUDA reuses its address. Only success is cached.
struct SmallSharedConfiguration {
  U64 context_id;
  int device;
  U32 bytes;
};
struct SmallSharedRegistry {
  std::mutex mutex;
  std::vector<SmallSharedConfiguration> entries;
};
SmallSharedRegistry& SmallSharedConfigurations() {
  // Process-lifetime registry, matching the native module/pool lifetime. Avoid
  // CUDA calls at teardown; records own no device/context resources.
  static SmallSharedRegistry* registry = new SmallSharedRegistry;
  return *registry;
}
cudaError_t SmallSharedLimit(const Workspace& workspace, U32* result) {
  SmallSharedRegistry& registry = SmallSharedConfigurations();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const SmallSharedConfiguration& entry : registry.entries) {
    if (entry.context_id == workspace.context_id() &&
        entry.device == workspace.device()) {
      *result = entry.bytes;
      return cudaSuccess;
    }
  }
  cudaFuncAttributes attributes{};
  int optin = 0;
  CUDA_TRY(cudaFuncGetAttributes(&attributes, SmallSharedDecodeSpecialized));
  CUDA_TRY(cudaDeviceGetAttribute(
      &optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, workspace.device()));
  U32 bytes = 0;
  if (optin > 0 && attributes.sharedSizeBytes < std::size_t(optin))
    bytes = U32(std::min<std::size_t>(
        65536, std::size_t(optin) - attributes.sharedSizeBytes));
  if (int(bytes) > attributes.maxDynamicSharedSizeBytes)
    CUDA_TRY(cudaFuncSetAttribute(SmallSharedDecodeSpecialized,
        cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
  registry.entries.push_back({workspace.context_id(), workspace.device(), bytes});
  *result = bytes;
  return cudaSuccess;
}
// END SMALL SHARED CONFIGURATION

cudaError_t Decompress(cudaStream_t stream, std::int64_t max_candidates,
                        std::int64_t max_blocks, const U8* input, U64 full_size,
                        U8* output, U32 expected, U32* result,
                        Workspace& workspace) {
  auto fail = [&](U32 status) -> cudaError_t {
    if (expected) CUDA_TRY(cudaMemsetAsync(output, 0, expected, stream));
    return SetStatus(stream, result, status);
  };
  if (full_size > kMaxBytes || max_candidates < 1 ||
      max_candidates > kMaxCandidates || max_blocks < 1 || max_blocks > kMaxBlocks)
    return fail(kInvalidBounds);
  if (full_size < 8) return fail(kTruncatedZlib);
  const bool default_limits = max_candidates == kMaxCandidates && max_blocks == kMaxBlocks;
  const bool small = default_limits && expected <= 65536 && full_size <= 131072;
  // The device checks the first block type before attempting token replay.
  const bool parallel_small = small && expected >= 24576 &&
                              full_size >= 8192 && full_size < expected;
  auto decode_small = [&](bool retry) -> cudaError_t {
    U32 shared_limit = 0;
    CUDA_TRY(SmallSharedLimit(workspace, &shared_limit));
    if (expected <= shared_limit) {
      SmallSharedDecodeSpecialized<<<1, kSmallThreads, expected, stream>>>(
          input, U32(full_size), output, expected,
          U32(max_blocks), result, retry);
    } else {
      SmallDecode<<<1, 32, 0, stream>>>(
          input, U32(full_size), output, expected,
          U32(max_blocks), result, false, retry);
    }
    return cudaGetLastError();
  };
  if (small && !parallel_small) return decode_small(false);
  if (parallel_small) CUDA_TRY(workspace.Reserve(8 * expected + (128 << 10)));
  if (expected) CUDA_TRY(cudaMemsetAsync(output, 0, expected, stream));

  // Default limits permit specialized routes; explicit bounds retain the
  // ordinary candidate/block accounting. Stored extents are only a necessary
  // condition: the device probe must authenticate the complete chain.
  U32* fast_metadata = nullptr;
  const bool stored_route = default_limits && full_size >= U64(expected) + 11 &&
      (full_size - expected - 6) % 5 == 0 &&
      (full_size - expected - 6) / 5 <= U64(max_blocks);
  const bool medium_route = default_limits && expected > 65536 &&
      expected <= 1048576 && full_size <= 29133;
  if (stored_route || medium_route) {
    const U32 fast_parts = std::max<U32>(1, (expected + 4095) / 4096);
    U64 *fast_partial_a = nullptr, *fast_partial_b = nullptr;
    U32* fast_actual = nullptr;
    CUDA_TRY(workspace.Allocate(&fast_metadata, 2));
    CUDA_TRY(workspace.Allocate(&fast_partial_a, fast_parts));
    CUDA_TRY(workspace.Allocate(&fast_partial_b, fast_parts));
    CUDA_TRY(workspace.Allocate(&fast_actual, 1));
    if (stored_route) {
      const U32 stored_blocks = U32((full_size - expected - 6) / 5);
      U32 *payloads = nullptr, *prefixes = nullptr, *lengths = nullptr;
      CUDA_TRY(workspace.Allocate(&payloads, stored_blocks));
      CUDA_TRY(workspace.Allocate(&prefixes, stored_blocks));
      CUDA_TRY(workspace.Allocate(&lengths, stored_blocks));
      // Short chains cost less to walk directly than to launch a second probe.
      if (stored_blocks >= 1024) {
        const U32 groups = (stored_blocks + kStoredGroup - 1) / kStoredGroup;
        ProbeStoredBlocks<kStoredGroup><<<groups, 256, 0, stream>>>(
            input, U32(full_size), stored_blocks,
            payloads, prefixes, lengths);
        CUDA_TRY(cudaGetLastError());
        ProbeStoredBlocks<true><<<1, 1, 0, stream>>>(
            input, U32(full_size), expected, stored_blocks,
            payloads, prefixes, lengths, fast_metadata);
      } else {
        ProbeStoredBlocks<false><<<1, 1, 0, stream>>>(
            input, U32(full_size), expected, stored_blocks,
            payloads, prefixes, lengths, fast_metadata);
      }
      CUDA_TRY(cudaGetLastError());
      CopyStoredBlocks<<<std::min<U32>(16384, stored_blocks), 256, 0, stream>>>(
          input, output, stored_blocks,
          payloads, prefixes, lengths, fast_metadata);
    } else {
      SmallDecode<<<1, 32, 0, stream>>>(
          input, U32(full_size), output, expected,
          U32(max_blocks), fast_metadata, true);
    }
    CUDA_TRY(cudaGetLastError());
    checksum::adler_parts<<<fast_parts, 256, 0, stream>>>(
        output, expected, fast_partial_a, fast_partial_b, fast_metadata);
    CUDA_TRY(cudaGetLastError());
    checksum::adler_finish<<<1, 256, 0, stream>>>(
        fast_partial_a, fast_partial_b, fast_parts, expected, fast_actual, nullptr,
        fast_metadata);
    CUDA_TRY(cudaGetLastError());
    VerifyFusedChecksum<<<1, 1, 0, stream>>>(
        input, U32(full_size), fast_actual, fast_metadata);
    CUDA_TRY(cudaGetLastError());
  }
  // Pointer presence depends only on the static route, never a host status read.
  if (fast_metadata) {
    ClearFusedFailure<<<std::max<U32>(1, std::min<U32>(16384, (expected + 255) / 256)),
                        256, 0, stream>>>(fast_metadata, output, expected);
    CUDA_TRY(cudaGetLastError());
  }

  const U8* data = input + 2;
  const U32 length = U32(full_size - 6);
  const bool pipeline_stream = length && U64(expected) >= U64(4) * U64(length);
  // Discovery has at most eight bit starts and one stored-end seed per body
  // byte, including duplicates. The split prefix path has the same bound;
  // its start-zero seed replaces bit zero. The extra slot is conservative.
  constexpr U32 small_capacity = 1024;
  const U32 candidate_capacity = parallel_small ? small_capacity :
      U32(std::min<U64>(U64(max_candidates), U64(length) * 9 + 1));
  const U32 block_capacity = parallel_small ? small_capacity : U32(max_blocks);
  U64 *unsorted = nullptr, *starts = nullptr, *ends = nullptr;
  U32 *control = nullptr, *sizes = nullptr, *finals = nullptr, *status = nullptr;
  CUDA_TRY(workspace.Allocate(&unsorted, candidate_capacity));
  CUDA_TRY(workspace.Allocate(&starts, candidate_capacity));
  CUDA_TRY(workspace.Allocate(&control, kDiscoveryWords));
  CUDA_TRY(cudaMemsetAsync(control, 0, kDiscoveryWords * sizeof(U32), stream));
  U32* framing = control + kFramingOffset;
  U32* candidates = control + kCandidateCountOffset;
  U32* blocks = control + kBlockCountOffset;
  U32* chain_status = control + kChainStatusOffset;
  U32* discovery_status = control + kDiscoveryStatusOffset;
  DecompressionFraming<<<1, 1, 0, stream>>>(
      input, U32(full_size), framing, fast_metadata, parallel_small);
  CUDA_TRY(cudaGetLastError());
  const U32 discovery_grid = std::min<U32>(16384, (length + 127) / 128);
  if (length > (1u << 20)) {
    // Prefix matches are speculative and have a separate capacity from valid
    // candidates. Scratch is bounded to one eighth of the compressed input.
    const U32 prefix_capacity = (length + 63) / 64;
    U64* prefixes = nullptr;
    CUDA_TRY(workspace.Allocate(&prefixes, prefix_capacity));
    decoder::scan_prefixes<<<discovery_grid, 128, 0, stream>>>(
        data, length, unsorted, control, candidate_capacity,
        prefixes, control + 1, prefix_capacity, framing);
    CUDA_TRY(cudaGetLastError());
    decoder::validate_prefixes<<<std::min<U32>(16384, (prefix_capacity + 127) / 128),
                                  128, 0, stream>>>(
        data, length, unsorted, control, candidate_capacity,
        prefixes, control + 1, prefix_capacity, framing);
    CUDA_TRY(cudaGetLastError());
    ResetDenseDiscovery<<<1, 1, 0, stream>>>(control, prefix_capacity);
    CUDA_TRY(cudaGetLastError());
    decoder::discover<<<discovery_grid, 128, 0, stream>>>(
        data, length, unsorted, control, candidate_capacity, framing + 3);
    CUDA_TRY(cudaGetLastError());
  } else {
    decoder::discover<<<discovery_grid, 128, 0, stream>>>(
        data, length, unsorted, control, candidate_capacity, framing + 3);
    CUDA_TRY(cudaGetLastError());
  }
  FinalizeCandidates<<<std::min<U32>(512, (candidate_capacity + 255) / 256),
                         256, 0, stream>>>(unsorted, candidate_capacity, control, data);
  CUDA_TRY(cudaGetLastError());

  // full_size <= 2^28 and the body excludes six framing bytes, so every real
  // bit position is below 2^31. Upper key words are zero, and the low-32-bit
  // sentinel sorts strictly after all real keys, preserving duplicates.
  std::size_t sort_bytes = 0;
  CUDA_TRY(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, unsorted, starts,
                                          int(candidate_capacity), 0, 32, stream));
  U8* sort_workspace = nullptr;
  CUDA_TRY(workspace.Allocate(&sort_workspace, sort_bytes));
  CUDA_TRY(cub::DeviceRadixSort::SortKeys(sort_workspace, sort_bytes, unsorted,
                                          starts, int(candidate_capacity), 0, 32, stream));
  CUDA_TRY(workspace.Allocate(&ends, candidate_capacity));
  CUDA_TRY(workspace.Allocate(&sizes, candidate_capacity));
  CUDA_TRY(workspace.Allocate(&finals, candidate_capacity));
  CUDA_TRY(workspace.Allocate(&status, candidate_capacity));
  U32 *candidate_tokens = nullptr, *block_tokens = nullptr;
  if (pipeline_stream) CUDA_TRY(workspace.Allocate(&candidate_tokens, candidate_capacity));
  // Borrow the alternate root plane until emission completes. Keep the
  // stored and high-expansion paths. A single-block limit needs no
  // alternate plane and therefore cannot enable replay.
  const U32 slots = !stored_route && block_capacity > 1 && U64(expected) < 64 * U64(length)
      ? expected / decoder::REPLAY_TOKENS : 0;
  const U32 rounds = RefinementRounds(slots ? expected : block_capacity);
  U32* alternate = nullptr;
  if (rounds) CUDA_TRY(workspace.Allocate(&alternate, expected));
  decoder::Replay replay = {alternate, control + kReplayCounterOffset, slots,
                            unsorted, starts, candidates, control + kDynamicCountOffset,
                            nullptr, 0};
  // Large bodies need enough independent CTAs to balance block parsing.
  const U32 parser_grid = length > (1u << 20) ? 8192u : 512u;
  if (pipeline_stream && !slots) {
    decoder::describe_candidates_counted<<<std::min<U32>(parser_grid, candidate_capacity), 1, 0, stream>>>(
        data, length, starts, expected, ends, sizes, finals, status,
        candidates, discovery_status, candidate_tokens);
  } else {
    const U32 parser_threads = slots ? 32 : 1;
    decoder::describe_candidates<<<std::min<U32>(parser_grid, candidate_capacity), parser_threads, 0, stream>>>(
        data, length, starts, expected, ends, sizes, finals, status,
        candidates, discovery_status, replay, candidate_tokens);
  }
  CUDA_TRY(cudaGetLastError());
  U64 *block_starts = nullptr, *block_ends = nullptr;
  U32 *prefix = nullptr, *block_sizes = nullptr;
  CUDA_TRY(workspace.Allocate(&block_starts, block_capacity));
  CUDA_TRY(workspace.Allocate(&block_ends, block_capacity));
  CUDA_TRY(workspace.Allocate(&prefix, block_capacity));
  CUDA_TRY(workspace.Allocate(&block_sizes, block_capacity));
  if (pipeline_stream) CUDA_TRY(workspace.Allocate(&block_tokens, std::size_t(block_capacity) + 1));

  // Dummy summary columns are untouched unless the exact chain requests tiles.
  if (pipeline_stream) {
    decoder::select_chain_counted<<<1, 32, 0, stream>>>(
        data, length, starts, ends, sizes, finals, status, 0, expected,
        block_starts, block_ends, prefix, block_sizes, blocks, block_capacity,
        chain_status, 0, ends, sizes, ends, sizes, status, status,
        candidate_tokens, block_tokens, candidates, discovery_status);
  } else {
    decoder::select_chain<<<1, 32, 0, stream>>>(
        data, length, starts, ends, sizes, finals, status, 0, expected,
        block_starts, block_ends, prefix, block_sizes, blocks, block_capacity,
        chain_status, 0, ends, sizes, ends, sizes, status, status,
        candidates, discovery_status);
  }
  CUDA_TRY(cudaGetLastError());
  // Eager storage is bounded to 1024 bytes per 2048-byte body tile (<=128MiB).
  // Both launches skip unless the exact first chain requests fixed summaries.
  const U32 tiles = (length + kFixedTileBytes - 1) / kFixedTileBytes;
  const std::size_t entries = std::size_t(tiles) * 32;
  U64 *summary_ends = nullptr, *first_ends = nullptr;
  U32 *summary_sizes = nullptr, *first_sizes = nullptr;
  U32 *summary_flags = nullptr, *summary_status = nullptr;
  CUDA_TRY(workspace.Allocate(&summary_ends, entries));
  CUDA_TRY(workspace.Allocate(&summary_sizes, entries));
  CUDA_TRY(workspace.Allocate(&first_ends, entries));
  CUDA_TRY(workspace.Allocate(&first_sizes, entries));
  CUDA_TRY(workspace.Allocate(&summary_flags, entries));
  CUDA_TRY(workspace.Allocate(&summary_status, entries));
  decoder::fixed_summaries<<<std::min<U32>(16384, tiles), 32, 0, stream>>>(
      data, length, kFixedTileBytes, summary_ends, summary_sizes, first_ends,
      first_sizes, summary_flags, summary_status, chain_status);
  CUDA_TRY(cudaGetLastError());
  if (pipeline_stream) {
    decoder::select_chain_counted<<<1, 1, 0, stream>>>(
        data, length, starts, ends, sizes, finals, status, 0, expected,
        block_starts, block_ends, prefix, block_sizes, blocks, block_capacity,
        chain_status, kFixedTileBytes, summary_ends, summary_sizes, first_ends,
        first_sizes, summary_flags, summary_status, candidate_tokens, block_tokens, candidates, discovery_status,
        chain_status);
  } else {
    decoder::select_chain<<<1, 1, 0, stream>>>(
        data, length, starts, ends, sizes, finals, status, 0, expected,
        block_starts, block_ends, prefix, block_sizes, blocks, block_capacity,
        chain_status, kFixedTileBytes, summary_ends, summary_sizes, first_ends,
        first_sizes, summary_flags, summary_status, candidates, discovery_status,
        chain_status);
  }
  CUDA_TRY(cudaGetLastError());
  U32 *roots = nullptr, *emission = nullptr;
  checksum::DecodeState* decode_state = nullptr;
  CUDA_TRY(workspace.Allocate(&roots, expected));
  if (!rounds) alternate = roots;
  CUDA_TRY(workspace.Allocate(&emission, std::size_t(block_capacity) * 2));
  CUDA_TRY(workspace.Allocate(&decode_state, 1));
  ChainStatus<<<1, 1, 0, stream>>>(blocks, chain_status, block_capacity, decode_state);
  CUDA_TRY(cudaGetLastError());

  // Radix sort has finished. Its temporary storage can hold one bit
  // per 32 roots, with no change to the replay capacity or workspace.
  const U32 group_bytes = sizeof(U32) * ((expected + 1023) / 1024);
  // On smaller high-expansion streams, marking dense seeds costs more
  // than walking the cache-resident roots. Single-warp replay can also
  // use this space for sparse matches and runs sharing a seed.
  const bool mark_dense = pipeline_stream && expected >= (8u << 20);
  if (rounds && sort_bytes >= group_bytes &&
      (mark_dense || (slots && !pipeline_stream))) {
    replay.groups = reinterpret_cast<U32*>(sort_workspace);
    // Marking dense seeds pays off on large blocks. Limit the total
    // history windows to half the output and skip short independent chunks.
    replay.target_limit = mark_dense ? expected / 65536 : 0;
    CUDA_TRY(cudaMemsetAsync(replay.groups, 0, group_bytes, stream));
  }
  const U32 emission_grid = std::min<U32>(parser_grid, block_capacity);
  const U32 emission_threads = slots ? 32 : 1;
  // The accepted chain selects exactly one emitter on-device. Only launch
  // the wide replay option when tokens have storage.
  if (pipeline_stream) {
    const U32 replay_threads = 32 * decoder::REPLAY_LANES;
    const U32* route = block_tokens + block_capacity;
    if (slots) {
      decoder::emit_blocks<<<emission_grid, replay_threads, 0, stream>>>(
          data, length, block_starts, block_ends, prefix, block_sizes,
          expected, roots, emission, framing + 1, blocks, &decode_state->status, replay, route);
      CUDA_TRY(cudaGetLastError());
    }
    decoder::emit_blocks<<<emission_grid, emission_threads, 0, stream>>>(
        data, length, block_starts, block_ends, prefix, block_sizes,
        expected, roots, emission, framing + 1, blocks, &decode_state->status, replay, route);
    CUDA_TRY(cudaGetLastError());
    decoder::emit_blocks_pipeline<<<emission_grid, slots ? replay_threads : 64, 0, stream>>>(
        data, length, block_starts, block_ends, prefix, block_sizes,
        expected, roots, emission, framing + 1, blocks, &decode_state->status,
        block_tokens, route, replay);
  } else {
    decoder::emit_blocks<<<emission_grid, emission_threads, 0, stream>>>(
        data, length, block_starts, block_ends, prefix, block_sizes,
        expected, roots, emission, framing + 1, blocks, &decode_state->status, replay);
  }
  CUDA_TRY(cudaGetLastError());
  decoder::emit_blocks_warp<<<emission_grid, 32, 0, stream>>>(
      data, length, block_starts, block_ends, prefix, block_sizes,
      expected, roots, emission, framing + 1, blocks, &decode_state->status);
  CUDA_TRY(cudaGetLastError());
  decoder::emit_stored<<<emission_grid, 256, 0, stream>>>(
      data, length, block_starts, block_ends, prefix, block_sizes,
      expected, roots, emission, framing + 1, blocks, &decode_state->status);
  CUDA_TRY(cudaGetLastError());
  EmissionStatus<<<1, 256, 0, stream>>>(emission, blocks, decode_state, prefix,
      replay.groups, replay.target_limit);
  CUDA_TRY(cudaGetLastError());
  CUDA_TRY(FinishDecode(stream, workspace, expected, roots, alternate, rounds,
                        replay.groups, decode_state, output,
                        control + 2, framing + 2, result, fast_metadata));
  if (parallel_small) {
    // On a rejected header, overflow or decode error, retry the original
    // stream with the full block budget and original error precedence.
    // The retry checks the completed status entirely on the device.
    return decode_small(true);
  }
  return cudaSuccess;
}

ffi::Error RuntimeError(cudaError_t error) {
  if (error == cudaSuccess) return ffi::Error::Success();
  return ffi::Error::Internal(std::string("native CUDA codec: ") +
                              cudaGetErrorString(error));
}

template <typename Function>
ffi::Error Execute(cudaStream_t stream, ffi::ResultBuffer<ffi::U32> metadata,
                    Function&& function, std::size_t files = 0, bool allow_index = false) {
  try {
    // A malformed ABI result cannot safely receive the normal metadata status.
    const auto dims = metadata->dimensions();
    if (files ? (dims.size() != 2 || dims[0] != files || dims[1] != 2) :
                (!IsVector(*metadata) || metadata->element_count() < 2 ||
                 (!allow_index && metadata->element_count() != 2)))
      return ffi::Error::InvalidArgument(files ?
          "batch codec metadata must have shape (files, 2)" :
          "codec metadata must have shape (2,)");
    Workspace workspace(stream);
    cudaError_t error = workspace.error();
    if (error == cudaSuccess) error = function(workspace);
    cudaError_t release = workspace.Release();
    return RuntimeError(error == cudaSuccess ? release : error);
  } catch (const std::exception&) {
    return ffi::Error::Internal("native CUDA codec handler exception");
  } catch (...) {
    return ffi::Error::Internal("native CUDA codec handler exception");
  }
}

ffi::Error CompressImpl(cudaStream_t stream, std::int64_t chunk_bytes,
                         ffi::Buffer<ffi::U8> input,
                         ffi::ResultBuffer<ffi::U8> output,
                         ffi::ResultBuffer<ffi::U32> metadata) {
  return Execute(stream, metadata, [&](Workspace& workspace) {
    return Compress(stream, chunk_bytes, input, output, metadata, workspace);
  }, 0, true);
}

ffi::Error DecompressImpl(cudaStream_t stream, std::int64_t max_candidates,
                           std::int64_t max_blocks, ffi::Buffer<ffi::U8> input,
                           ffi::ResultBuffer<ffi::U8> output,
                           ffi::ResultBuffer<ffi::U32> metadata) {
  return Execute(stream, metadata, [&](Workspace& workspace) {
    if (!IsVector(*output) || output->element_count() > kMaxBytes)
      return SetStatus(stream, metadata->typed_data(), kInvalidBounds);
    // An invalid input extent uses the same zero-fill and status path as
    // an oversized buffer. Never dereference it.
    const U64 size = IsVector(input) ? input.element_count() : kMaxBytes + 1;
    return Decompress(stream, max_candidates, max_blocks, input.typed_data(), size,
                      output->typed_data(), U32(output->element_count()),
                      metadata->typed_data(), workspace);
  });
}

// Metadata is [encoded bytes, status, chunk bytes, start of chunk 1, ...].
// Offsets are absolute byte positions in the zlib stream. The first start
// and last end are implicit, so no untrusted index can skip a prefix or tail.
__global__ void IndexedHeader(const U8* input, U32 capacity, const U32* index,
                              U32 chunks, U32 expected, U32* control,
                              checksum::DecodeState* state) {
  if (threadIdx.x) return;
  const U32 size = index[0], chunk = index[2];
  U32 error = kInvalidIndex;
  if (!index[1] && size >= 8 && size <= capacity &&
      (capacity == size || capacity == expected + chunks * 5 + 6) &&
      chunk >= 256 && chunk <= 65535 &&
      chunks == max(1u, (expected + chunk - 1) / chunk)) {
    // The independent-chunk encoder always writes this RFC 1950 header.
    error = (input[0] == 0x78 && input[1] == 0x01) ? 0 : kInvalidHeader;
    control[1] = (U32(input[size - 4]) << 24) | (U32(input[size - 3]) << 16) |
                 (U32(input[size - 2]) << 8) | U32(input[size - 1]);
  }
  control[0] = chunks;
  *state = {error, 0, 0, 0, 0, 0};
}

// Every chunk owns disjoint output and token ranges even when its input
// offsets are corrupt.
template <bool Split>
__global__ void IndexedParse(const U8* input, U32 capacity, const U32* index, U32 expected,
                             const checksum::DecodeState* state, decoder::u16* tokens,
                             U32* counts, U32* status, U8* output,
                             U32 first, U32 chunks, U32 limit) {
  if (state->status) return;
  if constexpr (!Split) {
    first = 0;
    chunks = gridDim.x;
  }
  const U32 i = first + blockIdx.x, stride = index[2], prefix = i * stride;
  const U32 size = min(stride, expected - prefix);
  const bool last = i + 1 == chunks;
  const U32 begin = i ? index[i + 2] : 2;
  const U32 end = last ? index[0] - 4 : index[i + 3];
  if (!threadIdx.x) {
    counts[i] = 0;
    status[i + chunks] = 0;
    status[i] = kInvalidIndex;
  }
  // The first grid may run while the suffix is still uploading. Check
  // every end against the uploaded prefix, even for a malformed index.
  if (begin < 2 || begin >= end || (Split && end > limit) ||
      end > index[0] - 4 || end - begin > size + 5)
    return;
  // Only the encoder's zero-padded capacity is valid beyond the stream.
  if (capacity > index[0]) {
    U32 trailing = 0;
    for (U32 pos = index[0] + i * 32 + threadIdx.x; pos < capacity; pos += chunks * 32)
      trailing |= input[pos];
    if (__any_sync(0xffffffffu, trailing)) return;
  }
  const U8* data = input + begin;
  const U32 bytes = end - begin;
  if ((data[0] & 1) != last) return;
  const U32 type = (data[0] >> 1) & 3;
  if (type == 0) {
    if (bytes != size + 5 || (data[1] | (U32(data[2]) << 8)) != size ||
        (data[3] | (U32(data[4]) << 8)) != (size ^ 65535u)) return;
    // The encoder always chooses stored on a tie. At full capacity every
    // chunk is stored, so the checksum kernel can gather directly.
    if (index[0] != expected + 5 * chunks + 6) {
      for (U32 j = threadIdx.x; j < size; j += 32)
        output[prefix + j] = data[j + 5];
    }
    if (!threadIdx.x) status[i] = 0;
    return;
  }
  if (type == 3 || bytes == size + 5) return;
  __shared__ decoder::DecodeTables tables;
  __shared__ decoder::ReplayTrees trees;
  decoder::u16* words = tokens + i * stride;
  decoder::BlockInfo info = {};
  if (type == 2) {
    info = decoder::describe_dynamic_warp(
        data, bytes, 0, size, words, size, tables, trees);
    __syncwarp();
  }
  if (threadIdx.x) return;
  if (!info.end) {
    info = decoder::parse_block<false, true, 0, true>(
        data, bytes, 0, size, 0, nullptr, tables, 32768, 0, words, size);
  }
  if (info.status || info.size != size || info.external > size ||
      (size && !info.external)) return;
  const U64 bits = U64(bytes) * 8;
  if (last ? (info.end + 7) / 8 != bytes :
             !decoder::empty_stored_gap(data, bits, info.end, bits)) return;
  status[i] = 0;
  counts[i] = info.external;
}

// Small grids cannot hide a long chain of dependent reads. In a dense
// chunk, five output bytes per slot leave room for the entire token list
// beside a default-sized output in 48 KiB of shared memory.
constexpr U32 kIndexedHistory = 32768;
constexpr U32 kIndexedSlots = 8192;
__host__ __device__ constexpr U32 IndexedSharedBytes(U32 chunks) {
  return chunks <= 128 ? kIndexedHistory + 2 * kIndexedSlots : 0;
}

// Replay checks distances against the current chunk's own history. Dense
// matches use several warps, while literal-heavy chunks use just one.
template <U32 Width, bool Split>
__global__ void IndexedEmit(const U32* index, U32 expected,
                            const checksum::DecodeState* state, const decoder::u16* tokens,
                            const U32* counts, U32* status, U8* output,
                            U32 first, U32 chunks) {
  if (state->status) return;
  if constexpr (!Split) {
    first = 0;
    chunks = gridDim.x;
  }
  const U32 i = first + blockIdx.x, count = counts[i];
  if (!count) return;
  const U32 stride = index[2], prefix = i * stride;
  const U32 size = min(stride, expected - prefix);
  // Long-distance matches take two slots. Dispatch by output bytes per
  // slot so that chunks with long copies still use cooperative writes.
  if ((size >= 5 * count) != (Width > 1)) return;
  const decoder::u16* words = tokens + i * stride;
  if constexpr (Width > 1) {
    // A run of identical bytes can be filled by the entire CTA.
    if (count <= blockDim.x && words[0] < 256) {
      const U32 token = threadIdx.x < count ?
          decoder::load_token(words + threadIdx.x) : words[0];
      if (__syncthreads_and(token == words[0] || (token >> 16) == 1)) {
        for (U32 j = threadIdx.x; j < size; j += blockDim.x)
          output[prefix + j] = words[0];
        return;
      }
    }
  }
  extern __shared__ decoder::u16 cache[];
  const bool stage = Width > 1 && IndexedSharedBytes(chunks) &&
                     size <= kIndexedHistory && count <= kIndexedSlots;
  U8* dest = output + prefix;
  if (stage) {
    for (U32 j = threadIdx.x; j < count; j += blockDim.x) cache[j] = words[j];
    __syncthreads();
    words = cache;
    dest = reinterpret_cast<U8*>(cache + kIndexedSlots);
  }
  // A chunk can start with an irregular group before a long match run.
  if (Width == 1 && count >= 32 && (size >= count * 2 || decoder::has_match_runs(words)))
    decoder::replay_tokens<1, false, true>(words, count, 0, size, 32768,
        dest, status + i, chunks, nullptr, false);
  else
    decoder::replay_tokens<Width, false>(words, count, 0, size, 32768,
        dest, status + i, chunks, nullptr, false);
  if (stage) {
    __syncthreads();
    if (status[i]) return;
    for (U32 j = threadIdx.x; j < size; j += blockDim.x)
      output[prefix + j] = dest[j];
  }
}

// A device call launches the whole grid. The host path can schedule several
// disjoint ranges with the same global offsets and a single final checksum.
template <typename Schedule = std::nullptr_t>
cudaError_t DecompressIndexed(cudaStream_t stream, const U8* input, U32 size,
                              const U32* offsets, U32 chunks, U8* output,
                              U32 expected, U32* metadata, Workspace& workspace,
                              Schedule schedule = nullptr) {
  constexpr bool split = !std::is_same_v<Schedule, std::nullptr_t>;
  if (expected) CUDA_TRY(cudaMemsetAsync(output, 0, expected, stream));
  decoder::u16* tokens;
  U32 *counts, *status, *control;
  checksum::DecodeState* state;
  CUDA_TRY(workspace.Allocate(&state, 1));
  CUDA_TRY(workspace.Allocate(&control, 3));
  CUDA_TRY(workspace.Allocate(&counts, chunks));
  CUDA_TRY(workspace.Allocate(&status, 2 * chunks));
  // Each chunk consumes at most one 16-bit slot per output byte.
  CUDA_TRY(workspace.Allocate(&tokens, expected));
  const U32 shared = IndexedSharedBytes(chunks);
  auto launch = [&](U32 first, U32 count, U32 limit,
                    cudaEvent_t ready = nullptr) -> cudaError_t {
    if (!first) {
      IndexedHeader<<<1, 1, 0, stream>>>(
          input, size, offsets, chunks, expected, control, state);
      CUDA_TRY(cudaGetLastError());
    }
    IndexedParse<split><<<count, 32, 0, stream>>>(input, size, offsets, expected, state,
        tokens, counts, status, output, first, chunks, limit);
    CUDA_TRY(cudaGetLastError());
    IndexedEmit<1, split><<<count, 32, 0, stream>>>(
        offsets, expected, state, tokens, counts, status, output, first, chunks);
    CUDA_TRY(cudaGetLastError());
    constexpr U32 wide = 8;
    IndexedEmit<wide, split><<<count, 32 * wide, shared, stream>>>(
        offsets, expected, state, tokens, counts, status, output, first, chunks);
    CUDA_TRY(cudaGetLastError());
    // Replay has finished writing this range. The private download may
    // overlap the final checksum, but Python still waits for validation.
    if (ready) CUDA_TRY(cudaEventRecord(ready, stream));
    if (first + count < chunks) return cudaSuccess;
    EmissionStatus<<<1, 256, 0, stream>>>(status, control, state, nullptr, nullptr, 0);
    CUDA_TRY(cudaGetLastError());
    return FinishDecode(stream, workspace, expected, nullptr, nullptr, 0,
                        nullptr, state, output, control + 2, control + 1,
                        metadata, nullptr, input, offsets, chunks);
  };

  if constexpr (split) {
    return schedule(launch);
  } else {
    return launch(0, chunks, size);
  }
}

ffi::Error DecompressIndexedImpl(cudaStream_t stream, ffi::Buffer<ffi::U8> input,
                                 ffi::Buffer<ffi::U32> index,
                                 ffi::ResultBuffer<ffi::U8> output,
                                 ffi::ResultBuffer<ffi::U32> metadata) {
  return Execute(stream, metadata, [&](Workspace& workspace) -> cudaError_t {
    if (!IsVector(input) || !IsVector(index) || !IsVector(*output) ||
        input.element_count() > kMaxBytes || output->element_count() > kMaxBytes ||
        index.element_count() < 3 || index.element_count() > (kMaxBlocks + 1) / 2 + 2)
      return cudaErrorInvalidValue;
    return DecompressIndexed(stream, input.typed_data(), U32(input.element_count()),
                             index.typed_data(), U32(index.element_count()) - 2,
                             output->typed_data(), U32(output->element_count()),
                             metadata->typed_data(), workspace);
  });
}

using Sizes = ffi::Span<const std::int64_t>;

ffi::Error CompressBatchImpl(cudaStream_t stream, std::int64_t chunk_bytes,
                             Sizes input_sizes, ffi::Buffer<ffi::U8> input,
                             ffi::ResultBuffer<ffi::U8> output,
                             ffi::ResultBuffer<ffi::U32> metadata) {
  const std::size_t count = input_sizes.size();
  if (!count || count > kMaxBlocks)
    return ffi::Error::InvalidArgument("batch file count must be in [1, 262144]");
  return Execute(stream, metadata, [&](Workspace& workspace) -> cudaError_t {
    if (!IsVector(input) || !IsVector(*output) ||
        input.element_count() > kMaxBytes || output->element_count() > kMaxBytes ||
        chunk_bytes < 256 || chunk_bytes > 65535) return cudaErrorInvalidValue;
    const U32 chunk = U32(chunk_bytes);
    U64 input_extent = 0, output_extent = 0, total_chunks = 0;
    std::vector<BatchEncodeFile> files;
    std::vector<BatchEncodeChunk> chunks;
    files.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto size = input_sizes[i];
      if (size < 0 || size > kMaxBytes) return cudaErrorInvalidValue;
      const U64 n = std::max<U64>(1, (U64(size) + chunk - 1) / chunk);
      const U64 capacity = U64(size) + n * 5 + 6;
      if (2 * n - 1 > kMaxBlocks || input_extent + size > kMaxBytes ||
          output_extent + capacity > kMaxBytes || total_chunks + n > kMaxBlocks)
        return cudaErrorInvalidValue;
      files.push_back({U32(input_extent), U32(size), U32(output_extent),
                       U32(capacity), U32(total_chunks), U32(n)});
      for (U32 j = 0; j < n; ++j) chunks.push_back({U32(i), j});
      input_extent += size;
      output_extent += capacity;
      total_chunks += n;
    }
    if (input_extent != input.element_count() ||
        output_extent != output->element_count()) return cudaErrorInvalidValue;
    BatchEncodeFile* device_files = nullptr;
    BatchEncodeChunk* device_chunks = nullptr;
    U8* scratch = nullptr;
    U32 *tokens = nullptr, *sizes = nullptr, *status = nullptr;
    const U32 slot_bytes = (chunk * 9 + 7) / 8 + 16;
    CUDA_TRY(workspace.Allocate(&device_files, count));
    CUDA_TRY(workspace.Allocate(&device_chunks, total_chunks));
    CUDA_TRY(workspace.Allocate(&scratch, total_chunks * slot_bytes));
    CUDA_TRY(workspace.Allocate(&tokens, input_extent));
    CUDA_TRY(workspace.Allocate(&sizes, total_chunks));
    CUDA_TRY(workspace.Allocate(&status, total_chunks));
    CUDA_TRY(cudaMemcpyAsync(device_files, files.data(), count * sizeof(files[0]),
                             cudaMemcpyHostToDevice, stream));
    CUDA_TRY(cudaMemcpyAsync(device_chunks, chunks.data(), chunks.size() * sizeof(chunks[0]),
                             cudaMemcpyHostToDevice, stream));
    // Descriptor storage is owned by this invocation. Complete the two uploads
    // before releasing the host vectors; there are no per-file synchronizations.
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemsetAsync(output->typed_data(), 0, output_extent, stream));
    BatchEncode<<<U32(total_chunks), 128, 0, stream>>>(
        input.typed_data(), chunk, slot_bytes, device_files, device_chunks,
        U32(count), U32(total_chunks), scratch, sizes, status, tokens);
    CUDA_TRY(cudaGetLastError());
    BatchFinish<<<U32(count), 256, 0, stream>>>(
        input.typed_data(), device_files, U32(count), U32(total_chunks), slot_bytes,
        scratch, sizes, status, output->typed_data(), metadata->typed_data());
    return cudaGetLastError();
  }, count);
}

ffi::Error DecompressBatchImpl(cudaStream_t stream, Sizes input_sizes,
                               Sizes output_sizes, ffi::Buffer<ffi::U8> input,
                               ffi::Buffer<ffi::U32> encoded_metadata,
                               ffi::ResultBuffer<ffi::U8> output,
                               ffi::ResultBuffer<ffi::U32> metadata) {
  const std::size_t count = input_sizes.size();
  if (!count || count > kMaxBlocks || output_sizes.size() != count)
    return ffi::Error::InvalidArgument("batch sizes must have matching nonempty lengths");
  const auto dims = encoded_metadata.dimensions();
  const bool has_lengths = encoded_metadata.element_count() != 0;
  if (has_lengths ? (dims.size() != 2 || dims[0] != count || dims[1] != 2) :
                    (dims.size() != 1))
    return ffi::Error::InvalidArgument("encoded metadata must have shape (files, 2) or (0,)");
  return Execute(stream, metadata, [&](Workspace& workspace) -> cudaError_t {
    if (!IsVector(input) || !IsVector(*output) ||
        input.element_count() > kMaxBytes || output->element_count() > kMaxBytes)
      return cudaErrorInvalidValue;
    std::vector<BatchDecodeFile> files;
    files.reserve(count);
    U64 input_extent = 0, output_extent = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto size = input_sizes[i], expected = output_sizes[i];
      if (size < 0 || expected < 0 || size > kMaxBytes || expected > kMaxBytes ||
          input_extent + size > kMaxBytes || output_extent + expected > kMaxBytes)
        return cudaErrorInvalidValue;
      files.push_back({U32(input_extent), U32(size), U32(output_extent), U32(expected)});
      input_extent += size;
      output_extent += expected;
    }
    if (input_extent != input.element_count() || output_extent != output->element_count())
      return cudaErrorInvalidValue;
    BatchDecodeFile* device_files = nullptr;
    CUDA_TRY(workspace.Allocate(&device_files, count));
    CUDA_TRY(cudaMemcpyAsync(device_files, files.data(), count * sizeof(files[0]),
                             cudaMemcpyHostToDevice, stream));
    CUDA_TRY(cudaStreamSynchronize(stream));
    BatchDecode<<<U32(count), 32, 0, stream>>>(
        input.typed_data(), output->typed_data(), device_files, U32(count),
        kMaxBlocks, metadata->typed_data(),
        has_lengths ? encoded_metadata.typed_data() : nullptr);
    return cudaGetLastError();
  }, count);
}

}  // namespace

#ifdef CUDA_ZLIB_PYTHON
// Only advise pages entirely inside the new, unpublished output. Linux can
// decline the hint. Ordinary pageable memory is correct in either case.
static void PreferLargePages(char* data, std::size_t size) {
#ifdef MADV_HUGEPAGE
  if (size < (4u << 20)) return;
  const long page = sysconf(_SC_PAGESIZE);
  if (page <= 0) return;
  const auto start = reinterpret_cast<std::uintptr_t>(data);
  const auto begin = (start + page - 1) / page * page;
  const auto end = (start + size) / page * page;
  if (end > begin)
    madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
#endif
}

static std::shared_ptr<TransferBuffers> FindTransferBuffers(CUcontext owner) {
  U64 id;
  if (Driver::Get().context_id(owner, &id) != CUDA_SUCCESS) return {};
  PoolRegistry& registry = Pools();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const Pool& pool : registry.pools)
    if (pool.context_id == id) return pool.transfers;
  return {};
}

constexpr std::size_t kUploadThreshold = 12u << 20;
constexpr std::size_t kDownloadThreshold = 32u << 20;
// The upload has already primed staging for mid-sized compressed results.
constexpr std::size_t kEncodedDownloadThreshold = 8u << 20;

// Large indexed calls share their pinned area between both directions.
// Upload workers join the others downloading completed output.
constexpr int kDuplexWorkers = 9;
constexpr U32 kDuplexRanges = 4;

// Keep the first buffer's parallelism. Additional streams already overlap
// copies, so they need fewer host threads to sustain transfer throughput.
struct TransferWorkers {
  int upload, download, duplex;
};
constexpr TransferWorkers kPrimaryWorkers{4, kTransferWorkers, kDuplexWorkers};
constexpr TransferWorkers kAdditionalWorkers{2, 4, 5};

template <typename Direct, typename Staged>
static cudaError_t WithTransferBuffer(CUcontext owner, Direct direct, Staged staged) {
  auto buffers = FindTransferBuffers(owner);
  if (!buffers) return direct();
  for (auto& buffer : *buffers) {
    std::unique_lock<std::mutex> lock(buffer.mutex, std::try_to_lock);
    if (!lock) continue;
    if (!buffer.data) {
      cudaError_t error = buffer.Allocate();
      if (error == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return direct();
      }
      if (error != cudaSuccess) return error;
    }
    const auto workers = &buffer == &buffers->front() ? kPrimaryWorkers : kAdditionalWorkers;
    return staged(buffer.data, workers);
  }
  return direct();
}

// Uploads complete out of order. Publish a range only after the whole input
// prefix has arrived and its event has been recorded on the decode stream.
struct IndexedRanges {
  U32 input[kDuplexRanges]{}, output[kDuplexRanges]{};
  cudaEvent_t ready[kDuplexRanges]{};
  U32 received[kDuplexRanges]{}, published = 0;
  std::mutex mutex;
  std::condition_variable changed;
  cudaError_t failure = cudaSuccess;

  ~IndexedRanges() {
    for (auto event : ready)
      if (event) cudaEventDestroy(event);
  }

  void Cancel(cudaError_t reason) {
    std::lock_guard<std::mutex> lock(mutex);
    if (failure == cudaSuccess) failure = reason;
    changed.notify_all();
  }

  cudaError_t Wait(std::size_t end, std::size_t& available) {
    std::unique_lock<std::mutex> lock(mutex);
    changed.wait(lock, [&] {
      return failure != cudaSuccess || (published && output[published - 1] >= end);
    });
    if (failure != cudaSuccess) return failure;
    U32 i = 0;
    while (output[i] < end) ++i;
    available = output[i];
    lock.unlock();
    return cudaStreamWaitEvent(cudaStreamPerThread, ready[i], 0);
  }
};

template <typename Copy>
static cudaError_t RunTransfers(CUcontext owner, int count, Copy copy,
                                IndexedRanges* ranges = nullptr) {
  std::array<cudaError_t, kDuplexWorkers> errors{};
  auto run = [&](int i) {
    ScopedContext context;
    auto& error = errors[i];
    error = context.Enter(owner);
    if (error == cudaSuccess) error = copy(i);
    if (error != cudaSuccess && ranges) ranges->Cancel(error);
  };
  std::array<std::thread, kDuplexWorkers - 1> workers;
  try {
    for (int i = 1; i < count; ++i) workers[i - 1] = std::thread(run, i);
  } catch (...) {
    // Worker zero can drain both queues if thread creation fails.
  }
  run(0);
  for (auto& worker : workers)
    if (worker.joinable()) worker.join();
  for (auto error : errors)
    if (error != cudaSuccess) return error;
  return cudaSuccess;
}

template <typename Complete>
static cudaError_t UploadChunks(const char* src, char* dest, std::size_t size,
                                char* slot, std::size_t chunk, std::atomic<std::size_t>& next,
                                Complete complete) {
  for (;;) {
    const auto pos = next.fetch_add(chunk, std::memory_order_relaxed);
    if (pos >= size) return cudaSuccess;
    const auto bytes = std::min(chunk, size - pos);
    std::memcpy(slot, src + pos, bytes);
    CUDA_TRY(cudaMemcpyAsync(dest + pos, slot, bytes, cudaMemcpyHostToDevice,
                             cudaStreamPerThread));
    CUDA_TRY(cudaStreamSynchronize(cudaStreamPerThread));
    CUDA_TRY(complete(pos, bytes));
  }
}

// Group adjacent copies to reduce contention when faulting in output pages.
// Each slot holds two chunks. A transfer can cross a decoded range boundary.
template <std::size_t chunk = 480u << 10, std::size_t group = 5 * chunk>
static cudaError_t DownloadChunks(const char* src, char* dest, std::size_t size,
                                  char* slot, std::atomic<std::size_t>& next,
                                  IndexedRanges* ranges = nullptr) {
  char* ready = slot + chunk;
  std::size_t available = ranges ? 0 : size;
  std::size_t previous = 0, pending = 0;
  for (;;) {
    const auto start = next.fetch_add(group, std::memory_order_relaxed);
    if (start >= size) break;
    const auto end = std::min(start + group, size);
    for (auto pos = start; pos < end; pos += chunk) {
      const auto bytes = std::min(chunk, end - pos);
      if (pos + bytes > available) CUDA_TRY(ranges->Wait(pos + bytes, available));
      CUDA_TRY(cudaMemcpyAsync(slot, src + pos, bytes, cudaMemcpyDeviceToHost,
                               cudaStreamPerThread));
      // Only the other slot is ready. Copy it while the GPU fills this one.
      if (pending) std::memcpy(dest + previous, ready, pending);
      CUDA_TRY(cudaStreamSynchronize(cudaStreamPerThread));
      std::swap(slot, ready);
      previous = pos;
      pending = bytes;
    }
  }
  if (pending) std::memcpy(dest + previous, ready, pending);
  return cudaSuccess;
}

static cudaError_t CopyBytes(CUcontext owner, const char* src, char* dest,
                             std::size_t size, cudaStream_t upload = nullptr,
                             std::size_t download_threshold = kDownloadThreshold) {
  auto direct = [&]() -> cudaError_t {
    if (upload) return cudaMemcpyAsync(dest, src, size, cudaMemcpyHostToDevice, upload);
    return cudaMemcpy(dest, src, size, cudaMemcpyDeviceToHost);
  };
  if (size < (upload ? kUploadThreshold : download_threshold)) return direct();
  return WithTransferBuffer(owner, direct, [&](char* data, TransferWorkers workers) -> cudaError_t {
    // Publish stream-ordered allocations only after allocation completes.
    if (upload) CUDA_TRY(cudaStreamSynchronize(upload));
    std::atomic<std::size_t> next{0};
    return RunTransfers(owner, upload ? workers.upload : workers.download, [&](int i) {
      char* slot = data + i * kTransferChunk;
      if (!upload) return DownloadChunks(src, dest, size, slot, next);
      return UploadChunks(src, dest, size, slot, kTransferChunk, next,
                          [](std::size_t, std::size_t) { return cudaSuccess; });
    });
  });
}

// Enter the selected device's primary context for the synchronous Python
// calls, then restore any different context owned by the caller.
template <typename Function>
static cudaError_t InPrimaryContext(int ordinal, Function function) {
  Driver& driver = Driver::Get();
  CUcontext owner = nullptr;
  CUdevice device;
  if (!driver.device_get || !driver.retain_primary || !driver.release_primary ||
      driver.device_get(&device, ordinal) != CUDA_SUCCESS ||
      driver.retain_primary(&owner, device) != CUDA_SUCCESS)
    return cudaErrorInvalidDevice;
  cudaError_t error;
  {
    ScopedContext context;
    error = context.Enter(owner);
    if (error == cudaSuccess) {
      try {
        error = function(owner);
      } catch (...) {
        error = cudaErrorUnknown;
      }
    }
  }
  driver.release_primary(device);
  return error;
}

extern "C" PyObject* CudaZlibDownloadBytes(int ordinal, const void* data,
                                            std::size_t size) {
  if (!data || size > kMaxBytes) {
    PyErr_SetString(PyExc_ValueError, "invalid CUDA output buffer");
    return nullptr;
  }
  cudaError_t error;
  PyObject* result = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(size));
  if (!result) return nullptr;
  char* dest = PyBytes_AS_STRING(result);
  Py_BEGIN_ALLOW_THREADS
  PreferLargePages(dest, size);
  error = InPrimaryContext(ordinal, [&](CUcontext owner) {
    return CopyBytes(owner, static_cast<const char*>(data), dest, size);
  });
  Py_END_ALLOW_THREADS
  if (error != cudaSuccess) {
    Py_DECREF(result);
    PyErr_SetString(PyExc_RuntimeError, cudaGetErrorString(error));
    return nullptr;
  }
  return result;
}

// A host-to-host call needs no XLA executable for the exact compressed
// length. The private stream owns both I/O buffers through the last copy.
struct HostStream {
  cudaStream_t stream = nullptr;
  ~HostStream() {
    if (stream) {
      // Drain pending work on early error before Python releases the inputs.
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
    }
  }
};

// Keep enough blocks per grid to fill the GPU and limit the number of
// launches for small chunk sizes. Leave short inputs on the single-grid path.
constexpr U32 kMinEncodeBytes = 8u << 20;

static U32 EncodeGridSize(U32 size, U32 chunk, U32 chunks) {
  U32 step = 512;
  while (step * chunk < kMinEncodeBytes) step *= 2;
  return size < 2 * step * chunk ? chunks : step;
}

template <typename Launch>
static cudaError_t ScheduleEncode(CUcontext owner, cudaStream_t stream, const char* src,
                                  char* input, U32 size, U32 chunk, U32 step, Launch launch) {
  const U32 stride = step * chunk;
  if (stride >= size) {
    if (size) CUDA_TRY(CopyBytes(owner, src, input, size, stream));
    return launch(0);
  }
  auto direct = [&]() -> cudaError_t {
    CUDA_TRY(cudaMemcpyAsync(input, src, size, cudaMemcpyHostToDevice, stream));
    for (U32 first = 0; first * chunk < size; first += step)
      CUDA_TRY(launch(first));
    return cudaSuccess;
  };
  return WithTransferBuffer(owner, direct, [&](char* data, TransferWorkers workers) -> cudaError_t {
    // Publish the stream-ordered allocations before upload workers use them.
    CUDA_TRY(cudaStreamSynchronize(stream));
    // The power-of-two grid size lets us halve each copy to fit a slot
    // without crossing a grid boundary, even for odd chunk sizes.
    U32 copy_bytes = stride;
    while (copy_bytes > kTransferChunk) copy_bytes /= 2;
    std::atomic<std::size_t> next{0};
    std::array<std::atomic<U32>, kMaxBytes / kMinEncodeBytes> remaining;
    for (U32 i = 0; i * stride < size; ++i)
      remaining[i].store(std::min(stride, size - i * stride), std::memory_order_relaxed);
    // The last worker to finish a grid can enqueue it immediately. Packing
    // still reads the per-chunk slots in stream order after all grids finish.
    auto complete = [&](std::size_t pos, std::size_t bytes) -> cudaError_t {
      const U32 i = U32(pos / stride);
      if (remaining[i].fetch_sub(U32(bytes)) == bytes) return launch(i * step);
      return cudaSuccess;
    };
    return RunTransfers(owner, workers.upload, [&](int i) {
      return UploadChunks(src, input, size, data + i * kTransferChunk, copy_bytes, next, complete);
    });
  });
}

static PyObject* CompressBytes(int ordinal, PyObject* data, U32 chunk, PyObject* index) {
  U32 chunks, capacity;
  if (!PyBytes_Check(data) ||
      !CompressionLayout(PyBytes_GET_SIZE(data), chunk, &chunks, &capacity)) {
    PyErr_SetString(PyExc_ValueError, "invalid CUDA encode buffer or chunk size");
    return nullptr;
  }
  const U32 words = index ? chunks + 2 : 2;
  Py_buffer offsets{};
  if (index) {
    if (PyObject_GetBuffer(index, &offsets, PyBUF_WRITABLE) < 0) return nullptr;
    if (offsets.len != Py_ssize_t(words * sizeof(U32))) {
      PyBuffer_Release(&offsets);
      PyErr_SetString(PyExc_ValueError, "invalid CUDA chunk index extent");
      return nullptr;
    }
  }
  const U32 size = U32(PyBytes_GET_SIZE(data));
  const char* src = PyBytes_AS_STRING(data);
  PyObject* result = nullptr;
  std::array<U32, 2> info{};
  cudaError_t error;
  Py_BEGIN_ALLOW_THREADS
  error = InPrimaryContext(ordinal, [&](CUcontext owner) -> cudaError_t {
    HostStream host;
    CUDA_TRY(cudaStreamCreateWithFlags(&host.stream, cudaStreamNonBlocking));
    cudaStream_t stream = host.stream;
    Workspace workspace(stream);
    U8 *input, *output;
    U32* metadata;
    CUDA_TRY(workspace.Allocate(&input, size));
    CUDA_TRY(workspace.Allocate(&output, capacity));
    CUDA_TRY(workspace.Allocate(&metadata, words));
    const U32 step = EncodeGridSize(size, chunk, chunks);
    auto schedule = [&](auto launch) {
      return ScheduleEncode(owner, stream, src, reinterpret_cast<char*>(input), size,
                            chunk, step, launch);
    };
    CUDA_TRY(EncodeChunks(stream, input, size, chunk, chunks, output, capacity,
                          metadata, index != nullptr, workspace, &info, step, schedule));
    if (info[1]) return cudaSuccess;
    if (info[0] < 8 || info[0] > capacity) return cudaErrorInvalidValue;
    if (index) {
      CUDA_TRY(cudaMemcpyAsync(offsets.buf, metadata, offsets.len,
                               cudaMemcpyDeviceToHost, stream));
    }

    // Reacquire the GIL only to allocate the exact, still private bytes object.
    char* dest = nullptr;
    Py_BLOCK_THREADS
    result = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(info[0]));
    if (result) dest = PyBytes_AS_STRING(result);
    Py_UNBLOCK_THREADS
    if (!result) return cudaSuccess;  // Preserve the Python allocation error.
    PreferLargePages(dest, info[0]);
    // Packing and the checksum can run during allocation. Finish both before
    // the download workers read the output from their own streams.
    CUDA_TRY(cudaStreamSynchronize(stream));
    const auto threshold = size >= kUploadThreshold ? kEncodedDownloadThreshold
                                                   : kDownloadThreshold;
    CUDA_TRY(CopyBytes(owner, reinterpret_cast<const char*>(output), dest,
                       info[0], nullptr, threshold));
    CUDA_TRY(workspace.Release());
    return cudaStreamSynchronize(stream);
  });
  Py_END_ALLOW_THREADS
  if (index) PyBuffer_Release(&offsets);
  if (error == cudaSuccess && !info[1]) return result;
  Py_XDECREF(result);
  if (error == cudaSuccess) return PyLong_FromUnsignedLong(info[1]);
  PyErr_SetString(PyExc_RuntimeError, cudaGetErrorString(error));
  return nullptr;
}

extern "C" PyObject* CudaZlibCompressBytes(int ordinal, PyObject* data, U32 chunk) {
  return CompressBytes(ordinal, data, chunk, nullptr);
}

extern "C" PyObject* CudaZlibCompressIndexedBytes(int ordinal, PyObject* data,
                                                 U32 chunk, PyObject* index) {
  return CompressBytes(ordinal, data, chunk, index);
}

// Keep enough chunks per grid to hide the cost of parsing literal-heavy
// streams. Compression ratio is only a scheduling hint. The GPU checks
// every offset and validates the full stream regardless of the split.
static U32 IndexedRangeCount(U32 size, U32 expected, U32 chunks) {
  if (size < kUploadThreshold + 4 || expected < (64u << 20)) return 2;
  const U32 minimum = size >= expected - expected / 16 ? 1024 : 512;
  return std::clamp(chunks / minimum, 2u, kDuplexRanges);
}

// Exact, non-stored streams produce final bytes during replay. Keep them
// private until the single checksum over all ranges has also succeeded.
template <typename Launch>
static cudaError_t ScheduleIndexed(CUcontext owner, cudaStream_t stream, const char* src,
                                   char* input, U32 size, const U32* index, U32 chunks,
                                   U32 expected, const char* output, char* dest, Launch launch) {
  const bool staged = size >= kUploadThreshold + 4;
  const U32 count = IndexedRangeCount(size, expected, chunks);
  const U32 step = chunks / count;
  const bool duplex = count > 2;
  IndexedRanges ranges;
  if (staged) {
    // The header kernel also reads the trailer. Fetch the range boundaries
    // from the device index in one strided copy before starting workers.
    CUDA_TRY(cudaMemcpyAsync(input + size - 4, src + size - 4, 4, cudaMemcpyHostToDevice, stream));
    CUDA_TRY(cudaMemcpy2DAsync(ranges.input, sizeof(U32), index + 2 + step,
                               step * sizeof(U32), sizeof(U32), count - 1,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_TRY(cudaStreamSynchronize(stream));
    ranges.input[count - 1] = size - 4;
  }

  auto direct = [&]() -> cudaError_t {
    if (staged) {
      CUDA_TRY(cudaMemcpyAsync(input, src, size, cudaMemcpyHostToDevice, stream));
      CUDA_TRY(launch(0, chunks, size));
    }
    CUDA_TRY(cudaStreamSynchronize(stream));
    return cudaMemcpy(dest, output, expected, cudaMemcpyDeviceToHost);
  };
  for (U32 i = 0; i < count; ++i) {
    // Leave malformed offsets to the normal device validation path.
    if (staged && ranges.input[i] <= (i ? ranges.input[i - 1] : 2)) return direct();
    // A valid stride is at least ceil(expected / chunks). Never trust an
    // offset from the index to determine the safe extent of a download.
    ranges.output[i] = i + 1 == count ? expected :
        (i + 1) * step * ((expected + chunks - 1) / chunks);
    CUDA_TRY(cudaEventCreateWithFlags(&ranges.ready[i], cudaEventDisableTiming));
  }

  auto publish = [&](U32 i) -> cudaError_t {
    const U32 first = i * step;
    CUDA_TRY(launch(first, i + 1 == count ? chunks - first : step,
                    staged ? ranges.input[i] : size, ranges.ready[i]));
    ++ranges.published;
    return cudaSuccess;
  };
  if (!staged) {
    // Let a small input decode while allocating the download buffer.
    CUDA_TRY(cudaMemcpyAsync(input, src, size, cudaMemcpyHostToDevice, stream));
    for (U32 i = 0; i < count; ++i) CUDA_TRY(publish(i));
  }
  PreferLargePages(dest, expected);
  return WithTransferBuffer(owner, direct, [&](char* data, TransferWorkers workers) -> cudaError_t {
    auto complete = [&](std::size_t pos, std::size_t bytes) -> cudaError_t {
      std::lock_guard<std::mutex> lock(ranges.mutex);
      if (ranges.failure != cudaSuccess) return ranges.failure;
      for (U32 i = ranges.published; i < count; ++i) {
        if (pos >= ranges.input[i]) continue;
        ranges.received[i] += std::min(bytes, ranges.input[i] - pos);
      }
      while (ranges.published < count &&
             ranges.received[ranges.published] == ranges.input[ranges.published]) {
        CUDA_TRY(publish(ranges.published));
        ranges.changed.notify_all();
      }
      return cudaSuccess;
    };

    constexpr std::size_t slice = (kTransferScratch / kDuplexWorkers) & ~std::size_t(4095);
    constexpr std::size_t chunk = slice / 2;
    std::atomic<std::size_t> up{0}, down{0};
    auto upload = [&](int i) {
      const auto bytes = duplex ? slice : kTransferChunk;
      return UploadChunks(src, input, size - 4, data + i * bytes, bytes, up, complete);
    };
    if (duplex) {
      // Upload workers switch to downloading once they exhaust the input.
      return RunTransfers(owner, workers.duplex, [&](int i) -> cudaError_t {
        if (i < workers.upload) CUDA_TRY(upload(i));
        return DownloadChunks<chunk, 3 * chunk>(output, dest, expected, data + i * slice,
                                                down, &ranges);
      }, &ranges);
    }
    if (staged) CUDA_TRY(RunTransfers(owner, workers.upload, upload));
    return RunTransfers(owner, workers.download, [&](int i) {
      return DownloadChunks(output, dest, expected, data + i * kTransferChunk, down, &ranges);
    });
  });
}

static cudaError_t DecodeBytes(CUcontext owner, const char* src, U32 size,
                               char* dest, U32 expected, const U32* index,
                               U32 words, U32* status) {
  HostStream host;
  CUDA_TRY(cudaStreamCreateWithFlags(&host.stream, cudaStreamNonBlocking));
  cudaStream_t stream = host.stream;
  Workspace io(stream);
  U8 *input, *output;
  U32* metadata;
  CUDA_TRY(io.Allocate(&input, size));
  CUDA_TRY(io.Allocate(&output, expected));
  CUDA_TRY(io.Allocate(&metadata, 2));
  const U32 chunks = index ? words - 2 : 0;
  // Padded and entirely stored streams can require the checksum kernel to
  // write output. Only overlap reads when replay produces the final bytes.
  const bool overlap = chunks >= 2 && expected >= kDownloadThreshold &&
                       size != expected + chunks * 5 + 6;
  if (!overlap)
    CUDA_TRY(CopyBytes(owner, src, reinterpret_cast<char*>(input), size, stream));

  // Keep the same scratch capacity and release ordering as the JAX handlers.
  Workspace scratch(stream);
  CUDA_TRY(scratch.error());
  if (overlap) {
    auto schedule = [&](auto launch) {
      return ScheduleIndexed(owner, stream, src, reinterpret_cast<char*>(input),
                             size, index, chunks, expected, reinterpret_cast<char*>(output),
                             dest, launch);
    };
    CUDA_TRY(DecompressIndexed(stream, input, size, index, chunks, output,
                               expected, metadata, scratch, schedule));
  } else if (index) {
    CUDA_TRY(DecompressIndexed(stream, input, size, index, chunks, output,
                               expected, metadata, scratch));
  } else {
    CUDA_TRY(Decompress(stream, kMaxCandidates, kMaxBlocks, input, size, output,
                        expected, metadata, scratch));
  }
  CUDA_TRY(scratch.Release());
  CUDA_TRY(cudaMemcpyAsync(status, metadata, sizeof(U32), cudaMemcpyDeviceToHost, stream));
  CUDA_TRY(cudaStreamSynchronize(stream));
  if (!overlap && !*status && expected) {
    PreferLargePages(dest, expected);
    CUDA_TRY(CopyBytes(owner, reinterpret_cast<const char*>(output), dest, expected));
  }
  CUDA_TRY(io.Release());
  return cudaStreamSynchronize(stream);
}

extern "C" PyObject* CudaZlibDecompressBytes(int ordinal, PyObject* payload,
                                             std::size_t expected, const U32* index,
                                             std::size_t words) {
  if (!PyBytes_Check(payload) || PyBytes_GET_SIZE(payload) > kMaxBytes ||
      expected > kMaxBytes || (index ? words < 3 || words > (kMaxBlocks + 1) / 2 + 2
                                     : words != 0)) {
    PyErr_SetString(PyExc_ValueError, "invalid CUDA decode buffer");
    return nullptr;
  }
  const U32 size = U32(PyBytes_GET_SIZE(payload));
  const char* src = PyBytes_AS_STRING(payload);
  PyObject* result = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(expected));
  if (!result) return nullptr;
  char* dest = PyBytes_AS_STRING(result);
  U32 status = 0;
  cudaError_t error;
  Py_BEGIN_ALLOW_THREADS
  error = InPrimaryContext(ordinal, [&](CUcontext owner) {
    return DecodeBytes(owner, src, size, dest, U32(expected), index, U32(words), &status);
  });
  Py_END_ALLOW_THREADS
  if (error == cudaSuccess && !status) return result;
  Py_DECREF(result);
  if (error == cudaSuccess) return PyLong_FromUnsignedLong(status);
  PyErr_SetString(PyExc_RuntimeError, cudaGetErrorString(error));
  return nullptr;
}
#endif

#undef CUDA_TRY

// Configuration is installed once, before this library registers its handlers.
extern "C" int CudaZlibSetWorkspaceRetention(U64 bytes) noexcept {
  try {
    PoolRegistry& registry = Pools();
    std::lock_guard<std::mutex> lock(registry.mutex);
    if (!registry.pools.empty()) return cudaErrorInvalidValue;
    registry.retention = bytes;
    return cudaSuccess;
  } catch (...) {
    return cudaErrorUnknown;
  }
}

extern "C" int CudaZlibWorkspacePoolStatsV2(int device, U64* stats, int reset_peak) noexcept {
  if (device < 0 || !stats) return cudaErrorInvalidValue;
  try {
    return InspectPools(device, stats, false, reset_peak != 0);
  } catch (...) {
    return cudaErrorUnknown;
  }
}

extern "C" int CudaZlibWorkspacePoolStats(int device, U64* stats) noexcept {
  if (!stats) return cudaErrorInvalidValue;
  U64 values[5];
  const int error = CudaZlibWorkspacePoolStatsV2(device, values, 0);
  if (!error) std::copy_n(values, 4, stats);
  return error;
}

extern "C" int CudaZlibTrimWorkspacePool(int device) noexcept {
  if (device < 0) return cudaErrorInvalidValue;
  try {
    U64 stats[5];
    return InspectPools(device, stats, true);
  } catch (...) {
    return cudaErrorUnknown;
  }
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CudaZlibCompress, CompressImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("chunk_bytes")
        .Arg<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CudaZlibDecompress, DecompressImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("max_candidates")
        .Attr<std::int64_t>("max_blocks")
        .Arg<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CudaZlibDecompressIndexed, DecompressIndexedImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CudaZlibCompressBatch, CompressBatchImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<std::int64_t>("chunk_bytes")
        .Attr<Sizes>("input_sizes")
        .Arg<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U32>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    CudaZlibDecompressBatch, DecompressBatchImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<Sizes>("input_sizes")
        .Attr<Sizes>("output_sizes")
        .Arg<ffi::Buffer<ffi::U8>>()
        .Arg<ffi::Buffer<ffi::U32>>()
        .Ret<ffi::Buffer<ffi::U8>>()
        .Ret<ffi::Buffer<ffi::U32>>());
