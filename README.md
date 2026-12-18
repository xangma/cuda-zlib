# cuda-zlib

Experimental compression and decompression of general zlib byte streams on CUDA,
using JAX FFI. JAX owns input/output buffers and supplies the CUDA execution
stream. Version `0.1.0a1` is an alpha release; performance and compatibility
depend on the workload and CUDA environment.

```python
import numpy as np
import cuda_zlib

encoded = cuda_zlib.compress_zlib(b"hello" * 1000, device=0)
decoded = cuda_zlib.decompress_zlib(encoded, 5000, device=0)
assert np.asarray(decoded).tobytes() == b"hello" * 1000
```

Both functions accept `bytes` or one-dimensional JAX `uint8` arrays on the
requested CUDA device. `device=` accepts a CUDA ordinal or JAX CUDA device.
They return completed JAX arrays with independent output buffers and check
codec status before returning. No CPU codec fallback occurs. Package import
does not import JAX or initialize CUDA. `cuda_zlib.jax` also provides convenience
wrappers requiring an explicit JAX device.

Use `compress_zlib_host` and `decompress_zlib_host` for output on the host.

```python
import zlib

stream = cuda_zlib.compress_zlib_host(b"hello" * 1000, device=0)
assert zlib.decompress(memoryview(stream)) == b"hello" * 1000
host = cuda_zlib.decompress_zlib_host(encoded, 5000, device=0)
view = memoryview(host)
assert view.readonly
assert view == b"hello" * 1000
```

Each accepts the same inputs and performs the same checks as its device
counterpart. Compression transfers only the exact encoded stream, without
padding. Both return completed, read-only, contiguous NumPy `uint8` arrays.
Nonempty outputs use JAX-owned pinned host memory. Each array retains its
storage across subsequent calls. `memoryview(host)` shares that storage without
another copy; `host.tobytes()` allocates and copies into a Python `bytes` object.

Pass the array or memoryview directly to consumers that accept the buffer
protocol. For numerical streams, `np.frombuffer(host, dtype=...)` also shares
storage: use the dtype, byte order and shape recorded with your data. These
views are read-only. Retaining a view keeps the underlying storage alive.

To write a decoded file without allocating a Python `bytes` output:

```sh
python examples/decompress_file.py input.zlib output.bin --expected-bytes 67108864
```

The [file example](examples/decompress_file.py) validates the stream before
creating the output, refuses to overwrite an existing file, and writes the
memoryview directly. It still reads the compressed file into memory and
performs normal file I/O. This is a bounded, whole-stream decoder.
See [output-format benchmarks](BENCHMARKS.md#consumer-output-formats-on-rtx-4090)
for matching CPU/CUDA array, memoryview and bytes timings.

For compiled workflows, use the fixed-shape interfaces:

```python
import jax

device = jax.devices("gpu")[0]
encode = jax.jit(lambda x: cuda_zlib.compress_zlib_padded(x, device))
buffer, metadata = encode(jax.device_put(np.zeros(4096, dtype=np.uint8), device))
length, status = np.asarray(metadata)
assert status == 0
stream = buffer[:int(length)]

decode = jax.jit(lambda x: cuda_zlib.decompress_zlib_checked(x, 4096, device))
output, metadata = decode(stream)
assert np.asarray(metadata)[0] == 0
```

Compression metadata is `[encoded_length, status]`; the unused buffer tail is
zero padded. Decompression metadata is `[status, 0]`. **Check status before using
output:** zero means success. The synchronous exact-length APIs perform this
check on the host and cannot be used inside `jax.jit`. Devices, chunk sizes and
expected output lengths must be static while tracing. These byte operations
have no automatic differentiation rule. Handler execution includes bounded
host control synchronization; a compiled call does not imply an entirely
asynchronous pipeline.

To process decoded bytes inside a compiled workflow, gate the consumer on the
device status and return that status to the caller:

```python
import jax.numpy as jnp

@jax.jit
def decode_and_sum(stream):
    output, metadata = cuda_zlib.decompress_zlib_checked(stream, 4096, device)
    value = jax.lax.cond(
        metadata[0] == 0,
        lambda x: x.astype(jnp.float32).sum(),
        lambda x: jnp.float32(-1),
        output,
    )
    return value, metadata
```

Both returned buffers are owned by JAX. Failed decode output is invalid;
the failure branch must return an explicit sentinel or error result without
processing those bytes. Check the returned metadata at the application boundary.

## Multiple files

Batch independent files to share dispatch, workspace and transfer costs:

```python
files = (b"first file" * 100, b"second file" * 500, b"")
sizes = tuple(map(len, files))
streams = cuda_zlib.compress_zlib_batch_host(files, device=0)
outputs = cuda_zlib.decompress_zlib_batch_host(streams, sizes, device=0)
assert tuple(memoryview(view) for view in outputs) == files
```

Files can have different lengths, including zero. Each gets its own zlib
wrapper, history and checksum. The host compression API returns a tuple of
`bytes`; host decompression returns read-only NumPy views of one packed pinned
host allocation. `compress_zlib_batch` and `decompress_zlib_batch` return tuples
of completed JAX arrays. Exact per-file JAX slicing adds dispatch work; prefer
packed outputs in compiled workflows.

Host batch APIs reuse compiled calls in bounded process caches keyed by device
and file sizes, plus chunk size for compression. The first call for each layout
includes XLA compilation; warm that layout before measuring steady throughput.

For `jax.jit`, supply one flat buffer and static file sizes:

```python
sizes = (4096, 256, 0)
chunk_bytes = 32768
capacities = tuple(n + 5 * max(1, (n + chunk_bytes - 1) // chunk_bytes) + 6
                   for n in sizes)

@jax.jit
def roundtrip(packed):
    streams, encoded = cuda_zlib.compress_zlib_batch_padded(
        packed, sizes, device, chunk_bytes=chunk_bytes)
    output, decoded = cuda_zlib.decompress_zlib_batch_checked(
        streams, capacities, sizes, device, encoded_metadata=encoded)
    return output, encoded, decoded

packed = jax.device_put(np.zeros(sum(sizes), dtype=np.uint8), device)
output, encoded, decoded = roundtrip(packed)
assert not np.any(np.asarray(encoded)[:, 1])
assert not np.any(np.asarray(decoded)[:, 0])
```

Compression places each stream in a fixed-capacity slot, with zero padding.
Its `(files, 2)` metadata rows contain `[encoded_length, status]`. Passing that
metadata to decompression keeps actual lengths on device. For externally
encoded streams, concatenate their exact bytes, supply their exact static
lengths as `input_sizes`, and omit `encoded_metadata`. Decoded files are packed
without padding; metadata rows are `[status, 0]`. Check every file's status
before using its output. Convenience APIs raise an error naming the first
failed file.

Batching supports at most 262144 files, with combined input and output bounds
of 256 MiB. Compression also bounds the combined chunk count and padded
capacity. Batch decoding assigns a CUDA warp to each file and is intended for
many small streams. Use the single-stream API for large files. Small single
streams usually use a fused decoder with cooperative byte copies and checksum
reductions. At the default limits, selected streams starting with a nonfinal
dynamic block can decode multiple blocks in parallel. If that attempt fails,
the fused decoder retries on the GPU with the original block limit.

## Performance

The [RTX 4090 benchmarks](BENCHMARKS.md) cover five workloads at
[`d1ceefd`](https://github.com/xangma/cuda-zlib/tree/d1ceefdd050d68615c34624938d0b94b64a3310a) on 2026-12-18.
For **64 MiB** outputs with the compressed stream already on the GPU,
median checked decode time fell from **11.18 to 8.49 ms** for Gaussian
float32 and from **11.91 to 9.10 ms** for integer counters. The
[comparison with the previous run](BENCHMARKS.md#change-since-the-previous-rtx-4090-baseline)
also shows gains on zeros and text. Random bytes changed little.

For **Python bytes in and out**, CUDA delivered **16.71–25.17×** the
compression throughput of CPU zlib level 1 and **1.31–6.15×**
the CPU throughput for decoding identical level-6 streams at 64 MiB.
The CPU reference used single-threaded zlib on the same AMD Threadripper
PRO 3995WX workstation.

| Input size | Compression vs CPU level 1 | Decompression vs CPU |
| --- | ---: | ---: |
| 64 KiB | 0.11–1.50× | 0.04–0.24× |
| 1 MiB | 2.09–20.55× | 0.22–2.60× |
| 64 MiB | 16.71–25.17× | 1.31–6.15× |

Ranges cover five synthetic workloads. Each ratio divides median CPU time by
median CUDA time, so values above 1× favor CUDA. Both paths start and end with
Python `bytes`. CUDA timings include transfers, allocations, status checks and
output conversion after warmup. CUDA has no zlib-equivalent compression level.
Compare [encoded sizes](BENCHMARKS.md#64-mib-encoded-size) alongside speed.

![64 MiB host-byte compression and decompression speedups on RTX 4090](benchmarks/figures/cpu-speedup.png)

At **1 MiB**, CUDA was faster for compression on all five workloads.
For decoding, CUDA led on zeros and float32 and nearly tied CPU zlib
on counters. CPU zlib decoded all five **64 KiB** inputs faster.
[Short-call timings](BENCHMARKS.md#repeatability-at-64-kib) varied on
the shared workstation.

- **[Compression to host bytes](BENCHMARKS.md#pinned-compression-output)** — The table uses
  the original NumPy download. In a paired comparison on 64 MiB of float32,
  switching to `compress_zlib_host(...).tobytes()` cut the median from
  116.3 to 69.6 ms.
- **[Small files](BENCHMARKS.md#independent-small-files-on-rtx-4090)** — Packing 128 independent
  64 KiB files gave **2.68–33.14×** CPU compression throughput. Decompression
  reached **12.36×** CPU throughput for zeros, **2.50×** for text and **0.90×**
  for random bytes.
- **[Host output](BENCHMARKS.md#consumer-output-formats-on-rtx-4090)** — Decoding 64 MiB of
  float32 data took **19.0 ms** for a pinned NumPy array, **19.0 ms** for a
  memoryview and **71.5 ms** for Python `bytes` on CUDA.
- **[Resident decoding](BENCHMARKS.md#resident-checked-decoding-on-rtx-4090)** — Checked JIT
  calls keep inputs, outputs and status on the GPU. They exclude transfers
  and host checks.

In a [follow-up experiment](experiments/RTX4090_DESCRIPTION.md), a sliding
bit window increased GPU-resident checked decode throughput at **64 MiB**
by **52%** on counters, **25%** on text and **9%** on float32.
Faster [reference refinement](experiments/RTX4090_REFINEMENT.md) then
increased throughput over the sliding-window decoder by **17.5%** on text,
**8.7%** on counters and **4.0%** on float32 at the same size.
With [cooperative match copies and two-bit parsing](experiments/RTX4090_EMISSION.md),
64 MiB throughput rose a further **24.8%** on text and **8.5%** on counters.
Float32 was essentially unchanged.
[Parallel Huffman decoding](experiments/RTX4090_HUFFMAN.md) then raised
throughput by **31.5%** on text and **6.8%** on float32 at 64 MiB.
At 4 MiB it more than doubled text throughput and improved float32 by
**78.0%** and counters by **37.4%**.

The host-byte table above and the [Nsight figures](PROFILING.md) measure
the [original token replay decoder](experiments/RTX4090_REPLAY.md). Earlier
experiments cover [warp encoding](experiments/RTX4090_OPTIMIZATIONS.md),
[header filtering](experiments/RTX4090_ROUND2.md), [small and stored streams](experiments/RTX4090_ROUND3.md)
and [uniform chunks and smaller trees](experiments/RTX4090_ROUND4.md).

The parallel decoder can split a dynamic block across a warp and save
tokens only from ranges that agree on exact token boundaries. It replays
them in groups of 32 after the GPU selects the exact block chain.
It borrows the second reference buffer until refinement begins. Blocks
that do not fit retain the original emitters. Eligible dense blocks can
still overlap parsing and writing using a shared FIFO with two 32-token
slots. High-expansion streams add
`4 * (candidate_capacity + block_capacity + 1)` bytes of token-count scratch.
See [workspace accounting](BENCHMARKS.md#recorded-cuda-results).

[BENCHMARKS.md](BENCHMARKS.md) records the measured source, per-workload ratios,
compressed sizes, startup costs, memory accounting and reproduction commands.

## Installation

Install from a source checkout with CUDA-enabled JAX:

```sh
git clone https://github.com/xangma/cuda-zlib.git
cd cuda-zlib
python -m pip install ".[cuda12]"
```

Codec calls require Python 3.12 or later, Linux, an NVIDIA GPU, JAX/JAXlib 0.11.2 or later, and a
compatible CUDA toolkit (12.0 or later) containing `nvcc`. Set `CUDACXX=/path/to/nvcc` or
`CUDA_HOME=/path/to/cuda` when the compiler is not on `PATH`. The `cuda12` extra
installs JAX's CUDA 12 runtime; the toolkit compiler is installed separately.
The `jax` extra installs JAX without selecting its GPU runtime. For an existing
compatible GPU JAX installation, install the base package with
`python -m pip install .`. See [JAX GPU installation instructions](https://docs.jax.dev/en/latest/installation.html).
CPU-only framing and optional-backend tests can run without JAX or CUDA.

The wheel carries CUDA sources. The first codec call builds the native
library locally and caches it in
`$XDG_CACHE_HOME/cuda-zlib` (default `~/.cache/cuda-zlib`). Set
`CUDA_ZLIB_CACHE_DIR` to choose another directory. Its cache key includes source,
FFI headers, JAXlib version, CUDA compiler, architecture and compiler options;
process and thread locks serialize cache construction. `compile_kernels(0)`
builds/loads the library explicitly. XLA compilation for each input/output shape
and workflow remains lazy; warm each workflow before measuring steady throughput.
See the [release checklist](RELEASING.md) to build and verify both distributions.

The decoder supports fresh RFC 1950 zlib streams with stored, fixed, and dynamic
DEFLATE blocks, including cross-block history. It checks CMF/FLG, advertised
window, exact output size, exact stream extent, and original Adler32. It rejects
gzip, raw DEFLATE, dictionaries, concatenation, and trailing bytes. This is a
bounded subset, not a complete implementation of all RFC 1950 features.

RFC 1950 framing, declared window and checksum parameters stay on the GPU in
checked decoding. Discovery and accepted-chain counts, conditional retries and
reference-resolution state also stay on device. The native checked path queues
bounded sorting and launches without intermediate counter copies or explicit
stream waits. Output and final status remain JAX device arrays for compiled
consumers; completing the returned arrays waits for all decoding and validation.

Input/output bounds are 256 MiB; candidate and block limits are 262144.
Each invocation uses its own temporary workspace, allocated and freed on XLA's
stream. Private CUDA pools reuse freed workspace allocations, with one pool per
CUDA context and device. The default release threshold is 1 GiB per pool;
it is a retention policy, not a memory limit. Set
`CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=0` before loading the backend to disable
retention, or set another nonnegative byte count. Pool handles live for the
backend's process lifetime. `workspace_pool_stats(device)` reports retained and
live bytes; `trim_workspace_pool(device)` asks CUDA to release unused pages.
Complete outstanding calls first to make their scratch eligible for trimming.

Compression conservatively requires its worst-case encoded extent to
fit the decoder input limit. Each 256–65535 byte chunk has fresh LZ77 history and
one hash candidate. Exact bit costs select stored, fixed or dynamic Huffman
coding; stored blocks bound expansion. There are no zlib compression levels or
dictionaries. Long fixed regions use fresh GPU token-boundary summaries when
the actual stream requires them.

Compression caches match tokens in a workspace of four bytes per input byte
(256 MiB for a 64 MiB input). Parallel decoding, including eligible streams
at or below 64 KiB, reserves eight bytes per declared output byte for
reference buffers under the default limits, plus up to 128 MiB of fixed
tile summaries and bounded candidate/block metadata. Scratch is allocated before
the GPU determines the stream's status, including for eligible medium fast parses
and malformed input. The 256 MiB output limit can require 2 GiB of reference
scratch alone. Reference resolution and final error checks run on the device;
output bytes are gathered while calculating checksum partials. Large compressed
inputs use a speculative-prefix queue of about one eighth the compressed input
size. The queue is bounded; dense prefixes use a GPU fallback path. Allocation
failures remain possible even within the codec bounds.

For eligible 24–64 KiB outputs, the parallel path reserves eight bytes per
output byte plus 128 KiB in a single allocation. Additional temporary buffers
can still use the workspace pool. Long chains of stored blocks are probed in
groups of 32. The decoder uses a group only when it connects to the verified
chain at the exact byte offset.

`CodecError` means malformed input, integrity failure, or a codec workspace limit.
`UnsupportedStream` means an unsupported wrapper feature. `BackendUnavailable`
means an absent backend, native build/load failure or invalid/unavailable device.
Other argument errors use `TypeError`/`ValueError`; unexpected CUDA/XLA runtime
errors propagate.

## Validation

```sh
python -m pip install ".[test]"
python -m pytest -q tests
```

GitHub CI builds and tests the installed wheel on CPU runners. CUDA tests skip
when the GPU backend is unavailable; CPU CI does not establish GPU correctness.
Tests use stdlib zlib only as an independent oracle/baseline and forbid CPU codec
calls inside CUDA operations.

## License

[MIT](LICENSE), copyright xangma. See [PROVENANCE.md](PROVENANCE.md) for
ownership and dependency information. Dependencies retain their own licenses.
