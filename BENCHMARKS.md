# General byte-stream benchmarks

These four benchmarks ran on 2026-12-18 at [`28e7189`](https://github.com/xangma/cuda-zlib/tree/28e7189e7ba8e7ebb5452a82d1c888aac24d971f)
on a shared RTX 4090 and AMD Threadripper PRO 3995WX workstation. CPU
comparisons use single-threaded stdlib zlib on the same host. Host-byte
measurements include packing, transfers and byte copies. Compiled resident
measurements exclude transfers and host status checks.

| Dataset | Inputs | CUDA timing scope | CPU comparison |
| --- | --- | --- | --- |
| Single streams | 64 KiB, 1 MiB, 64 MiB; five workloads | Eager exact-length APIs; resident and host outputs reported separately | Same-host CPU, with matching host-byte outputs for speedup |
| Consumer output formats | 64 KiB, 1 MiB, 64 MiB; float32 | Synchronous host-input decode returning an array, memoryview or bytes | Same-host CPU with matching output formats |
| Independent small files | 256 B, 4 KiB, 64 KiB; 1, 8, 32, 128 files | Compiled resident calls and synchronous host-byte calls | Same-host CPU processing the same files |
| Resident checked decode | 64 KiB–64 MiB; five workloads | One completed checked `jax.jit` call | None; no CPU speedup inferred |

[Nsight profiles](PROFILING.md) show kernel stages, host phases and transfers
from an earlier RTX 3090 run at `d323fee`. Changes in GPU and runtime prevent
attributing differences between the two machines to the code changes alone.

These synthetic workloads cover discrete input sizes. Results may vary with
other activity on the workstation. They do not establish exact crossover
sizes or compare against parallel CPU compression. CUDA has no zlib-equivalent
compression level, so read throughput alongside encoded size.

The compressor divides input into independent **32 KiB chunks** by default,
which can be encoded concurrently. External DEFLATE streams can contain larger
compressed blocks, variable-length Huffman codes and back-references into
earlier output, including across block boundaries up to 32 KiB away.
[RFC 1951](https://www.rfc-editor.org/rfc/rfc1951.html#section-2) describes these
block and history rules. Those parsing and history dependencies can limit the
parallel work available during decoding, so results are separated by stream
layout and timing scope.

Eligible dense serial blocks use concurrent token parsing and reference-root
emission in one CUDA kernel on XLA's stream. A shared FIFO has two slots of
32 tokens each. A conservative whole-stream cost gate keeps literal-heavy,
short and mixed serial workloads on the standard emitter. The FIFO uses fixed
shared memory; high-expansion streams also use the token-count workspace
reported below.

## Single-stream results on RTX 4090

Across the five **64 MiB** inputs, CUDA delivered **16.62–25.50×** the
throughput of CPU zlib level 1 for compression and **1.32–5.58×** the
CPU throughput for decoding identical level-6 streams. Both paths start and
end with Python `bytes`. The CUDA timings include uploads, downloads, memory
allocation, codec status checks and output conversion.

At **1 MiB**, CUDA compressed all five inputs faster. CUDA decoded zeros and
Gaussian float32 faster, while CPU zlib decoded text, counters and random
bytes faster. At **64 KiB**, CPU zlib decoded every workload faster. CUDA
led compression for float32 and random bytes only.

### GPU versus CPU, including transfers

**Speedup = CPU median elapsed time / CUDA median elapsed time.** Above 1× favors
CUDA. Below 1× favors CPU. Compression compares `cuda_compress_host_host` with
CPU compression. Decompression compares `cuda_decompress_level6_host_host` with
CPU decoding the identical level-6 stream. The host-array workflow returns a
read-only NumPy view of pinned storage; the host-byte workflow additionally
calls `.tobytes()`. CPU speedup uses matching Python `bytes` outputs.

![64 MiB host-byte speedup over same-host CPU on RTX 4090](benchmarks/figures/cpu-speedup.png)

[SVG](benchmarks/figures/cpu-speedup.svg) · [PDF](benchmarks/figures/cpu-speedup.pdf)

### 64 MiB speedup

| Workload | Compression vs CPU level 1 | Compression vs CPU level 6 | Decompression vs CPU, level-6 stream |
| --- | ---: | ---: | ---: |
| Zero bytes | 17.69× | 40.94× | 5.04× |
| Generated text | 18.67× | 59.75× | 2.52× |
| Integer counters | 17.12× | 122.67× | 4.35× |
| Gaussian float32 | 25.50× | 28.41× | 5.58× |
| Uniform random bytes | 16.62× | 16.74× | 1.32× |

### Smaller inputs

These ratios have the same host-byte scope; compression uses CPU level 1 and
decompression uses identical level-6 streams.

| Workload | 64 KiB compression | 1 MiB compression | 64 KiB decompression | 1 MiB decompression |
| --- | ---: | ---: | ---: | ---: |
| Zero bytes | 0.08× | 1.66× | 0.23× | 2.56× |
| Generated text | 0.14× | 2.13× | 0.04× | 0.17× |
| Integer counters | 0.29× | 3.93× | 0.03× | 0.68× |
| Gaussian float32 | 1.27× | 16.61× | 0.06× | 1.73× |
| Uniform random bytes | 1.17× | 14.72× | 0.04× | 0.46× |

Only the three recorded sizes were measured. Lines between points do not
identify intermediate performance or a crossover size.

### 64 MiB encoded size

Compressed bytes divided by input bytes; lower is better. Values over 100%
indicate expansion. CUDA uses 32768-byte chunks and has no compression level.

| Workload | CUDA | CPU level 1 | CPU level 6 |
| --- | ---: | ---: | ---: |
| Zero bytes | 0.153% | 0.436% | 0.097% |
| Generated text | 13.179% | 12.121% | 10.293% |
| Integer counters | 34.621% | 34.589% | 34.576% |
| Gaussian float32 | 92.629% | 92.887% | 92.617% |
| Uniform random bytes | 100.015% | 100.030% | 100.031% |

![Encoded size for 64 MiB inputs on RTX 4090](benchmarks/figures/encoded-size.png)

[SVG](benchmarks/figures/encoded-size.svg) · [PDF](benchmarks/figures/encoded-size.pdf)

### 64 MiB compression throughput

Values are **MiB/s of uncompressed input**. Resident inputs and outputs stay on
the GPU; eager API status checks and exact-length slicing remain included.
Host-byte timings include both transfers and output conversion. Allocations
and synchronization are included; startup and warmup compilation are excluded.

| Workload | CUDA resident | CUDA host bytes | CPU level 1 | CPU level 6 |
| --- | ---: | ---: | ---: | ---: |
| Zero bytes | 24699.6 | 7916.8 | 447.5 | 193.4 |
| Generated text | 10149.7 | 3917.8 | 209.9 | 65.6 |
| Integer counters | 4603.8 | 1029.6 | 60.1 | 8.4 |
| Gaussian float32 | 7755.4 | 543.1 | 21.3 | 19.1 |
| Uniform random bytes | 11773.3 | 520.9 | 31.3 | 31.1 |

![Compression throughput across measured sizes on RTX 4090](benchmarks/figures/compression-throughput.png)

[SVG](benchmarks/figures/compression-throughput.svg) · [PDF](benchmarks/figures/compression-throughput.pdf)

### 64 MiB decompression throughput

Values are **MiB/s of decoded output**. Each CPU/CUDA pair decodes the same
compressed bytes. Codec-produced and stdlib level-6 streams have different
layouts and are shown separately. Host-array output and host-byte output also
have separate timing scopes.

| Workload | CUDA resident, codec stream | CPU, codec stream | CUDA resident, level-6 stream | CUDA host array, level-6 stream | CUDA host bytes, level-6 stream | CPU, level-6 stream |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero bytes | 14457.1 | 215.4 | 19627.3 | 10118.0 | 1095.6 | 217.5 |
| Generated text | 7279.3 | 290.7 | 4371.9 | 3326.8 | 888.8 | 352.8 |
| Integer counters | 4385.2 | 204.4 | 4832.0 | 3487.9 | 892.8 | 205.1 |
| Gaussian float32 | 3781.3 | 149.3 | 3985.1 | 2596.3 | 810.8 | 145.4 |
| Uniform random bytes | 36993.1 | 762.0 | 26608.9 | 5378.2 | 1002.6 | 759.2 |

![Decompression of identical stdlib level-6 streams on RTX 4090](benchmarks/figures/decompression-throughput.png)

[SVG](benchmarks/figures/decompression-throughput.svg) · [PDF](benchmarks/figures/decompression-throughput.pdf)

![Eager resident decoding by compressed stream layout at 64 MiB on RTX 4090](benchmarks/figures/decode-stream-layout.png)

[SVG](benchmarks/figures/decode-stream-layout.svg) · [PDF](benchmarks/figures/decode-stream-layout.pdf)

The stream-layout figure compares current workflows on identical inputs within
each CPU/CUDA pair. It is separate from the checked JIT dataset below.

The [15-case report](benchmarks/results/rtx4090-20261218.json) contains the samples,
encoded sizes, payload and stream hashes, startup times and environment details.
Each workflow has one untimed warmup followed by 15 CUDA or five CPU samples.
All timed calls run to completion. The harness checks the **last output of each
workflow** against the original bytes outside the timed region. Stdlib decodes
CUDA output and CUDA decodes independent level-6 streams. A failed check stops the run.

## Consumer output formats on RTX 4090

These measurements start with **host compressed bytes** and finish with the
requested completed host object. CUDA uses `decompress_zlib_host`, including
input validation, upload, native decoding/status checks and a pinned-host
download. Returning its array or `memoryview(array)` shares that storage;
requesting `array.tobytes()` additionally allocates and copies the decoded data.
CPU uses fresh `zlib.decompress` output for every call. Its arrays and memoryviews
share the resulting immutable Python bytes without another output copy.

Values are median **milliseconds**, lower is better. All six series decode
identical stdlib level-6 streams containing Gaussian float32 bytes.

| Raw size | CPU array | CUDA array | CPU memoryview | CUDA memoryview | CPU bytes | CUDA bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 0.464 | 8.145 | 0.472 | 8.213 | 0.469 | 8.229 |
| 1 MiB | 5.928 | 3.635 | 5.915 | 3.636 | 5.910 | 3.719 |
| 64 MiB | 464.140 | 26.379 | 464.203 | 26.316 | 463.976 | 78.011 |

At 64 MiB, CUDA array/memoryview output took about **34% of the time** required
for CUDA bytes output. The array and memoryview share the decoded buffer.
Producing Python bytes adds an allocation and a copy. CPU zlib was faster
at 64 KiB for all three formats. CUDA was faster at 1 MiB and 64 MiB for this
float32 fixture.

![Completed host-output decompression latency by consumer format](benchmarks/figures/host-outputs/host-output-latency.png)

[SVG](benchmarks/figures/host-outputs/host-output-latency.svg) ·
[PDF](benchmarks/figures/host-outputs/host-output-latency.pdf) ·
[Samples](benchmarks/results/host-outputs/rtx4090-float32.json)

Each series has two untimed warmups and 12 samples, interleaved in seeded,
randomized rounds. Every one of the **252 outputs**, including warmups, is
checked outside timing; array/view checks do not construct Python bytes.
Fixture generation, native initialization, output release, oracle comparisons
and file I/O are excluded. The figure displays all 216 measured observations,
with independent latency scales for each size. The report includes the runtime,
helper and native hashes and before/after resource snapshots. The portable
export redacts device UUIDs and replaces process IDs with anonymous IDs.

To reproduce the run, use a fresh output path and the [recorded environment](#recorded-cuda-results).

```sh
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python benchmarks/host_outputs.py --source-revision "$(git rev-parse HEAD)" \
  --sizes 65536 1048576 67108864 --workload float32 --samples 12 --warmups 2 \
  --seed 20261008 --order-seed 20261009 --device 0 --output /tmp/cuda-zlib-host-outputs.json
python benchmarks/plot_host_outputs.py --input /tmp/cuda-zlib-host-outputs.json \
  --output-dir /tmp/cuda-zlib-host-output-figures
```

The [file consumer example](examples/decompress_file.py) passes a memoryview
directly to unbuffered file writes. For numerical streams,
`np.frombuffer(host, dtype=...)` shares the decoded buffer when the recorded
dtype and byte order are supplied. Retaining either view keeps the host storage
alive. File I/O remains outside the timing scope above.

## Independent small files on RTX 4090

For **128 independent 64 KiB files**, CUDA's packed host-byte API delivered
**2.84–31.22×** the compression throughput of CPU zlib level 1. With the same
level-6 streams, CUDA decompression reached **12.17×** CPU throughput for
zeros, **2.24×** for text and **1.02×** for random bytes.

For **one file** in this suite, CPU zlib was faster than the CUDA single-file
API for every workload and size. Compression of 64 KiB random data was close
to parity. The single-file loop measured 0.92× CPU throughput and the packed
API measured 1.04×. The [single-stream benchmark](#smaller-inputs) measured
1.17× on the same payload with a separate sampling schedule.

Packing independent streams shares dispatch costs. Each file has its own
wrapper, history and checksum; batch decoding assigns one CUDA warp per file.
The resident single-file comparison is one warmed `jax.jit` containing
independent FFI calls; the packed workflow
uses one batch FFI call. Host single-file timings use a Python loop of
synchronous APIs. Host batch APIs reuse compiled calls for static layouts.

### Amortized latency with 128 files

Values are **microseconds per file**, calculated by dividing the median time
for the completed batch by 128. Lower is better. CPU and CUDA host workflows
start and finish with Python `bytes`; CUDA includes packing, transfers, status
checks and output copies. Resident buffers and metadata stay on the GPU.
Decompression uses identical independent stdlib level-6 streams.

| File size | Workload | CPU compression, level 1 | CUDA batch compression, resident | CUDA batch compression, host bytes | CPU decompression | CUDA batch decompression, resident | CUDA batch decompression, host bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 B | Zero bytes | 3.48 | 1.27 | 7.27 | 1.27 | 1.56 | 6.93 |
| 256 B | Generated text | 8.29 | 2.19 | 7.74 | 3.21 | 1.84 | 7.02 |
| 256 B | Uniform random bytes | 31.16 | 3.61 | 9.12 | 0.58 | 0.97 | 6.92 |
| 4 KiB | Zero bytes | 7.83 | 2.01 | 9.95 | 14.67 | 1.57 | 7.62 |
| 4 KiB | Generated text | 19.76 | 3.32 | 11.23 | 8.81 | 3.08 | 9.98 |
| 4 KiB | Uniform random bytes | 99.57 | 4.91 | 12.99 | 2.40 | 1.11 | 8.26 |
| 64 KiB | Zero bytes | 105.34 | 30.58 | 37.06 | 203.33 | 2.28 | 16.71 |
| 64 KiB | Generated text | 249.87 | 10.86 | 49.13 | 92.99 | 19.81 | 41.57 |
| 64 KiB | Uniform random bytes | 1747.03 | 9.08 | 55.96 | 37.41 | 3.69 | 36.71 |

### Small-file plots

All six figure families show sizes 256 B, 4 KiB and 64 KiB at counts 1, 8, 32 and
128. Points are medians of seven completed calls; whiskers show sample minimum
and maximum. Lines connect measured counts. Resident calls complete output and
metadata before timing ends; host status checks and oracle checks follow.
Host APIs validate codec status within their timed calls. The first native build
and per-layout XLA compilation are excluded from steady-state timings.

![Zero bytes: amortized compression/decompression latency, host bytes](benchmarks/figures/small-batch/rtx4090-zeros-host-bytes.png)

[SVG](benchmarks/figures/small-batch/rtx4090-zeros-host-bytes.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-zeros-host-bytes.pdf)

![Zero bytes: amortized compression/decompression latency, resident](benchmarks/figures/small-batch/rtx4090-zeros-resident.png)

[SVG](benchmarks/figures/small-batch/rtx4090-zeros-resident.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-zeros-resident.pdf)

![Generated text: amortized compression/decompression latency, host bytes](benchmarks/figures/small-batch/rtx4090-text-host-bytes.png)

[SVG](benchmarks/figures/small-batch/rtx4090-text-host-bytes.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-text-host-bytes.pdf)

![Generated text: amortized compression/decompression latency, resident](benchmarks/figures/small-batch/rtx4090-text-resident.png)

[SVG](benchmarks/figures/small-batch/rtx4090-text-resident.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-text-resident.pdf)

![Uniform random bytes: amortized compression/decompression latency, host bytes](benchmarks/figures/small-batch/rtx4090-random-host-bytes.png)

[SVG](benchmarks/figures/small-batch/rtx4090-random-host-bytes.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-random-host-bytes.pdf)

![Uniform random bytes: amortized compression/decompression latency, resident](benchmarks/figures/small-batch/rtx4090-random-resident.png)

[SVG](benchmarks/figures/small-batch/rtx4090-random-resident.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-random-resident.pdf)

The [36-case report](benchmarks/results/small-batch-rtx4090-20261218.json)
includes seven samples per workflow, encoded lengths and hashes. Every final
output passed byte checks. After timing, the harness decoded the compressed
streams with stdlib and checked resident metadata and padding. The report also
records a compiled padded batch round trip with encoded lengths kept on device.
The plots show compression and decompression separately.

## Resident checked decoding on RTX 4090

These measurements use one warmed `jax.jit` checked decode of an independent
stdlib level-6 stream. The input, output and final metadata stay on the device;
completion waits for both returned arrays. Timings exclude compilation, initial
uploads and post-call host status/byte checks. GPU codec validation and temporary
allocations are included. This timing scope differs from the host-byte and eager
API measurements elsewhere; no CPU speedup is inferred from this dataset.

| Stream size | Workload | Compressed bytes | Completed latency (ms) | Throughput (MiB/s) |
| --- | --- | ---: | ---: | ---: |
| 64 KiB | Zero bytes | 84 | 0.215 | 290.0 |
| 64 KiB | Generated text | 7064 | 2.233 | 28.0 |
| 64 KiB | Integer counters | 22701 | 8.953 | 7.0 |
| 64 KiB | Gaussian float32 | 60709 | 7.304 | 8.6 |
| 64 KiB | Uniform random bytes | 65562 | 0.237 | 263.3 |
| 128 KiB | Zero bytes | 149 | 0.358 | 349.3 |
| 128 KiB | Generated text | 13844 | 4.712 | 26.5 |
| 128 KiB | Integer counters | 45357 | 6.051 | 20.7 |
| 128 KiB | Gaussian float32 | 121355 | 2.654 | 47.1 |
| 128 KiB | Uniform random bytes | 131118 | 0.402 | 310.7 |
| 256 KiB | Zero bytes | 277 | 0.385 | 648.9 |
| 256 KiB | Generated text | 27438 | 9.035 | 27.7 |
| 256 KiB | Integer counters | 90669 | 6.190 | 40.4 |
| 256 KiB | Gaussian float32 | 242724 | 2.721 | 91.9 |
| 256 KiB | Uniform random bytes | 262230 | 0.442 | 565.3 |
| 1 MiB | Zero bytes | 1039 | 0.562 | 1779.6 |
| 1 MiB | Generated text | 108353 | 9.985 | 100.1 |
| 1 MiB | Integer counters | 362577 | 6.329 | 158.0 |
| 1 MiB | Gaussian float32 | 970987 | 2.864 | 349.2 |
| 1 MiB | Uniform random bytes | 1048902 | 0.415 | 2409.4 |
| 8 MiB | Zero bytes | 8163 | 1.733 | 4616.5 |
| 8 MiB | Generated text | 863857 | 10.376 | 771.0 |
| 8 MiB | Integer counters | 2900368 | 6.435 | 1243.3 |
| 8 MiB | Gaussian float32 | 7768654 | 3.924 | 2038.9 |
| 8 MiB | Uniform random bytes | 8391174 | 0.447 | 17903.8 |
| 64 MiB | Zero bytes | 65238 | 2.888 | 22159.4 |
| 64 MiB | Generated text | 6907553 | 14.535 | 4403.0 |
| 64 MiB | Integer counters | 23203543 | 12.572 | 5090.8 |
| 64 MiB | Gaussian float32 | 62154385 | 15.163 | 4220.8 |
| 64 MiB | Uniform random bytes | 67129345 | 1.960 | 32656.9 |

![Resident checked decode latency and throughput on RTX 4090](benchmarks/figures/resident-checked.png)

[SVG](benchmarks/figures/resident-checked.svg) · [PDF](benchmarks/figures/resident-checked.pdf)

Medians use 31 completed calls after all shapes are warmed; whiskers show sample
minimum/maximum. Axes are logarithmic. The final returned sample in each case
passed status and independent byte checks; CPU codec functions are forbidden
during every timed CUDA call.
[Samples and hashes](benchmarks/results/resident-checked-rtx4090-20261218.json).

The resident report identifies the package, harness and loaded library by
their hashes. We added the Git revision to the public copy after matching
the source hashes to the checkout and the build to the other three reports.
The private workspace pool retained 576 MiB with zero live scratch
under a 1 GiB retention threshold. This excludes JAX inputs and outputs.
See [workspace bounds](README.md#installation).

```sh
git checkout 28e7189e7ba8e7ebb5452a82d1c888aac24d971f
CUDACXX=/path/to/nvcc CUDA_ZLIB_CACHE_DIR=/path/to/codec-cache \
  XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=1073741824 \
  PYTHONPATH=src python benchmarks/profile_resident.py --sizes 65536 131072 262144 1048576 8388608 67108864 \
  --workloads zeros text uint32 float32 random --seed 20261008 --samples 31 --output resident.json
python benchmarks/plot_resident.py resident.json --output-dir resident-figures
```

## Workloads

All four datasets use seed `20261008`. Small-file payloads
use `seed + file_index`; all other payloads use the same seed for each workload.
The text and zero generators ignore the seed, so files within each text/zero
batch contain identical bytes. Random files within a batch have distinct seeded
contents. Each measured batch uses one workload and one file size.

- `zeros`: all zero bytes.
- `text`: generated ASCII request records with varying fields; an 8192-record
  block repeats to fill larger inputs.
- `uint32`: ascending little-endian unsigned 32-bit counters.
- `float32`: seeded Gaussian samples encoded as little-endian float32.
- `random`: seeded uniform bytes.

Generation, initial resident uploads and post-timing oracle checks are outside
timed regions. Runtime codec validation and allocations are included. Payload
and encoded-stream hashes establish the exact inputs in the portable reports.

## Recorded CUDA results

All four runs used an NVIDIA GeForce RTX 4090 and AMD Ryzen Threadripper PRO
3995WX 64-Cores on Linux x86_64 with driver 610.57.04, Python 3.12.8, NumPy
2.2.6, JAX/JAXlib 0.11.2 and stdlib zlib 1.3.1.
JAX reported CUDA platform `cuda 12090`; the native codec compiler was
`nvcc` 12.1.105 targeting `sm_89`. The JAX platform string and native compiler
version describe different components.
File dates use Europe/London; `created_utc` timestamps in the portable reports use UTC.

The measured checkout [`28e7189`](https://github.com/xangma/cuda-zlib/tree/28e7189e7ba8e7ebb5452a82d1c888aac24d971f) includes the
[compression changes](https://github.com/xangma/cuda-zlib/commit/4f80dbfbab0d9139d9a7ab0bf1ecdc26f518dbe9)
and the [decompression changes](https://github.com/xangma/cuda-zlib/commit/28e7189e7ba8e7ebb5452a82d1c888aac24d971f).
The portable reports record the Git revision, harness and codec source hashes.
The `native_build` record identifies the loaded library, compiler, flags,
source and header hashes and FFI targets. The single-stream and small-file
reports store this record under `environment`. Each figure manifest pins
its input report and exports.

All four datasets identify native library SHA-256
`814a6ec28fc8f2ba00aed5a8a3a15489c78864ac1a0189f934cc0042ec259319`,
cache key `3237ffaea1e2713e448aac6b8ed63b3f63575871f2cd004c66b744b9fe07f857`
and build SHA-256 `23a23c68893180806a6b1ec48a57ce05cb7943c508067a968f1ec049e9833d08`.

All four runs reused the prebuilt library from a dedicated cache. The
`compile_kernels` time covers loading and FFI registration. The single-stream
and batch benchmarks also record startup times and final workspace usage.

| Run | Imports and CUDA init (s) | Native load and registration (s) | Reserved workspace after run (MiB) | Live scratch after run (bytes) |
| --- | ---: | ---: | ---: | ---: |
| Single streams | 0.917 | 0.008 | 576 | 0 |
| Small-file batches | 0.860 | 0.008 | 64 | 0 |

The release threshold was **1 GiB**. Reserved pages permit reuse and remain
allocated after scratch is freed. Peak usage can exceed the retention threshold.
Pool accounting excludes JAX input/output and pinned-host buffers. For the
high-expansion route, additional token-count scratch is
`4 * (candidate_capacity + block_capacity + 1)` bytes; it is separate from the
fixed shared FIFO and included in private-pool accounting. All four runs used
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Other processes occupied GPU memory
during this run. The device snapshots do not establish isolation.

Separate [Apple M4 Max CPU reference measurements](benchmarks/CPU_BASELINES.md)
were recorded on 2026-10-06 on macOS. They retain their own environment and are
not GPU speedup baselines.

## Reproduce

Use the recorded revision to measure the codec. The run used Python 3.12.8,
NumPy 2.2.6 and CUDA-enabled JAX/JAXlib 0.11.2. The zlib version depends on
the Python build. Set `CUDACXX` to the toolkit compiler and choose a writable
cache directory.

```sh
git clone https://github.com/xangma/cuda-zlib.git
cd cuda-zlib
git checkout 28e7189e7ba8e7ebb5452a82d1c888aac24d971f
python -m pip install ".[cuda12]" "jax==0.11.2" "jaxlib==0.11.2" "numpy==2.2.6" matplotlib
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_ZLIB_CACHE_DIR=/path/to/codec-cache CUDACXX=/path/to/nvcc
export CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=1073741824
python -c "import cuda_zlib; cuda_zlib.compile_kernels(0)"
python benchmarks/benchmark.py --sizes 65536 1048576 67108864 \
  --workloads zeros text uint32 float32 random --samples 15 --cpu-samples 5 \
  --seed 20261008 --device 0 --output results-cuda.json
python benchmarks/small_batch.py --sizes 256 4096 65536 --counts 1 8 32 128 \
  --workloads zeros text random --samples 7 --seed 20261008 --device 0 \
  --roundtrip --output small-batch.json
```

Use the same environment for the [consumer output](#consumer-output-formats-on-rtx-4090)
and [resident decode](#resident-checked-decoding-on-rtx-4090) commands above.
The prebuild prepares the library before measuring cached load. Native build,
registration and per-shape XLA compilation are excluded from steady-state
timings. Each single-stream and batch workflow has one untimed warmup.

The recorded run used a Git archive with `CUDA_ZLIB_SOURCE_REVISION` set to
the full commit ID. Package and harness hashes identify the actual files.
For publication, [export_public_report.py](benchmarks/export_public_report.py)
takes `--input` and `--output` paths, preserves the samples and records the
private report's SHA-256. Keep original reports outside the public checkout.

### Regenerate the published figures

Use the **current checkout** with the reports already in `benchmarks/results`.
We rendered the PNG, SVG and PDF files in a separate environment using
Matplotlib 3.11.2 and NumPy 2.5.3.

```sh
python benchmarks/plot_results.py --input benchmarks/results/rtx4090-20261218.json
python benchmarks/plot_small_batch.py benchmarks/results/small-batch-rtx4090-20261218.json \
  --output-dir benchmarks/figures/small-batch --prefix rtx4090
python benchmarks/plot_resident.py benchmarks/results/resident-checked-rtx4090-20261218.json \
  --output-dir benchmarks/figures
python benchmarks/plot_host_outputs.py --input benchmarks/results/host-outputs/rtx4090-float32.json \
  --output-dir benchmarks/figures/host-outputs --prefix rtx4090
python benchmarks/verify_figures.py
```

The [publication settings](benchmarks/figures/publication.json) pin the four
RTX 4090 benchmarks to `28e7189` and the three [RTX 3090 profiles](PROFILING.md)
to `d323fee`. The verifier checks each group against its own revision, using
the [archived encoder and decoder](benchmarks/sources/d323fee215658d2c03731c2e282b395860a27ac8/src/cuda_zlib/)
for the earlier measurements. It also verifies report, renderer and export hashes.

To run CPU-only measurements, install NumPy and use `--cpu-only`.

```sh
python -m pip install numpy
python benchmarks/benchmark.py --cpu-only --cpu-samples 5 \
  --seed 20261008 --output results-cpu.json
python benchmarks/small_batch.py --cpu-only --samples 7 \
  --seed 20261008 --output small-batch-cpu.json
```

For a focused general smoke check, use `--sizes 65536 --samples 1 --cpu-samples 1`.
Choose workload and output type before comparing timings; these measurements
cover the documented bounded codec and do not establish universal performance.

## Profiling

Capture warmed resident checked decompression with Nsight Systems:

```sh
CUDACXX=/path/to/nvcc python benchmarks/trace.py \
  --nsys /path/to/nsys --output traces/decode --cuda-profiler-single-range -- \
  python benchmarks/profile_resident.py --sizes 1048576 8388608 \
  --workloads zeros text random --cuda-profiler-range --output traces/decode.json
```

The workload warms every requested shape, then completes one decode per case
inside a single continuous profiler range. NVTX labels identify workload and
uncompressed size. Inputs stay resident; both output and status are completed on
the GPU. Status is checked before output bytes after capture, and CPU codec calls
are forbidden during decoding. Capture retains all outputs until the range ends,
so device memory grows with the sum of requested input and output sizes. Use
fewer cases per process when memory is limited. Startup, compilation, uploads,
oracle checks and file writes are outside the capture.

For ordinary completed resident timings, run the workload directly without
`--cuda-profiler-range` and choose `--samples`. These timings exclude initial
uploads and post-call host status/byte checks. They measure a checked JIT API
workflow and have a different scope from host-byte benchmarks above. Timings
under Nsight are diagnostic; use separate normal runs for performance comparisons.
`benchmarks/profile.py` also measures eager compression and both codec-produced
and stdlib streams; `trace.py --cuda-profiler-range` supports its separate ranges.

`trace.py` writes the Nsight report, SQLite export, log and a `.trace.json`
manifest containing the CLI version, capture mode and record counts. It requires
successful execution, imported GPU kernels and CUDA API records, and rejects
known import errors or a disconnected agent even when Nsight returns zero. Choose
a fresh output prefix for each run. The single-range mode stops collection after
one range while allowing the workload to finish its validation.

The default `--nvtx-domain-exclude=TSL` retains CUDA and other NVTX records while
omitting JAX TSL annotations for import compatibility on JAX 0.11.2 / Nsight
Systems 2026.1.3. On a compatible stack, `--nvtx-domain-exclude=""` includes all
domains. Capture workloads leave `environment.gpu_after` unset; collect device
snapshots after `trace.py` exits to avoid subprocesses during deferred export.
