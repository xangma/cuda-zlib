# RTX 4090 benchmarks

Choose the measurement that matches where your data starts and ends.
Sizes are uncompressed. Each speedup compares medians from the same run
on a shared RTX 4090 and Threadripper PRO 3995WX.

| Workload | Measurement | Package tree |
| --- | --- | --- |
| Python `bytes` with a GPU index | [Round trips and CPU comparisons](#indexed-bytes-round-trips) | [`ab9354d`](https://github.com/xangma/cuda-zlib/tree/f15ee73792a699c106b5a7acf155e0270411f662/src/cuda_zlib) |
| Python `bytes` in and out | [Cold and warm compression](#compression-to-python-bytes) | [`fa16593`](https://github.com/xangma/cuda-zlib/tree/d3a357c177c79a944d9b1bd98ba3b1d8578777c2/src/cuda_zlib) |
| Python `bytes` in and out | [Cold and warm decompression](#python-bytes-output) | [`1ad12d4`](https://github.com/xangma/cuda-zlib/tree/bbf529b8fb9654b207f7b968dbe2c9fe4582ed95/src/cuda_zlib) |
| Arrays stay on the GPU | [Decode with and without a chunk index](#indexed-decoding) | [`e684116`](https://github.com/xangma/cuda-zlib/tree/35e0c3d2d6e8300997bfeaa87e1b862939f1a951/src/cuda_zlib) |
| GPU decoding across input sizes | [Checked calls without an index](#resident-checked-decoding-on-rtx-4090) | [`fd4a826`](benchmarks/sources/fd4a82651a141c68f8af13748b01c79900952a26/src/cuda_zlib) |
| Single files | [CPU comparisons](#single-stream-results-on-rtx-4090) and [encoded size](#64-mib-encoded-size) | `fd4a826` |
| CPU consumers that accept a buffer | [Pinned arrays, views and copies](#consumer-output-formats-on-rtx-4090) | `fd4a826` |
| Many small files | [Batch latency per file](#independent-small-files-on-rtx-4090) | `fd4a826` |

The Python bytes runs were measured on 2026-12-20. The other tables and
figures use data from 2026-12-19. See [hardware and workloads](#recorded-cuda-results),
[reproduction commands](benchmarks/README.md) and [Nsight profiles](PROFILING.md).

## Indexed bytes round trips

Each method compressed Python `bytes` and immediately decoded its own
stream to fresh `bytes`. CUDA used `compress_zlib_bytes(..., return_index=True)`
with 32 KiB chunks and passed the returned GPU index to `decompress_zlib_bytes`.
Times include transfers, checks and index creation. The separate index
adds 8,200 bytes for a 64 MiB input. CPU used single-threaded Python zlib.

The tables show **cold / warm median milliseconds**. We timed each full
round trip directly. Standalone decode times use an existing stream and,
on CUDA, a ready index. Encoded sizes exclude the index.

### 64 MiB inputs

| Workload | Method | Stream / input | Compress | Decode | Round trip |
| --- | --- | ---: | ---: | ---: | ---: |
| Gaussian float32 | CUDA | 92.629% | 13.93 / 11.80 | 9.55 / 7.15 | 21.50 / 18.99 |
| Gaussian float32 | zlib 1 | 92.887% | 3078.99 / 3032.94 | 481.57 / 473.66 | 3563.61 / 3508.17 |
| Gaussian float32 | zlib 6 | 92.617% | 3392.85 / 3372.95 | 473.60 / 466.33 | 3868.71 / 3840.36 |
| 32-bit counters | CUDA | 34.621% | 10.20 / 8.13 | 8.05 / 5.87 | 16.12 / 13.92 |
| 32-bit counters | zlib 1 | 34.589% | 1070.16 / 1069.75 | 347.66 / 350.90 | 1417.26 / 1401.06 |
| 32-bit counters | zlib 6 | 34.576% | 7670.80 / 7682.51 | 349.19 / 351.73 | 8022.19 / 8016.97 |
| Generated text | CUDA | 13.179% | 10.16 / 7.42 | 7.57 / 6.12 | 16.19 / 13.26 |
| Generated text | zlib 1 | 12.121% | 315.85 / 304.95 | 208.09 / 172.34 | 523.92 / 477.87 |
| Generated text | zlib 6 | 10.293% | 984.55 / 974.61 | 197.28 / 157.96 | 1182.01 / 1132.62 |
| Zeros | CUDA | 0.153% | 6.56 / 4.37 | 6.64 / 4.56 | 11.14 / 8.76 |
| Zeros | zlib 1 | 0.436% | 145.80 / 143.55 | 133.58 / 134.87 | 280.75 / 279.24 |
| Zeros | zlib 6 | 0.097% | 333.32 / 330.25 | 309.26 / 307.78 | 643.60 / 638.30 |
| Random bytes | CUDA | 100.015% | 11.92 / 9.72 | 10.84 / 8.65 | 20.94 / 18.65 |
| Random bytes | zlib 1 | 100.030% | 2096.30 / 2097.86 | 131.24 / 132.20 | 2226.06 / 2231.54 |
| Random bytes | zlib 6 | 100.031% | 2106.63 / 2100.31 | 134.86 / 134.86 | 2241.31 / 2235.84 |

For a direct decoder comparison, CPU zlib also read the CUDA streams
without using the index. It took **466.87 / 456.93 ms** for float32 and
**354.24 / 353.44 ms** for 32-bit counters. The CUDA decode column above
uses these same streams and their GPU indexes.

### Smaller round trips

| Workload | Input | CUDA | zlib 1 | zlib 6 |
| --- | ---: | ---: | ---: | ---: |
| Gaussian float32 | 64 KiB | 2.97 / 2.33 | 3.01 / 3.71 | 3.22 / 3.91 |
| 32-bit counters | 64 KiB | 2.73 / 2.10 | 1.24 / 1.21 | 7.23 / 8.83 |
| Gaussian float32 | 1 MiB | 3.53 / 2.78 | 54.09 / 51.83 | 59.33 / 56.89 |
| 32-bit counters | 1 MiB | 3.02 / 2.39 | 22.04 / 20.08 | 127.68 / 126.35 |

Cold CUDA calls start with a loaded library and device, cleared JAX caches
and trimmed codec pools. Cold CPU calls run first in fresh workers. Process
startup, imports, input preparation and resets are outside timing. CUDA
used six cold calls and 18 warm calls after two warmups. CPU used three
cold calls and five warm calls after one warmup. Every result was checked
after timing.

[CUDA samples](benchmarks/results/rtx4090-roundtrip-20261220-ab9354d-cuda.json) · [zlib level 1](benchmarks/results/rtx4090-roundtrip-20261220-ab9354d-zlib-1.json) · [zlib level 6](benchmarks/results/rtx4090-roundtrip-20261220-ab9354d-zlib-6.json)

## Indexed decoding

Median **milliseconds** for 64 MiB cuda-zlib streams with 32 KiB chunks.
Each pair timed the same GPU-resident stream with and without its index.
We alternated order for 24 pairs after two warmups. Each checked JIT call
ended when output and status were ready. Compilation, transfers and
byte comparisons were outside timing.

| Workload | Standard ms | Indexed ms | Speedup | Standard peak MiB | Indexed peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16-bit counters | 4.692 | 2.864 | 1.64× | 569.3 | 128.3 |
| 32-bit counters | 2.212 | 1.141 | 1.94× | 545.2 | 128.3 |
| 64-bit counters | 3.315 | 1.002 | 3.31× | 540.9 | 128.3 |
| Gaussian float32 | 4.049 | 2.025 | 2.00× | 568.4 | 128.3 |
| Generated text | 4.097 | 1.904 | 2.15× | 538.6 | 128.3 |
| Zeros | 1.554 | 0.526 | 2.95× | 533.4 | 128.3 |
| Random bytes | 0.785 | 0.474 | 1.65× | 571.6 | 128.3 |

Peak scratch is the CUDA pool high-water mark for a warmed call. It excludes
JAX inputs, outputs and the index. The index adds 8 KiB to the usual two
metadata words at 64 MiB. The largest absolute change in median padded
encode time was 0.032 ms. Both encoders produced identical streams
that decoded with Python zlib.

[Paired samples at 1 and 64 MiB](benchmarks/results/rtx4090-indexed-20261219-e684116.json) · [Earlier measurements](benchmarks/README.md#earlier-measurements)

## Compression to Python bytes

Median **milliseconds** from Python `bytes` to a fresh zlib stream in
Python `bytes`, including upload, encoding, status checks and download.
All three paths used the RTX 4090, 32 KiB chunks and no chunk index.

- **Ordinary** uses `np.asarray(compress_zlib(data)).tobytes()`.
- **Pinned** uses `compress_zlib_host(data).tobytes()`.
- **Direct** uses `compress_zlib_bytes(data)` with CPython development headers.

| Workload | Input | Ordinary cold | Pinned cold | Direct cold | Ordinary warm | Pinned warm | Direct warm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian float32 | 64 KiB | 59.616 | 58.398 | 1.747 | 2.177 | 2.224 | 1.180 |
| 32-bit counters | 64 KiB | 53.593 | 54.478 | 1.702 | 2.115 | 2.146 | 1.143 |
| Gaussian float32 | 1 MiB | 54.617 | 55.059 | 1.985 | 2.349 | 2.245 | 1.411 |
| 32-bit counters | 1 MiB | 53.688 | 53.357 | 1.846 | 2.168 | 2.141 | 1.245 |
| Gaussian float32 | 64 MiB | 159.564 | 119.705 | 14.053 | 113.379 | 74.429 | 11.441 |
| 32-bit counters | 64 MiB | 83.651 | 78.306 | 10.094 | 35.208 | 37.967 | 7.735 |
| 16-bit counters | 64 MiB | 167.440 | 123.947 | 14.697 | 116.051 | 76.063 | 11.676 |
| 64-bit counters | 64 MiB | 65.557 | 65.747 | 12.106 | 18.116 | 16.566 | 9.249 |
| Generated text | 64 MiB | 61.302 | 59.440 | 9.356 | 16.453 | 14.729 | 7.179 |
| Zeros | 64 MiB | 56.257 | 54.987 | 6.123 | 7.271 | 7.291 | 3.823 |
| Random bytes | 64 MiB | 124.890 | 81.479 | 12.438 | 118.546 | 76.631 | 9.374 |

Each path ran six **cold** calls with JAX compilation caches cleared and
codec pools trimmed before each call. The native library and CUDA context
were already loaded. Timing excludes resets and includes any per-shape JAX
compilation. **Warm** medians use 18 calls per path after two warmups.
Both phases cycled through all six call orders. Each result matched the
same reference stream byte for byte. Python zlib decoded the reference
back to the original input outside timing.

On 64 MiB inputs, direct compression overlapped uploads with encoding and
reused a 64 MiB token buffer. Its [GPU pool](examples/README.md#gpu-workspace)
peaked at **264.3 MiB**, including input and output buffers. We measured
the peak in a separate warm call for each workload.

Call order affected pinned copies. For 64 MiB of 32-bit counters, warm
pinned times ranged from 15.66 to 38.49 ms. Direct times ranged from
7.65 to 7.79 ms. See the [samples and call order](benchmarks/results/rtx4090-compress-bytes-20261220-fa16593.json).

## Python bytes output

Median **milliseconds** from a compressed stream in host memory to fresh
Python `bytes`. CPU zlib used `zlib.decompress` on a Threadripper PRO 3995WX.
The RTX 4090 paths used `decompress_zlib_host(...).tobytes()` (pinned)
and `decompress_zlib_bytes` (bytes). Both include upload, decoding, validation
and download. The indexed rows use cuda-zlib streams with 32 KiB chunks.
Each CUDA call uploads the index. CPU zlib reads the same stream without it.
For the two indexed streams below, the bytes path can download completed
chunks while later chunks upload and decode. The call returns only after
the full output passes validation.

| Stream | Workload | Output | CPU warm | Pinned warm | Bytes cold | Bytes warm | Warm vs CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zlib-6 | Gaussian float32 | 64 KiB | 0.374 | 1.278 | 1.152 | 0.619 | 0.60× |
| zlib-6 | Gaussian float32 | 1 MiB | 5.911 | 1.556 | 1.401 | 0.885 | 6.68× |
| zlib-6 | Gaussian float32 | 64 MiB | 468.454 | 68.004 | 13.010 | 11.829 | 39.60× |
| zlib-6 | 32-bit counters | 64 MiB | 341.204 | 61.717 | 10.249 | 7.991 | 42.70× |
| zlib-6 | Generated text | 64 MiB | 157.353 | 60.712 | 10.080 | 8.060 | 19.52× |
| zlib-6 | Zeros | 64 MiB | 307.465 | 59.239 | 9.138 | 6.449 | 47.67× |
| zlib-6 | Random bytes | 64 MiB | 135.503 | 64.941 | 11.637 | 8.754 | 15.48× |
| Indexed | Gaussian float32 | 64 MiB | 468.190 | 65.909 | 9.795 | 7.738 | 60.51× |
| Indexed | 32-bit counters | 64 MiB | 353.238 | 60.677 | 8.274 | 6.454 | 54.73× |

**Cold** is the median of six calls, clearing JAX compilation caches and
trimming codec pools before each call. This includes allocating the pinned
buffer when needed. Process startup, native compilation, CUDA initialization
and the resets are outside timing. **Warm** uses 18 calls per method after
two warmups, cycling through all six orders. Speedup divides warm CPU time
by warm bytes time. Results were checked after timing.

The run used seed `20261009` and CPython development headers. The GPU was
shared, so short calls are sensitive to other activity.

[Raw samples](benchmarks/results/rtx4090-bytes-20261220-1ad12d4.json) · [Earlier measurements](benchmarks/README.md#earlier-measurements)

## Resident checked decoding on RTX 4090

Median **milliseconds** for a warmed `jax.jit` call to
`decompress_zlib_checked`. Timing includes workspace allocation and device
validation and ends when both output and status are ready. Input and output
stay on the GPU. Timing excludes transfers, compilation and host checks.

The first five columns use stdlib zlib level 6. The last column uses
cuda-zlib with 32 KiB chunks on the same 64 MiB of uncompressed data.

| Workload | 64 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB | 64 MiB cuda-zlib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.185 | 0.538 | 1.144 | 1.536 | 2.117 | 1.576 |
| Generated text | 2.191 | 1.312 | 1.429 | 1.775 | 3.139 | 4.176 |
| 16-bit counters | 0.653 | 0.802 | 0.930 | 1.539 | 3.910 | 4.706 |
| 32-bit counters | 0.601 | 0.890 | 0.799 | 1.102 | 2.221 | 2.275 |
| 64-bit counters | 0.716 | 0.785 | 1.043 | 1.196 | 2.343 | 3.356 |
| Gaussian float32 | 0.654 | 0.733 | 0.910 | 1.615 | 4.237 | 4.073 |
| Random bytes | 0.195 | 0.368 | 0.415 | 0.521 | 0.789 | 0.781 |

Each median combines two runs with two warmups per run. Each run timed
12 calls for cuda-zlib streams and for 16- and 64-bit counters, and 16
for the remaining cases. Calls alternated with a comparison build.
Every result passed status and byte checks. The [samples](benchmarks/results/rtx4090-resident-fd4a826.csv)
include stream hashes and the Git tree ID for `src/cuda_zlib`.

See the [Nsight stage breakdown](PROFILING.md#kernel-time-by-stage).

## Single-stream results on RTX 4090

This earlier comparison used `decompress_zlib_host(...).tobytes()` on CUDA.
For direct Python output, see [compression](#compression-to-python-bytes)
and [decompression](#python-bytes-output).
Both paths start and finish with Python `bytes`. **Speedup** divides median
CPU time by median CUDA time, so values above 1× favor CUDA. Compression
compares with CPU zlib level 1. Both decoders use identical level-6 streams.
CUDA timings include transfers, allocations, status checks and byte copies.

| Workload | Encode 64 KiB | Encode 1 MiB | Encode 64 MiB | Decode 64 KiB | Decode 1 MiB | Decode 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.11× | 1.95× | 17.19× | 0.27× | 2.58× | 5.02× |
| Generated text | 0.15× | 2.21× | 18.70× | 0.04× | 0.77× | 3.04× |
| Integer counters | 0.57× | 7.77× | 19.03× | 0.20× | 2.43× | 5.12× |
| Gaussian float32 | 1.50× | 19.71× | 24.98× | 0.30× | 3.96× | 6.52× |
| Random bytes | 1.30× | 17.24× | 16.12× | 0.04× | 0.46× | 1.33× |

CPU zlib decoded every 64 KiB workload faster in this comparison.
The [64 KiB repeat run](benchmarks/results/rtx4090-64kib-repeat-20261219-fd4a826.json)
shows how short calls vary.

![Host compression and decompression speedups at 64 MiB](benchmarks/figures/cpu-speedup.png)

The [single-stream report](benchmarks/results/rtx4090-20261219-fd4a826.json)
contains 15 CUDA and five CPU samples per case after one warmup.
Each workflow's last output was checked against the input outside timing.
Compression used `np.asarray(compress_zlib(...)).tobytes()`.

### 64 MiB encoded size

Each percentage is compressed bytes divided by original bytes. Lower is
smaller. CUDA uses independent 32 KiB chunks and has no compression level.

| Workload | CUDA | CPU level 1 | CPU level 6 |
| --- | ---: | ---: | ---: |
| Zeros | 0.153% | 0.436% | 0.097% |
| Generated text | 13.179% | 12.121% | 10.293% |
| Integer counters | 34.621% | 34.589% | 34.576% |
| Gaussian float32 | 92.629% | 92.887% | 92.617% |
| Random bytes | 100.015% | 100.030% | 100.031% |

### Pinned compression output

`compress_zlib_host` transfers only the exact stream into pinned memory.
In a separate [16-pair comparison](benchmarks/results/host-outputs/rtx4090-compression-20261219-fd4a826.csv)
on 64 MiB of float32, this took **69.76 ms** at the median, compared with
**116.57 ms** via `np.asarray`. Both paths returned fresh Python bytes.
The run alternated call order and checked every stream after timing.

## Consumer output formats on RTX 4090

Median **milliseconds** to decode host-resident level-6 streams of Gaussian
float32. Each series used two warmups and 12 interleaved samples.
CPU arrays and views share the bytes returned by `zlib.decompress`.
On CUDA, `decompress_zlib_host` returns a pinned NumPy array that
`memoryview` can share. Calling `.tobytes()` allocates and copies the output.

| Raw size | CPU array | CUDA array | CPU view | CUDA view | CPU bytes | CUDA bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 0.378 | 1.317 | 0.376 | 1.321 | 0.378 | 1.318 |
| 1 MiB | 5.912 | 1.478 | 5.899 | 1.466 | 5.900 | 1.568 |
| 64 MiB | 465.410 | 14.620 | 465.244 | 14.735 | 466.060 | 67.002 |

At 64 MiB, returning the array saved about **52 ms** per CUDA call.
See the [samples](benchmarks/results/host-outputs/rtx4090-float32-20261219-fd4a826.json)
and [file example](examples/decompress_file.py). File I/O was outside timing.

## Independent small files on RTX 4090

Batching amortizes dispatch and transfer costs. The table shows
**microseconds per file** for 128 independent 64 KiB files, dividing the
median of seven completed batches by 128. Both paths start and end with
Python `bytes`. CPU compression used level 1. Both decoders read the same
level-6 streams.

| Workload | CPU encode | CUDA encode | CPU decode | CUDA decode |
| --- | ---: | ---: | ---: | ---: |
| Zeros | 106.63 | 39.11 | 206.45 | 16.71 |
| Generated text | 250.60 | 49.44 | 91.84 | 37.39 |
| Random bytes | 1740.87 | 50.07 | 35.08 | 43.62 |

For this batch size, CUDA decode throughput relative to CPU zlib was
12.35× on zeros, 2.46× on text and 0.80× on random bytes. The
[batch report](benchmarks/results/small-batch-rtx4090-20261219-fd4a826.json)
also covers 256 B and 4 KiB files, counts of 1, 8 and 32, and GPU-resident
calls. Each file has independent history and checksum.

## Recorded CUDA results

The Linux workstation used driver 610.57.04, CUDA compiler 12.1.105
targeting `sm_89`, Python 3.12.8, NumPy 2.2.6 and JAX/JAXlib 0.11.2.
CPU comparisons used single-threaded stdlib zlib 1.3.1 on that host.

Steady-state timings exclude startup and compilation. In the
[single-stream run](benchmarks/results/rtx4090-20261219-fd4a826.json)
with a cached library, imports and CUDA initialization took 0.951 s.
Loading and registering the codec took 0.009 s. The pool retained
576 MiB with no live scratch allocations. See [GPU workspace](examples/README.md#gpu-workspace).

The synthetic inputs are zeros, repeating ASCII request records,
little-endian unsigned counters, little-endian Gaussian float32 and uniform
random bytes. The default seed was `20261008` unless specified. Batches add the file
index to that seed. The text and zero generators produce identical files within a batch.
Counters start at zero and wrap at their respective widths. All counters
are 32-bit unless labeled otherwise. To generate `size` bytes of 16- or
64-bit counters, use `np.arange(size // width, dtype=f"<u{width}").tobytes()`
with `width` set to 2 or 8.

The [resident figure data](benchmarks/results/resident-checked-rtx4090-20261219-fd4a826.json)
come from a separate run with six sizes and 31 samples per case. The
[publication settings](benchmarks/figures/publication.json) identify the
measured source for each set of figures.

<details>
<summary>Download figures in PNG, SVG or PDF</summary>

| Figure | Formats |
| --- | --- |
| CPU speedup | [PNG](benchmarks/figures/cpu-speedup.png) · [SVG](benchmarks/figures/cpu-speedup.svg) · [PDF](benchmarks/figures/cpu-speedup.pdf) |
| Encoded size | [PNG](benchmarks/figures/encoded-size.png) · [SVG](benchmarks/figures/encoded-size.svg) · [PDF](benchmarks/figures/encoded-size.pdf) |
| Compression throughput | [PNG](benchmarks/figures/compression-throughput.png) · [SVG](benchmarks/figures/compression-throughput.svg) · [PDF](benchmarks/figures/compression-throughput.pdf) |
| Decompression throughput | [PNG](benchmarks/figures/decompression-throughput.png) · [SVG](benchmarks/figures/decompression-throughput.svg) · [PDF](benchmarks/figures/decompression-throughput.pdf) |
| Decode by stream layout | [PNG](benchmarks/figures/decode-stream-layout.png) · [SVG](benchmarks/figures/decode-stream-layout.svg) · [PDF](benchmarks/figures/decode-stream-layout.pdf) |
| Host output latency | [PNG](benchmarks/figures/host-outputs/host-output-latency.png) · [SVG](benchmarks/figures/host-outputs/host-output-latency.svg) · [PDF](benchmarks/figures/host-outputs/host-output-latency.pdf) |
| Resident checked decode | [PNG](benchmarks/figures/resident-checked.png) · [SVG](benchmarks/figures/resident-checked.svg) · [PDF](benchmarks/figures/resident-checked.pdf) |
| Batch zeros, host bytes | [PNG](benchmarks/figures/small-batch/rtx4090-zeros-host-bytes.png) · [SVG](benchmarks/figures/small-batch/rtx4090-zeros-host-bytes.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-zeros-host-bytes.pdf) |
| Batch zeros, resident | [PNG](benchmarks/figures/small-batch/rtx4090-zeros-resident.png) · [SVG](benchmarks/figures/small-batch/rtx4090-zeros-resident.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-zeros-resident.pdf) |
| Batch text, host bytes | [PNG](benchmarks/figures/small-batch/rtx4090-text-host-bytes.png) · [SVG](benchmarks/figures/small-batch/rtx4090-text-host-bytes.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-text-host-bytes.pdf) |
| Batch text, resident | [PNG](benchmarks/figures/small-batch/rtx4090-text-resident.png) · [SVG](benchmarks/figures/small-batch/rtx4090-text-resident.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-text-resident.pdf) |
| Batch random, host bytes | [PNG](benchmarks/figures/small-batch/rtx4090-random-host-bytes.png) · [SVG](benchmarks/figures/small-batch/rtx4090-random-host-bytes.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-random-host-bytes.pdf) |
| Batch random, resident | [PNG](benchmarks/figures/small-batch/rtx4090-random-resident.png) · [SVG](benchmarks/figures/small-batch/rtx4090-random-resident.svg) · [PDF](benchmarks/figures/small-batch/rtx4090-random-resident.pdf) |

</details>

## Reproduce

The [benchmark guide](benchmarks/README.md) covers the environment,
[Python bytes and indexed measurements](benchmarks/README.md#single-stream-comparisons)
and [size sweeps](benchmarks/README.md#size-sweeps-and-batches).
For an independent CPU-only run, see the [Apple M4 Max baselines](benchmarks/CPU_BASELINES.md).

### Regenerate the published figures

Follow the [rendering instructions](benchmarks/README.md#regenerate-the-published-figures).
To verify existing exports and their source data without CUDA, run
`python benchmarks/verify_figures.py` from the repository root.
