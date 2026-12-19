# RTX 4090 benchmarks

The cost of moving data often determines whether CUDA helps. Choose the
measurement that matches your application.

| Where the data lives | Measurement | Measured source |
| --- | --- | --- |
| Arrays stay on the GPU | [Checked decode latency](#resident-checked-decoding-on-rtx-4090) | [Package](src/cuda_zlib) tree `95b44b8` |
| Python `bytes` in and out | [Single-stream speedup over CPU zlib](#single-stream-results-on-rtx-4090) and [encoded size](#64-mib-encoded-size) | [`d1ceefd`](https://github.com/xangma/cuda-zlib/tree/d1ceefdd050d68615c34624938d0b94b64a3310a) |
| CPU consumers can use a buffer | [Pinned output and copy costs](#consumer-output-formats-on-rtx-4090) | `d1ceefd` |
| Many small files | [Batch latency per file](#independent-small-files-on-rtx-4090) | `d1ceefd` |

The resident measurements were taken on 2026-12-19. Host comparisons
and plots use the earlier revision measured on 2026-12-18. All runs used
a shared RTX 4090. Sizes refer to uncompressed data.

## Resident checked decoding on RTX 4090

Median **milliseconds** for a warmed `jax.jit` call to
`decompress_zlib_checked` on a stdlib zlib level-6 stream. The input stays
on the GPU. Timing includes workspace allocation and device validation
and ends when both output and status are ready. Uploads, downloads,
compilation and host checks are excluded.

| Workload | 64 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.203 | 0.558 | 1.144 | 1.529 | 2.146 |
| Generated text | 2.158 | 1.393 | 1.520 | 1.895 | 3.378 |
| 16-bit counters | 1.388 | 1.683 | 2.060 | 3.401 | 8.584 |
| 32-bit counters | 0.901 | 1.417 | 1.331 | 2.327 | 4.214 |
| 64-bit counters | 5.546 | 1.190 | 1.952 | 6.141 | 8.904 |
| Gaussian float32 | 0.727 | 0.836 | 1.057 | 2.207 | 7.163 |
| Random bytes | 0.201 | 0.349 | 0.403 | 0.488 | 0.811 |

Each median combines two runs with two warmups per run. Each run
timed 12 calls for 16- and 64-bit counters and 16 for other workloads.
Calls alternated with a comparison build. Every result passed status
and byte checks. The [samples](benchmarks/results/rtx4090-resident-95b44b8.csv)
include stream hashes and the Git tree ID for `src/cuda_zlib`.

Stream layout matters. For **8 MiB encoded by cuda-zlib** with 32 KiB
chunks, 24 calls gave medians of **1.177 ms** for generated text,
**1.606 ms** for 32-bit counters and **1.746 ms** for float32.
See the [Nsight stage breakdown](PROFILING.md#kernel-time-by-stage).

## Single-stream results on RTX 4090

Both paths start and finish with Python `bytes`. **Speedup** divides median
CPU time by median CUDA time, so values above 1× favor CUDA. Compression
compares with CPU zlib level 1. Both decoders use identical level-6 streams.
CUDA timings include transfers, allocations, status checks and byte copies.

| Workload | Encode 64 KiB | Encode 1 MiB | Encode 64 MiB | Decode 64 KiB | Decode 1 MiB | Decode 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.11× | 2.09× | 17.33× | 0.24× | 2.60× | 4.93× |
| Generated text | 0.13× | 2.23× | 18.31× | 0.04× | 0.22× | 2.59× |
| Integer counters | 0.57× | 7.71× | 19.22× | 0.06× | 1.00× | 4.49× |
| Gaussian float32 | 1.50× | 20.55× | 25.17× | 0.19× | 2.21× | 6.15× |
| Random bytes | 1.48× | 16.89× | 16.71× | 0.04× | 0.46× | 1.31× |

CPU zlib decoded all five 64 KiB inputs faster. At 64 MiB, CUDA led on
all five inputs in both directions. At 1 MiB, counter decoding was nearly
tied at 4.94 ms on CUDA and 4.92 ms on CPU. The measured sizes do not
establish a crossover point. Short calls varied in a
[repeat run](benchmarks/results/rtx4090-64kib-repeat-20261218.json).

![Host compression and decompression speedups at 64 MiB](benchmarks/figures/cpu-speedup.png)

The [single-stream report](benchmarks/results/rtx4090-20261218.json)
contains 15 CUDA and five CPU samples per case after one warmup.
Each workflow's last output was checked against the input outside timing.
Compression used `np.asarray(compress_zlib(...)).tobytes()` and decoding
used `decompress_zlib_host(...).tobytes()`.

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

If you need compressed data on the host, `compress_zlib_host` transfers
only the exact stream into pinned memory. In a separate [16-pair comparison](benchmarks/results/host-outputs/rtx4090-compression.csv)
on 64 MiB of float32, this took **69.59 ms** at the median, compared with
**116.32 ms** via `np.asarray`. Both paths returned fresh Python bytes.
The run alternated call order and checked every stream after timing.

## Consumer output formats on RTX 4090

Median **milliseconds** to decode host-resident level-6 streams of Gaussian
float32. Each series used two warmups and 12 interleaved samples.
CPU arrays and views share the bytes returned by `zlib.decompress`.
On CUDA, `decompress_zlib_host` returns a pinned NumPy array that
`memoryview` can share. Calling `.tobytes()` allocates and copies the output.

| Raw size | CPU array | CUDA array | CPU view | CUDA view | CPU bytes | CUDA bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 0.469 | 2.489 | 0.466 | 2.472 | 0.471 | 2.510 |
| 1 MiB | 5.915 | 2.576 | 5.901 | 2.568 | 5.908 | 2.647 |
| 64 MiB | 466.799 | 19.029 | 467.015 | 19.039 | 466.534 | 71.471 |

At 64 MiB, accepting a buffer saved about **52 ms** per CUDA call.
See the [samples](benchmarks/results/host-outputs/rtx4090-float32.json)
and [file example](examples/decompress_file.py). File I/O was outside timing.

## Independent small files on RTX 4090

Batching amortizes dispatch and transfer costs. The table shows
**microseconds per file** for 128 independent 64 KiB files, dividing the
median of seven completed batches by 128. Both paths start and end with
Python `bytes`. CPU compression used level 1. Both decoders read the same
level-6 streams.

| Workload | CPU encode | CUDA encode | CPU decode | CUDA decode |
| --- | ---: | ---: | ---: | ---: |
| Zeros | 105.16 | 39.24 | 203.01 | 16.43 |
| Generated text | 252.47 | 50.77 | 93.07 | 37.23 |
| Random bytes | 1723.55 | 52.00 | 34.89 | 38.67 |

CUDA achieved 2.50× CPU decode throughput on text. CPU zlib still led on random
bytes. The [batch report](benchmarks/results/small-batch-rtx4090-20261218.json)
also covers 256 B and 4 KiB files, counts of 1, 8 and 32, and GPU-resident
calls. Each file has independent history and checksum.

## Recorded CUDA results

The shared Linux workstation used an NVIDIA GeForce RTX 4090 and an AMD
Ryzen Threadripper PRO 3995WX. CPU measurements used single-threaded stdlib
zlib 1.3.1 on the same host. The environment used driver 610.57.04, CUDA
compiler 12.1.105 targeting `sm_89`, Python 3.12.8, NumPy 2.2.6 and
JAX/JAXlib 0.11.2. Steady-state timings exclude startup and compilation.
With a cached library, the single-stream run took 0.922 s for imports and
CUDA initialization and 0.008 s to load and register the codec. The pool
retained 576 MiB after the run with no live scratch allocations.
See [workspace limits](README.md#stream-and-memory-limits).

The synthetic inputs are zeros, repeating ASCII request records,
little-endian unsigned counters, little-endian Gaussian float32 and uniform
random bytes. The seed was `20261008`. Batches add the file index to that
seed. The text and zero generators produce identical files within a batch.
Counters start at zero and wrap at their respective widths. All counters
are 32-bit unless labeled otherwise. To generate `size` bytes of 16- or
64-bit counters, use `np.arange(size // width, dtype=f"<u{width}").tobytes()`
with `width` set to 2 or 8.

The figures below use `d1ceefd`. The [resident report](benchmarks/results/resident-checked-rtx4090-20261218.json)
for this revision covers six sizes and 31 samples per case. The
[publication settings](benchmarks/figures/publication.json) identify the
source and reports for the figures.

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

Run from a clean checkout of the desired revision with [CUDA and JAX installed](README.md#installation).
For the resident table, `git rev-parse HEAD:src/cuda_zlib` should start with
`95b44b8`. The command below times one build. Use commit `d1ceefd` for
the other measurements.

```sh
out="$(mktemp -d)"
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=1073741824
python -c "import cuda_zlib; cuda_zlib.compile_kernels(0)"
python benchmarks/profile_resident.py --sizes 65536 1048576 4194304 16777216 67108864 \
  --workloads zeros text uint32 float32 random --seed 20261008 --samples 32 \
  --output "$out/resident.json"
python benchmarks/benchmark.py --sizes 65536 1048576 67108864 --samples 15 \
  --cpu-samples 5 --seed 20261008 --output "$out/single.json"
python benchmarks/small_batch.py --sizes 256 4096 65536 --counts 1 8 32 128 \
  --workloads zeros text random --samples 7 --seed 20261008 --roundtrip \
  --output "$out/batch.json"
python benchmarks/host_outputs.py --source-revision "$(git rev-parse HEAD)" \
  --workload float32 --samples 12 --warmups 2 --seed 20261008 --order-seed 20261009 \
  --output "$out/host.json"
python benchmarks/compare_compression_outputs.py --output "$out/compression.csv"
```

For the `d1ceefd` resident figure use `--samples 31` and
`--sizes 65536 131072 262144 1048576 8388608 67108864`. The single-stream
and batch commands accept `--cpu-only` with NumPy installed.

### Regenerate the published figures

Use the checkout containing the published reports. The figures were
rendered with Matplotlib 3.11.2 and NumPy 2.5.3. To verify existing exports
without rendering, run only the last command.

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
