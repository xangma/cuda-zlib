# RTX 4090 benchmarks

The cost of moving data often determines whether CUDA helps. Choose the
measurement that matches your application.

All benchmarks on this page were measured on a shared RTX 4090 on
2026-12-19 with [package tree `0f7249b`](src/cuda_zlib). Sizes refer to
uncompressed data.

| Where the data lives | Measurement |
| --- | --- |
| Arrays stay on the GPU | [Checked decode latency](#resident-checked-decoding-on-rtx-4090) |
| Python `bytes` in and out | [Single-stream speedup over CPU zlib](#single-stream-results-on-rtx-4090) and [encoded size](#64-mib-encoded-size) |
| CPU consumers can use a buffer | [Pinned output and copy costs](#consumer-output-formats-on-rtx-4090) |
| Many small files | [Batch latency per file](#independent-small-files-on-rtx-4090) |

## Resident checked decoding on RTX 4090

Median **milliseconds** for a warmed `jax.jit` call to
`decompress_zlib_checked` on a stdlib zlib level-6 stream. The input stays
on the GPU. Timing includes workspace allocation and device validation
and ends when both output and status are ready. Uploads, downloads,
compilation and host checks are excluded.

| Workload | 64 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.188 | 0.536 | 1.140 | 1.548 | 2.128 |
| Generated text | 2.193 | 1.340 | 1.472 | 1.811 | 3.127 |
| 16-bit counters | 0.665 | 0.784 | 0.921 | 1.557 | 3.931 |
| 32-bit counters | 0.604 | 0.888 | 0.775 | 1.073 | 2.221 |
| 64-bit counters | 0.702 | 0.767 | 1.038 | 1.190 | 2.375 |
| Gaussian float32 | 0.693 | 0.770 | 0.958 | 1.818 | 5.516 |
| Random bytes | 0.190 | 0.357 | 0.408 | 0.501 | 0.786 |

Each median combines two runs with two warmups per run. Each run
timed 12 calls for 16- and 64-bit counters and 16 for other workloads.
Calls alternated with a comparison build. Every result passed status
and byte checks. The [samples](benchmarks/results/rtx4090-resident-0f7249b.csv)
include stream hashes and the Git tree ID for `src/cuda_zlib`.

Stream layout matters. For **8 MiB encoded by cuda-zlib** with 32 KiB
chunks, 24 calls gave medians of **1.157 ms** for generated text,
**1.127 ms** for 32-bit counters and **1.664 ms** for float32.
See the [Nsight stage breakdown](PROFILING.md#kernel-time-by-stage).

## Single-stream results on RTX 4090

Both paths start and finish with Python `bytes`. **Speedup** divides median
CPU time by median CUDA time, so values above 1× favor CUDA. Compression
compares with CPU zlib level 1. Both decoders use identical level-6 streams.
CUDA timings include transfers, allocations, status checks and byte copies.

| Workload | Encode 64 KiB | Encode 1 MiB | Encode 64 MiB | Decode 64 KiB | Decode 1 MiB | Decode 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.11× | 1.94× | 19.77× | 0.26× | 2.57× | 5.01× |
| Generated text | 0.15× | 2.14× | 19.01× | 0.04× | 0.75× | 3.04× |
| Integer counters | 0.69× | 7.62× | 19.38× | 0.21× | 2.35× | 5.17× |
| Gaussian float32 | 1.49× | 18.97× | 25.04× | 0.29× | 3.65× | 6.48× |
| Random bytes | 1.34× | 17.14× | 16.20× | 0.04× | 0.45× | 1.34× |

For 64 MiB files, CUDA compression achieved 16.20–25.04× the throughput
of zlib level 1. CUDA decompression achieved 1.34–6.48× the throughput
of CPU zlib. At 64 KiB, CPU zlib decoded every workload faster. See the
[64 KiB repeat run](benchmarks/results/rtx4090-64kib-repeat-20261219-0f7249b.json)
for variation on short calls.

![Host compression and decompression speedups at 64 MiB](benchmarks/figures/cpu-speedup.png)

The [single-stream report](benchmarks/results/rtx4090-20261219-0f7249b.json)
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
only the exact stream into pinned memory. In a separate [16-pair comparison](benchmarks/results/host-outputs/rtx4090-compression-20261219-0f7249b.csv)
on 64 MiB of float32, this took **70.06 ms** at the median, compared with
**116.47 ms** via `np.asarray`. Both paths returned fresh Python bytes.
The run alternated call order and checked every stream after timing.

## Consumer output formats on RTX 4090

Median **milliseconds** to decode host-resident level-6 streams of Gaussian
float32. Each series used two warmups and 12 interleaved samples.
CPU arrays and views share the bytes returned by `zlib.decompress`.
On CUDA, `decompress_zlib_host` returns a pinned NumPy array that
`memoryview` can share. Calling `.tobytes()` allocates and copies the output.

| Raw size | CPU array | CUDA array | CPU view | CUDA view | CPU bytes | CUDA bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 0.375 | 1.297 | 0.375 | 1.290 | 0.378 | 1.305 |
| 1 MiB | 5.903 | 1.448 | 5.896 | 1.442 | 5.889 | 1.529 |
| 64 MiB | 467.345 | 16.610 | 467.189 | 16.562 | 467.361 | 69.450 |

At 64 MiB, returning the array saved about **53 ms** per CUDA call.
See the [samples](benchmarks/results/host-outputs/rtx4090-float32-20261219-0f7249b.json)
and [file example](examples/decompress_file.py). File I/O was outside timing.

## Independent small files on RTX 4090

Batching amortizes dispatch and transfer costs. The table shows
**microseconds per file** for 128 independent 64 KiB files, dividing the
median of seven completed batches by 128. Both paths start and end with
Python `bytes`. CPU compression used level 1. Both decoders read the same
level-6 streams.

| Workload | CPU encode | CUDA encode | CPU decode | CUDA decode |
| --- | ---: | ---: | ---: | ---: |
| Zeros | 105.23 | 39.85 | 203.05 | 16.38 |
| Generated text | 252.07 | 50.51 | 92.61 | 38.18 |
| Random bytes | 1727.56 | 53.76 | 34.92 | 38.15 |

For this batch size, CUDA decode throughput relative to CPU zlib was
12.39× on zeros, 2.43× on text and 0.92× on random bytes. The
[batch report](benchmarks/results/small-batch-rtx4090-20261219-0f7249b.json)
also covers 256 B and 4 KiB files, counts of 1, 8 and 32, and GPU-resident
calls. Each file has independent history and checksum.

## Recorded CUDA results

The shared Linux workstation used an NVIDIA GeForce RTX 4090 and an AMD
Ryzen Threadripper PRO 3995WX. CPU measurements used single-threaded stdlib
zlib 1.3.1 on the same host. The environment used driver 610.57.04, CUDA
compiler 12.1.105 targeting `sm_89`, Python 3.12.8, NumPy 2.2.6 and
JAX/JAXlib 0.11.2. Steady-state timings exclude startup and compilation.
With a cached library, imports and CUDA initialization took
0.953 s. Loading and registering the codec took 0.009 s. The pool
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

The [resident figure data](benchmarks/results/resident-checked-rtx4090-20261219-0f7249b.json)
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

Run from a clean checkout of the desired revision with [CUDA and JAX installed](README.md#installation).
The recorded source revision is the Git tree ID for `src/cuda_zlib`.
It should start with `0f7249b`. The commands below time one build.

```sh
out="$(mktemp -d)"
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_ZLIB_SOURCE_REVISION="$(git rev-parse HEAD:src/cuda_zlib)"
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
python benchmarks/host_outputs.py --source-revision "$CUDA_ZLIB_SOURCE_REVISION" \
  --workload float32 --samples 12 --warmups 2 --seed 20261008 --order-seed 20261009 \
  --output "$out/host.json"
python benchmarks/compare_compression_outputs.py --output "$out/compression.csv"
```

For the resident figure use `--samples 31` and
`--sizes 65536 131072 262144 1048576 8388608 67108864`. The single-stream
and batch commands accept `--cpu-only` with NumPy installed.

<details>
<summary>Time the 16-bit and 64-bit counter streams</summary>

The resident command above covers the five default workloads. This example
times the other two widths on one build with the same timing boundaries.
It prints the width in bits, the uncompressed size in bytes and the median
in milliseconds.

```python
import statistics
import time
import zlib

import jax
import numpy as np
import cuda_zlib

device = jax.devices("gpu")[0]
host = jax.sharding.SingleDeviceSharding(device, memory_kind="pinned_host")
for width in (2, 8):
    for size in (65536, 1 << 20, 4 << 20, 16 << 20, 64 << 20):
        raw = np.arange(size // width, dtype=f"<u{width}")
        stream = zlib.compress(raw, 6)
        data = jax.device_put(np.frombuffer(stream, np.uint8), device).block_until_ready()
        decode = jax.jit(lambda x: cuda_zlib.decompress_zlib_checked(x, size, device))
        samples = []
        for _ in range(26):
            start = time.perf_counter_ns()
            result, status = jax.block_until_ready(decode(data))
            samples.append((time.perf_counter_ns() - start) / 1e6)
            assert not np.asarray(status).any()
            assert np.array_equal(jax.device_put(result, host), raw.view(np.uint8))
            del result, status
        print(8 * width, size, statistics.median(samples[2:]))
```

</details>

### Regenerate the published figures

Use the checkout containing the published reports. The figures were
rendered with Matplotlib 3.11.2 and NumPy 2.5.3. To verify existing exports
without rendering, run only the last command.

```sh
python benchmarks/plot_results.py --input benchmarks/results/rtx4090-20261219-0f7249b.json
python benchmarks/plot_small_batch.py benchmarks/results/small-batch-rtx4090-20261219-0f7249b.json \
  --output-dir benchmarks/figures/small-batch --prefix rtx4090
python benchmarks/plot_resident.py benchmarks/results/resident-checked-rtx4090-20261219-0f7249b.json \
  --output-dir benchmarks/figures
python benchmarks/plot_host_outputs.py --input benchmarks/results/host-outputs/rtx4090-float32-20261219-0f7249b.json \
  --output-dir benchmarks/figures/host-outputs --prefix rtx4090
python benchmarks/verify_figures.py
```
