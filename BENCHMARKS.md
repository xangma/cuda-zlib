# RTX 4090 benchmarks

The cost of moving data often determines whether CUDA helps. Choose the
measurement that matches your application.

Measurements used a shared RTX 4090. Sizes refer to uncompressed data.
The Python bytes comparison was measured on 2026-12-20 with
[package tree `3ed7f21`](src/cuda_zlib). Other results are from 2026-12-19.
The GPU-resident index comparison uses [package tree `e684116`](https://github.com/xangma/cuda-zlib/tree/35e0c3d2d6e8300997bfeaa87e1b862939f1a951/src/cuda_zlib).
The earlier size sweeps and figures use
[package tree `fd4a826`](benchmarks/sources/fd4a82651a141c68f8af13748b01c79900952a26/src/cuda_zlib).
Each speedup compares medians from the same experiment.

| Where the data lives | Measurement |
| --- | --- |
| Arrays stay on the GPU | [Optional chunk index](#indexed-decoding) and [checked decode latency](#resident-checked-decoding-on-rtx-4090) |
| Python `bytes` in and out | [Python bytes output](#python-bytes-output), [earlier CPU comparison](#single-stream-results-on-rtx-4090) and [encoded size](#64-mib-encoded-size) |
| CPU consumers can use a buffer | [Pinned output and copy costs](#consumer-output-formats-on-rtx-4090) |
| Many small files | [Batch latency per file](#independent-small-files-on-rtx-4090) |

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

[Paired samples at 1 and 64 MiB](benchmarks/results/rtx4090-indexed-20261219-e684116.json) · [Earlier samples at `5c2ca56`](benchmarks/results/rtx4090-indexed-20261219-5c2ca56.json)

## Python bytes output

Median **milliseconds** from a compressed stream in host memory to fresh
Python `bytes`. CPU zlib used `zlib.decompress` on a Threadripper PRO 3995WX.
The RTX 4090 paths used `decompress_zlib_host(...).tobytes()` (pinned)
and `decompress_zlib_bytes` (bytes). Both include upload, decoding, validation
and download. The indexed rows use cuda-zlib streams with 32 KiB chunks.
Each CUDA call uploads the index. CPU zlib reads the same stream without it.
For the two indexed streams below, the bytes path overlaps GPU decoding
with both transfers. It validates the entire result before returning it.

| Stream | Workload | Output | CPU warm | Pinned warm | Bytes cold | Bytes warm | Warm vs CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zlib-6 | Gaussian float32 | 64 KiB | 0.384 | 1.462 | 1.174 | 0.632 | 0.61× |
| zlib-6 | Gaussian float32 | 1 MiB | 6.079 | 1.748 | 1.443 | 0.928 | 6.55× |
| zlib-6 | Gaussian float32 | 64 MiB | 475.209 | 70.251 | 14.273 | 12.083 | 39.33× |
| zlib-6 | 32-bit counters | 64 MiB | 341.102 | 61.443 | 10.132 | 7.911 | 43.12× |
| zlib-6 | Generated text | 64 MiB | 157.232 | 60.955 | 10.088 | 8.025 | 19.59× |
| zlib-6 | Zeros | 64 MiB | 307.673 | 58.984 | 9.063 | 6.528 | 47.13× |
| zlib-6 | Random bytes | 64 MiB | 146.060 | 68.934 | 12.498 | 9.118 | 16.02× |
| Indexed | Gaussian float32 | 64 MiB | 466.760 | 65.106 | 11.668 | 8.727 | 53.48× |
| Indexed | 32-bit counters | 64 MiB | 352.759 | 60.452 | 8.547 | 6.770 | 52.11× |

**Cold** is the median of six calls, clearing JAX compilation caches and
trimming codec pools before each call. This includes allocating the pinned
buffer when needed. Process startup, native compilation, CUDA initialization
and the resets are outside timing. **Warm** uses 18 calls per method after
two warmups, cycling through all six orders. Speedup divides warm CPU time
by warm bytes time. Results were checked after timing.

The run used seed `20261009` and CPython development headers. The GPU was
shared, so short calls are sensitive to other activity.

[Samples](benchmarks/results/rtx4090-bytes-20261220-3ed7f21.json) · [Earlier samples at `8c795e8`](benchmarks/results/rtx4090-bytes-20261220-8c795e8.json) · [Samples at `c6eeba5`](benchmarks/results/rtx4090-bytes-20261219-c6eeba5.json) · [Samples at `b65e03b`](benchmarks/results/rtx4090-bytes-20261219-b65e03b.json) · [Samples at `5c2ca56`](benchmarks/results/rtx4090-bytes-20261219-5c2ca56.json)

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
For the current decoder, see [Python bytes output](#python-bytes-output).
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

For 64 MiB files, CUDA compression achieved 16.12–24.98× the throughput
of zlib level 1. CUDA decompression achieved 1.33–6.52× the throughput
of CPU zlib. At 64 KiB, CPU zlib decoded every workload faster. See the
[64 KiB repeat run](benchmarks/results/rtx4090-64kib-repeat-20261219-fd4a826.json)
for variation on short calls.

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

If you need compressed data on the host, `compress_zlib_host` transfers
only the exact stream into pinned memory. In a separate [16-pair comparison](benchmarks/results/host-outputs/rtx4090-compression-20261219-fd4a826.csv)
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

The shared Linux workstation used an NVIDIA GeForce RTX 4090 and an AMD
Ryzen Threadripper PRO 3995WX. CPU measurements used single-threaded stdlib
zlib 1.3.1 on the same host. The environment used driver 610.57.04, CUDA
compiler 12.1.105 targeting `sm_89`, Python 3.12.8, NumPy 2.2.6 and
JAX/JAXlib 0.11.2. Steady-state timings exclude startup and compilation.
With a cached library, imports and CUDA initialization took
0.951 s. Loading and registering the codec took 0.009 s. The pool
retained 576 MiB after the run with no live scratch allocations.
See [workspace limits](README.md#stream-and-memory-limits).

The synthetic inputs are zeros, repeating ASCII request records,
little-endian unsigned counters, little-endian Gaussian float32 and uniform
random bytes. The seed was `20261008` unless specified. Batches add the file index to that
seed. The text and zero generators produce identical files within a batch.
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

Run from a clean checkout of the desired revision with [CUDA and JAX installed](README.md#installation).
The recorded source revision is the Git tree ID for `src/cuda_zlib`.
Use the tree identified above for the measurement you want to repeat.
The two comparison scripts require the index and Python bytes APIs. To repeat
the earlier size sweeps at `cb3c0db`, skip those two scripts.

```sh
out="$(mktemp -d)"
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_ZLIB_SOURCE_REVISION="$(git rev-parse HEAD:src/cuda_zlib)"
export CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=1073741824
python -c "import cuda_zlib; cuda_zlib.compile_kernels(0)"
(
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.022 CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=773849088
  python benchmarks/bench_indexed.py --revision "$CUDA_ZLIB_SOURCE_REVISION" --output "$out/indexed.json"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.017 python benchmarks/bench_bytes.py --revision "$CUDA_ZLIB_SOURCE_REVISION" --output "$out/bytes.json"
)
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
<summary>Time the other counter widths and cuda-zlib streams</summary>

Run this example from the repository root. It covers the additional
cases with two warmups and 24 timed calls per case. Compression,
uploads and verification are outside the timed region.

```python
import statistics
import time
import zlib

import jax
import numpy as np
import cuda_zlib
from benchmarks.benchmark import WORKLOADS, make_payload

device = jax.devices("gpu")[0]
host = jax.sharding.SingleDeviceSharding(device, memory_kind="pinned_host")

def measure(name, raw, data):
    data.block_until_ready()
    size = len(raw)
    decode = jax.jit(lambda x: cuda_zlib.decompress_zlib_checked(x, size, device))
    samples = []
    for _ in range(26):
        start = time.perf_counter_ns()
        result, status = jax.block_until_ready(decode(data))
        samples.append((time.perf_counter_ns() - start) / 1e6)
        assert not np.asarray(status).any()
        assert np.array_equal(jax.device_put(result, host), np.frombuffer(raw, np.uint8))
        del result, status
    print(name, size, statistics.median(samples[2:]), "ms")

for width in (2, 8):
    for size in (65536, 1 << 20, 4 << 20, 16 << 20, 64 << 20):
        raw = np.arange(size // width, dtype=f"<u{width}").tobytes()
        stream = np.frombuffer(zlib.compress(raw, 6), np.uint8)
        measure(f"zlib uint{8 * width}", raw, jax.device_put(stream, device))
        if size == 64 << 20:
            encoded = cuda_zlib.compress_zlib(raw, device, chunk_bytes=32768)
            measure(f"cuda-zlib uint{8 * width}", raw, encoded)

for name in WORKLOADS:
    raw = make_payload(name, 64 << 20, 20261008)
    encoded = cuda_zlib.compress_zlib(raw, device, chunk_bytes=32768)
    measure(f"cuda-zlib {name}", raw, encoded)
```

</details>

### Regenerate the published figures

Use the checkout containing the published reports. The figures were
rendered with Matplotlib 3.11.2 and NumPy 2.5.3. To verify existing exports
without rendering, run only the last command.

```sh
python benchmarks/plot_results.py --input benchmarks/results/rtx4090-20261219-fd4a826.json
python benchmarks/plot_small_batch.py benchmarks/results/small-batch-rtx4090-20261219-fd4a826.json \
  --output-dir benchmarks/figures/small-batch --prefix rtx4090
python benchmarks/plot_resident.py benchmarks/results/resident-checked-rtx4090-20261219-fd4a826.json \
  --output-dir benchmarks/figures
python benchmarks/plot_host_outputs.py --input benchmarks/results/host-outputs/rtx4090-float32-20261219-fd4a826.json \
  --output-dir benchmarks/figures/host-outputs --prefix rtx4090
python benchmarks/verify_figures.py
```
