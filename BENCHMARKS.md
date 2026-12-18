# General byte-stream benchmarks

These four benchmarks ran on 2026-12-18 at [`d1ceefd`](https://github.com/xangma/cuda-zlib/tree/d1ceefdd050d68615c34624938d0b94b64a3310a)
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

The [RTX 4090 Nsight profiles](PROFILING.md) show kernel stages, host
phases and transfers for the same codec sources. The profiles include
instrumentation and validation. The timings below come from separate runs.
The [sliding-window experiment](experiments/RTX4090_DESCRIPTION.md) compares
a subsequent decoder change against this revision on GPU-resident inputs.
The [reference refinement experiment](experiments/RTX4090_REFINEMENT.md)
uses the sliding-window decoder as its baseline and adds a 16 MiB case.
The [match copy and token parsing experiment](experiments/RTX4090_EMISSION.md)
then compares the refinement decoder with the combined changes over 64
paired calls per workload and size.
The [parallel Huffman experiment](experiments/RTX4090_HUFFMAN.md) measures
the next change with 32 pairs on stdlib streams and 24 pairs on cuda-zlib
streams. At 4 MiB, median decode time for stdlib text fell from 3.313 to
1.503 ms and float32 fell from 1.902 to 1.069 ms.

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

On the parallel decode path, the parser can save literal and match tokens
for dynamic blocks. Once the GPU selects the exact block chain, a warp
replays groups of 32 tokens and checks the declared history window. It
uses the existing alternate reference buffer until refinement begins.
Each slot holds 16,384 tokens, or 32,768 when every dynamic candidate fits
at that width. Blocks that exceed this budget use the original emitters.
See [token replay](experiments/RTX4090_REPLAY.md) for the design, paired
experiments and fallback tests.

## Change since the previous RTX 4090 baseline

At **64 MiB**, checked decode throughput rose **32% on float32** and
**31% on counters**. The table compares median times from the
[earlier run on `0a7dd44`](https://github.com/xangma/cuda-zlib/blob/a6013a042bb357cfe793a533c10b790ff497d705/BENCHMARKS.md)
with `d1ceefd`. The raw and compressed stream hashes match.
Compression uses the eager device-to-device API, which reads status and
length metadata on the host. Decompression uses the checked JIT API on
stdlib level-6 streams. Both columns exclude payload transfers.

| Workload | Resident compression (ms) | Speedup | Resident checked decode (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Zero bytes | 1.480 → 1.475 | 1.00× | 2.790 → 2.440 | 1.14× |
| Generated text | 5.955 → 6.106 | 0.98× | 13.756 → 12.237 | 1.12× |
| Integer counters | 5.597 → 5.701 | 0.98× | 11.912 → 9.096 | 1.31× |
| Gaussian float32 | 6.670 → 6.720 | 0.99× | 11.178 → 8.488 | 1.32× |
| Uniform random bytes | 4.025 → 4.088 | 0.98× | 0.691 → 0.700 | 0.99× |

The encoder source is unchanged. These two full runs were recorded
separately on a shared GPU, so timings can also shift with load. The
[paired decoder trials](experiments/RTX4090_REPLAY.md) alternate build
order and show the effect of token replay, header reuse and longer repeat
runs on resident decoding.

## Single-stream results on RTX 4090

Across the five **64 MiB** inputs, CUDA delivered **16.71–25.17×** the
throughput of CPU zlib level 1 for compression and **1.31–6.15×** the
CPU throughput for decoding identical level-6 streams. Both paths start and
end with Python `bytes`. CUDA timings include uploads, downloads, memory
allocation, codec status checks and output conversion.

At **1 MiB**, CUDA led on all five workloads for compression and on
zeros and float32 for decoding. Counter decoding was nearly tied at
4.94 ms on CUDA and 4.92 ms on CPU. At **64 KiB**, CPU zlib decoded every
workload faster. See the [repeat measurements](#repeatability-at-64-kib)
for the variation in short calls.

### GPU versus CPU, including transfers

**Speedup = CPU median elapsed time / CUDA median elapsed time.** Above 1× favors
CUDA. Below 1× favors CPU. Compression compares `cuda_compress_host_host` with
CPU compression. Decompression compares `cuda_decompress_level6_host_host` with
CPU decoding the identical level-6 stream. The compression benchmark keeps
the original `np.asarray(compress_zlib(...)).tobytes()` path to compare
against earlier runs. See [pinned compression output](#pinned-compression-output)
for the dedicated host API. Decompression uses the pinned host array from
`decompress_zlib_host` and calls `.tobytes()` for the host-byte result.

![64 MiB host-byte speedup over same-host CPU on RTX 4090](benchmarks/figures/cpu-speedup.png)

[SVG](benchmarks/figures/cpu-speedup.svg) · [PDF](benchmarks/figures/cpu-speedup.pdf)

### 64 MiB speedup

| Workload | Compression vs CPU level 1 | Compression vs CPU level 6 | Decompression vs CPU, level-6 stream |
| --- | ---: | ---: | ---: |
| Zero bytes | 17.33× | 40.09× | 4.93× |
| Generated text | 18.31× | 57.86× | 2.59× |
| Integer counters | 19.22× | 138.04× | 4.49× |
| Gaussian float32 | 25.17× | 28.01× | 6.15× |
| Uniform random bytes | 16.71× | 16.28× | 1.31× |

### Smaller inputs

These ratios have the same host-byte scope; compression uses CPU level 1 and
decompression uses identical level-6 streams.

| Workload | 64 KiB compression | 1 MiB compression | 64 KiB decompression | 1 MiB decompression |
| --- | ---: | ---: | ---: | ---: |
| Zero bytes | 0.11× | 2.09× | 0.24× | 2.60× |
| Generated text | 0.13× | 2.23× | 0.04× | 0.22× |
| Integer counters | 0.57× | 7.71× | 0.06× | 1.00× |
| Gaussian float32 | 1.50× | 20.55× | 0.19× | 2.21× |
| Uniform random bytes | 1.48× | 16.89× | 0.04× | 0.46× |

Only the three recorded sizes were measured. Lines between points do not
identify intermediate performance or a crossover size.

#### Repeatability at 64 KiB

Short CUDA calls varied on the shared GPU. We repeated all five 64 KiB
cases in a fresh process after profiling. The table shows CUDA host-byte
medians for the full run → repeat and speedups over the repeat's own CPU
measurements. Both runs use the same native library, payloads, compressed
streams and sample counts. The main tables and figures retain the full run.

| Workload | Compression (ms) | Decompression (ms) | Repeat vs CPU level 1 | Repeat vs CPU decode |
| --- | ---: | ---: | ---: | ---: |
| Zero bytes | 1.226 → 1.203 | 0.827 → 0.942 | 0.11× | 0.24× |
| Generated text | 2.082 → 2.501 | 2.870 → 3.078 | 0.13× | 0.06× |
| Integer counters | 2.067 → 2.170 | 4.450 → 4.538 | 0.57× | 0.07× |
| Gaussian float32 | 2.130 → 2.156 | 2.379 → 3.158 | 1.61× | 0.15× |
| Uniform random bytes | 1.426 → 2.103 | 0.754 → 1.054 | 1.02× | 0.03× |

Random-byte compression went from 1.48× CPU throughput in the full run
to near parity in the repeat. The benchmark's GPU utilization snapshots
read 0% before the repeat and 44% at its end. A separate check immediately
after the process exited read 100%. These snapshots cannot attribute the
variation to a particular process. CPU zlib decoded all five inputs faster
in both runs.

To reproduce the [repeat](benchmarks/results/rtx4090-64kib-repeat-20261218.json),
use the [single-stream command](#reproduce) with `--sizes 65536` and a new
output path.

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
| Zero bytes | 43399.7 | 7748.9 | 447.3 | 193.3 |
| Generated text | 10481.1 | 3802.5 | 207.7 | 65.7 |
| Integer counters | 11226.0 | 1155.9 | 60.1 | 8.4 |
| Gaussian float32 | 9524.0 | 534.7 | 21.2 | 19.1 |
| Uniform random bytes | 15655.7 | 510.8 | 30.6 | 31.4 |

![Compression throughput across measured sizes on RTX 4090](benchmarks/figures/compression-throughput.png)

[SVG](benchmarks/figures/compression-throughput.svg) · [PDF](benchmarks/figures/compression-throughput.pdf)

### 64 MiB decompression throughput

Values are **MiB/s of decoded output**. Each CPU/CUDA pair decodes the same
compressed bytes. Codec-produced and stdlib level-6 streams have different
layouts and are shown separately. Host-array output and host-byte output also
have separate timing scopes.

| Workload | CUDA resident, codec stream | CPU, codec stream | CUDA resident, level-6 stream | CUDA host array, level-6 stream | CUDA host bytes, level-6 stream | CPU, level-6 stream |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero bytes | 14923.9 | 214.7 | 22619.4 | 10080.6 | 1070.7 | 217.1 |
| Generated text | 7507.8 | 289.3 | 5098.1 | 3699.4 | 916.9 | 354.6 |
| Integer counters | 5777.0 | 203.7 | 6614.7 | 4126.0 | 915.1 | 203.7 |
| Gaussian float32 | 6208.2 | 149.3 | 7064.8 | 3378.5 | 895.8 | 145.7 |
| Uniform random bytes | 61192.2 | 765.6 | 58165.1 | 5588.6 | 999.9 | 764.8 |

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

### Pinned compression output

The dedicated `compress_zlib_host` API downloads the exact encoded stream
to pinned memory. The original route downloads with `np.asarray`.
Both start with **64 MiB of host input** and finish with `.tobytes()`.
On float32 and random bytes, pinned downloads reduced median time
by 40.2% and 40.8% respectively. The zero-filled input compressed to
0.153% of its original size, leaving little data to download.

| Workload | Ordinary (ms) | Pinned (ms) | Speedup | Pinned wins |
| --- | ---: | ---: | ---: | ---: |
| Zero bytes | 7.24 | 7.05 | 1.03× | 11/16 |
| Generated text | 16.06 | 14.35 | 1.12× | 16/16 |
| Integer counters | 44.77 | 26.97 | 1.66× | 16/16 |
| Gaussian float32 | 116.32 | 69.59 | 1.67× | 16/16 |
| Uniform random bytes | 120.96 | 71.60 | 1.69× | 16/16 |

This [separate comparison](benchmarks/results/host-outputs/rtx4090-compression.csv)
uses two warmup pairs followed by 16 timed pairs per workload, alternating
the first route. Each call produces fresh Python bytes. After timing, every
stream is compared with a reference checked by stdlib zlib. The hashes match
the full benchmark. Compute speedup from the two medians within this table.

Run the [comparison script](benchmarks/compare_compression_outputs.py)
from the current checkout in the [benchmark environment](#reproduce)
with a fresh output path.

```sh
PYTHONPATH=src python benchmarks/compare_compression_outputs.py --output /tmp/compression-outputs.csv
```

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
| 64 KiB | 0.469 | 2.489 | 0.466 | 2.472 | 0.471 | 2.510 |
| 1 MiB | 5.915 | 2.576 | 5.901 | 2.568 | 5.908 | 2.647 |
| 64 MiB | 466.799 | 19.029 | 467.015 | 19.039 | 466.534 | 71.471 |

At 64 MiB, returning a pinned host array took **27% of the time** required
to return Python bytes from CUDA. The array and memoryview share the
decoded buffer. Python bytes require an allocation and a copy. CPU zlib was faster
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
**2.68–33.14×** the compression throughput of CPU zlib level 1. With the same
level-6 streams, CUDA decompression reached **12.36×** CPU throughput for
zeros, **2.50×** for text and **0.90×** for random bytes.

With just **one 64 KiB file** of random data, the single-file compression
loop measured 1.10× CPU throughput and the packed API measured 1.28×.
The [single-stream benchmark](#smaller-inputs) measured 1.48× on the same
payload. These measurements use separate sampling schedules.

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
| 256 B | Zero bytes | 3.43 | 1.23 | 7.24 | 1.26 | 2.78 | 6.42 |
| 256 B | Generated text | 8.31 | 1.55 | 7.01 | 3.23 | 1.82 | 6.74 |
| 256 B | Uniform random bytes | 30.76 | 1.79 | 7.06 | 0.58 | 1.09 | 6.61 |
| 4 KiB | Zero bytes | 7.90 | 1.28 | 9.23 | 14.67 | 1.62 | 7.64 |
| 4 KiB | Generated text | 20.15 | 2.69 | 10.31 | 8.86 | 3.00 | 9.30 |
| 4 KiB | Uniform random bytes | 100.02 | 2.28 | 10.10 | 2.38 | 1.15 | 7.65 |
| 64 KiB | Zero bytes | 105.16 | 1.90 | 39.24 | 203.01 | 2.30 | 16.43 |
| 64 KiB | Generated text | 252.47 | 10.02 | 50.77 | 93.07 | 19.84 | 37.23 |
| 64 KiB | Uniform random bytes | 1723.55 | 6.30 | 52.00 | 34.89 | 3.66 | 38.67 |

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
| 64 KiB | Zero bytes | 84 | 0.181 | 345.8 |
| 64 KiB | Generated text | 7064 | 2.171 | 28.8 |
| 64 KiB | Integer counters | 22701 | 3.915 | 16.0 |
| 64 KiB | Gaussian float32 | 60709 | 1.724 | 36.3 |
| 64 KiB | Uniform random bytes | 65562 | 0.196 | 319.3 |
| 128 KiB | Zero bytes | 149 | 0.342 | 365.8 |
| 128 KiB | Generated text | 13844 | 4.672 | 26.8 |
| 128 KiB | Integer counters | 45357 | 3.836 | 32.6 |
| 128 KiB | Gaussian float32 | 121355 | 1.757 | 71.2 |
| 128 KiB | Uniform random bytes | 131118 | 0.385 | 324.9 |
| 256 KiB | Zero bytes | 277 | 0.371 | 673.1 |
| 256 KiB | Generated text | 27438 | 9.005 | 27.8 |
| 256 KiB | Integer counters | 90669 | 3.842 | 65.1 |
| 256 KiB | Gaussian float32 | 242724 | 1.777 | 140.7 |
| 256 KiB | Uniform random bytes | 262230 | 0.370 | 676.0 |
| 1 MiB | Zero bytes | 1039 | 0.541 | 1848.4 |
| 1 MiB | Generated text | 108353 | 7.498 | 133.4 |
| 1 MiB | Integer counters | 362577 | 4.083 | 244.9 |
| 1 MiB | Gaussian float32 | 970987 | 1.837 | 544.3 |
| 1 MiB | Uniform random bytes | 1048902 | 0.381 | 2621.4 |
| 8 MiB | Zero bytes | 8163 | 1.254 | 6378.8 |
| 8 MiB | Generated text | 863857 | 7.804 | 1025.1 |
| 8 MiB | Integer counters | 2900368 | 4.211 | 1899.7 |
| 8 MiB | Gaussian float32 | 7768654 | 2.331 | 3432.2 |
| 8 MiB | Uniform random bytes | 8391174 | 0.434 | 18417.9 |
| 64 MiB | Zero bytes | 65238 | 2.440 | 26228.6 |
| 64 MiB | Generated text | 6907553 | 12.237 | 5230.1 |
| 64 MiB | Integer counters | 23203543 | 9.096 | 7036.4 |
| 64 MiB | Gaussian float32 | 62154385 | 8.488 | 7539.7 |
| 64 MiB | Uniform random bytes | 67129345 | 0.700 | 91425.8 |

![Resident checked decode latency and throughput on RTX 4090](benchmarks/figures/resident-checked.png)

[SVG](benchmarks/figures/resident-checked.svg) · [PDF](benchmarks/figures/resident-checked.pdf)

Medians use 31 completed calls after warmup. Whiskers span the minimum
and maximum on logarithmic axes. Individual slow calls account for the
longest whiskers. For example, 30 of 31 calls on 64 MiB of random bytes
finished in under 0.78 ms. One took 9.27 ms. All samples are included.
The last result of each case passed status and independent byte checks.
The harness forbids CPU codec calls during every timed CUDA call.
[Samples and hashes](benchmarks/results/resident-checked-rtx4090-20261218.json).

The resident report identifies the package, harness and loaded library by
their hashes. We added the Git revision to the public copy after matching
the source hashes to the checkout and the build to the other three reports.
The private workspace pool retained 576 MiB with zero live scratch
under a 1 GiB retention threshold. This excludes JAX inputs and outputs.
See [workspace bounds](README.md#installation).

```sh
git checkout d1ceefdd050d68615c34624938d0b94b64a3310a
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

The measured checkout [`d1ceefd`](https://github.com/xangma/cuda-zlib/tree/d1ceefdd050d68615c34624938d0b94b64a3310a)
includes the [token replay decoder](experiments/RTX4090_REPLAY.md).

The portable reports record the Git revision, harness and codec source hashes.
The `native_build` record identifies the loaded library, compiler, flags,
source and header hashes and FFI targets. The single-stream and small-file
reports store this record under `environment`. Each figure manifest pins
its input report and exports.

All four datasets identify native library SHA-256
`94b2d5f1e672242d7ec5218285f4d540db126b6cf8913cb65c4ef870a24b8d42`,
cache key `ebea9bba86554d5bc95fc4d7fa7758f3053aa3f518d17b6f81a8736f2407d991`
and build SHA-256 `5db19296a783f81ad7e2325477c79ba9b0d84fb500975bd24f095d7e609c003d`.

All four runs reused the prebuilt library from a dedicated cache. The
`compile_kernels` time covers loading and FFI registration. The single-stream
and batch benchmarks also record startup times and final workspace usage.

| Run | Imports and CUDA init (s) | Native load and registration (s) | Reserved workspace after run (MiB) | Live scratch after run (bytes) |
| --- | ---: | ---: | ---: | ---: |
| Single streams | 0.922 | 0.008 | 576 | 0 |
| Small-file batches | 0.873 | 0.008 | 64 | 0 |

The release threshold was **1 GiB**. Reserved pages permit reuse and remain
allocated after scratch is freed. Peak usage can exceed the retention threshold.
Pool accounting excludes JAX input/output and pinned-host buffers. For the
high-expansion route, additional token-count scratch is
`4 * (candidate_capacity + block_capacity + 1)` bytes. Private-pool
accounting includes this scratch. The two-slot queue uses shared memory.
All four runs used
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
git checkout d1ceefdd050d68615c34624938d0b94b64a3310a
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
RTX 4090 benchmarks and three [Nsight figure sets](PROFILING.md) to `d1ceefd`.
They used the same native library. The verifier checks source, report,
renderer and figure hashes.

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
