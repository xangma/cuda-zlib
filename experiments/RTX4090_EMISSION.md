# Faster match copies and token parsing on the RTX 4090

On 2026-12-18 we compared the [refinement decoder](RTX4090_REFINEMENT.md)
with two changes. Several lanes now share long matches, and the parser can
read a two-bit match immediately after a literal. At **64 MiB**, checked
decode throughput rose **24.8% on generated text** and **8.5% on integer
counters**. Each workload won all 64 paired trials. The biggest text gains
came at 1 MiB and 4 MiB, where throughput rose 63.1% and 63.8%.

## Completed GPU calls

Each cell gives the baseline and new median milliseconds for one
`decompress_zlib_checked` call on the same GPU-resident stdlib zlib level-6
stream. Throughput gains use the ratio of the two unrounded medians.
A win means the new build completed sooner in a paired trial.

| Payload | 64 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB | Wins at 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.266 → 0.266 | 0.560 → 0.560 | 1.145 → 1.151 | 1.687 → 1.686 | 2.632 → 2.637 | 29/64 |
| Generated text | 2.159 → 2.159 | 5.046 → 3.094 | 5.543 → 3.385 | 6.117 → 4.047 | 8.714 → 6.984 | 64/64 |
| Integer counters | 1.948 → 1.587 | 2.231 → 1.867 | 2.167 → 1.802 | 2.968 → 2.576 | 5.734 → 5.285 | 64/64 |
| Gaussian float32 | 1.563 → 1.572 | 1.643 → 1.661 | 1.882 → 1.894 | 2.904 → 2.933 | 7.809 → 7.804 | 33/64 |
| Uniform random bytes | 0.255 → 0.252 | 0.371 → 0.370 | 0.426 → 0.426 | 0.535 → 0.524 | 0.846 → 0.842 | 34/64 |

An initial attempt ran out of GPU memory. We excluded that incomplete
comparison and pooled two complete runs of 32 pairs each. Other GPU work
affected the first run. At 64 MiB the separate text gains were 16.9% and
24.4%, and the counter gains were 8.3% and 9.0%. The pooled median uses
all 64 observations per build. Small differences on the controls varied
with load. Float32 throughput fell about 1% at 1 MiB and 16 MiB.

For **8 MiB produced by cuda-zlib** with default 32 KiB chunks, medians
fell from 1.733 to 1.594 ms on text and 2.827 to 2.211 ms on counters.
Float32 rose from 3.718 to 3.757 ms. These comparisons use 24 pairs.

## Sharing a match across lanes

The 64 MiB text stream had 225 dynamic blocks. One warp per block left
one lane copying each match, even for a 258-byte match. Splitting a block
into eight independent ranges reduced the available history. In a host
simulation, mean reference depth rose from 109 to 856 links per byte.

The [new emitter](../src/cuda_zlib/_decode_kernels.py) keeps each group
of 32 tokens together. On streams that expand by at least 4× and have
[replay](RTX4090_REPLAY.md) slots, the [launcher](../src/cuda_zlib/native/codec_ffi.cu)
provides 16 warps per block. A replayed block averaging at least eight
output bytes per token uses 16 adjacent lanes per token. Each warp scans
and validates the same group. A shuffle assigns each lane its match and
starting offset. For a literal, only the first lane in its set writes.

For a match, lane `r` writes bytes `r`, `r + 16`, and so on. Taking the
starting offset and stride modulo the distance handles overlapping copies.
A block-wide barrier publishes the completed group before any warp can
read it. References into the current group or earlier blocks stay as
backward indices. A short final block can disable queued emission for the
stream, so the ordinary emitter also handles wide copies. Blocks below the
density threshold keep the one-warp loop. A replay miss on the queued
path still has one producer and one consumer warp.

## Reading two codes after a literal

Of 16,776,964 matches in the counter stream, 16,711,171 used two bits.
When both Huffman trees assign a one-bit zero code, a length from 3 to 10
and a distance from 1 to 4 need no extra bits. The parser checks both
trees and can record the complete match after a literal when the next
two bits are zero. The second token must start within the current 32-bit
group, which preserves the existing capacity and output bounds.

Testing for pairs after every literal cost 8.9% throughput on 64 MiB
float32 in an early trial. The combined build keeps the original loop for
streams expanding by less than 2× and checks the trees once per eligible
block. Replay still validates the accepted history and the declared
window. Neither change adds a global workspace allocation.

## Kernel attribution

The [Nsight Systems measurements](rtx4090-emission-kernels.csv) are
mean milliseconds per 64 MiB decode over five calls per build, including
two warmups. They sum recorded GPU kernel durations. The completed calls
above ran separately without instrumentation.

| Payload | Description | Emission | Refinement | All kernels |
| --- | ---: | ---: | ---: | ---: |
| Generated text | 2.498 → 2.531 | 2.632 → 0.865 | 2.394 → 2.395 | 8.361 → 6.632 |
| Integer counters | 2.145 → 1.706 | 0.679 → 0.683 | 1.240 → 1.239 | 5.394 → 4.952 |
| Gaussian float32 | 3.172 → 3.219 | 0.799 → 0.806 | 0.361 → 0.361 | 7.518 → 7.572 |
| Zeros | 0.237 → 0.237 | 0.992 → 0.979 | 0.604 → 0.603 | 2.278 → 2.265 |

Text emission took 67% less time. Reference refinement changed by less
than 0.002 ms on that stream. Token description now accounts for 38% of
text kernel time, 34% on counters and 43% on float32.

## Measurement and checks

The [2,952 paired timings](rtx4090-emission-samples.csv) used seed 20261008,
the [benchmark payloads](../benchmarks/benchmark.py) and two JAX FFI targets.
We warmed each target twice, alternated which ran first and waited for both
output and metadata. We checked status and every output byte outside timing.
Match numbered samples within each study and case.

- `lanes` widens queued replay. `mixed` and `control-mixed` add wide copies
  on mixed chains. `wide` and `wide64` restore the original scalar copy loop
  for short matches.
- `pair`, `split` and `inline` test pair recognition after each literal,
  in a separate function and in two inline loops. The final code also
  keeps the ordinary parser for low-expansion streams.
- `full` and `reverse-full` test both changes against `base` in opposite
  registration orders. `confirm` and `reverse-confirm` repeat those orders.
  `own` and `reverse-own` use cuda-zlib streams with 16 or 32 KiB chunks.
  `extra` covers fixed, mixed and restricted-alphabet fixtures.

The shared RTX 4090 used driver 610.57.04, CUDA 12.1.105, Python 3.12.8,
NumPy 2.2.6 and JAX/JAXlib 0.11.2. The two files changed since the
[refinement build](RTX4090_REFINEMENT.md#measurement-and-checks) have
these measured SHA-256 digests.

| File | SHA-256 |
| --- | --- |
| `_decode_kernels.py` | `f1d78d011043a186db71589c744a6bcf8efce9511cce1fd50de2a04e6267cccf` |
| `native/codec_ffi.cu` | `ee82c73eddfb66b964eb087c6c29ccc049ee562d2154316cc155b758acb36c7c` |

The CUDA suite passed 767 tests and skipped four requiring a second GPU.
Statuses and successful outputs matched across 1,801 differential cases,
including all 32 eligible length and distance combinations and adjacent
codes requiring extra bits. Compute Sanitizer reported zero memory or
synchronization errors on 36 [replay](../tests/test_token_replay.py) and
[queued emission](../tests/test_pipeline_emission.py) cases.
