# Parallel Huffman decoding on the RTX 4090

On 2026-12-18 we split the work of describing a dynamic DEFLATE block
across one warp. Compared with the [two-bit parser](RTX4090_EMISSION.md),
GPU-resident checked decoding gained **31.5%** throughput on 64 MiB of
generated text and **6.8%** on Gaussian float32. At 4 MiB, throughput
rose **120.4%** on text, **78.0%** on float32 and **37.4%** on counters.
All five comparisons favored the new decoder in every paired trial.

## Completed GPU calls

These are median milliseconds before and after the change on identical
stdlib zlib level-6 streams. Throughput gains use the unrounded medians.
A win means the new decoder took less time in a pair of calls.

| Payload | 64 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB | Wins at 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.195 → 0.195 | 0.545 → 0.545 | 1.145 → 1.146 | 1.672 → 1.670 | 2.584 → 2.607 | 15/32 |
| Generated text | 2.142 → 2.136 | 3.177 → 1.384 | 3.313 → 1.503 | 3.912 → 2.242 | 6.938 → 5.274 | 32/32 |
| Integer counters | 1.575 → 0.906 | 1.908 → 1.409 | 1.809 → 1.317 | 2.497 → 2.508 | 5.242 → 5.255 | 16/32 |
| Gaussian float32 | 1.559 → 0.730 | 1.689 → 0.837 | 1.902 → 1.069 | 2.894 → 2.215 | 7.820 → 7.323 | 32/32 |
| Uniform random bytes | 0.194 → 0.196 | 0.358 → 0.359 | 0.398 → 0.423 | 0.476 → 0.475 | 0.843 → 0.803 | 17/32 |

At 64 MiB the two run orders gave text gains of 31.2% and 32.8%.
Both gave 7.0% on float32. Counters stayed within 0.3% of baseline.
Zeros lost 0.9% in the pooled result. Random bytes lost 6.0% at 4 MiB
and gained 4.9% at 64 MiB, with only 16 and 17 wins respectively.
Those stored streams bypass the new parser. The timing differences on
this shared GPU give little evidence of a consistent change there.

For **8 MiB produced by cuda-zlib** with default 32 KiB chunks, text
fell from 1.498 to 1.191 ms, counters from 2.115 to 1.645 ms and float32
from 3.359 to 1.759 ms. Each improved in all 24 pairs.

## Finding exact token boundaries

Huffman codes have variable widths. A lane that begins midway through a
token can eventually reach a true boundary by decoding forward. In a CPU
study we tried starts every 32 bits in the first 100 dynamic blocks of
each 64 MiB stream. Within 512 bits, 86.3% had converged on text, 93.5%
on counters and 99.4% on float32. Those rates guide the work split.
Correctness never depends on a guess succeeding.

The [parser](../src/cuda_zlib/_decode_kernels.py) builds and validates
the trees once per parallel attempt. Each lane scans a 2,048-bit range. Lane zero starts at
the known cursor. Other lanes start 768 bits early, or 1,536 bits early
when the expected output is at least twice the compressed body size.
A warp vote finds the first gap, overlap, error or end marker. Only the
contiguous prefix from lane zero can contribute. A prefix sum assigns
disjoint token slots, and a second pass writes those tokens. The next
iteration starts at the last accepted endpoint.

When one width from five through eight bits covers at least seven eighths
of the literal/length code space, a wrong offset can persist across a
block. The warp instead tries one token per lane at that spacing. The
first token with a different width still starts in the right place. Its
endpoint becomes the next cursor. This mattered on 64 KiB of uniform
samples from 128 byte values. The first design slowed decoding from
1.453 to 3.765 ms. With the width check, it fell from 1.448 to 0.616 ms
in a fresh eight-pair comparison.

The [launcher](../src/cuda_zlib/native/codec_ffi.cu) uses the existing
replay storage. At expansion ratios from 2× up to 4× with more than 256
dynamic candidates, the original parser retains its two-bit shortcut.
On 64 MiB of counters there were already 2,049 independent blocks.
Forcing speculative parsing increased isolated parsing time from 1.37
to 4.68 ms. On 4 MiB there were only 129 blocks, and splitting each one
cut parsing time from 1.00 to 0.60 ms.

An empty distance tree, a token longer than 32 bits, insufficient replay
space or an unsuccessful bounded scan sends the block to the checked
serial parser. The decoder publishes no partial replay entry. Chain
selection, history checks, output bounds and checksum verification stay
in place. The description kernel uses 2,464 bytes of shared memory per
block, up from 2,208. No new global buffer or kernel launch is needed.

## Nsight Systems at 64 MiB

The [kernel summaries](rtx4090-huffman-kernels.csv) give mean milliseconds
per call across five traced calls per build and workload, including two
warmups. The last column sums kernel durations. The table of completed
calls above comes from separate runs without tracing.

| Payload | Description | Emission | Refinement | All kernels |
| --- | ---: | ---: | ---: | ---: |
| Generated text | 2.531 → 0.828 | 0.860 → 0.861 | 2.401 → 2.398 | 6.630 → 4.931 |
| Integer counters | 1.704 → 1.711 | 0.683 → 0.685 | 1.238 → 1.238 | 4.951 → 4.957 |
| Gaussian float32 | 3.206 → 2.622 | 0.807 → 0.807 | 0.361 → 0.361 | 7.558 → 6.984 |
| Zeros | 0.237 → 0.237 | 0.990 → 0.982 | 0.604 → 0.604 | 2.277 → 2.269 |

Description took **67.3% less time on text** and **18.2% less on float32**.
Reference refinement now accounts for 48.6% of summed kernel time on text.
Description still accounts for 34.5% on counters and 37.5% on float32.

## Measurement and checks

The [sample file](rtx4090-huffman-samples.csv) holds 1,536 pairs.
Numbered samples match across variants within the same case and study.
We used seed 20261008 and the [benchmark payloads](../benchmarks/benchmark.py).
Two JAX FFI targets shared the same input. We warmed each twice, alternated
which ran first and waited for both output and status. We verified status
and every output byte outside the timed region. The measurements exclude
host transfers and compilation.

- `full` and `reverse-full` use opposite registration and workload orders,
  with 16 pairs per order on each stdlib input.
- `own` and `reverse-own` use 12 pairs per order for each cuda-zlib input
  with 16 or 32 KiB chunks.
- `early-extra` compares `base` with the first range parser (`coarse`).
  `extra` compares `base` with the final decoder (`full`). Both include
  fixed blocks, mixed streams and restricted alphabets.

The shared RTX 4090 used driver 610.57.04, CUDA 12.1.105, Python 3.12.8,
NumPy 2.2.6 and JAX/JAXlib 0.11.2. These are the SHA-256 digests of the
two runtime files changed since the [baseline](RTX4090_EMISSION.md#measurement-and-checks).

| File | SHA-256 |
| --- | --- |
| `_decode_kernels.py` | `b78871fb297f14880cba0190d7bb38e5bb80815e8270d94d553c76b8a7081b38` |
| `native/codec_ffi.cu` | `8d153f96af02bbd72ac67952efc202bd69f80d3be85871ba36a10b625cdae682` |

The CUDA suite passed 781 tests and skipped four requiring a second GPU.
The two decoders agreed on status in 2,125 differential cases. Successful
outputs matched stdlib zlib. Compute Sanitizer reported zero memory or
synchronization errors across 43 [replay](../tests/test_token_replay.py)
and [queued emission](../tests/test_pipeline_emission.py) tests. The new
fixtures cover end markers around a warp boundary, nonconverging starts,
changes in code width, long codes, truncation and recovery. A fresh CUDA
build from the wheel reproduced the measured build key. Racecheck found
no hazards across eight boundary and long-match tests using that wheel.
