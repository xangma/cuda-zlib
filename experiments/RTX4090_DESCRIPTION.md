# Faster token description on the RTX 4090

On 2026-12-18 we compared the [published decoder](https://github.com/xangma/cuda-zlib/tree/1075a2b2d0a9dd51cf6e1ed07b9c0d91b472adec)
with a [sliding bit window](../src/cuda_zlib/_decode_kernels.py) for dynamic
blocks. At 64 MiB, checked decoding took **34% less time on counters**,
**20% less on text** and **8% less on float32**. Each won all 32 pairs.

## Completed GPU calls

Each cell gives the baseline and new median times in milliseconds for
`decompress_zlib_checked` on the same resident stdlib zlib level-6 stream.
The last column counts pairs where the new build finished sooner.

| Payload | 64 KiB | 1 MiB | 4 MiB | 64 MiB | Wins at 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.193 → 0.191 | 0.533 → 0.537 | 1.111 → 1.114 | 2.545 → 2.598 | 15/32 |
| Generated text | 2.173 → 2.176 | 7.476 → 5.002 | 7.777 → 5.311 | 12.314 → 9.823 | 32/32 |
| Integer counters | 3.918 → 1.994 | 4.069 → 2.193 | 4.061 → 2.189 | 9.494 → 6.242 | 32/32 |
| Gaussian float32 | 1.749 → 1.541 | 1.838 → 1.629 | 2.067 → 1.861 | 8.818 → 8.095 | 32/32 |
| Uniform random bytes | 0.195 → 0.195 | 0.360 → 0.364 | 0.425 → 0.400 | 0.773 → 0.775 | 16/32 |

Zeros and stored random bytes bypass token replay. Their results varied
with load order. The 64 MiB zero median rose 2.1%, with a difference
under 0.2% in the reverse order. Compare builds within this experiment
on the shared GPU. The [published benchmarks](../BENCHMARKS.md) timed
one build at a time and also cover host transfers.

On **8 MiB produced by cuda-zlib** with default 32 KiB chunks, the
medians fell from 4.431 to 2.544 ms on counters, 2.132 to 1.710 ms on
text and 3.723 to 3.308 ms on float32. Each won 24 of 24 pairs.

## What changed

Parsing the accepted 64 MiB streams on the host exposed two common cases.
Of 16,776,964 counter matches, 16,776,678 had length three. Float32 had
66,527,422 literals and 191,206 matches. The decoder can record both
kinds of token directly when the primary Huffman tables contain the codes.

1. The parser keeps two 32-bit words in a 64-bit window and reads ahead
   while decoding. It advances by one word after consuming at least 32 bits.
2. It checks for 16 readable bytes, 32 free token slots and room for
   32 × 258 output bytes before a group. Every token consumes at least
   one bit. A match starting at bit 31 can consume all 33 remaining bits.
3. A table miss, end marker, reserved code or short tail returns control
   to the original parser at the first unconsumed bit. [Replay](RTX4090_REPLAY.md)
   still checks the accepted history and zlib window. No extra workspace
   is required.

## Kernel attribution

These [Nsight Systems measurements](rtx4090-description-kernels.csv) are
mean milliseconds per 64 MiB decode across five calls per build, including
two warmups. They sum recorded kernel durations. The completed-call table
uses separate runs without instrumentation.

| Payload | Description | Emission | Refinement | All kernels |
| --- | ---: | ---: | ---: | ---: |
| Integer counters | 5.423 → 2.145 | 0.682 → 0.682 | 1.745 → 1.743 | 9.175 → 5.893 |
| Generated text | 5.097 → 2.499 | 2.642 → 2.642 | 3.892 → 3.877 | 12.469 → 9.855 |
| Gaussian float32 | 3.878 → 3.193 | 0.801 → 0.801 | 0.630 → 0.631 | 8.516 → 7.846 |

Description still accounts for 36% of counter and 41% of float32 kernel
time. For text, refinement now leads at 39%. Measuring how many backward
links remain after replay would help explain the cost of that stage.

## Measurement and checks

The [1,566 timed pairs](rtx4090-description-samples.csv) used seed
20261008 and the [benchmark payloads](../benchmarks/benchmark.py).
We registered two JAX FFI targets, warmed both twice, alternated which ran
first and waited for output and metadata on the GPU. We checked every
status and output byte outside timing. Match numbered samples within each
study and case.

- `primary`, `sliding` and `bounded` compare successive prototypes to
  `base`. They add direct table decoding, prefetching, then grouped checks
  and a funnel shift. `short` compares the short-match arithmetic with
  `bounded` directly.
- `full` and `reverse-full` compare the final code with `base` in opposite
  registration orders, with 16 pairs per order. `own` and `reverse-own`
  use cuda-zlib streams with 16 or 32 KiB chunks and 12 pairs per order.
  `extra` covers fixed, mixed and restricted-alphabet streams.

The RTX 4090 used driver 610.57.04, CUDA 12.1.105, Python 3.12.8, NumPy
2.2.6 and JAX/JAXlib 0.11.2. The tested `_decode_kernels.py` SHA-256 was
`4b50ba6446fe67806c0164f4536e61404d30529672245959543a4b2ebc91fe62`.

The CUDA suite passed 751 tests and skipped four requiring a second GPU.
Across 1,538 differential cases, statuses and successful outputs matched
the baseline. Compute Sanitizer reported zero memory or synchronization
errors for `describe_candidates` on nine [replay cases](../tests/test_token_replay.py),
including a 33-bit match at bit 31, long codes and recovery after errors.
