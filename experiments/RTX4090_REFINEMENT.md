# Faster reference refinement on the RTX 4090

On 2026-12-18 we compared the [sliding-window decoder](https://github.com/xangma/cuda-zlib/tree/2283852de6583d1c821612dda878f2e66436234e)
with a decoder that takes shorter first passes through backward references
and skips writes to literals on sparse inputs. At **64 MiB**, checked decode
throughput rose **17.5% on generated text**, **8.7% on integer counters**
and **4.0% on Gaussian float32**. Each improvement held in all 32 pairs.

## Completed GPU calls

Each cell gives the baseline and new median times in milliseconds for one
`decompress_zlib_checked` call on the same GPU-resident stdlib zlib level-6
stream. A win means the new build completed sooner in a paired trial.

| Payload | 64 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB | Wins at 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.194 → 0.198 | 0.544 → 0.547 | 1.140 → 1.135 | 1.659 → 1.674 | 2.605 → 2.627 | 15/32 |
| Generated text | 2.175 → 2.178 | 5.027 → 5.012 | 5.375 → 5.346 | 6.247 → 5.991 | 10.239 → 8.710 | 32/32 |
| Integer counters | 1.997 → 1.997 | 2.195 → 2.189 | 2.189 → 2.152 | 3.078 → 2.934 | 6.201 → 5.705 | 32/32 |
| Gaussian float32 | 1.564 → 1.565 | 1.624 → 1.624 | 1.849 → 1.840 | 3.067 → 2.989 | 8.006 → 7.696 | 32/32 |
| Uniform random bytes | 0.204 → 0.203 | 0.370 → 0.370 | 0.417 → 0.400 | 0.526 → 0.543 | 0.837 → 0.835 | 16/32 |

The text gain was already visible at 16 MiB, with 32 wins in 32 pairs.
At 64 MiB, throughput on zeros fell 0.9% overall and the direction changed
with registration order. Random bytes took the stored path and bypassed
refinement. Their timings also varied with order on this shared GPU.

## Backward links after emission

A root is either a tagged literal or the offset of an earlier output byte.
A diagnostic build captured roots immediately before refinement. We checked
that each offset decreased and referenced the expected byte, then counted
links to the literal. The [depth histograms](rtx4090-refinement-depth.csv)
also give the maximum depth within each group of 32 consecutive bytes.

| 64 MiB payload | Bytes with links | Mean links per byte | Longest chain |
| --- | ---: | ---: | ---: |
| Generated text | 97.414% | 109.062 | 485 |
| Integer counters | 74.949% | 101.262 | 484 |
| Gaussian float32 | 0.141% | 0.001 | 2 |
| Zeros | 93.702% | 7.442 | 15 |

For text and counters, a long first walk repeats work for many neighboring
bytes. The [new kernel](../src/cuda_zlib/_postprocess.py) follows at most
15 links after loading each initial root. Later passes can follow up to 63
shortcuts. Dense passes read one buffer and write the other. The decoder
checks that offsets decrease before each lookup and after the final load.

Including the initial root, each unresolved entry skips at least 16 original
links after one pass, then 1,024, 65,536, 4,194,304 and 268,435,456.
The [launcher](../src/cuda_zlib/native/codec_ffi.cu) therefore needs at most
five passes for the 256 MiB output limit. Once all roots resolve, later
launches exit without changing which buffer holds the result.

Float32 had only 94,791 unresolved bytes. For a [replayed block](../src/cuda_zlib/_decode_kernels.py)
with `N` output bytes and `T` tokens, each match contributes its length
minus one to `N - T`. Since matches are at least three bytes long,
`N - T ≤ N / 32` bounds the matched fraction at 3/64. If every block
reporting unresolved links meets this test, the kernel updates only those
links in place. One thread owns each position. Relaxed device-wide atomic
loads can see either the old offset or a shortcut to the same literal.
A single dense block reporting links selects the two-buffer path for
the whole stream. The decoder adds one 32-bit flag per decode.

## Kernel attribution

The [Nsight Systems measurements](rtx4090-refinement-kernels.csv) give mean
milliseconds per 64 MiB call across five calls per build, including two
warmups. The table sums GPU kernel durations, including inactive launches.
The completed calls above ran separately without instrumentation.

| Payload | Description | Emission | Refinement | All kernels |
| --- | ---: | ---: | ---: | ---: |
| Generated text | 2.501 → 2.501 | 2.630 → 2.630 | 3.888 → 2.388 | 9.864 → 8.361 |
| Integer counters | 2.143 → 2.143 | 0.682 → 0.680 | 1.743 → 1.239 | 5.897 → 5.391 |
| Gaussian float32 | 3.174 → 3.152 | 0.812 → 0.810 | 0.629 → 0.361 | 7.847 → 7.512 |
| Zeros | 0.236 → 0.237 | 0.987 → 0.988 | 0.607 → 0.605 | 2.275 → 2.276 |

Emission now leads on text at 31% of kernel time. Token description
accounts for 40% on counters and 42% on float32.

## Measurement and checks

The [1,984 timed pairs](rtx4090-refinement-samples.csv) used the
[benchmark payloads](../benchmarks/benchmark.py) with seed 20261008.
We warmed two JAX FFI targets twice, alternated which ran first, waited for
output and status, then checked every status and byte outside timing.
Match numbered samples within each study and case.

- `hop31` and `hop63` compare a 15-link first pass followed by 31 or 63
  links against `base`. At 64 MiB both gained 16–18% on text and about 8%
  on counters. We kept 63 because it covers the output limit in five passes.
- `sparse` and `reverse-sparse` isolate in-place updates against `hop63`.
  At 64 MiB float32 gained 4.5% in each registration order.
- `full` and `reverse-full` compare the combined changes against `base`.
  The first table pools 16 pairs from each order. `own` and `reverse-own`
  cover cuda-zlib streams with 16 or 32 KiB chunks and 12 pairs per order.
  `extra` covers fixed, mixed and restricted-alphabet fixtures.

The RTX 4090 used driver 610.57.04, CUDA 12.1.105, Python 3.12.8, NumPy
2.2.6 and JAX/JAXlib 0.11.2. The measured files have these SHA-256 digests.

| File | SHA-256 |
| --- | --- |
| `_decode_kernels.py` | `97d6475b29c3f2ad10ff5b739414000af531d59b7027280db845a34ba3826e1e` |
| `_postprocess.py` | `a16d93f3306259270dae3f11bdfcccc1ee0cfb073c2fa2e96dd3480f2aaeeb80` |
| `native/codec_ffi.cu` | `4984690c5d556bb5651afbafe3f8e8e4309b1fc01313008a39eff11cf401565b` |

The CUDA suite passed 759 tests and skipped four requiring a second GPU.
Across 1,538 differential cases, statuses and successful outputs matched
the baseline. Compute Sanitizer reported zero memory or synchronization
errors on 17 [replay](../tests/test_token_replay.py) and [cross-block](../tests/test_decode.py)
cases. A separate CUDA harness checked 38 combinations of pass boundaries,
sparse and mixed flags, invalid links and insufficient pass budgets.
The longest synthetic chain spanned 4,194,304 links.
