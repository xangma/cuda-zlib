# RTX 4090 optimizations, round three

On 2026-12-18 we benchmarked three changes separately and together against
[`0347ab3`](https://github.com/xangma/cuda-zlib/tree/0347ab3fc4fd568d515262055ac4863926a3c50f).
Each cell shows baseline → candidate median milliseconds per GPU-resident
call. Compare within cells because the GPU was shared. The
[paired samples](rtx4090-round3-samples.csv) include the intermediate builds,
batches, alternate stream layouts and repeats.

## Combined build

| Payload | Encode 64 MiB | Decode 64 MiB | Decode 64 KiB |
| --- | ---: | ---: | ---: |
| Zeros | 1.995 → 1.991 | 3.760 → 3.763 | 0.764 → 0.725 |
| Generated text | 5.830 → 5.822 | 14.102 → 13.990 | 2.148 → 2.099 |
| Integer counters | 12.808 → 5.388 | 12.152 → 12.167 | 5.935 → 5.921 |
| Gaussian float32 | 6.497 → 6.308 | 11.806 → 11.783 | 2.575 → 2.572 |
| Uniform random bytes | 4.009 → 3.951 | 2.101 → 0.793 | 0.219 → 0.189 |

The combined build compressed 64 MiB of counters **2.38×** faster and
decoded 64 MiB of random bytes **2.65×** faster. It won all 16 pairs for
both workloads. The other four 64 MiB decode medians were within 1% of
baseline. On a batch of 512 random 256-byte files compression took 2.4%
longer, with the candidate winning 6 of 16 pairs.

Mixed-stream decoding improved **1.07×** at 32 KiB and **1.06×** at 64 KiB.
These measurements use the [round-two build](RTX4090_ROUND2.md) as the
baseline. They show how much of the previous slowdown this round recovered.

## Separate encoder and small-decoder builds

The encode columns measure the new encoder alone. The decode column
measures the small-stream changes alone.

| Payload | Encode 64 KiB | Encode 64 MiB | Decode 64 KiB |
| --- | ---: | ---: | ---: |
| Zeros | 0.422 → 0.422 | 2.035 → 2.041 | 0.211 → 0.185 |
| Generated text | 1.299 → 1.284 | 5.835 → 5.803 | 2.141 → 2.090 |
| Integer counters | 2.984 → 1.195 | 12.786 → 5.315 | 5.912 → 5.911 |
| Gaussian float32 | 1.283 → 1.231 | 6.501 → 6.301 | 2.567 → 2.565 |
| Uniform random bytes | 0.780 → 0.759 | 4.000 → 3.961 | 0.231 → 0.204 |

### Short matches

The [encoder](../src/cuda_zlib/_encode_kernels.py) compares all three bytes
of a hash key together. Tiles containing only literals bypass match handling.
For multiple three-byte matches, the warp checks whether the selected starts
cover every competing candidate in greedy order. Longer, overlapping or
boundary cases that fail the check use the original loop.

The first prototype used 68 registers per thread and slowed down 64 MiB text
compression from 5.84 to 8.30 ms. We reduced the launch from 256 to 128
threads and tested the full-key comparison and literal shortcut in turn.
The final kernel uses 48 registers per thread. On counters it won all 16 pairs
at 64 KiB and 64 MiB. A batch of 512 counter files of 4 KiB each improved
from 0.608 to 0.386 ms.

### Small streams

One warp still parses each [small shared-memory stream](../src/cuda_zlib/native/batch_decode.cuh).
All 256 threads now clear history and combine the output copy with the Adler-32
reduction. The parser follows pairs of consecutive literal codes when both
fit. Selected parallel decodes share a single scratch allocation, with the
workspace pool available for additional storage.

The 64 KiB mixed case contains three quarters random bytes followed by zeros.
Parallel finishing alone changed its median by less than 1%. Adding paired
literals reduced the time by 3.4% against that trial's baseline. The final
small-decoder build saved **5.2%** at 64 KiB and **6.2%** at 32 KiB,
winning all 16 pairs at each size.

## Separate stored-block build

For chains of at least 1,024 stored blocks, the
[decoder](../src/cuda_zlib/native/codec_ffi.cu) searches for likely starts
in groups of 32 blocks. It validates the wrapper and follows the chain from
byte two. A group must begin exactly at the preceding group's end. Unmatched
groups are parsed directly, so arbitrary payload bytes cannot redirect the
chain. The original serial walk handles shorter chains.

| Random bytes | Level 6 stream | Level 0 stream |
| --- | ---: | ---: |
| 1 MiB | 0.371 → 0.371 | 0.347 → 0.346 |
| 4 MiB | 0.416 → 0.435 | 0.409 → 0.431 |
| 8 MiB | 0.539 → 0.564 | 0.442 → 0.511 |
| 16 MiB | 0.617 → 0.517 | 0.479 → 0.514 |
| 32 MiB | 1.152 → 0.669 | 0.646 → 0.688 |
| 64 MiB | 2.033 → 0.803 | 1.065 → 0.914 |

We reversed library registration and the first timed call in a second
trial. For an 8 MiB level-0 stream the candidate went from 15.6% slower
to 8.7% faster. Other short chains showed similar reversals, so their
small absolute differences are inconclusive. At 64 MiB the level-6 speedup
was **2.53×** in the first trial and **2.73×** in the repeat. Level 0
improved **1.17×** and **1.25×**, respectively.

## Verification

The standard inputs use [the benchmark generator](../benchmarks/benchmark.py)
with seed 20261008 and 32 KiB compression chunks. Standard decode cases
use independently generated level-6 zlib streams. The stored tests also
use level 0. Each process registers two JAX FFI targets and runs two warmups
per build, then alternates call order for 12 or 16 pairs. Both input buffers
and results reside on the GPU. Timing ends when both output and metadata
are ready. Downloads, checksum comparisons and verification run outside timing.
The CSV contains 4,556 timed pairs. Sample columns align by round within
each study, payload, size and file count.

The RTX 4090 used driver 610.57.04, CUDA 12.1.105, Python 3.12.8, JAX and
JAXlib 0.11.2 and NumPy 2.2.6. The combined suite passed **724 tests** and
skipped four requiring a second GPU. New regression tests cover overlapping
three-byte matches, checksum bounds, literal tails and disconnected groups
of valid-looking headers inside stored payloads.

The combined encoder matched the baseline's output bytes, padding and metadata
on 1,202 files at each of six chunk sizes. The decoder matched baseline statuses
and all successful outputs on 1,242 cases plus 296 checks around routing
thresholds, including corrupted inputs.
Compute Sanitizer reported zero memory or synchronization errors and zero
race hazards in targeted encoder checks and nine decoder cases covering the
shared-memory and stored-block kernels.
