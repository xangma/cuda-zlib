# RTX 4090 optimizations, round two

We compared three independent changes with [`c4d3776`](https://github.com/xangma/cuda-zlib/tree/c4d37768bf8900883cdb4d4e3630da32f6effd2d)
on 2026-12-18, then tested all three together. Each cell gives the baseline
and candidate median in milliseconds for a complete GPU-resident call.
The [paired samples](rtx4090-round2-samples.csv) include smaller inputs,
batches, alternate stream layouts and repeat trials. The GPU was shared.
Compare times within a cell because load varied across studies.

## Independent results

| Payload | Encode 64 MiB | Decode 64 MiB with filter | Decode 64 KiB with selection |
| --- | ---: | ---: | ---: |
| Zeros | 2.055 → 1.997 | 2.892 → 2.941 | 0.213 → 0.211 |
| Generated text | 5.919 → 5.831 | 14.155 → 14.062 | 2.123 → 2.135 |
| Integer counters | 12.706 → 12.331 | 16.408 → 14.297 | 8.854 → 5.887 |
| Gaussian float32 | 6.589 → 6.217 | 20.901 → 18.437 | 7.223 → 2.559 |
| Uniform random bytes | 4.328 → 3.991 | 2.655 → 2.383 | 0.233 → 0.234 |

### Compression

The [encoder](../src/cuda_zlib/_encode_kernels.py) now counts literal and
length code depths across a warp on Ampere and newer GPUs. Lanes with
the same depth assign consecutive canonical codes in symbol order. The
kernel reuses tree storage and uses 50 registers per thread, down from 56.

For 64 MiB float32, speedups were **1.06×** and **1.11×** in two trials.
For random bytes they were **1.08×** and **1.05×**. In a batch of 512 random
4 KiB files the first trial improved from 0.408 to 0.312 ms. The repeat
improved from 1.729 to 1.619 ms and won only 8 of 16 pairs.

### Dynamic block discovery

The [header filter](../src/cuda_zlib/_decode_kernels.py) checks all eight
bit offsets in a byte at once. It counts the code space used by groups of
three lengths with shifts and masks, avoiding divergent constant-memory lookups.
Accepted candidates still undergo full validation.

Float32 decoding improved **1.13×** and counters **1.15×** at 64 MiB.
In a second trial, they improved **1.16×** and **1.10×**, respectively,
winning all 20 pairs each. The apparent gain on random bytes in the first
trial won only 7 of 16 pairs and disappeared in the repeat.

### Decoder selection

At the default limits, the [small decoder](../src/cuda_zlib/native/codec_ffi.cu)
can try parallel decoding for outputs of 24–64 KiB. The encoded stream must
be at least 16 KiB and smaller than the output. The GPU checks for a nonfinal
dynamic first block. The attempt reserves 1,024 candidates, 1,024 blocks
and eight bytes of reference storage per output byte. A rejected header
or failed attempt sends the original stream to the fused decoder with the
full block budget.

Above 64 KiB, the [medium path](../src/cuda_zlib/native/batch_decode.cuh)
defers directly to the existing full decoder when the encoded size is
16,384–29,133 bytes, expansion is at most fourfold and the first block is
dynamic and nonfinal. This preserves the full decoder's error precedence.

At 64 KiB, decoder selection alone improved float32 **2.82×** and
counters **1.50×**. At 80 KiB, counters improved **2.09×**. Each won
all 16 pairs. The header check can reject the parallel path after setup
has started. In a mixed stream of three quarters random bytes followed
by zeros, that overhead cost about 0.14 ms at both 32 KiB (+12.2%) and
64 KiB (+6.7%). These cases lost all 10 pairs at each size.

## Combined build

| Payload | Encode 64 MiB | Decode 64 MiB | Decode 64 KiB |
| --- | ---: | ---: | ---: |
| Zeros | 2.084 → 2.024 | 2.877 → 2.945 | 0.220 → 0.220 |
| Generated text | 5.929 → 5.856 | 14.116 → 14.057 | 2.217 → 2.228 |
| Integer counters | 12.660 → 12.333 | 12.504 → 12.137 | 8.852 → 5.883 |
| Gaussian float32 | 6.739 → 6.345 | 12.857 → 11.756 | 7.224 → 2.554 |
| Uniform random bytes | 4.376 → 4.029 | 2.077 → 2.096 | 0.234 → 0.235 |

The combined encoder ran **1.06×** faster on 64 MiB float32 and **1.09×**
faster on random bytes. Float32 decoding improved **1.09×** at 64 MiB and
**2.83×** at 64 KiB. The candidate won all 16 pairs for each of these
comparisons. At 64 MiB, decoding zeros took 2.4% longer and random bytes
took 1.0% longer. The candidate won 7 and 8 pairs respectively, so those
differences are less conclusive.

## Measurement and checks

We used the [standard workload generator](../benchmarks/benchmark.py),
seed 20261008, 32 KiB compression chunks and independent zlib level-6 streams
for the standard decode cases. The special cases include fixed-code requests,
restricted alphabets, mixed content and a hand-built single dynamic block.
The RTX 4090 ran driver 610.57.04 with CUDA 12.1.105, Python 3.12.8, JAX and
JAXlib 0.11.2 and NumPy 2.2.6.

Each pair ran in one process with separate FFI targets and identical device
inputs. After two warmups per build we alternated call order for 10–20 pairs.
Timing started at the warmed JIT call and ended when both the output and
metadata were ready. Checks and downloads followed each pair. The sample
columns align by round within each study, workload, file count and size.

The combined encoder matched baseline output and metadata on 1,202 inputs
at each of six chunk sizes. The decoder matched baseline statuses and
successful outputs on 1,242 cases plus 296 additional checks near the size
thresholds. The latter uncovered an error-ordering difference in an earlier
version. The [regression tests](../tests/test_small_shared_decode.py) cover
that ordering, workspace overflow, checksum failure and recovery.

Compute Sanitizer found no memory, synchronization or race errors in
targeted encoder checks and no memory errors in the three decoder
regression cases. The GPU suite passed 716 tests and skipped four that
require a second GPU.
