# Independent RTX 4090 optimization results

On 2026-12-18 we compared each change with [`7aa9aba`](https://github.com/xangma/cuda-zlib/tree/7aa9aba27bd055da7203c2a6c7d537f1f39d06d6)
on a shared RTX 4090. The three columns below measure separate experiments.
Each cell shows baseline → candidate median wall time in milliseconds for
64 MiB. The host column includes compression and transfers. The resident
columns start and finish on the GPU. The savings cannot be added together.

| Payload | Compression to host array | Resident compression | Resident decompression |
| --- | ---: | ---: | ---: |
| Zeros | 8.441 → 8.582 | 2.195 → 2.151 | 2.906 → 2.942 |
| Generated text | 15.995 → 14.381 | 5.829 → 5.696 | 14.465 → 14.057 |
| Integer counters | 27.028 → 23.166 | 13.423 → 12.686 | 12.574 → 12.545 |
| Gaussian float32 | 68.637 → 25.754 | 7.910 → 6.889 | 15.161 → 12.864 |
| Uniform random bytes | 69.064 → 20.565 | 5.350 → 4.358 | 2.176 → 2.170 |

The [individual samples](rtx4090-optimization-samples.csv) include smaller
inputs, batches, repeated trials and the launch-size sweep. Each study has
its own baseline. Compare rows with the same study, output, workload, file
count and size. Sample columns match by round.

## Pinned compression output

The `host` trial used the same native library on both sides. Each call
started with host bytes and returned a fresh, completed NumPy array.
`np.asarray(compress_zlib(data))` downloaded the exact stream normally.
[`compress_zlib_host(data)`](../src/cuda_zlib/_codec.py) transferred that
same stream to JAX-owned pinned memory. A read-only memoryview retains it.

The float32 case improved **2.67×**. Requiring a Python `bytes` result
reduced the advantage to **1.69×** (117.28 → 69.52 ms). Pinning helped
little at 64 KiB or with zeros, where 64 MiB compressed to 102,402 bytes.

## Dynamic header validation

The [discovery validator](../src/cuda_zlib/_decode_kernels.py) counts prefix
code space directly from runs of code lengths. It handles repeats crossing
the alphabet boundary and checks for the end-of-block code. Only payload
parsing needs the full literal and distance tables. The compiled stack
frame for `validate_prefixes` and `discover` fell from 2,560 to 368 bytes
per thread. The ordinary parser keeps a direct path for single lengths.

In `decode`, float32 improved **1.18×** and won all 16 pairs. Text improved
**1.03×**. Other 64 MiB medians were within 1.3% of baseline. The separate
64 KiB fused decoder took 7.29 ms on float32 with either build.

## Encoder warp reductions

Parallel cost calculations alone were slightly slower on float32
(7.64 → 7.69 ms). The [final encoder](../src/cuda_zlib/_encode_kernels.py)
also uses warp minima to merge the two lightest literal/length tree nodes
on Ampere and newer GPUs. Ordering by weight and node ID preserves ties.
Smaller alphabets and pre-Ampere builds keep the heap builder.

The `encode` trial improved float32 **1.15×** and random bytes **1.23×**.
The candidate won 16 of 16 pairs on each of those inputs and on counters.
Zeros and text each won 8 of 16, so their small median changes are inconclusive.

The separate `sweep` trial rotated four builds through each timing position.
Only the encoder launch width varied among the three candidates. We kept
256 threads because 128 tied it on float32 and 64 lost time on counters
and random bytes.

| 64 MiB input | Baseline | 256 threads | 128 threads | 64 threads |
| --- | ---: | ---: | ---: | ---: |
| Integer counters | 13.356 | 12.587 | 12.627 | 12.969 |
| Gaussian float32 | 7.756 | 6.793 | 6.792 | 6.902 |
| Uniform random bytes | 5.283 | 4.286 | 4.347 | 4.525 |

## Measurement and checks

We used [the standard payloads](../benchmarks/benchmark.py), seed 20261008,
32 KiB compression chunks and independent stdlib level-6 decode streams.
The driver was 610.57.04 with CUDA 12.1.105, Python 3.12.8, JAX and JAXlib
0.11.2 and NumPy 2.2.6. After two warmups per variant, host tests alternated
order for 10 pairs and resident tests for 16 pairs. The sweep used 16 rounds.
Resident builds used separate FFI targets in one process. Timing covered
the warmed JIT call through completion of both output and status arrays.
The host tests also included upload, status checking and output conversion.
We checked streams, metadata, padding and decoded bytes outside timing.

Load varied on the shared GPU. In the repeat trials, float32 improved
2.47× for host arrays and 1.17× for resident decoding. Random-byte decoding
was 3.6% slower in the repeat. The encoder sweep reproduced the float32
improvement at 1.14× with 256 threads.

The encoder matched baseline bytes on 1,202 inputs at each of six chunk
sizes. The decoder matched baseline statuses and successful outputs on
1,242 cases including corrupt streams. CUDA Compute Sanitizer reported
no memory, synchronization or race hazards in targeted encoder checks.
The combined suite passed 711 tests and skipped four requiring a second GPU.
