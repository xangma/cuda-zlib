# Warp compression on RTX 4090

On 2026-12-18, the encoder produced identical streams to `b8e5e46` on the
15 single-stream benchmark cases. The largest improvement in the paired
64 MiB runs was for float32, from 89.91 to 16.85 ms per completed call.
These measurements use a shared RTX 4090, driver 610.57.04, CUDA compiler
12.1.105, Python 3.12.8, JAX and JAXlib 0.11.2, and NumPy 2.2.6.
The measured [encoder](../src/cuda_zlib/_encode_kernels.py) has SHA-256
`3573ceff770cd84b706c2dedf136d7ab88955d20bb9114f5aaaea8e12f3a2897`.

## Where the time went

In the [earlier RTX 3090 float32 trace](../benchmarks/results/workflow/rtx3090-compress-float32.json),
`encode_chunks` took 99.57% of the recorded kernel time over 20 warmed calls.
To separate the work inside that kernel, instrumented builds on the RTX 4090
sampled lane zero's cycle counter around token collection, tree and mode
selection, and output writing. For 512 chunks of 32 KiB of float32, median
cycles per chunk changed as follows.

| Stage | Baseline | Optimized |
| --- | ---: | ---: |
| Match finding and token collection | 16,601,988 | 1,984,672 |
| Tree construction and mode selection | 1,121,960 | 1,118,805 |
| Output writing | 11,027,441 | 1,016,690 |

The warp now looks up 32 candidate positions together. Lanes sharing a
hash pick their nearest earlier lane before the last lane updates the
dictionary. Greedy selection still consumes matches in order. Within an
overlapping match, only the last period and two trailing prefixes need
inserting beyond the tile. A second warp-wide pass assigns bit positions
to tokens with a prefix sum and writes complete bytes together.

The dictionary uses 16-bit positions within the existing 65,535-byte chunk
limit. Static shared memory fell from 39,776 to 23,600 bytes per block in
both encoder kernels. Registers per thread rose from 56 to 64 for single
streams and stayed at 64 for batches. Global token storage is unchanged.

## Completed calls

The paired test registered each uninstrumented library under a separate JAX
FFI name in one process. It alternated call order for ten pairs after two
warmups per build. Times cover `jax.jit(compress_zlib_padded)` through
completion of both arrays, with resident input, 32 KiB chunks and seed
20261008. Checks outside timing compared status, encoded extent, stream
bytes and padding against the baseline and validated the baseline with
stdlib zlib. The table shows medians in milliseconds for 64 MiB.

| Input | Baseline | Optimized | Speedup |
| --- | ---: | ---: | ---: |
| Zeros | 13.38 | 10.23 | 1.31× |
| Generated text | 40.85 | 14.78 | 2.76× |
| uint32 counters | 84.11 | 24.28 | 3.46× |
| Gaussian float32 | 89.91 | 16.85 | 5.34× |
| Random bytes | 60.61 | 14.06 | 4.31× |

The same paired protocol for 512 independent 4 KiB files measured
1.26–3.21× speedups. For 512 files of 256 bytes, the smallest change was
0.383 to 0.375 ms for zeros, too small to infer a reliable gain here.

## Reproduce the public API comparison

Run this in each checkout with separate output paths. The repository
profiler measures the exact-length `compress_zlib` API, including host
status checking and the output slice. Input and output stay on the GPU.

```sh
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python benchmarks/profile.py --seed 20261008 --samples 5 \
  --sizes 65536 1048576 67108864 --output profile.json
```

| Input | 1 MiB baseline → optimized (ms) | 64 MiB baseline → optimized (ms) |
| --- | ---: | ---: |
| Zeros | 1.456 → 1.152 | 6.050 → 2.854 |
| Generated text | 4.698 → 2.001 | 33.692 → 7.474 |
| uint32 counters | 9.799 → 4.061 | 77.161 → 17.057 |
| Gaussian float32 | 9.498 → 2.341 | 82.738 → 9.865 |
| Random bytes | 6.057 → 1.612 | 53.259 → 6.590 |

These were separate processes on a shared GPU. The initial 64 KiB run
showed slower zeros, text and uint32 calls, with simultaneous slowdowns
in unchanged decoder controls. Repeating with nine samples in optimized,
baseline, baseline, optimized order gave lower compression medians for all
five inputs in both repeats. For example, zeros initially took 1.33 → 9.20 ms,
then 1.12, 1.29, 1.22 and 1.08 ms in repeat order. Small-call timings are
sensitive to shared load. Neither comparison includes host payload transfers.
