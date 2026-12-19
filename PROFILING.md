# RTX 4090 profiles

Nsight Systems separates GPU kernel time from host work. For elapsed
call times without the profiler, see the [benchmarks](BENCHMARKS.md).

The kernel profiles below predate the optional chunk index and direct Python
`bytes` output. See the [indexed decode](BENCHMARKS.md#indexed-decoding) and
[host output](BENCHMARKS.md#direct-python-bytes) comparisons for elapsed times.

## Kernel time by stage

In the 2026-12-19 profile of [package tree `fd4a826`](benchmarks/sources/fd4a82651a141c68f8af13748b01c79900952a26/src/cuda_zlib),
block discovery for stdlib zlib streams accounted for **34.5%** of GPU kernel time on 16-bit
counters, **16.1%** on 32-bit counters and **17.6%** on 64-bit counters.

The table gives mean **milliseconds per call** for five traced GPU-resident
checked decodes, including two warmups. The producers used stdlib zlib
level 6 or cuda-zlib with 32 KiB chunks. Totals include framing, sorting,
checksums and status checks. Transfers and gaps between kernels are excluded.

| Producer | 64 MiB output | Discover | Parse | Select chain | Emit | Refine | All kernels |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zlib | Zeros | 0.007 | 0.232 | 0.004 | 0.984 | 0.139 | 1.790 |
| zlib | Generated text | 0.192 | 0.801 | 0.012 | 0.882 | 0.485 | 2.805 |
| zlib | 16-bit counters | 1.238 | 0.858 | 0.107 | 0.805 | 0.142 | 3.589 |
| zlib | 32-bit counters | 0.311 | 0.421 | 0.047 | 0.563 | 0.153 | 1.927 |
| zlib | 64-bit counters | 0.364 | 0.295 | 0.046 | 0.520 | 0.414 | 2.068 |
| zlib | Gaussian float32 | 1.043 | 1.265 | 0.226 | 0.823 | 0.140 | 3.939 |
| cuda-zlib | Zeros | 0.018 | 0.212 | 0.080 | 0.506 | 0.035 | 1.289 |
| cuda-zlib | Generated text | 0.224 | 0.686 | 0.220 | 1.020 | 1.316 | 3.900 |
| cuda-zlib | 32-bit counters | 0.321 | 0.437 | 0.077 | 0.567 | 0.138 | 1.974 |
| cuda-zlib | Gaussian float32 | 1.049 | 1.067 | 0.231 | 0.884 | 0.143 | 3.805 |

Discovery tests eight possible block starts per byte. The scanner reads
aligned words inside the stream and individual bytes near the ends.
For each possible dynamic header, the validator compares a seven-bit
prefix with all code-length boundaries in parallel.

A warp can decode up to 32 pairs of Huffman tokens at a time. On 16-bit
counters it often finds two literals with different code lengths. On wider
counters it often finds a literal followed by a match. The parser checks
each predicted pair and resumes at the first change. For streams with
variable token widths, each lane writes aligned groups of four tokens.

Chain selection checks up to 32 consecutive block boundaries at once.
When an empty stored block aligns the next chunk, the warp checks its
header, length and complement. It counts the block against the stream
limit without scheduling an output write.

During emission, a warp can reuse the same source bytes across groups of
16 pairs when each literal alternates with a three-byte match at distance
four or a seven-byte match at distance eight. A change in the pattern
ends reuse. Longer matches can use multiple warps. Refinement follows
remaining references before the checksum is verified.

[Kernel measurements](benchmarks/results/nsight/rtx4090-kernels-fd4a826.csv) ·
[Completed call timings](BENCHMARKS.md#resident-checked-decoding-on-rtx-4090)

## Synchronized workflow timelines

The timelines and figures below were recorded on 2026-12-18 with [`d1ceefd`](https://github.com/xangma/cuda-zlib/tree/d1ceefdd050d68615c34624938d0b94b64a3310a). They include
**64 MiB of Gaussian float32** per file, two warmups and 20 measured calls.
Compression used 32 KiB chunks. Decompression read a stdlib level-6 stream.
Each workflow uploaded the input, completed a compiled call, read metadata,
downloaded a fresh array with `np.asarray`, converted it to Python `bytes`
and checked the result.

### Host download and validation costs

Recorded kernels averaged **5.89 ms** per file for compression and
**9.08 ms** for decompression. The host also waited for transfers, copied
data and validated every file. Each row below is a separate **median in
milliseconds** over the 20 files.

| Host phase | Compression | Decompression |
| --- | ---: | ---: |
| Enqueue upload | 8.51 | 8.03 |
| Complete codec call | 13.01 | 15.80 |
| Download metadata | 0.45 | 0.36 |
| Check status and length | 0.03 | 0.03 |
| Download output to NumPy | 51.84 | 51.57 |
| Copy array to Python bytes | 48.23 | 51.41 |
| Validate output | 460.62 | 5.29 |

The codec phase waits for the input transfer, output and metadata.
The compression workflow downloads the full padded buffer and converts
only the encoded prefix. Its validation step decodes each result with CPU
zlib and checks byte equality. The decompression workflow compares output
with the original payload. The independent checks run outside the codec.

A [separate transfer comparison](benchmarks/results/workflow/rtx4090-download-float32.json)
on the same input found that downloading decoded data into pinned memory
took **3.74 ms** at the median, compared with **52.12 ms** via `np.asarray`.
Copying the pinned array into Python bytes still took **51.76 ms**.
[Passing a memoryview](BENCHMARKS.md#consumer-output-formats-on-rtx-4090)
lets a consumer share the array.

![Warmed decompression workflow for 64 MiB of Gaussian float32](benchmarks/figures/workflow/decompress-warmed-loop.png)

The dashed boundaries mark the measured loop. Each transfer contributes
its bytes to the 10 ms interval in which it completed. GPU activity
shows the fraction of the interval covered by kernels. Whole-device
memory includes other applications. On the CPU plot, 100% represents
one logical core. Missing samples appear as gaps.

[Compression data](benchmarks/results/workflow/rtx4090-compress-float32.json) ·
[Decompression data](benchmarks/results/workflow/rtx4090-decompress-float32.json) ·
[Coarse timeline](benchmarks/results/timeline/rtx4090-float32.json) ·
[Instrumentation comparison](benchmarks/results/workflow/instrumentation.json)

## Resident decoding stage matrix

The [16 resident traces](benchmarks/results/nsight/rtx4090-decode.json)
at `d1ceefd` contain one warmed, checked `jax.jit` decode per case.
The inputs cover five workloads at 64 KiB, 1 MiB and 64 MiB, plus counters
at 128 KiB. Uploads and host checks happened outside the capture.
Every output passed an independent byte comparison.

![Share of recorded kernel time by decode stage at d1ceefd](benchmarks/figures/nsight/stage-shares.png)

Each bar sums to 100% of recorded kernel durations, including guarded
launches. The label shows the kernel sum in milliseconds.
In the [activity timeline](benchmarks/figures/nsight/activity-timeline.png),
GPU span runs from the first recorded GPU activity to the last. Gaps
alone cannot identify synchronization, CPU execution or preemption.

Nsight warned that CUDA events might be missing in all 16 captures.
Workflow captures also reported CUDA startup and NVTX warnings.
All expected host ranges were matched, but missing GPU activities could
affect stage shares and gaps.

## Published profile data and reproduction

These captures used Nsight Systems 2026.1.3 on the
[benchmark workstation](BENCHMARKS.md#recorded-cuda-results).
All figures in this section use `d1ceefd`.

<details>
<summary>Download figures in PNG, SVG or PDF</summary>

| Figure | Formats |
| --- | --- |
| Compression, whole process | [PNG](benchmarks/figures/workflow/compress-whole-process.png) · [SVG](benchmarks/figures/workflow/compress-whole-process.svg) · [PDF](benchmarks/figures/workflow/compress-whole-process.pdf) |
| Compression, warmed loop | [PNG](benchmarks/figures/workflow/compress-warmed-loop.png) · [SVG](benchmarks/figures/workflow/compress-warmed-loop.svg) · [PDF](benchmarks/figures/workflow/compress-warmed-loop.pdf) |
| Decompression, whole process | [PNG](benchmarks/figures/workflow/decompress-whole-process.png) · [SVG](benchmarks/figures/workflow/decompress-whole-process.svg) · [PDF](benchmarks/figures/workflow/decompress-whole-process.pdf) |
| Decompression, warmed loop | [PNG](benchmarks/figures/workflow/decompress-warmed-loop.png) · [SVG](benchmarks/figures/workflow/decompress-warmed-loop.svg) · [PDF](benchmarks/figures/workflow/decompress-warmed-loop.pdf) |
| Coarse decode, whole process | [PNG](benchmarks/figures/timeline/whole-process.png) · [SVG](benchmarks/figures/timeline/whole-process.svg) · [PDF](benchmarks/figures/timeline/whole-process.pdf) |
| Coarse decode, warmed loop | [PNG](benchmarks/figures/timeline/warmed-loop.png) · [SVG](benchmarks/figures/timeline/warmed-loop.svg) · [PDF](benchmarks/figures/timeline/warmed-loop.pdf) |
| Kernel time by stage | [PNG](benchmarks/figures/nsight/stage-shares.png) · [SVG](benchmarks/figures/nsight/stage-shares.svg) · [PDF](benchmarks/figures/nsight/stage-shares.pdf) |
| GPU activity timeline | [PNG](benchmarks/figures/nsight/activity-timeline.png) · [SVG](benchmarks/figures/nsight/activity-timeline.svg) · [PDF](benchmarks/figures/nsight/activity-timeline.pdf) |

</details>

### Capture a resident decode

Use the [benchmark environment](BENCHMARKS.md#reproduce) with `nsys` on
`PATH`. For the kernel table, capture each workload separately. This
command traces five calls including the harness's first warmup.

```sh
out="$(mktemp -d)"
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python benchmarks/trace.py --output "$out/text" -- \
  python benchmarks/profile_resident.py --sizes 67108864 --workloads text \
    --seed 20261008 --samples 4 --output "$out/text.json"
nsys stats --report cuda_gpu_kern_sum "$out/text.nsys-rep"
```

For a single warmed call as in the stage matrix, add
`--cuda-profiler-single-range` before `--` and replace `--samples 4`
with `--cuda-profiler-range`.

### Capture both workflows

Install `psutil`, `nvidia-ml-py` and Matplotlib alongside CUDA-enabled JAX.
Adjust the NVTX path for your toolkit. The runner captures, validates and
plots both operations. Use `--no-plots` to collect data without Matplotlib.

```sh
out="$(mktemp -d)"
GPU_UUID="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
NVTX=/usr/local/cuda-12.1/lib64/libnvToolsExt.so
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python benchmarks/run_workflow.py --output-dir "$out/workflows" \
  --gpu-uuid "$GPU_UUID" --device 0 --nvtx-library "$NVTX" \
  --operation both --size 67108864 --workload float32 --seed 20261008 \
  --warmups 2 --iterations 20 --sample-ms 10 --compare-instrumentation
```

### Render the published figures

Use the checkout containing the reports, Matplotlib 3.11.2 and NumPy 2.5.3.
The final command checks the source, report, renderer and export hashes
without requiring a GPU or the original traces.

```sh
python benchmarks/plot_nsight.py
python benchmarks/plot_timeline.py
python benchmarks/plot_workflow.py \
  --compress benchmarks/results/workflow/rtx4090-compress-float32.json \
  --decompress benchmarks/results/workflow/rtx4090-decompress-float32.json
python benchmarks/verify_figures.py
```
