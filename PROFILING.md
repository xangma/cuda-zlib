# Compression and decompression profiles on RTX 4090

These profiles were recorded on 2026-12-18 on a shared NVIDIA GeForce RTX 4090
at [`cc1b52d`](https://github.com/xangma/cuda-zlib/tree/cc1b52dc05b303ce4565231f9b6514dea51dc274). The [workflow timelines](#synchronized-workflow-timelines)
cover complete calls with transfers and output checks. The
[resident decode traces](#resident-decoding-stage-matrix) isolate a warmed
decode with data already on the GPU.

Across 20 measured workflows with **64 MiB of Gaussian float32 data**,
chunk encoding accounted for **93.0%** of recorded compression kernel
time. Candidate discovery was the largest decompression stage at **36.8%**.
On the host, compression spent the most time validating the encoded stream.
Decompression spent the most time creating the host array and copying it
into Python bytes. See the [benchmarks](BENCHMARKS.md) for throughput and
CPU comparisons.

## Synchronized workflow timelines

Both operations use the same seeded 64 MiB Gaussian float32 payload, two complete
warmups and 20 checked workflows. Each workflow uploads input, completes a JIT
codec call, checks native metadata, downloads output, constructs Python bytes
and validates the result. Decompression consumes an independent stdlib level-6
stream. Compression uses 32 KiB chunks. It downloads the full
67,119,110-byte padded array and converts the 62,162,219-byte encoded prefix
to Python `bytes` after checking its length.

The CUDA/NVTX traces below recorded **7.55 ms** of compression kernels and
**15.43 ms** of decompression kernels per file on average. Each value is the
sum of recorded kernel durations in the measured loop divided by 20. The
[completed codec call](#host-download-and-validation-costs) also includes
the host's wait for the input transfer and for both output arrays.

### Compression

![Compression, full process](benchmarks/figures/workflow/compress-whole-process.png)

[SVG](benchmarks/figures/workflow/compress-whole-process.svg) ·
[PDF](benchmarks/figures/workflow/compress-whole-process.pdf)

![Compression, warmed loop](benchmarks/figures/workflow/compress-warmed-loop.png)

[SVG](benchmarks/figures/workflow/compress-warmed-loop.svg) ·
[PDF](benchmarks/figures/workflow/compress-warmed-loop.pdf)

Compression validation independently decompresses every returned stream with
stdlib zlib and compares its bytes. This CPU oracle is a separate phase outside
the CPU-codec guard. Codec and transfer phases forbid CPU codec calls.

### Decompression

![Decompression, full process](benchmarks/figures/workflow/decompress-whole-process.png)

[SVG](benchmarks/figures/workflow/decompress-whole-process.svg) ·
[PDF](benchmarks/figures/workflow/decompress-whole-process.pdf)

![Decompression, warmed loop](benchmarks/figures/workflow/decompress-warmed-loop.png)

[SVG](benchmarks/figures/workflow/decompress-warmed-loop.svg) ·
[PDF](benchmarks/figures/workflow/decompress-warmed-loop.pdf)

Decompression validation compares decoded bytes with the original payload.
Neither operation's validation phase is part of resident codec latency.
These workflows use ordinary `np.asarray(device_array)` output materialization;
the benchmark host-array API, `decompress_zlib_host`, explicitly transfers to
JAX pinned host memory. Their host timing scopes differ.

### Host download and validation costs

The five-condition [instrumentation comparison](benchmarks/results/workflow/instrumentation.json)
uses separate processes, the same fixture and native build, and fresh outputs.
Each entry divides measured loop wall time by 20 files. It includes validation
and time between annotations.

| Condition, in recorded order | Compression (ms/file) | Decompression (ms/file) |
| --- | ---: | ---: |
| Plain, no telemetry or NVTX | 602.2 | 148.3 |
| Process-tree telemetry | 599.7 | 150.1 |
| Telemetry + CUDA/NVTX | 595.0 | 147.6 |
| Telemetry + CUDA/NVTX/OSRT | 603.2 | 147.6 |
| Plain repeat | 605.6 | 146.7 |

The plain runs bracket the instrumented runs in time. They show similar
overall costs. This sequential experiment on a shared GPU cannot separate
profiler overhead from changes in system load.

The next table shows the median duration of each host phase across the
20 measured files in the **CUDA/NVTX** run used for the figures. The codec
phase waits for input, output and metadata. Each row has its own median,
so summing the rows will not reproduce the loop mean above.

| Host phase | Compression (ms) | Decompression (ms) |
| --- | ---: | ---: |
| Upload enqueue | 8.28 | 7.99 |
| Completed codec call | 15.39 | 22.13 |
| Native metadata download | 0.40 | 0.38 |
| Status and extent checks | 0.03 | 0.03 |
| Output materialization | 51.05 | 51.36 |
| Host array → Python bytes | 46.96 | 51.82 |
| Output validation | 457.34 | 5.25 |

For compression, the independent CPU zlib check took **457.34 ms** per file
at the median. It decodes each stream and compares the result with the input.
For decompression, making the host array and copying its contents into
Python bytes took **51.36 ms** and **51.82 ms** respectively. These steps
follow the completed codec call. Materializing the host array includes both
allocation and transfer work.

### Pinned transfers and bounded scheduling

A separate [download diagnostic](benchmarks/results/workflow/rtx4090-download-float32.json)
uses the same 64 MiB fixture with inputs already on the GPU. Each route has
two warmups and 12 measured files. The table divides batch wall time by 12,
including host byte construction and validation. Each call produces a fresh
result.

| Host route | Compression (ms/file) | Decompression (ms/file) |
| --- | ---: | ---: |
| Ordinary `np.asarray` | 596.52 | 146.32 |
| Pinned host transfer, serial | 539.08 | 86.95 |
| Pinned host transfer, depth-two queue | 539.44 | 86.23 |

The next table isolates the **output materialization** phase. Values are the
medians across 12 decompressions. The pinned routes use a JAX transfer to
pinned host memory. The ordinary route calls `np.asarray` on the device array.

| Decompression output route | Wall time (ms) | Calling-thread CPU (ms) | Process minor faults |
| --- | ---: | ---: | ---: |
| Ordinary `np.asarray` | 53.10 | 45.89 | 16,385 |
| Pinned host transfer, serial | 3.55 | 0.25 | 0 |
| Pinned host transfer, depth-two queue | 17.89 | 0.26 | 0 |

Serial pinned transfer also reduced median output materialization for
compression, from **50.72 ms** to **3.55 ms**. The lower calling-thread CPU
time and minor-fault counts are consistent with a reduction in host allocation
and first-touch costs. Process counters include other threads, so they cannot
identify a particular allocation. Median major faults were zero.

After a serial pinned download, converting the decompressed array to Python
`bytes` still took **53.00 ms** at the median. `decompress_zlib_host` returns
a read-only array in pinned host memory. A consumer that accepts a
`memoryview` can share that buffer, as the [file example](examples/decompress_file.py)
does. See [consumer output formats](BENCHMARKS.md#consumer-output-formats-on-rtx-4090)
for complete calls starting with host input and matching CPU output types.

The depth-two queue submits the next independent codec call before consuming
the current output. It retains at most two results and checks metadata before
each host transfer. Its batch times were close to serial pinned times. A
queued download can include scheduling and waiting. The fixed run order and
shared machine limit what we can conclude about overlap.

In a separate decompression cache probe, the first `np.asarray` took
**52.68 ms**. Repeating it on the same result took
**0.070 ms** and shared the first array's storage. Both probe
calls are excluded from the fresh-result table.

Use a fresh output path to reproduce this diagnostic.

```sh
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python benchmarks/profile_download.py --source-revision "$(git rev-parse HEAD)" \
  --operation both --size 67108864 --iterations 12 --warmups 2 \
  --output /tmp/cuda-zlib-download.json
```

The public normalized report records phase wall/thread CPU times, process and
optional thread page faults, source/native hashes and every output check.
Collection commands, logs and receipts stay with the local capture package.
This diagnostic does not replace host-byte CPU comparisons in
[benchmarks](BENCHMARKS.md).

### Reading the panels

All panels share one elapsed-time axis. Dashed lines bound the measured loop;
the zoom includes up to 40 ms of context on each side.

| Panel | Interpretation |
| --- | --- |
| Host annotations | Nested wall-time ranges. Upload enqueues work; codec waits for output and metadata. Download/check contains metadata download, status/extent checks, output download, host bytes conversion and validation. Initialization may also enqueue GPU work. |
| CUDA intervals | Exact recorded kernels, copies and memsets for the worker process tree on the selected physical GPU. Host annotations do not establish exclusive GPU ownership. |
| Transfers | Bytes assigned to 10 ms bins at copy completion, separated by direction; these are not instantaneous PCIe bandwidth. |
| Kernel activity | Union of recorded kernel intervals divided by actual bin duration, including the final partial bin; activity coverage is not occupancy. |
| GPU memory | Observed worker-PID compute allocations alongside whole-device used memory. Other applications contribute to the whole-device line. |
| CPU | Differences in cumulative process-tree CPU time over actual counter intervals; 100% represents one logical CPU. |
| RSS | Summed process-tree resident memory, which can count shared pages more than once. |

Telemetry requests 10 ms polling but records actual query brackets, lifetimes
and errors. Curves use per-metric query midpoints; CPU averages use the midpoint
of the counter interval. The figure states achieved cadence and the NVTX origin
bracket's host/CUDA alignment uncertainty. Resource sampling has its own wider
query windows. Missing observations remain gaps. NVML utilization has a native
reporting window that polling cannot improve.

| Capture | Resource samples | Median interval (ms) | Origin uncertainty (µs) | GPU activities |
| --- | ---: | ---: | ---: | ---: |
| Compression | 380 | 42.63 | ±44.339 | 246 |
| Decompression | 244 | 41.74 | ±45.676 | 950 |
| Coarse decompression | 206 | 49.16 | ±41.553 | 950 |

Nsight warned that some NVTX events might be missing. The extractor matched
all **180** expected host ranges in each detailed trace and all **70** in
the coarse trace. In the detailed timelines, the CUDA startup and
no-CUDA-event warnings refer to the collector and a different process in
the worker's process tree. All 246 and 950 recorded GPU activities belong to
the corresponding codec worker. Without scheduling data,
gaps in recorded activity cannot be assigned to CPU execution, preemption
or synchronization.

[Normalized compression](benchmarks/results/workflow/rtx4090-compress-float32.json)
and [normalized decompression](benchmarks/results/workflow/rtx4090-decompress-float32.json)
reports retain runtime, harness, runner, extractor and native-library identities.
Raw traces and collection receipts remain local. The public reports and
figures can be verified without them. The
[coarse decoding capture](benchmarks/results/timeline/rtx4090-float32.json)
provides the same seven resource and activity panels with fewer host annotations
([whole process](benchmarks/figures/timeline/whole-process.png),
[warmed loop](benchmarks/figures/timeline/warmed-loop.png)).

## Resident decoding stage matrix

These Nsight Systems figures show **recorded GPU activity for one warmed,
checked JIT decoding call per case**. They identify where recorded kernel time
is spent.

The input streams were compressed with stdlib zlib level 6.
The matrix covers five synthetic workloads at 64 KiB, 1 MiB and 64 MiB,
plus a 128 KiB integer stream. Inputs are already on the GPU. Native build,
compilation, payload generation, upload, host status reads and output byte
comparisons happen outside the capture. Each result is checked byte for byte
against the CPU oracle after capture; CPU codec calls are forbidden during
the measured call.

All 16 captures include the warning **“Not all CUDA events might have been
collected.”** Each SQLite import passed the checks for kernel mapping, input
identity and output bytes. The figures show the recorded activities. Missing
events could affect the stage shares and gaps. These traces cannot establish
instruction stalls, bandwidth limits or the reason for a gap.

## Kernel time by stage

![Recorded decoding kernel time by stage](benchmarks/figures/nsight/stage-shares.png)

[SVG](benchmarks/figures/nsight/stage-shares.svg) ·
[PDF](benchmarks/figures/nsight/stage-shares.pdf)

Each bar divides the **sum of recorded kernel durations** into stages. Memory
operations and intervals without recorded GPU activity are excluded from this
denominator. The number beside each bar is the kernel sum in milliseconds;
equal bar lengths do not imply equal decoding time. Guarded launches count
even when a kernel takes an early exit.

Emission accounts for the largest share of kernel time for 64 MiB of zeros,
text and counters. Candidate discovery leads for float32. Stored-block chain
selection dominates random bytes. These percentages come from individual
resident calls, so they can differ from the 20-file workflow averages.

| 64 MiB workload | Kernel sum (ms) | GPU span (ms) | Largest stage | Share of kernel sum |
| --- | ---: | ---: | --- | ---: |
| Zeros | 2.711 | 2.843 | Emission | 47.37% |
| Generated text | 14.724 | 14.817 | Emission | 40.47% |
| Integer counters | 12.697 | 12.794 | Emission | 41.89% |
| Gaussian float32 | 15.292 | 15.390 | Discovery | 37.03% |
| Uniform random bytes | 1.818 | 1.910 | Chain selection | 76.46% |

For the 128 KiB integer stream in the [activity timeline](#execution-timeline),
token description and emission together account for
**98.12%** of the 6.097 ms kernel sum. Each 64 KiB case
used one fused kernel, so its internal work cannot be separated in this view.

| Stage | Work represented by the recorded kernels |
| --- | --- |
| Fused decode | Combined stream parsing, output emission and internal checks; work within each kernel cannot be timed separately here |
| Framing | Validate stream framing and initialize or clear decoder output |
| Discovery | Find and validate possible block starts; finalize candidate storage |
| Sorting | CUB radix sort of candidate positions |
| Token description | Parse candidate blocks and optional fixed-block summaries; record extents and output sizes |
| Chain selection | Select the valid block chain, including validation of stored-only block chains |
| Emission | Emit literal or reference roots and stored bytes using the selected emitters |
| Refinement | Resolve reference roots |
| Checksum | Write output bytes and compute/reduce Adler-32 |
| Status verification | Check chain, emission and refinement status and the final result |

## Execution timeline

![Recorded decoding GPU activity timeline](benchmarks/figures/nsight/activity-timeline.png)

[SVG](benchmarks/figures/nsight/activity-timeline.svg) ·
[PDF](benchmarks/figures/nsight/activity-timeline.pdf)

Each panel has its own time scale, starting at its first recorded GPU
activity. Every imported kernel, memset and memcpy interval is shown.
**GPU span** runs from the first activity start to the last activity end.
**Uncovered time** is that span minus the union of recorded activity intervals;
it is not attributed to CPU work or synchronization. Kernel and memory sums
can differ from the span and from the harness's completed-call wall time.

## Published profile data and reproduction

The [normalized report](benchmarks/results/nsight/rtx4090-decode.json) records
per-activity durations, kernel geometry, source and native-library identities,
and collection warnings. The repository publishes the normalized reports and
figures. The private capture package retains the original Nsight traces,
launch receipts and logs. SQLite exports can be regenerated from the traces.
The figure verifier checks normalized reports, source identities and exported
figure hashes without requiring private files.

All captures used **Nsight Systems 2026.1.3**, CUDA toolkit **12.1.105**,
driver **610.57.04**, Python **3.12.8**, NumPy **2.2.6** and JAX/JAXlib
**0.11.2**. The [RTX 4090 benchmarks](BENCHMARKS.md#recorded-cuda-results)
and these profiles have identical codec source hashes and native build
settings. All the profiles used one freshly built library. Its SHA-256 is
`0282f14ea13ca04e501e316a8b1967ecb690fcbb11e28a3bc06768dcb73e5b31`.
The earlier benchmark binary has a different hash.

The shared workstation's display driver blocked the first Nsight launch.
For these headless runs we used a private mount namespace with `/dev/null`
bound over `/dev/nvidia-modeset` for the profiling process tree. The CUDA
compute devices remained available. The commands below assume a working
Nsight installation and a prebuilt native cache.

### Render all eight figures

Use the current checkout and Matplotlib 3.11.2 with NumPy 2.5.3 to
regenerate the figures from the published reports.

```sh
python benchmarks/plot_nsight.py
python benchmarks/plot_timeline.py
python benchmarks/plot_workflow.py \
  --compress benchmarks/results/workflow/rtx4090-compress-float32.json \
  --decompress benchmarks/results/workflow/rtx4090-decompress-float32.json
python benchmarks/verify_figures.py
```

### Capture the resident decode stages

Run the following commands from the repository root at the measured revision.

```sh
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
nsys profile --trace=cuda --cuda-graph-trace=node --cuda-event-trace=false \
  --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
  --capture-range-end=stop --discard-environment=true \
  --output /tmp/uint32-131072 \
  python benchmarks/profile_resident.py --sizes 131072 --workloads uint32 \
    --samples 1 --seed 20261008 --cuda-profiler-range \
    --output /tmp/uint32-131072-profile.json

nsys export --type sqlite --output /tmp/uint32-131072.sqlite \
  /tmp/uint32-131072.nsys-rep
```

For the full matrix, run a separate process per workload and size, with
one marked decode per trace. Use `zeros`, `text`, `uint32`, `float32` and
`random` at 65536, 1048576 and 67108864 bytes, plus `uint32` at 131072 bytes.
Keep the command, logs, launch time and artifact digests for every case,
together with the stage and native receipts for the run.

To extract locally collected stage captures, export each `.nsys-rep` to an
adjacent `.sqlite` file with the command above, then provide the local capture
directory and receipts to the extractor.

```sh
python benchmarks/extract_nsight.py --capture-dir /tmp/cuda-zlib-captures \
  --stage-receipt /tmp/cuda-zlib-captures/STAGE.json \
  --native-receipt /tmp/cuda-zlib-captures/native.json \
  --source-revision cc1b52dc05b303ce4565231f9b6514dea51dc274 \
  --output /tmp/rtx4090-decode.json
```

If regenerating SQLite from a saved trace, `--reexported-sqlite` allows the
SQLite hash to differ from the original export. The extractor checks the
raw trace, source, fixture and launch identities. It rejects unmapped
kernels and failed imports and retains collection warnings.

### Capture and plot both workflows with one command

Install `psutil`, `nvidia-ml-py`, NumPy and Matplotlib in a compatible CUDA/JAX
profiling environment. This example selects GPU 0 and the CUDA 12.1 NVTX
library. Adjust the library path for your toolkit. Use a fresh output
directory and a prebuilt native cache to match this run.

```sh
GPU_UUID="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
NVTX=/usr/local/cuda-12.1/lib64/libnvToolsExt.so
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python benchmarks/run_workflow.py --output-dir /tmp/cuda-zlib-workflows \
  --gpu-uuid "$GPU_UUID" --device 0 --nvtx-library "$NVTX" \
  --operation both --size 67108864 --workload float32 --seed 20261008 \
  --warmups 2 --iterations 20 --sample-ms 10 --compare-instrumentation
```

The runner records the checkout revision. For a source archive, supply its full
`--source-revision`. Source hashes identify the actual runtime and harness.
It captures CUDA/NVTX, exports private SQLite intermediates, validates and
normalizes each capture, and renders both whole-process and warmed-loop plots
as PNG, SVG and PDF. Every subprocess has a launch receipt, exact command,
PID, log and stop command. Failure leaves its diagnostic files and stops the
owned launch tree. `--operation compress` or `decompress` selects one codec.
`--no-plots` permits collection without Matplotlib on the GPU host.

The `--compare-instrumentation` option runs, in order, plain, telemetry-only,
CUDA/NVTX, CUDA/NVTX/OSRT, then a second plain control for each operation.
`comparison.json` contains the complete measured-loop duration and separate
phase statistics for every condition. Nested phases must not be added to their
parent duration. The published figures use the CUDA/NVTX run for each
operation. `--trace cuda,nvtx,osrt` selects the OS runtime trace for rendering.

The default `--nvtx-domain-exclude=TSL` keeps the application's markers
and excludes JAX's TSL domain. These captures used `psutil` 7.0.0 and
`nvidia-ml-py` 13.615.71. Extraction checks imported kernels, output bytes,
source and native build identities, the physical GPU, clock alignment and
host launch correlations. Collection warnings remain in each report.

### Capture the coarse decode timeline

Use the same `GPU_UUID` and `NVTX` values as above. This separate capture
groups the download and validation phases together.

```sh
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
nsys profile --trace=cuda,nvtx,osrt --nvtx-domain-exclude=TSL \
  --cuda-graph-trace=node --cuda-event-trace=false --sample=none \
  --cpuctxsw=none --wait=all --discard-environment=true \
  --output /tmp/cuda-zlib-coarse \
  python benchmarks/profile_timeline.py --output /tmp/cuda-zlib-coarse.json \
    --source-revision "$(git rev-parse HEAD)" --gpu-uuid "$GPU_UUID" \
    --nvtx-library "$NVTX" --device 0 --size 67108864 --workload float32 \
    --seed 20261008 --warmups 2 --iterations 20 --sample-ms 10
nsys export --type sqlite --output /tmp/cuda-zlib-coarse.sqlite \
  /tmp/cuda-zlib-coarse.nsys-rep
```

Use [extract_timeline.py](benchmarks/extract_timeline.py) for the coarse
capture and [extract_workflow.py](benchmarks/extract_workflow.py) for
detailed captures. Both accept `--sqlite`, `--telemetry`, `--receipt` and
`--output`. Keep the command, logs and artifact hashes with the capture
receipt. The detailed workflow runner writes this receipt as `capture.json`.
If a fresh SQLite export differs, update its hash in a copy of the receipt
while preserving all other hashes.
