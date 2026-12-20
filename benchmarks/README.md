# Running the benchmarks

See the [RTX 4090 results](../BENCHMARKS.md) for timings and the
[profiling guide](../PROFILING.md) for Nsight captures. Run these commands
from the repository root. They save measurements in a temporary directory.

## CPU smoke test

With NumPy installed, check the harness without loading CUDA.

```sh
out="$(mktemp -d)"
python benchmarks/benchmark.py --cpu-only --sizes 65536 --cpu-samples 1 --output "$out/cpu.json"
```

To match the workload in the [Apple M4 Max baselines](CPU_BASELINES.md),
use `--sizes 65536 1048576 67108864 --cpu-samples 5 --seed 20261006`.

## Environment

Use a clean checkout with [CUDA and JAX installed](../README.md#installation).
The recorded revision identifies the Git tree for `src/cuda_zlib`. To repeat
a published measurement, select its revision before running this setup.
The Python bytes benchmarks also need CPython development headers at build time.

```sh
out="$(mktemp -d)"
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_ZLIB_SOURCE_REVISION="$(git rev-parse HEAD:src/cuda_zlib)"
export CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=1073741824
python -c "import cuda_zlib; cuda_zlib.compile_kernels(0)"
```

## Concurrent Python calls

Measure [concurrent Python calls](../examples/README.md#concurrent-python-calls)
after [environment setup](#environment). The script times compression with
index creation and decompression with a ready GPU index separately. Both
include transfers and return Python `bytes`. Each worker holds a distinct
input, its compressed stream and five results until validation.

Compare aggregate GB/s, per-call p50 and p95 latency and peak GPU workspace
across stream counts. The script generates Gaussian float32 values and
disjoint sequences of 32-bit counters locally.

```sh
(
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.01
  for size in 32 64; do
    export CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=$((size * 48 * 1024 * 1024))
    python benchmarks/bench_streams.py --size-mib "$size" --streams 1 2 4 8 \
      --rounds 7 --calls 5 --revision "$CUDA_ZLIB_SOURCE_REVISION" \
      --output "$out/streams-$size.json"
  done
)
```

To reproduce the baseline, use the same script with `src/cuda_zlib` from
[`f15ee73`](https://github.com/xangma/cuda-zlib/tree/f15ee73792a699c106b5a7acf155e0270411f662)
and set `CUDA_ZLIB_SOURCE_REVISION` to `$(git rev-parse f15ee73:src/cuda_zlib)`.

## Single-stream comparisons

The [indexed round trips](../BENCHMARKS.md#indexed-bytes-round-trips)
used tree `ab9354d` at [`f15ee73`](https://github.com/xangma/cuda-zlib/tree/f15ee73792a699c106b5a7acf155e0270411f662).
Run each method separately on the same host.
The CPU tests use fresh worker processes for cold calls. The CUDA test
also times CPU zlib decoding the exact same compressed streams.

```sh
(
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
  export CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=536870912 XLA_PYTHON_CLIENT_MEM_FRACTION=0.018
  for method in zlib-1 zlib-6 cuda; do
    python benchmarks/bench_roundtrip.py --method "$method" \
      --revision "$CUDA_ZLIB_SOURCE_REVISION" --output "$out/roundtrip-$method.json"
  done
)
```

The other Python bytes runs used tree `fa16593` at [`d3a357c`](https://github.com/xangma/cuda-zlib/tree/d3a357c177c79a944d9b1bd98ba3b1d8578777c2)
for [compression](../BENCHMARKS.md#compression-to-python-bytes)
and tree `1ad12d4` at [`bbf529b`](https://github.com/xangma/cuda-zlib/tree/bbf529b8fb9654b207f7b968dbe2c9fe4582ed95)
for [decompression](../BENCHMARKS.md#python-bytes-output).
The [resident indexed run](../BENCHMARKS.md#indexed-decoding)
used tree `e684116` at [`35e0c3d`](https://github.com/xangma/cuda-zlib/tree/35e0c3d2d6e8300997bfeaa87e1b862939f1a951).
Each command can also measure the current checkout.

```sh
(
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
  CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=536870912 XLA_PYTHON_CLIENT_MEM_FRACTION=0.018 \
    python benchmarks/bench_compress_bytes.py \
    --revision "$CUDA_ZLIB_SOURCE_REVISION" --output "$out/compress-bytes.json"
  export CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=773849088
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.015 python benchmarks/bench_bytes.py \
    --revision "$CUDA_ZLIB_SOURCE_REVISION" --output "$out/bytes.json"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.022 python benchmarks/bench_indexed.py \
    --revision "$CUDA_ZLIB_SOURCE_REVISION" --output "$out/indexed.json"
)
```

## Size sweeps and batches

The published sweeps used tree `fd4a826` at [`cb3c0db`](https://github.com/xangma/cuda-zlib/tree/cb3c0db7a1647235711299bf0ee161d4d1fb7b36).
Run these commands after the [environment setup](#environment).

```sh
python benchmarks/profile_resident.py --sizes 65536 1048576 4194304 16777216 67108864 \
  --workloads zeros text uint32 float32 random --seed 20261008 --samples 32 \
  --output "$out/resident.json"
python benchmarks/benchmark.py --sizes 65536 1048576 67108864 --samples 15 \
  --cpu-samples 5 --seed 20261008 --output "$out/single.json"
python benchmarks/small_batch.py --sizes 256 4096 65536 --counts 1 8 32 128 \
  --workloads zeros text random --samples 7 --seed 20261008 --roundtrip \
  --output "$out/batch.json"
python benchmarks/host_outputs.py --source-revision "$CUDA_ZLIB_SOURCE_REVISION" \
  --workload float32 --samples 12 --warmups 2 --seed 20261008 --order-seed 20261009 \
  --output "$out/host.json"
python benchmarks/compare_compression_outputs.py --output "$out/compression.csv"
```

The commands above run one build at a time. The [resident table](../BENCHMARKS.md#resident-checked-decoding-on-rtx-4090)
combines two runs that alternated builds. For the resident figure, use
`--samples 31` and
`--sizes 65536 131072 262144 1048576 8388608 67108864`. The single-stream
and batch commands accept `--cpu-only` with NumPy installed.

<details>
<summary>Time the other counter widths and cuda-zlib streams</summary>

Run this example from the repository root. It covers the additional
cases with two warmups and 24 timed calls per case. Compression,
uploads and verification are outside the timed region.

```python
import statistics
import time
import zlib

import jax
import numpy as np
import cuda_zlib
from benchmarks.benchmark import WORKLOADS, make_payload

device = jax.devices("gpu")[0]
host = jax.sharding.SingleDeviceSharding(device, memory_kind="pinned_host")

def measure(name, raw, data):
    data.block_until_ready()
    size = len(raw)
    decode = jax.jit(lambda x: cuda_zlib.decompress_zlib_checked(x, size, device))
    samples = []
    for _ in range(26):
        start = time.perf_counter_ns()
        result, status = jax.block_until_ready(decode(data))
        samples.append((time.perf_counter_ns() - start) / 1e6)
        assert not np.asarray(status).any()
        assert np.array_equal(jax.device_put(result, host), np.frombuffer(raw, np.uint8))
        del result, status
    print(name, size, statistics.median(samples[2:]), "ms")

for width in (2, 8):
    for size in (65536, 1 << 20, 4 << 20, 16 << 20, 64 << 20):
        raw = np.arange(size // width, dtype=f"<u{width}").tobytes()
        stream = np.frombuffer(zlib.compress(raw, 6), np.uint8)
        measure(f"zlib uint{8 * width}", raw, jax.device_put(stream, device))
        if size == 64 << 20:
            encoded = cuda_zlib.compress_zlib(raw, device, chunk_bytes=32768)
            measure(f"cuda-zlib uint{8 * width}", raw, encoded)

for name in WORKLOADS:
    raw = make_payload(name, 64 << 20, 20261008)
    encoded = cuda_zlib.compress_zlib(raw, device, chunk_bytes=32768)
    measure(f"cuda-zlib {name}", raw, encoded)
```

</details>

## Regenerate the published figures

Use the checkout containing the published reports. The figures were
rendered with Matplotlib 3.11.2 and NumPy 2.5.3. To verify existing exports
without rendering, run only the last command.

```sh
python benchmarks/plot_results.py --input benchmarks/results/rtx4090-20261219-fd4a826.json
python benchmarks/plot_small_batch.py benchmarks/results/small-batch-rtx4090-20261219-fd4a826.json \
  --output-dir benchmarks/figures/small-batch --prefix rtx4090
python benchmarks/plot_resident.py benchmarks/results/resident-checked-rtx4090-20261219-fd4a826.json \
  --output-dir benchmarks/figures
python benchmarks/plot_host_outputs.py --input benchmarks/results/host-outputs/rtx4090-float32-20261219-fd4a826.json \
  --output-dir benchmarks/figures/host-outputs --prefix rtx4090
python benchmarks/verify_figures.py
```

See [Nsight figure commands](../PROFILING.md#render-the-published-figures)
for the workflow and kernel plots.

## Earlier measurements

The dates link to raw JSON samples. Each report records the full package tree ID.

The [earlier compression run](results/rtx4090-compress-bytes-20261220-00ce33d.json)
used package tree `00ce33d` at [`b16a17a`](https://github.com/xangma/cuda-zlib/tree/b16a17ab3476e52f0e2ce2256786c028a21d838c).

| Package tree | Python bytes decoding | Resident indexed |
| --- | --- | --- |
| [`3ed7f21`](https://github.com/xangma/cuda-zlib/tree/7e070659cb81a70bda0e1815a9b9af0a5e488845/src/cuda_zlib) | [2026-12-20](results/rtx4090-bytes-20261220-3ed7f21.json) | — |
| [`8c795e8`](https://github.com/xangma/cuda-zlib/tree/f21e2f79feffdba30ebfccdc7bf70613d16179b4/src/cuda_zlib) | [2026-12-20](results/rtx4090-bytes-20261220-8c795e8.json) | — |
| [`c6eeba5`](https://github.com/xangma/cuda-zlib/tree/d25360a65c2317f855e88c7d9a1297914f09bcc9/src/cuda_zlib) | [2026-12-19](results/rtx4090-bytes-20261219-c6eeba5.json) | — |
| [`b65e03b`](https://github.com/xangma/cuda-zlib/tree/28efb509f4f537b3e9459515f7c6745856ed16ba/src/cuda_zlib) | [2026-12-19](results/rtx4090-bytes-20261219-b65e03b.json) | — |
| [`5c2ca56`](https://github.com/xangma/cuda-zlib/tree/a8aef9538b3bb27f27e05e20b75c9a5114f0f9d1/src/cuda_zlib) | [2026-12-19](results/rtx4090-bytes-20261219-5c2ca56.json) | [2026-12-19](results/rtx4090-indexed-20261219-5c2ca56.json) |
