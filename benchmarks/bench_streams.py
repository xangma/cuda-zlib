# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Measure concurrent indexed bytes compression and decompression independently."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from threading import Barrier
from time import perf_counter_ns
import zlib

import numpy as np

from benchmark import CHUNK_BYTES, cpu_model, gpu_snapshot, make_payload, native_build
import cuda_zlib as codec
from cuda_zlib import _ffi

SEED = 20261008
WARMUPS = 2


def fixture(workload, lane, size, device):
    if workload == "uint32":
        start = lane * (size // 4)
        raw = np.arange(start, start + size // 4, dtype="<u4").tobytes()
    else:
        raw = make_payload(workload, size, SEED + lane)
    stream, index = codec.compress_zlib_bytes(raw, device, return_index=True)
    if zlib.decompress(stream) != raw:
        raise ValueError("fixture failed Python zlib validation")
    return raw, stream, index, np.asarray(index).copy()


def burst(pool, device, inputs, operation, calls):
    gate = Barrier(len(inputs), timeout=60)

    def worker(case):
        raw, stream, index, _ = case
        if operation == "compress":
            def invoke():
                return codec.compress_zlib_bytes(raw, device, return_index=True)
        else:
            def invoke():
                return codec.decompress_zlib_bytes(stream, len(raw), device, index=index)

        results = []
        gate.wait()
        for _ in range(calls):
            start = perf_counter_ns()
            result = invoke()
            results.append((start, perf_counter_ns(), result))
        return results

    codec.workspace_pool_stats(device, reset_peak=True)
    lanes = list(pool.map(worker, inputs))
    stats = codec.workspace_pool_stats(device)
    if stats["used_bytes"]:
        raise RuntimeError("live workspace after completed calls")

    # Keep results alive until every worker finishes. Check outside all timers.
    durations = []
    for lane, (raw, stream, _, offsets) in zip(lanes, inputs):
        for start, end, result in lane:
            durations.append(end - start)
            if operation == "compress":
                if result[0] != stream or not np.array_equal(np.asarray(result[1]), offsets):
                    raise ValueError("different stream or index under concurrency")
            elif result != raw:
                raise ValueError("incorrect decompressed bytes")

    events = [(t, delta) for lane in lanes for start, end, _ in lane
              for t, delta in ((start, 1), (end, -1))]
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    elapsed = max(lane[-1][1] for lane in lanes) - min(lane[0][0] for lane in lanes)
    return dict(elapsed_ns=elapsed, peak_concurrent_calls=peak, latency_ns=durations,
                peak_used_bytes=stats["peak_used_bytes"])


def measure(pool, device, inputs, operation, args):
    codec.trim_workspace_pool(device)
    burst(pool, device, inputs, operation, WARMUPS)
    samples = [burst(pool, device, inputs, operation, args.calls) for _ in range(args.rounds)]
    codec.trim_workspace_pool(device)
    volume = len(inputs) * args.calls * len(inputs[0][0])
    throughput = median(volume / row["elapsed_ns"] for row in samples)
    latency = [ns / 1e6 for row in samples for ns in row["latency_ns"]]
    return dict(operation=operation, streams=len(inputs), median_gb_s=throughput,
                p50_ms=median(latency), p95_ms=float(np.percentile(latency, 95)),
                peak_used_bytes=max(row["peak_used_bytes"] for row in samples), samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Git tree for src/cuda_zlib")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size-mib", type=int, default=32)
    parser.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--calls", type=int, default=5, help="calls per worker per round")
    args = parser.parse_args()
    if not 1 <= args.size_mib <= 255 or min(min(args.streams), args.rounds, args.calls) < 1:
        parser.error("use 1–255 MiB and positive worker, round and call counts")

    import jax
    import jaxlib
    device = jax.devices("gpu")[0]
    if not _ffi.bytes_indexed_encoder(device) or not _ffi.bytes_decoder(device):
        parser.error("native Python bytes support requires CPython headers at build time")
    size = args.size_mib << 20
    report = dict(revision=args.revision, started_utc=datetime.now(timezone.utc).isoformat(),
                  cpu=cpu_model(), gpu=gpu_snapshot(), device=device.device_kind,
                  python=platform.python_version(), jax=jax.__version__, jaxlib=jaxlib.__version__,
                  numpy=np.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION,
                  library_sha256=native_build(device)["library_sha256"],
                  retention_bytes=codec.workspace_pool_stats(device)["retention_bytes"],
                  size_bytes=size, chunk_bytes=CHUNK_BYTES, seed=SEED, warmups=WARMUPS,
                  rounds=args.rounds, calls_per_worker=args.calls, fixtures={}, cases=[])
    with args.output.open("x") as output, ThreadPoolExecutor(max(args.streams)) as pool:
        for workload in ("float32", "uint32"):
            inputs = [fixture(workload, i, size, device) for i in range(max(args.streams))]
            report["fixtures"][workload] = [
                dict(size_bytes=len(stream), raw_sha256=hashlib.sha256(raw).hexdigest(),
                     stream_sha256=hashlib.sha256(stream).hexdigest(),
                     index_sha256=hashlib.sha256(offsets).hexdigest())
                for raw, stream, _, offsets in inputs]
            for operation in ("compress", "decompress"):
                for count in args.streams:
                    case = measure(pool, device, inputs[:count], operation, args)
                    report["cases"].append(dict(workload=workload, **case))
                    print(workload, operation, count, f"{case['median_gb_s']:.2f} GB/s", flush=True)
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
