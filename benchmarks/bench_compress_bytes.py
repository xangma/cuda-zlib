# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Time three CUDA compression paths from Python bytes to exact Python bytes."""

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import platform
from statistics import median
import time
import zlib

import jax
import numpy as np

from benchmark import CHUNK_BYTES, cpu_model, gpu_snapshot, make_payload, native_build
import cuda_zlib as codec
from cuda_zlib import _ffi

COLD_ROUNDS = 6
WARMUPS = 2
ROUNDS = 18
SEED = 20261008


def measure(device, workload, size):
    if workload in ("uint16", "uint64"):
        dtype = np.dtype("<u2" if workload == "uint16" else "<u8")
        raw = np.arange(size // dtype.itemsize, dtype=dtype).tobytes()
    else:
        raw = make_payload(workload, size, SEED)
    methods = {
        "ordinary": lambda: np.asarray(codec.compress_zlib(raw, device)).tobytes(),
        "pinned": lambda: codec.compress_zlib_host(raw, device).tobytes(),
        "bytes": lambda: codec.compress_zlib_bytes(raw, device),
    }
    orders = list(permutations(methods))
    reference = None
    samples = {}
    medians = {}
    for phase, count in (("cold", COLD_ROUNDS), ("warmup", WARMUPS), ("warm", ROUNDS)):
        rows = []
        for i in range(count):
            # Each path runs in each position equally often in both timed phases.
            order = orders[i % len(orders)]
            times = {}
            for name in order:
                if phase == "cold":
                    jax.clear_caches()
                    codec.trim_workspace_pool(device)
                start = time.perf_counter_ns()
                stream = methods[name]()
                times[name] = (time.perf_counter_ns() - start) / 1e6
                if reference is None:
                    if zlib.decompress(stream) != raw:
                        raise ValueError(f"{workload} failed stdlib validation")
                    reference = stream
                if type(stream) is not bytes or stream != reference:
                    raise ValueError(f"{workload} mismatch on {name} {phase} {i}")
                del stream
            rows.append(dict(order=order, ms=times))
        if phase != "warmup":
            samples[phase] = rows
            medians[phase] = {key: median(row["ms"][key] for row in rows) for key in methods}
    # Isolate the direct call's GPU pool peak from the two JAX paths.
    codec.workspace_pool_stats(device, reset_peak=True)
    if methods["bytes"]() != reference:
        raise ValueError(f"{workload} mismatch during workspace measurement")
    peak = codec.workspace_pool_stats(device)["peak_used_bytes"]
    print(workload, size, medians, peak, flush=True)
    return dict(workload=workload, size=size, stream_bytes=len(reference),
                input_sha256=hashlib.sha256(raw).hexdigest(),
                encoded_sha256=hashlib.sha256(reference).hexdigest(),
                median_ms=medians, samples=samples, direct_peak_bytes=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_compilation_cache", False)
    device = jax.devices("gpu")[0]
    if not _ffi.bytes_encoder(device):
        raise RuntimeError("This measurement requires a build with Python development headers")
    result = dict(revision=args.revision, gpu=gpu_snapshot(), cpu=cpu_model(),
                  jax=jax.__version__, numpy=np.__version__, python=platform.python_version(),
                  kernel=platform.release(), zlib=zlib.ZLIB_RUNTIME_VERSION, seed=SEED,
                  library_sha256=native_build(device)["library_sha256"],
                  retention_bytes=codec.workspace_pool_stats(device)["retention_bytes"],
                  chunk_bytes=CHUNK_BYTES, cold_rounds=COLD_ROUNDS, warmups=WARMUPS,
                  rounds=ROUNDS, unit="ms", cases=[])
    for size in (65536, 1 << 20, 64 << 20):
        workloads = ["float32", "uint32"]
        if size == 64 << 20:
            workloads += ["uint16", "uint64", "text", "zeros", "random"]
        for workload in workloads:
            result["cases"].append(measure(device, workload, size))
            codec.trim_workspace_pool(device)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
