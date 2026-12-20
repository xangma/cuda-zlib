# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Compare zlib and CUDA decoders from Python bytes to fresh Python bytes."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import platform
import resource
from statistics import median
import time
import zlib

import jax
import numpy as np

from benchmark import cpu_model, gpu_snapshot, make_payload
import cuda_zlib as codec
from cuda_zlib import _ffi


COLD_ROUNDS = 6
WARMUPS = 2
ROUNDS = 18
SEED = 20261009


def sample(method, fn, raw, iteration):
    before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    start = time.perf_counter_ns()
    result = fn()
    ms = (time.perf_counter_ns() - start) / 1e6
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before
    if type(result) is not bytes or result != raw:
        raise ValueError(f"{method} output mismatch")
    return dict(method=method, round=iteration, ms=ms, minor_faults=faults)


def measure(device, workload, size, *, indexed=False):
    raw = make_payload(workload, size, SEED)
    if indexed:
        encoded, offsets = codec.compress_zlib(raw, device, chunk_bytes=32768, return_index=True)
        stream = np.asarray(encoded).tobytes()
        index = np.asarray(offsets).copy()
        del encoded, offsets
    else:
        stream = zlib.compress(raw, 6)
        index = None

    def decode(fn):
        # Include the side index upload in every indexed CUDA call.
        offsets = None if index is None else jax.device_put(index, device)
        return fn(stream, size, device, index=offsets)

    methods = {
        "zlib": lambda: zlib.decompress(stream),
        "pinned": lambda: decode(codec.decompress_zlib_host).tobytes(),
        "bytes": lambda: decode(codec.decompress_zlib_bytes),
    }
    # Cold here means a loaded backend with empty JAX compilation caches
    # and trimmed codec pools. Process startup and trimming are outside timing.
    cold = []
    for i in range(COLD_ROUNDS):
        jax.clear_caches()
        codec.trim_workspace_pool(device)
        cold.append(sample("bytes", methods["bytes"], raw, i))
    rows = []
    # Give every method the same number of turns in each position.
    orders = list(permutations(methods))
    for i in range(-WARMUPS, ROUNDS):
        for name in orders[i % len(orders)]:
            row = sample(name, methods[name], raw, i)
            if i >= 0:
                rows.append(row)
    times = {k: median(r["ms"] for r in rows if r["method"] == k) for k in methods}
    cold_ms = median(r["ms"] for r in cold)
    producer = "cuda-zlib" if indexed else "zlib-6"
    print(producer, workload, size, cold_ms, times, flush=True)
    return dict(workload=workload, size=size, producer=producer, stream_bytes=len(stream),
                index_bytes=0 if index is None else index.nbytes,
                sha256=hashlib.sha256(stream).hexdigest(),
                cold_median_ms=cold_ms, cold_samples=cold, median_ms=times, samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_compilation_cache", False)
    device = jax.devices("gpu")[0]
    if not _ffi.bytes_decoder(device):
        raise RuntimeError("This measurement requires a build with Python development headers")
    result = dict(revision=args.revision, gpu=gpu_snapshot(), cpu=cpu_model(),
                  jax=jax.__version__, numpy=np.__version__, python=platform.python_version(),
                  kernel=platform.release(), zlib=zlib.ZLIB_RUNTIME_VERSION, seed=SEED,
                  level=6, chunk_bytes=32768, cold_rounds=COLD_ROUNDS, warmups=WARMUPS, rounds=ROUNDS,
                  unit="ms", cases=[])
    for workload, size in (("float32", 65536), ("float32", 1 << 20),
                           ("float32", 64 << 20), ("uint32", 64 << 20),
                           ("text", 64 << 20), ("zeros", 64 << 20),
                           ("random", 64 << 20)):
        result["cases"].append(measure(device, workload, size))
        codec.trim_workspace_pool(device)
    for workload in ("float32", "uint32"):
        result["cases"].append(measure(device, workload, 64 << 20, indexed=True))
        codec.trim_workspace_pool(device)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
