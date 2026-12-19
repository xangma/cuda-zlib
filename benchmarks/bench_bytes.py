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


WARMUPS = 2
ROUNDS = 18
SEED = 20261009


def measure(device, workload, size):
    raw = make_payload(workload, size, SEED)
    stream = zlib.compress(raw, 6)
    methods = {
        "zlib": lambda: zlib.decompress(stream),
        "pinned": lambda: codec.decompress_zlib_host(stream, size, device).tobytes(),
        "bytes": lambda: codec.decompress_zlib_bytes(stream, size, device),
    }
    rows = []
    # Give every method the same number of turns in each position.
    orders = list(permutations(methods))
    for i in range(-WARMUPS, ROUNDS):
        for name in orders[i % len(orders)]:
            fn = methods[name]
            before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
            start = time.perf_counter_ns()
            result = fn()
            ms = (time.perf_counter_ns() - start) / 1e6
            faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before
            if type(result) is not bytes or result != raw:
                raise ValueError(f"{name} output mismatch")
            del result
            if i >= 0:
                rows.append(dict(method=name, round=i, ms=ms, minor_faults=faults))
    times = {k: median(r["ms"] for r in rows if r["method"] == k) for k in methods}
    print(workload, size, times, flush=True)
    return dict(workload=workload, size=size, sha256=hashlib.sha256(stream).hexdigest(),
                median_ms=times, samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    device = jax.devices("gpu")[0]
    if not _ffi.bytes_download(device):
        raise RuntimeError("This measurement requires a build with Python development headers")
    result = dict(revision=args.revision, gpu=gpu_snapshot(), cpu=cpu_model(),
                  jax=jax.__version__, numpy=np.__version__, python=platform.python_version(),
                  kernel=platform.release(), zlib=zlib.ZLIB_RUNTIME_VERSION, seed=SEED,
                  level=6, warmups=WARMUPS, rounds=ROUNDS, unit="ms", cases=[])
    for workload, size in (("float32", 65536), ("float32", 1 << 20),
                           ("float32", 64 << 20), ("uint32", 64 << 20),
                           ("text", 64 << 20), ("zeros", 64 << 20),
                           ("random", 64 << 20)):
        result["cases"].append(measure(device, workload, size))
        codec.trim_workspace_pool(device)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
