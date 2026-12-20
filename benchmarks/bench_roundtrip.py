# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Time complete bytes round trips and standalone decoding on the same streams."""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import platform
from statistics import median
import time
import zlib

import numpy as np

from benchmark import CHUNK_BYTES, cpu_model, gpu_snapshot, make_payload, native_build
import cuda_zlib as codec

SEED = 20261008
CPU_COUNTS = (3, 1, 5)
CUDA_COUNTS = (6, 2, 18)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def round_trip(raw, level, device=None):
    size = len(raw)
    if device is None:
        start = time.perf_counter_ns()
        stream = zlib.compress(raw, level)
        middle = time.perf_counter_ns()
        decoded = zlib.decompress(stream)
        end = time.perf_counter_ns()
        index = None
    else:
        start = time.perf_counter_ns()
        stream, index = codec.compress_zlib_bytes(raw, device, return_index=True)
        middle = time.perf_counter_ns()
        decoded = codec.decompress_zlib_bytes(stream, size, device, index=index)
        end = time.perf_counter_ns()
    if type(stream) is not bytes or type(decoded) is not bytes or decoded != raw:
        raise ValueError("round trip failed")
    return ((middle - start) / 1e6, (end - start) / 1e6, digest(stream),
            None if index is None else digest(np.asarray(index)))


def decode_only(stream, raw, device=None, index=None):
    size = len(raw)
    start = time.perf_counter_ns()
    if device is None:
        result = zlib.decompress(stream)
    else:
        result = codec.decompress_zlib_bytes(stream, size, device, index=index)
    ms = (time.perf_counter_ns() - start) / 1e6
    if type(result) is not bytes or result != raw:
        raise ValueError("standalone decode failed")
    return ms


def reset(device):
    import jax
    jax.clear_caches()
    codec.trim_workspace_pool(device)


def measure(workload, size, level, device, pool):
    raw = make_payload(workload, size, SEED)
    if device is None:
        stream, index = zlib.compress(raw, level), None
    else:
        stream, index = codec.compress_zlib_bytes(raw, device, return_index=True)
    if zlib.decompress(stream) != raw:
        raise ValueError("reference stream failed stdlib validation")
    hashes = digest(stream), None if index is None else digest(np.asarray(index))
    cold, warmups, warm = CPU_COUNTS if device is None else CUDA_COUNTS
    samples = {}
    for phase, count in (("cold", cold), ("warmup", warmups), ("warm", warm)):
        rows = []
        for _ in range(count):
            if phase == "cold" and device is None:
                # A fresh worker for each operation. Process startup, imports
                # and IPC finish before the worker starts its clock.
                encode, total, *actual = pool.apply(round_trip, (raw, level))
                decode = pool.apply(decode_only, (stream, raw))
            else:
                if phase == "cold":
                    reset(device)
                encode, total, *actual = round_trip(raw, level, device)
                if phase == "cold":
                    reset(device)
                decode = decode_only(stream, raw, device, index)
            if tuple(actual) != hashes:
                raise ValueError("stream or chunk index changed between calls")
            rows.append(dict(encode=encode, decode=decode, round_trip=total))
        if phase != "warmup":
            samples[phase] = rows
    medians = {phase: {k: median(row[k] for row in rows) for k in rows[0]}
               for phase, rows in samples.items()}
    result = dict(workload=workload, size=size, input_sha256=digest(raw),
                  stream_bytes=len(stream), stream_sha256=hashes[0], index_sha256=hashes[1],
                  index_bytes=0 if index is None else index.nbytes,
                  median_ms=medians, samples_ms=samples)
    if device is not None:
        # Compare decoders on identical bytes without interleaving the CPU
        # control with timed CUDA calls. CPU zlib needs no index.
        codec.trim_workspace_pool(device)
        c, w, n = CPU_COUNTS
        first = [pool.apply(decode_only, (stream, raw)) for _ in range(c)]
        for _ in range(w):
            decode_only(stream, raw)
        steady = [decode_only(stream, raw) for _ in range(n)]
        result["zlib_decode_same_stream_ms"] = dict(cold=first, warm=steady)
    print(workload, size, medians, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("cuda", "zlib-1", "zlib-6"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    device = level = None
    report = dict(revision=args.revision, method=args.method, cpu=cpu_model(),
                  python=platform.python_version(), numpy=np.__version__, kernel=platform.release(),
                  zlib=zlib.ZLIB_RUNTIME_VERSION, seed=SEED, cases=[])
    if args.method == "cuda":
        import jax
        from cuda_zlib import _ffi
        jax.config.update("jax_enable_compilation_cache", False)
        device = jax.devices("gpu")[0]
        if not _ffi.bytes_indexed_encoder(device) or not _ffi.bytes_decoder(device):
            raise RuntimeError("native indexed bytes calls require CPython development headers")
        report.update(gpu=gpu_snapshot(), jax=jax.__version__, chunk_bytes=CHUNK_BYTES,
                      retention_bytes=codec.workspace_pool_stats(device)["retention_bytes"],
                      library_sha256=native_build(device)["library_sha256"],
                      same_stream_cpu_warmups=CPU_COUNTS[1])
    else:
        level = int(args.method[-1])
    counts = CPU_COUNTS if device is None else CUDA_COUNTS
    report.update(cold_rounds=counts[0], warmups=counts[1], warm_rounds=counts[2])
    with args.output.open("x") as output, get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for size in (65536, 1 << 20, 64 << 20):
            workloads = ["float32", "uint32"]
            if size == 64 << 20:
                workloads += ["text", "zeros", "random"]
            for workload in workloads:
                report["cases"].append(measure(workload, size, level, device, pool))
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
