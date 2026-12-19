# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Compare checked JIT calls with and without a device chunk index."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import time
import zlib

import jax
import numpy as np

import cuda_zlib as codec
from benchmark import gpu_snapshot, make_payload


def paired(device, methods, check):
    samples = []
    peaks = {}
    for pair in range(-2, 24):
        held = []
        for key in (list(methods) if pair % 2 == 0 else list(reversed(methods))):
            fn = methods[key]
            if pair == -1:
                codec.workspace_pool_stats(device, reset_peak=True)
            start = time.perf_counter_ns()
            output, status = jax.block_until_ready(fn())
            ms = (time.perf_counter_ns() - start) / 1e6
            if pair == -1:
                peaks[key] = codec.workspace_pool_stats(device)["peak_used_bytes"]
            held.append((key, output, status))
            if pair >= 0:
                samples.append(dict(method=key, pair=pair, ms=ms))
        # Download only after both timings. Reuse pinned memory so allocation
        # and release of pageable arrays cannot delay the next paired call.
        for key, output, status in held:
            check(key, output, status)
        del output, status, held
    times = {key: median(r["ms"] for r in samples if r["method"] == key) for key in methods}
    print(times, peaks, flush=True)
    return dict(median_ms=times, peak_bytes=peaks, samples=samples)


def measure(device, name, size):
    if name in ("uint16", "uint64"):
        dtype = np.dtype("<u2" if name == "uint16" else "<u8")
        raw = np.arange(size // dtype.itemsize, dtype=dtype).tobytes()
    else:
        raw = make_payload(name, size, 20261008)
    pinned = jax.sharding.SingleDeviceSharding(device, memory_kind="pinned_host")

    def download(array):
        return np.asarray(jax.device_put(array, pinned).block_until_ready())

    host = np.frombuffer(raw, np.uint8)
    data = jax.device_put(host, device).block_until_ready()
    stream, index = codec.compress_zlib(data, device, return_index=True)
    encoded, offsets = download(stream), np.asarray(index)
    if zlib.decompress(encoded.tobytes()) != raw:
        raise ValueError("independent zlib verification failed")
    print(name, size, "encoding", flush=True)

    def check_encode(key, output, status):
        wanted = offsets if key == "indexed" else offsets[:2]
        if not np.array_equal(np.asarray(status), wanted) or offsets[1]:
            raise ValueError("incorrect encoded metadata")
        if not np.array_equal(download(output)[:len(encoded)], encoded):
            raise ValueError("compressed streams differ")

    plain = jax.jit(lambda x: codec.compress_zlib_padded(x, device))
    indexed = jax.jit(lambda x: codec.compress_zlib_padded(x, device, return_index=True))
    encode = paired(device, {"standard": lambda: plain(data),
                             "indexed": lambda: indexed(data)}, check_encode)
    del data
    print(name, size, "decoding", flush=True)

    def check_decode(key, output, status):
        if np.any(np.asarray(status)) or not np.array_equal(download(output), host):
            raise ValueError(f"incorrect {key} output or status")

    decode = jax.jit(lambda x: codec.decompress_zlib_checked(x, size, device))
    with_index = jax.jit(lambda x, i: codec.decompress_zlib_checked(x, size, device, index=i))
    decoded = paired(device, {"standard": lambda: decode(stream),
                              "indexed": lambda: with_index(stream, index)}, check_decode)
    return dict(workload=name, size=size, stream_bytes=len(encoded), index_bytes=offsets.nbytes,
                sha256=hashlib.sha256(encoded).hexdigest(), encode=encode, decode=decoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    device = jax.devices("gpu")[0]
    result = dict(revision=args.revision, gpu=gpu_snapshot(), jax=jax.__version__,
                  numpy=np.__version__, python=platform.python_version(),
                  seed=20261008, chunk_bytes=32768, warmups=2, pairs=24,
                  unit="ms", cases=[])
    for size in (1 << 20, 64 << 20):
        for name in ("uint32", "float32", "uint16", "uint64", "text", "zeros", "random"):
            result["cases"].append(measure(device, name, size))
            codec.trim_workspace_pool(device)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
