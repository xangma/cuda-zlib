# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Compare two host-byte compression paths on the same 64 MiB fixtures."""

import argparse
import csv
import hashlib
from pathlib import Path
import time
import zlib

import jax
import numpy as np

import cuda_zlib
from benchmark import WORKLOADS, make_payload, native_build, source_revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    cuda_zlib.compile_kernels(args.device)
    native = native_build(jax.devices("gpu")[args.device])
    revision = source_revision()
    with args.output.open("x", newline="") as handle:
        rows = csv.writer(handle, lineterminator="\n")
        rows.writerow(["workload", "pair", "first", "ordinary_ns", "pinned_ns",
                       "input_sha256", "encoded_sha256", "source_revision", "library_sha256"])
        for workload in WORKLOADS:
            raw = make_payload(workload, 64 * 1024**2, 20261008)
            original = hashlib.sha256(raw).hexdigest()
            reference = None
            for pair in range(-2, 16):
                order = ("ordinary", "pinned") if pair % 2 == 0 else ("pinned", "ordinary")
                times = {}
                for route in order:
                    start = time.perf_counter_ns()
                    if route == "ordinary":
                        stream = np.asarray(cuda_zlib.compress_zlib(raw, args.device)).tobytes()
                    else:
                        stream = cuda_zlib.compress_zlib_host(raw, args.device).tobytes()
                    times[route] = time.perf_counter_ns() - start
                    if reference is None:
                        if zlib.decompress(stream) != raw:
                            raise ValueError(f"{workload} failed stdlib validation")
                        reference = stream
                        encoded = hashlib.sha256(stream).hexdigest()
                    if stream != reference:
                        raise ValueError(f"{workload} changed on {route} pair {pair}")
                    del stream
                if pair >= 0:
                    rows.writerow([workload, pair, order[0], times["ordinary"], times["pinned"],
                                   original, encoded, revision, native["library_sha256"]])


if __name__ == "__main__":
    main()
