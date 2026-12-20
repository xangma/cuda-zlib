# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT
"""Check both archives and the installed package without a CUDA runtime."""

import argparse
from importlib.metadata import version
from pathlib import Path
import sys
import tarfile
import zipfile

import cuda_zlib


ROOT = Path(__file__).resolve().parents[1]


def verify(dist):
    loaded = {"cupy", "jax", "pycbc", "lal"} & sys.modules.keys()
    if loaded:
        raise SystemExit(f"Unexpected imports on CPU: {sorted(loaded)}")
    release = version("cuda-zlib")
    if release != cuda_zlib.__version__:
        raise SystemExit(f"Installed metadata {release} differs from cuda_zlib {cuda_zlib.__version__}")

    stem = f"cuda_zlib-{release}"
    wheel = dist / f"{stem}-py3-none-any.whl"
    sdist = dist / f"{stem}.tar.gz"
    # uv build adds a .gitignore alongside the distributions.
    if set(dist.iterdir()) - {dist / ".gitignore"} != {wheel, sdist}:
        raise SystemExit(f"Expected only {wheel.name} and {sdist.name} in {dist}")

    package = ROOT / "src" / "cuda_zlib"
    installed = Path(cuda_zlib.__file__).parent
    with zipfile.ZipFile(wheel) as whl, tarfile.open(sdist) as src:
        fixtures = ("*.py", "figures/publication.json", "figures/manifest.json",
                    "figures/resident-checked-manifest.json", "figures/*/rtx*-manifest.json")
        expected = {f"{stem}/{p.relative_to(ROOT).as_posix()}"
                    for pattern in fixtures for p in (ROOT / "benchmarks").glob(pattern)}
        included = {m.name for m in src if m.isfile() and m.name.startswith(f"{stem}/benchmarks/")}
        if included != expected:
            raise SystemExit(f"Benchmark files differ in source distribution: {sorted(included ^ expected)}")
        for name in ("LICENSE", "README.md", "PYPI.md", "PROVENANCE.md", "RELEASING.md",
                     "examples/README.md", "examples/decompress_file.py", "tools/check_dist.py"):
            if src.extractfile(f"{stem}/{name}").read() != (ROOT / name).read_bytes():
                raise SystemExit(f"Incorrect {name} in source distribution")
        if whl.read(f"{stem}.dist-info/licenses/LICENSE") != (ROOT / "LICENSE").read_bytes():
            raise SystemExit("Incorrect wheel license")

        # The native library is built on the user's machine. A missing header
        # would otherwise pass the import test and fail only on the first call.
        files = [*package.glob("*.py"), *package.glob("native/*.cu"),
                 *package.glob("native/*.cuh")]
        expected = {f"cuda_zlib/{path.relative_to(package).as_posix()}" for path in files}
        contents = {name for name in whl.namelist() if not name.startswith(f"{stem}.dist-info/")}
        if contents != expected:
            raise SystemExit(f"Wheel files differ from runtime sources: {sorted(contents ^ expected)}")
        for path in files:
            rel = path.relative_to(package)
            target = f"cuda_zlib/{rel.as_posix()}"
            data = path.read_bytes()
            if not (src.extractfile(f"{stem}/src/{target}").read()
                    == whl.read(target) == (installed / rel).read_bytes() == data):
                raise SystemExit(f"Distribution or install differs from source: {target}")
    print(f"Verified cuda-zlib {release} archives, lazy import and {len(files)} runtime files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    verify(parser.parse_args().dist)
