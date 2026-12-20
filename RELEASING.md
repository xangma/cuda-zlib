# Preparing a cuda-zlib release

The distribution is `cuda-zlib` and the Python import is `cuda_zlib`.
Keep the version in `pyproject.toml` and `src/cuda_zlib/__init__.py` in
sync. Review the alpha status, version and installation examples in
[the project README](README.md) and [the PyPI description](PYPI.md).

## Build and check

Use a clean checkout, an empty `dist/` and a fresh Python 3.12 virtual
environment. From the repository root, run the CPU checks.

```sh
python tools/check_docs.py
python benchmarks/verify_figures.py
python -m pip install build twine pytest
python -m build
python -m twine check --strict dist/*
python -m pip install dist/*.whl
python -m pip check
python -I tools/check_dist.py dist
python -m pytest -q tests
out="$(mktemp -d)"
python benchmarks/benchmark.py --cpu-only --sizes 65536 --cpu-samples 1 --output "$out/cpu.json"
```

The build creates a source archive and builds the wheel from that archive.
The checker compares the runtime files across the checkout, source archive,
wheel and installation. It also verifies the license, version and lazy import.
The source archive includes the [examples](examples/README.md), test helpers
and public manifests used by the tests. Measurements, private captures and
plots stay outside both distributions.

Alternatively, run **CPU package tests** manually from GitHub Actions at
the intended revision. Check both Python jobs and download the
`cuda-zlib-<commit SHA>` artifact from the Python 3.12 job. Unpack it into
an empty `dist/`. The workflow has read-only repository permissions and
does not publish to an index.

## GPU smoke test

On a Linux CUDA host meeting the [installation requirements](README.md#installation),
use a fresh Python 3.12 environment and the exact wheel under review.

```sh
python -m pip install 'jax[cuda12]>=0.11.2' dist/*.whl
python -I - <<'PY'
import zlib
import numpy as np
import cuda_zlib

raw = b"cuda-zlib" * 8192
encoded = cuda_zlib.compress_zlib(raw, device=0)
assert zlib.decompress(np.asarray(encoded).tobytes()) == raw
output = cuda_zlib.decompress_zlib(zlib.compress(raw), len(raw), device=0)
assert np.asarray(output).tobytes() == raw
PY
```

## Publish only after approval

Confirm the project name, account access and version on the target index.
[TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/)
uses separate credentials. For an approved rehearsal, run
`python -m twine upload --repository testpypi dist/*`. In a fresh
environment, install NumPy from PyPI first and test the exact release
with `python -m pip install --no-deps --index-url https://test.pypi.org/simple/ "cuda-zlib==0.1.0a1"`.
Update the version in this command for later releases.

For an approved [PyPI release](https://packaging.python.org/en/latest/tutorials/packaging-projects/),
upload the same checked files with `python -m twine upload --repository pypi dist/*`.
Use Twine's interactive prompt for credentials. Verify the rendered project
description and repeat the GPU smoke test with the exact version from PyPI.
