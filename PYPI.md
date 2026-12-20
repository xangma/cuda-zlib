# cuda-zlib

Compress and decompress RFC 1950 zlib streams on an NVIDIA GPU. The
experimental codec uses JAX FFI and supports device arrays, host output
and fixed-shape calls inside `jax.jit`.

## Installation

For GPU use, start with Linux, Python 3.12 or newer, a compatible NVIDIA
driver and a CUDA 12 toolkit with `nvcc`. Install the alpha with JAX's
CUDA 12 runtime.

```sh
python -m pip install "cuda-zlib[cuda12]>=0.1.0a1"
```

The wheel includes CUDA sources. The first call compiles them locally and
caches the library. Set `CUDACXX` to the path of `nvcc` if the compiler is
outside `PATH`. See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for driver and runtime requirements.

With a compatible CUDA-enabled JAX and JAXlib installation (0.11.2 or
newer), install `cuda-zlib>=0.1.0a1` without the extra. The base package
imports on Python 3.10 or newer without loading JAX or initializing CUDA.
Codec calls require a GPU and have no CPU fallback.

## Round trip

```python
import cuda_zlib

data = b"hello" * 1000
encoded = cuda_zlib.compress_zlib(data, device=0)
decoded = cuda_zlib.decompress_zlib_bytes(encoded, len(data), device=0)
assert decoded == data
```

Use `decompress_zlib` for GPU arrays or `decompress_zlib_host` for pinned
NumPy arrays. For repeated GPU decoding, `compress_zlib(..., return_index=True)`
returns the standard stream and a separate index. Pass the index to the
decoder with `index=`. Install CPython development headers before the first
build to let `decompress_zlib_bytes` decode Python `bytes` inputs without
recompiling for each compressed size.

Supply the exact uncompressed byte count when decoding. Inputs and outputs
are bounded at 256 MiB. Compression must also fit its worst-case encoded
size within that limit. The decoder accepts one complete zlib stream and
rejects gzip, raw DEFLATE, preset dictionaries and trailing data.

See the [API examples](https://github.com/xangma/cuda-zlib#readme),
[benchmarks](https://github.com/xangma/cuda-zlib/blob/main/BENCHMARKS.md)
and [MIT license](https://github.com/xangma/cuda-zlib/blob/main/LICENSE).
