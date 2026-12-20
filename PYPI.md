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
encoded = cuda_zlib.compress_zlib_bytes(data, device=0)
decoded = cuda_zlib.decompress_zlib_bytes(encoded, len(data), device=0)
assert decoded == data
```

Supply the **exact uncompressed byte count** when decoding. Inputs and
outputs are each bounded at 256 MiB, including worst-case encoded capacity.
Use one complete zlib stream. The decoder rejects gzip, raw DEFLATE,
preset dictionaries and trailing data.

## Choosing an output

- Use `compress_zlib` and `decompress_zlib` to keep results on the GPU.
- Use the `_host` functions for read-only NumPy buffers.
- For fast `bytes` input and output, install CPython development headers
  before the first build. The `_bytes` functions still use CUDA without them.

For repeated decoding, `compress_zlib_bytes(..., return_index=True)` returns a
standard stream and a separate JAX chunk index on the GPU. Pass the matching
index to the decoder with `index=`. Python zlib can read the stream on its own.

[Getting started](https://github.com/xangma/cuda-zlib#readme) ·
[Examples](https://github.com/xangma/cuda-zlib/blob/main/examples/README.md) ·
[Benchmarks](https://github.com/xangma/cuda-zlib/blob/main/BENCHMARKS.md) ·
[MIT license](https://github.com/xangma/cuda-zlib/blob/main/LICENSE)
