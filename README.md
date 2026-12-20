# cuda-zlib

Compress and decompress standard zlib streams on NVIDIA GPUs. Keep the data
in JAX arrays, return Python `bytes` or share a pinned NumPy buffer with a
CPU consumer. Decoding requires the **exact uncompressed size in bytes**.

[Examples](examples/README.md) · [Benchmarks](BENCHMARKS.md) · [Nsight profiles](PROFILING.md)

## Installation

For GPU use, start with Linux, Python 3.12 or newer, an NVIDIA driver and
a CUDA 12 toolkit with `nvcc`. Install the experimental `0.1.0a1` from source
with JAX's CUDA 12 runtime.

```sh
git clone https://github.com/xangma/cuda-zlib.git
cd cuda-zlib
python -m pip install ".[cuda12]"
```

If you already have [CUDA-enabled JAX](https://docs.jax.dev/en/latest/installation.html)
and JAXlib, both 0.11.2 or newer, use `python -m pip install .`. The base
package imports on Python 3.10 or newer. Codec calls require CUDA and have
no CPU fallback.

The first call compiles and caches the bundled CUDA sources. Set `CUDACXX`
to the path of `nvcc` if needed. See [build and cache settings](examples/README.md#build-and-cache-settings)
to prepare the library ahead of time.

## Round trip

```python
import numpy as np
import cuda_zlib

data = b"hello" * 1000
encoded = cuda_zlib.compress_zlib(data, device=0)
decoded = cuda_zlib.decompress_zlib(encoded, len(data), device=0)
assert np.asarray(decoded).tobytes() == data
```

Both calls check status and return completed JAX arrays. Inputs can be
Python `bytes` or one-dimensional JAX `uint8` arrays on the selected GPU.
Pass a CUDA ordinal or a JAX device as `device`.

## Choosing an API

| Goal | Use |
| --- | --- |
| Keep data on the GPU | `compress_zlib` and `decompress_zlib` |
| Decode a stream repeatedly | [Keep its chunk index](examples/README.md#repeated-decoding) with `return_index=True` |
| Return Python `bytes` | [`compress_zlib_bytes` and `decompress_zlib_bytes`](examples/README.md#host-output) |
| Share a buffer with NumPy or write a file | [`compress_zlib_host` and `decompress_zlib_host`](examples/README.md#host-output) |
| Process many small files | [Batch APIs](examples/README.md#multiple-files) |
| Call the codec inside `jax.jit` | [Padded compression and checked decoding](examples/README.md#compiled-workflows) |

## Stream and memory limits

- Supply one complete RFC 1950 zlib stream. The decoder checks the header,
  window, output length and Adler-32 checksum. It rejects gzip, raw
  DEFLATE, preset dictionaries, concatenated streams and trailing bytes.
  The [indexed API](examples/README.md#compiled-workflows) also accepts the
  zero padding in its own fixed-capacity buffer.
- Inputs and outputs are each limited to **256 MiB**, including batch totals.
  The worst-case compressed size must also fit. The encoder uses independent
  32 KiB chunks by default and has no compression level.
- GPU workspace can exceed the output size. See [limits and errors](examples/README.md#limits-and-errors)
  and [GPU memory management](examples/README.md#gpu-workspace).

## Performance

On a shared RTX 4090, [compression to Python bytes](BENCHMARKS.md#compression-to-python-bytes)
took **13.93 ms** for 64 MiB of Gaussian float32 and **10.19 ms** for
32-bit counters. [Indexed decompression](BENCHMARKS.md#python-bytes-output)
of the same output sizes took **7.74 ms** and **6.45 ms** respectively.
These warm medians include both transfers, validation and a fresh result.
Compression ran without an index. Decoding included index upload.
CPU zlib decoded 64 KiB of float32 faster.

With data already on the GPU, a [separate indexed run](BENCHMARKS.md#indexed-decoding)
measured **2.02 ms** for float32 and **1.14 ms** for counters. See the
[benchmark results](BENCHMARKS.md) for measured revisions, compression ratios
and comparisons with CPU zlib.

## Validation

```sh
python -m pip install ".[test]"
python -m pytest -q tests
```

CUDA tests skip when a GPU backend is unavailable. For distribution checks,
see the [release checklist](RELEASING.md).

## License

[MIT](LICENSE), copyright xangma. See [provenance](PROVENANCE.md).
