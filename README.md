# cuda-zlib

Compress and decompress zlib streams on an NVIDIA GPU using JAX FFI.
Keep data on the GPU, return it to pinned host memory, or batch independent
files. Decoding requires the **exact uncompressed byte count**.

Version `0.1.0a1` is experimental. Codec calls require CUDA and have no CPU fallback.

[Benchmarks](BENCHMARKS.md) · [Nsight profiles](PROFILING.md) · [Release checklist](RELEASING.md)

## Installation

For GPU use, start with Linux, Python 3.12 or newer, an NVIDIA driver and
a CUDA 12 toolkit with `nvcc`. Install from source with JAX's CUDA 12 runtime.

```sh
git clone https://github.com/xangma/cuda-zlib.git
cd cuda-zlib
python -m pip install ".[cuda12]"
```

If you already have [CUDA-enabled JAX](https://docs.jax.dev/en/latest/installation.html)
and JAXlib, both 0.11.2 or newer, use `python -m pip install .`. The base
package imports on Python 3.10 or newer without loading JAX or initializing CUDA.

The wheel includes CUDA sources. The first call compiles them locally and
caches the library under `$XDG_CACHE_HOME/cuda-zlib` (default
`~/.cache/cuda-zlib`). Set `CUDACXX` to the path of `nvcc` if needed, or
`CUDA_ZLIB_CACHE_DIR` to move the cache. `cuda_zlib.compile_kernels(0)`
prepares the native library. XLA still compiles each new input and output shape.

## Round trip

```python
import numpy as np
import cuda_zlib

data = b"hello" * 1000
encoded = cuda_zlib.compress_zlib(data, device=0)
decoded = cuda_zlib.decompress_zlib(encoded, len(data), device=0)
assert np.asarray(decoded).tobytes() == data
```

Both functions accept Python `bytes` or a one-dimensional JAX `uint8` array
on the requested CUDA device. Use a CUDA ordinal or JAX device for `device`.
They check status and return completed JAX arrays with independent storage.

### Host output

```python
import zlib
import cuda_zlib

data = b"hello" * 1000
stream = cuda_zlib.compress_zlib_host(data, device=0)
assert zlib.decompress(memoryview(stream)) == data
host = cuda_zlib.decompress_zlib_host(zlib.compress(data), len(data), device=0)
assert memoryview(host) == data
```

The host APIs return read-only, contiguous NumPy `uint8` arrays. Nonempty
results use pinned memory. `memoryview(host)` and `np.frombuffer(host, dtype=...)`
share that storage and keep it alive. `host.tobytes()` makes a separate copy.

The [file example](examples/decompress_file.py) validates a complete stream
and writes a memoryview without overwriting an existing file.

```sh
python examples/decompress_file.py input.zlib output.bin --expected-bytes 67108864
```

## Multiple files

Batch many small files to share dispatch and transfer costs. Each file
has its own zlib header, history and checksum. Empty files are supported.

```python
import cuda_zlib

files = (b"first file" * 100, b"second file" * 500, b"")
sizes = tuple(map(len, files))
streams = cuda_zlib.compress_zlib_batch_host(files, device=0)
outputs = cuda_zlib.decompress_zlib_batch_host(streams, sizes, device=0)
assert tuple(memoryview(view) for view in outputs) == files
```

Host batch compression returns a tuple of `bytes`. Decompression returns
read-only views into a shared pinned array. For tuples of GPU arrays, use
`compress_zlib_batch` and `decompress_zlib_batch`. Use the single-stream
APIs for large files.

## Compiled workflows

Use the fixed-shape APIs inside `jax.jit`. Keep device, chunk size and
expected output lengths static. The caller must check metadata before
consuming output.

```python
import jax
import numpy as np
import cuda_zlib

device = jax.devices("gpu")[0]
encode = jax.jit(lambda x: cuda_zlib.compress_zlib_padded(x, device))
decode = jax.jit(lambda x: cuda_zlib.decompress_zlib_checked(x, 4096, device))

packed, meta = encode(jax.device_put(np.zeros(4096, dtype=np.uint8), device))
length, status = np.asarray(meta)
assert status == 0
output, meta = decode(packed[:int(length)])
assert np.asarray(meta)[0] == 0
```

Compression returns a zero-padded buffer and `[encoded_length, status]`.
Decompression returns the output and `[status, 0]`. **Only use output when
status is zero.** Within compiled code, use `jax.lax.cond` to skip processing
failed results and return the status. These byte operations have no
automatic differentiation rule.

<details>
<summary>Keep batch lengths on the GPU</summary>

With the imports and device above, concatenate inputs and pass their static
sizes. The padded compressor assigns each file a worst-case capacity. Passing
its metadata to the decoder supplies the actual lengths on device.

```python
sizes = (4096, 256, 0)
chunk_bytes = 32768
capacities = tuple(n + 5 * max(1, (n + chunk_bytes - 1) // chunk_bytes) + 6
                   for n in sizes)

@jax.jit
def roundtrip(packed):
    streams, encoded = cuda_zlib.compress_zlib_batch_padded(
        packed, sizes, device, chunk_bytes=chunk_bytes)
    output, decoded = cuda_zlib.decompress_zlib_batch_checked(
        streams, capacities, sizes, device, encoded_metadata=encoded)
    return output, encoded, decoded

packed = jax.device_put(np.zeros(sum(sizes), dtype=np.uint8), device)
output, encoded, decoded = roundtrip(packed)
assert not np.any(np.asarray(encoded)[:, 1])
assert not np.any(np.asarray(decoded)[:, 0])
```

Each metadata row refers to one file. For external zlib streams,
concatenate their exact bytes, pass the encoded lengths as `input_sizes`
and omit `encoded_metadata`. Decoded bytes are packed without padding.

</details>

## Stream and memory limits

- The decoder accepts one RFC 1950 zlib stream with stored, fixed or
  dynamic DEFLATE blocks. It checks the header, window, exact lengths and
  Adler-32 checksum. It rejects gzip, raw DEFLATE, preset dictionaries,
  concatenated streams and trailing bytes.
- Inputs and outputs are each bounded at **256 MiB**, including batch totals.
  Compression requires the worst-case encoded size to fit. The default
  chunk size is 32 KiB, configurable from 256 to 65,535 bytes. Each chunk
  has independent history. The encoder has no zlib compression levels.
- Batches support up to 262,144 files, subject to combined chunk and
  padded capacity limits. Single-stream decoding allows up to 262,144
  candidates and blocks.
- Workspace can exceed the payload size. Compression caches four bytes
  per input byte. Parallel decoding can need eight bytes per output byte
  for references alone, up to **2 GiB**, plus temporary tables and metadata.

The CUDA workspace pool retains freed pages for reuse. Its default 1 GiB
release threshold allows higher peak usage. Set
`CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=0` before loading the backend to
disable retention. After calls complete, `workspace_pool_stats(device)`
reports live and reserved bytes and `trim_workspace_pool(device)` requests
release of unused pages.

Synchronous calls raise `CodecError` for malformed input, failed integrity
checks or codec limits, `UnsupportedStream` for unsupported wrapper features
and `BackendUnavailable` for device or native backend failures.

## Performance

On an RTX 4090, [checked decoding](BENCHMARKS.md#resident-checked-decoding-on-rtx-4090)
of 64 MiB of counters took **3.91 ms** for 16-bit values, **2.22 ms** for
32-bit values and **2.34 ms** for 64-bit values. Generated text took
**3.14 ms** and Gaussian float32 took **4.24 ms**. Medians use stdlib
zlib level-6 streams with input and output on the GPU.

For applications using host data, see the
[CPU comparisons](BENCHMARKS.md#single-stream-results-on-rtx-4090),
[output formats](BENCHMARKS.md#consumer-output-formats-on-rtx-4090) and
[batch results](BENCHMARKS.md#independent-small-files-on-rtx-4090).

## Validation

```sh
python -m pip install ".[test]"
python -m pytest -q tests
```

CUDA tests skip when a GPU backend is unavailable. CPU tests check packaging
and framing. GPU tests compare against Python's independent zlib implementation.

## License

[MIT](LICENSE), copyright xangma. See [provenance](PROVENANCE.md).
