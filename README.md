# cuda-zlib

Compress and decompress zlib streams on an NVIDIA GPU using JAX FFI.
Keep data on the GPU, return a pinned NumPy array or Python `bytes`, or
batch independent files. Decoding requires the **exact uncompressed byte count**.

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
prepares the native library. JAX array calls also compile for new shapes.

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

### Repeated decoding

Keep the optional chunk index on the GPU when you plan to decode a stream
again. The compressed bytes stay compatible with standard zlib.

```python
stream, index = cuda_zlib.compress_zlib(data, device=0, return_index=True)
decoded = cuda_zlib.decompress_zlib(stream, len(data), device=0, index=index)
assert np.asarray(decoded).tobytes() == data
```

The index stores the length, status, chunk size and internal byte offsets
as JAX uint32 values. At 32 KiB per chunk it adds 8 KiB to the usual
metadata for 64 MiB. Pass the matching index only with its own stream.
CUDA checks chunk boundaries, independent history and the stream checksum.
For external streams, omit `index`.

### Host output

```python
import zlib
import cuda_zlib

data = b"hello" * 1000
stream = cuda_zlib.compress_zlib_host(data, device=0)
assert zlib.decompress(memoryview(stream)) == data
payload = zlib.compress(data)
host = cuda_zlib.decompress_zlib_host(payload, len(data), device=0)
assert memoryview(host) == data
assert cuda_zlib.decompress_zlib_bytes(payload, len(data), device=0) == data
```

Both host array functions return read-only, contiguous NumPy `uint8` arrays. Nonempty
results use pinned memory. `memoryview(host)` and `np.frombuffer(host, dtype=...)`
share that storage and keep it alive. `host.tobytes()` makes a separate copy.

Use `decompress_zlib_bytes` for Python `bytes` output. With CPython development
headers at build time, `bytes` inputs go directly to the CUDA decoder without
compiling an XLA executable for each stream length. A device index stays
on the GPU. Builds without the headers use JAX and a pinned host array.

Uploads of at least 12 MiB and downloads of at least 32 MiB can share one
6 MiB pinned buffer per CUDA context. Up to three helper threads handle
uploads and up to five handle downloads. Each download worker copies
into the result while the GPU fills its other slot. Smaller transfers
and calls that find the buffer busy use a direct copy.

For exact indexed `bytes` streams producing at least 32 MiB, the decoder
can start on the first half of the chunks while the rest upload. It can
also download the first results while decoding the rest. The call returns
only after all copies finish and the full stream passes validation.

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

To keep the stream on the GPU inside `jax.jit`, pass `return_index=True`
to `compress_zlib_padded`. The returned metadata includes the index.
Pass it as `index=metadata` to `decompress_zlib_checked` with the entire zero-padded
buffer. Check both statuses before using the result.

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
  concatenated streams and trailing bytes. With an index it also accepts the
  zero padding of the matching fixed-capacity buffer.
- Inputs and outputs are each bounded at **256 MiB**, including batch totals.
  Compression requires the worst-case encoded size to fit. The default
  chunk size is 32 KiB, configurable from 256 to 65,535 bytes. Each chunk
  has independent history. The encoder has no zlib compression levels.
- Batches support up to 262,144 files, subject to combined chunk and
  padded capacity limits. Single-stream decoding allows up to 262,144
  candidates and blocks.
- Compression caches four bytes per input byte. Indexed decoding reserves
  two bytes per output byte for tokens, plus chunk metadata and checksum
  buffers. Without an index, parallel decoding can need eight bytes per
  output byte for references alone, up to **2 GiB**.

The CUDA workspace pool retains freed pages for reuse. Its default 1 GiB
release threshold allows higher peak usage. Set
`CUDA_ZLIB_WORKSPACE_RETENTION_BYTES=0` before loading the backend to
disable retention. After calls complete, `workspace_pool_stats(device)`
reports live, reserved and peak pool usage. Use `reset_peak=True` before
a measurement and read `peak_used_bytes` after the call completes. This
sums per-pool peaks and excludes JAX allocations and pinned host memory.
The native bytes-to-bytes path also uses this pool for the compressed input
and decoded output, so both count toward its peak.
A threshold below 6 MiB also disables the pinned buffer for Python `bytes`.
`trim_workspace_pool(device)` requests release of unused GPU pages and
frees the pinned buffer when idle.

Synchronous calls raise `CodecError` for malformed input, failed integrity
checks or codec limits, `UnsupportedStream` for unsupported wrapper features
and `BackendUnavailable` for device or native backend failures.

## Performance

On an RTX 4090, [indexed decoding](BENCHMARKS.md#indexed-decoding)
of 64 MiB of GPU-resident float32 data took **2.02 ms** with the index
and **4.05 ms** without it. For 32-bit counters, the medians were
**1.14 ms** and **2.21 ms**. With 32 KiB chunks, indexed decoding
used **128.3 MiB** of peak CUDA scratch on all seven workloads.

With 64 MiB of output, [`decompress_zlib_bytes`](BENCHMARKS.md#python-bytes-output)
took **14.27 ms** cold and **12.08 ms** warm for zlib level-6 float32.
Warm indexed calls took **8.73 ms** for float32 and **6.77 ms** for 32-bit
counters. These medians include both transfers, index upload when used,
validation and a fresh Python `bytes` result. Cold calls start with the backend
loaded, JAX caches cleared and pools trimmed. CPU zlib was faster for 64 KiB
of float32.

See [GPU-resident decoding by input size](BENCHMARKS.md#resident-checked-decoding-on-rtx-4090),
[CPU comparisons](BENCHMARKS.md#single-stream-results-on-rtx-4090)
and [batch results](BENCHMARKS.md#independent-small-files-on-rtx-4090).

## Validation

```sh
python -m pip install ".[test]"
python -m pytest -q tests
```

CUDA tests skip when a GPU backend is unavailable. CPU tests check packaging
and framing. GPU tests compare against Python's independent zlib implementation.

## License

[MIT](LICENSE), copyright xangma. See [provenance](PROVENANCE.md).
