# Using cuda-zlib

[Installation](../README.md#installation) · [Round trip](../README.md#round-trip) · [Performance](../BENCHMARKS.md)

Each example runs independently on the first visible CUDA device.
Use the exact uncompressed byte count when decoding.

## Repeated decoding

Keep the index when encoding a stream you plan to decode repeatedly.
The compressed bytes remain compatible with standard zlib. Supply the
matching index only with its own stream. Omit `index` for external streams.

```python
import numpy as np
import cuda_zlib

data = b"hello" * 1000
stream, index = cuda_zlib.compress_zlib(data, device=0, return_index=True)
decoded = cuda_zlib.decompress_zlib(stream, len(data), device=0, index=index)
assert np.asarray(decoded).tobytes() == data
```

The index is a JAX `uint32` array containing the encoded length, status,
chunk size and internal byte offsets. With 32 KiB chunks, it adds 8 KiB to
the usual metadata for 64 MiB of input. The GPU still checks chunk
boundaries, independent history and the stream checksum on every call.

## Host output

Use the `_bytes` functions for Python `bytes`. Compression returns the
exact zlib stream, with no padding. Use the `_host` functions when a
consumer accepts an array or a buffer.

```python
import zlib
import cuda_zlib

data = b"hello" * 1000
encoded, index = cuda_zlib.compress_zlib_bytes(data, device=0, return_index=True)
assert zlib.decompress(encoded) == data
assert cuda_zlib.decompress_zlib_bytes(encoded, len(data), device=0, index=index) == data

stream = cuda_zlib.compress_zlib_host(data, device=0)
assert zlib.decompress(memoryview(stream)) == data
payload = zlib.compress(data)
host = cuda_zlib.decompress_zlib_host(payload, len(data), device=0)
assert memoryview(host) == data
```

Keep the matching [chunk index](#repeated-decoding) on the GPU for faster
decoding. It is separate from the stream. If you only need the compressed
bytes, omit `return_index=True` and use `encoded = cuda_zlib.compress_zlib_bytes(data)`.

The `_host` functions return read-only, contiguous NumPy `uint8` arrays.
Nonempty results use pinned memory. A `memoryview` or `np.frombuffer` view
keeps the storage alive. Calling `.tobytes()` makes a separate copy.

The [file example](decompress_file.py) validates a complete stream before
creating the output file. It writes a memoryview and refuses to overwrite
an existing file. From the repository root, for a 64 MiB output, run

```sh
python examples/decompress_file.py input.zlib output.bin --expected-bytes 67108864
```

### Large transfers

For Python `bytes` input and output, install CPython development headers
before the first build. Native calls avoid compiling an XLA executable
for each input length. With `return_index=True`, the native encoder stages
the small chunk index through host memory and returns a ready JAX array on
the selected GPU. JAX inputs use the JAX encoder. Builds without the
headers use JAX and a pinned host array.

Native calls can stage uploads from 12 MiB, compressed downloads from
8 MiB when the input is at least 12 MiB, and decoded downloads from
32 MiB. Smaller transfers use a direct copy.

With the default 32 KiB chunks, `compress_zlib_bytes` can encode 16 MiB
at a time while later chunks upload. This applies to Python `bytes` inputs
of at least 32 MiB with native staging, with or without a chunk index.

For exact indexed streams producing at least 32 MiB, decoding can overlap
with transfers. With at least 64 MiB of output and enough chunks, the GPU
can download completed ranges while later ranges upload. This uses up to
eight helper threads plus the caller. Upload workers switch to downloading
as they finish. Padded and fully stored streams use the sequential path.
The call returns only after validation and all copies finish.

### Concurrent Python calls

For independent inputs, use one Python thread per in-flight call. Each
native call has its own CUDA stream. A transfer can overlap work on
another stream. Keep each index paired with its compressed bytes.

```python
from concurrent.futures import ThreadPoolExecutor
import cuda_zlib

def encode(data):
    return cuda_zlib.compress_zlib_bytes(data, device=0, return_index=True)

def decode(item):
    stream, index = item
    return cuda_zlib.decompress_zlib_bytes(stream, 32 << 20, device=0, index=index)

inputs = [bytes([i]) * (32 << 20) for i in range(2)]
with ThreadPoolExecutor(max_workers=2) as pool:
    encoded = list(pool.map(encode, inputs))
    assert list(pool.map(decode, encoded)) == inputs
```

More concurrent calls increase [workspace](#gpu-workspace) and can
increase latency. [Benchmark different stream counts](../benchmarks/README.md#concurrent-python-calls)
to choose a worker count for your GPU.

## Multiple files

Batch small, independent files to share dispatch and transfer costs.
Each stream has its own header, history and checksum. Empty files work too.

```python
import cuda_zlib

files = (b"first file" * 100, b"second file" * 500, b"")
sizes = tuple(map(len, files))
streams = cuda_zlib.compress_zlib_batch_host(files, device=0)
outputs = cuda_zlib.decompress_zlib_batch_host(streams, sizes, device=0)
assert tuple(memoryview(view) for view in outputs) == files
```

Host compression returns a tuple of `bytes`. Host decompression returns
read-only views into one shared pinned array. For tuples of GPU arrays,
use `compress_zlib_batch` and `decompress_zlib_batch`.

## Compiled workflows

For `jax.jit`, keep the device, chunk size and expected output lengths
static. Use the fixed-shape functions and **check status before consuming
output**. These byte operations have no automatic differentiation rule.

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

Compression returns a padded buffer and `[encoded_length, status]`.
Decompression returns output and `[status, 0]`. Inside compiled code,
use `jax.lax.cond` to skip processing failed results and return the status.

To avoid slicing the compressed stream on the host, call
`compress_zlib_padded(..., return_index=True)`. Pass the full buffer and
its metadata to `decompress_zlib_checked(..., index=metadata)`. The decoder
accepts the matching zero padding. Check both statuses.

### Keep batch lengths on the GPU

Concatenate the inputs and supply their static sizes. Each file gets its
worst-case encoded capacity. The metadata supplies actual lengths on device.

```python
import jax
import numpy as np
import cuda_zlib

device = jax.devices("gpu")[0]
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

Each metadata row refers to one file. For external streams, concatenate the
exact bytes, pass the encoded lengths as `input_sizes` and omit
`encoded_metadata`. Decoded bytes are packed without padding.

## Limits and errors

- The decoder accepts one complete zlib stream with stored, fixed or dynamic
  DEFLATE blocks. Single-stream decoding allows up to 262,144 candidates and blocks.
- Inputs, outputs and batch totals are bounded at 256 MiB. The worst-case
  encoded capacity must also fit. Set `chunk_bytes` between 256 and 65,535.
  Batches allow up to 262,144 files subject to chunk and capacity limits.
- Synchronous calls raise `CodecError` for malformed input, failed integrity
  checks or codec limits. Unsupported wrapper features raise
  `UnsupportedStream`. An unavailable device or backend raises `BackendUnavailable`.

### GPU workspace

Compression uses four bytes of token storage per input byte being encoded.
For inputs of at least 32 MiB with the default chunk size, native Python
bytes compression reuses a 64 MiB token buffer. The input, output and
per-chunk buffers still scale with the full input size.

Indexed decoding reserves two bytes per output byte for tokens, plus
metadata and checksum buffers.
Without an index, references alone can use eight bytes per output byte,
up to 2 GiB.

Set `CUDA_ZLIB_WORKSPACE_RETENTION_BYTES` before loading the backend.
The default 1 GiB release threshold allows higher peak usage. Zero disables
retention. Native Python `bytes` transfers allocate pinned host buffers
on demand, up to eight 6 MiB buffers per CUDA context. The threshold
also limits the total size of these buffers, so values below 6 MiB
disable staging. A call uses a direct copy if all buffers are busy.

Use `workspace_pool_stats(device, reset_peak=True)` before a measurement.
After all calls finish, read `workspace_pool_stats(device)["peak_used_bytes"]`.
This sums per-pool peaks and includes input and output buffers for native
bytes calls. It excludes JAX allocations and pinned host memory.
`trim_workspace_pool(device)` requests release of unused GPU pages and
frees idle pinned buffers.

## Build and cache settings

The wheel bundles CUDA sources. Run `cuda_zlib.compile_kernels(0)` to
prepare the native library before processing data. JAX can still compile
new array shapes on first use.

| Setting | Purpose |
| --- | --- |
| `CUDACXX` | Path to the CUDA toolkit's `nvcc` compiler |
| `CUDA_ZLIB_CACHE_DIR` | Native library cache, defaulting to `$XDG_CACHE_HOME/cuda-zlib` or `~/.cache/cuda-zlib` |
| `CUDA_ZLIB_WORKSPACE_RETENTION_BYTES` | [GPU pool release threshold](#gpu-workspace) in bytes |
