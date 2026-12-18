# RTX 4090 optimizations, round four

On 2026-12-18 we tested three changes independently and together against
[`4eb43e0`](https://github.com/xangma/cuda-zlib/tree/4eb43e0c2f79799d6581305fcd745e74d3bdeea1).
The combined build cut median latency by **54.4%** for compressing 64 MiB
of zeros and **4.1%** for decoding 64 MiB of Gaussian float32 data.
It won all 32 timed pairs on both workloads.

## Combined build

Each cell shows baseline → candidate median milliseconds per GPU-resident
call. The medians pool 16 pairs in each of two library load orders. The
[paired samples](rtx4090-round4-samples.csv) also cover intermediate
builds, smaller inputs and batches. Compare within a cell because the
GPU was shared.

| Payload | Encode 64 KiB | Encode 64 MiB | Decode 64 MiB |
| --- | ---: | ---: | ---: |
| Zeros | 0.424 → 0.231 | 2.051 → 0.935 | 2.919 → 2.925 |
| Generated text | 1.275 → 1.255 | 5.773 → 5.657 | 13.953 → 13.814 |
| Integer counters | 1.191 → 1.180 | 5.312 → 5.255 | 12.124 → 12.000 |
| Gaussian float32 | 1.234 → 1.215 | 6.291 → 6.178 | 11.789 → 11.301 |
| Uniform random bytes | 0.777 → 0.774 | 3.956 → 3.949 | 0.838 → 0.837 |

The zero-filled compression speedup was **2.17×** with the baseline loaded
first and **2.21×** with the candidate loaded first. The median time for
float32 decoding fell by 4.2% and 4.3% in the two runs. Small differences
were less consistent. For example, decoding 64 MiB of zeros took 0.8%
longer in the first run and 0.8% less time in the second. The candidate
won 16 of 32 pairs on that case.

## Independent builds

Each column measures one change on 64 MiB inputs. The first two columns
time compression and the last column times checked decompression.

| Payload | Trees, encode | Uniform, encode | Header filter, decode |
| --- | ---: | ---: | ---: |
| Zeros | 2.016 → 2.022 | 2.028 → 0.936 | 2.918 → 2.910 |
| Generated text | 5.786 → 5.661 | 5.780 → 5.752 | 13.953 → 13.934 |
| Integer counters | 5.289 → 5.204 | 5.306 → 5.309 | 12.177 → 12.057 |
| Gaussian float32 | 6.196 → 6.108 | 6.275 → 6.274 | 11.738 → 11.198 |
| Uniform random bytes | 3.903 → 3.896 | 3.958 → 3.965 | 0.833 → 0.828 |

### Smaller Huffman trees

The [encoder](../src/cuda_zlib/_encode_kernels.py) now uses the first warp
to build the distance and code-length trees as well as the literal/length
tree. Both smaller alphabets fit in one slot per lane. The same weight and
node ordering preserves ties. Pre-Ampere devices and trees with fewer than
two active leaves still use the serial heap.

The tree change alone reduced median compression time by 6.2% on batches
of 512 float32 files of 4 KiB each. The combined build reduced it by 5.3%
and won 31 of 32 pairs. The combined kernel and baseline both used 48
registers per thread.

### Uniform chunks

For chunks of 256 bytes or more, a sample can reject nonuniform input.
All threads then check the remaining candidates byte for byte. For a
uniform chunk the greedy parser would produce one literal, distance-one
matches of up to 258 bytes and at most two trailing literals. The encoder
can write these tokens and their frequencies directly, skipping the
dictionary. Block selection and bit packing still follow the usual path.

The first version sampled adjacent bytes and the last byte. Some counter
chunks passed this test and incurred a full scan. The first combined build
took 1.7% longer on 64 KiB of counters and 1.3% longer on 1 MiB. Sampling
bytes 0, 4 and the last byte removed the slowdown in both load orders.
The final build won 30 of 32 pairs at 64 KiB and 28 of 32 at 1 MiB.

### Dynamic header filter

The [decoder](../src/cuda_zlib/_decode_kernels.py) checks the code-length
alphabet before building speculative Huffman tables. It separates up to
19 three-bit lengths into three bit masks, counts each nonzero length and
sums the occupied slots in the 128-entry tree. This replaces a loop with
a fixed sequence of population counts. Full header validation still
follows the filter. On 64 MiB of float32 data the filter alone cut median
decode time by 4.6% and won 32 of 32 pairs.

## Measurement and verification

We used the [benchmark generator](../benchmarks/benchmark.py) with seed
20261008, 32 KiB compression chunks and independent level-6 zlib streams
for decoding. Each process registered two JAX FFI targets, warmed each
twice and alternated call order for 16 pairs. A fresh process reversed
registration and the first timed call. Timing ended when both the output
and metadata were ready. Downloads and verification ran outside timing.

The CSV contains 6,160 timed pairs. Match sample numbers within a study,
payload, size and file count. Combine each study with its `reverse-`
counterpart for the tables above. Studies containing `trial-` use the
initial uniform check. The first uniform-only trial overlapped heavy GPU
activity, so we also recorded a `repeat-` run. The tables use the final
versions of each change.

The RTX 4090 ran driver 610.57.04 with NVCC 12.1.105, Python 3.12.8,
JAX and JAXlib 0.11.2 and NumPy 2.2.6. The combined build passed **733
tests**. Four tests requiring a second GPU were skipped.

- The encoder matched baseline bytes, padding and metadata for 1,202 files
  at each of six chunk sizes. The warp and heap builders produced identical
  lengths and codes for 384 trees across the three alphabets.
- The decoder matched baseline statuses and successful outputs on 1,242
  cases plus 296 checks near routing boundaries. The CPU comparison of the
  two header filters matched on 6,291,456 decisions across all bit offsets.
- Compute Sanitizer found no memory, synchronization or race errors in the
  targeted encoder checks and no memory errors in four decoder checks.
