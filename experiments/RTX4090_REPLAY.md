# Token replay on the RTX 4090

Reusing dynamic-block tokens cut median decode time for 64 MiB of counters
and float32 by about **24%**. The largest gain was **44.6%** on 4 MiB of
generated text. The first implementation made large text streams slower.
Resolving references to earlier groups of tokens during replay fixed that
regression.

These 2026-12-18 experiments compare the [previous baseline](https://github.com/xangma/cuda-zlib/tree/a6013a042bb357cfe793a533c10b790ff497d705)
with the [decoder and launch configuration in `d1ceefd`](https://github.com/xangma/cuda-zlib/tree/d1ceefdd050d68615c34624938d0b94b64a3310a/src/cuda_zlib).
The encoder was unchanged. The [benchmarks](../BENCHMARKS.md) and
[Nsight profiles](../PROFILING.md) measure the updated decoder in
separate runs. The paired trials below isolate the effect of each change.

## Completed calls

The table shows baseline → final median milliseconds for
`decompress_zlib_checked` on GPU-resident inputs made by Python zlib at
level 6. Each cell pools 16 pairs in each of two library load orders.

| Payload | 64 KiB | 1 MiB | 4 MiB | 64 MiB | Wins at 64 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.195 → 0.195 | 0.545 → 0.543 | 1.439 → 1.119 | 2.945 → 2.580 | 31/32 |
| Generated text | 2.134 → 2.135 | 9.893 → 7.539 | 14.165 → 7.845 | 13.826 → 12.313 | 32/32 |
| Integer counters | 6.045 → 3.912 | 6.272 → 4.108 | 6.218 → 4.094 | 12.142 → 9.236 | 32/32 |
| Gaussian float32 | 2.617 → 1.771 | 2.703 → 1.848 | 2.969 → 2.074 | 11.550 → 8.811 | 32/32 |
| Uniform random bytes | 0.202 → 0.203 | 0.367 → 0.365 | 0.426 → 0.435 | 0.791 → 0.787 | 16/32 |

Stored random bytes showed no consistent gain. The 4 MiB pooled median
rose 2.1% even though the candidate won 17 of 32 pairs. Compare like
workloads within each run on this shared GPU.

## What changed

1. **Cache complete dynamic blocks.** The descriptor stores one 32-bit
   word per literal or length/distance pair. After sorting, unused input
   keys hold the cache offset and count. The alternate root buffer holds
   the tokens until emission finishes. No new device allocation is needed.
   A missed slot, oversized block or failed description never exposes a
   partial token list to the emitter.
2. **Replay groups of 32 tokens.** One warp computes output offsets by
   prefix sum. Each lane expands a literal or a match from its preceding
   seed, checking available history and the zlib window. The warp can
   read completed groups in the same block after synchronization. References
   into the current group or earlier blocks stay as backward indices.
   These indices strictly decrease, so the output length bounds the chain.
   Replay allows up to six 32-hop refinement passes, with inactive passes
   gated on the device.
3. **Skip redundant header reads.** On the first uncounted chain pass,
   an exact descriptor already contains the header validation result.
   The selector still reads headers for missing candidates, fixed-block
   retries and decisions about the queued emitter. This change alone
   cut median time by 6.7% on float32 and 3.0% on counters at 64 MiB.
4. **Extend runs of distance-one matches.** For a two-bit length/distance
   pair that expands to 258 bytes, the parser and warp emitter now check
   up to four consecutive bit windows per run. On its own, this reduced
   median time for 64 MiB of zeros from 2.882 to 2.595 ms. Text took 1.2%
   longer in that isolated trial. The combined version improved both.

## Why the slot size matters

A fixed limit of 16,384 tokens worked well for standard zlib streams.
With cuda-zlib's default 32 KiB chunks, recording a block and then
reparsing it on overflow made 8 MiB counters **10.3% slower** and
float32 **6.7% slower**. Requesting a second slot mid-block added work
to the inner loop. The final implementation chooses 32,768 tokens when
all discovered dynamic candidates fit at that width, otherwise 16,384.
The pool stays bounded by the declared output size. Probable stored
streams, expansions of at least 64× and single-block workspace limits
keep the previous emission path.

On 8 MiB encoded by cuda-zlib with 32 KiB chunks, 24 timed pairs per case
gave **6.468 → 4.449 ms** on counters, **5.330 → 3.746 ms** on float32
and **2.595 → 2.158 ms** on text. Each won all 24 pairs. Zeros and
random bytes split the wins evenly. The benchmark also covers 16 KiB
chunks. Random data at that size was sensitive to registration order.

## Where the decoder spends time now

These [Nsight Systems kernel summaries](rtx4090-replay-kernels.csv) show
baseline → final mean milliseconds per 64 MiB call. For each stream we
sum durations across five calls, including two warmups, and divide by
five. Selection includes the gated retry. Emission includes stored,
serial, queued and warp emitters. The sums exclude host overhead and
transfers. Other GPU activity affected the first text and counter captures.
The table uses the repeats marked `againbase` and `againfull` for those
two workloads. Both sets are in the CSV.

| Payload | Description | Selection | Emission | Refinement | All kernels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zeros | 0.323 → 0.237 | 0.010 → 0.010 | 1.285 → 0.987 | 0.606 → 0.604 | 2.657 → 2.273 |
| Generated text | 4.120 → 5.098 | 0.112 → 0.113 | 5.992 → 2.631 | 3.083 → 3.875 | 14.044 → 12.443 |
| Integer counters | 4.488 → 5.214 | 0.819 → 0.482 | 5.399 → 0.662 | 0.607 → 1.700 | 12.141 → 8.863 |
| Gaussian float32 | 3.215 → 3.723 | 1.851 → 1.187 | 3.310 → 0.793 | 0.621 → 0.630 | 10.909 → 8.246 |

The first replay prototype spent only 0.787 ms emitting text but left
8.847 ms of work for refinement. Resolving earlier groups during replay
cut that cost to 3.875 ms. That tradeoff explains why timing only the
emitter would have selected the slower design.

The next target is token description, now 59% of counter and 45% of
float32 kernel time. Measure the cost of recording literals and matches
separately before changing their representation. For text, refinement
still takes 31%. Measure the distribution of unresolved reference depths
before changing how many links each pass follows.

## Compression

We inserted lane-zero `clock64()` readings around three parts of
`encode_chunks`. Each of three trials used 2,048 chunks of 32 KiB and
128 threads per block. The table gives the median of the three
[per-trial medians](rtx4090-encode-stages.csv), in thousands of cycles
per chunk. The first interval includes initialization and token collection.
The last covers header and payload writing, including copies for stored
blocks. The raw Deflate stream was identical across trials for each input
and decompressed correctly with zlib.

| Payload | Setup and matching | Trees and mode choice | Output |
| --- | ---: | ---: | ---: |
| Zeros | 78.8 | 46.7 | 8.1 |
| Generated text | 3,040.7 | 72.5 | 114.9 |
| Integer counters | 2,224.4 | 123.3 | 572.5 |
| Gaussian float32 | 1,879.4 | 149.3 | 1,370.3 |
| Uniform random bytes | 1,796.1 | 88.5 | 75.7 |

The clearest next compression experiment is to reduce dictionary lookup
and greedy token selection work on text and counters. For float32, packing
also deserves a separate trial. These cycle readings include stalls and
instrumentation overhead. Chunks execute concurrently, so adding their
times would overstate elapsed kernel time.

## Measurement and verification

The [2,596 timed pairs](rtx4090-replay-samples.csv) use seed 20261008
and the [benchmark payloads](../benchmarks/benchmark.py). Each process
registered two JAX FFI targets, warmed each twice and alternated call order.
Timing ended when both device arrays were ready. We checked status and
every decoded byte outside timing. Input generation, compression and
transfers were excluded. The RTX 4090 ran driver 610.57.04, NVCC 12.1.105,
Python 3.12.8, JAX and JAXlib 0.11.2 and NumPy 2.2.6.

Match numbered samples within a study and case. The `final` and
`reverse-final` studies compare the baseline with `full`. The `own-final`
studies use streams from cuda-zlib, with the chunk size in bytes in place
of zlib level. The early trials were exploratory. In particular, the
first `reuse` run had little free GPU memory and unusually high random-byte
latency.

| Variant | Change from the baseline |
| --- | --- |
| `reuse` | Replay tokens with all match references left for refinement |
| `segment` | Also resolve seeds in earlier groups of the same block |
| `chain` | Skip duplicate header reads alone |
| `combo` | Combine local seed resolution and header reuse with fixed 16,384-token slots |
| `extended` | Claim an additional slot during parsing on overflow |
| `adaptive` | Pick a slot width before parsing |
| `repeat` | Extend distance-one runs alone |
| `full` | Adaptive replay, header reuse, longer repeat runs and a bypass for likely stored streams |

The full suite passed **749 tests**. Four tests requiring a second GPU
were skipped. The final decoder matched baseline statuses and successful
outputs on 1,242 cases plus 296 routing checks. Compute Sanitizer reported
zero errors in memory and synchronization checks on eight
[replay cases](../tests/test_token_replay.py). These cover both slot
limits, overflow, restricted windows, missing history, checksum failure
and recovery. The [repeat tests](../tests/test_repeat_emission.py) also
exercise lookahead at each bit alignment and guarded output boundaries.
