# Repository guidance

- Keep the README, PyPI description, examples and benchmark documentation
  concise and current. Update affected pages alongside changes to the API,
  installation, supported configurations or performance.
- Write for people installing, using or evaluating cuda-zlib. Keep development
  diaries, discarded experiments, local paths, raw traces and scratch scripts
  out of public docs and release artifacts.
- Keep one authoritative table for each benchmark and link to it. Label the
  measured revision, hardware, workload, units and timing boundaries. Keep
  host transfers, GPU-resident calls and profiler timings distinct.
- Rerun affected benchmarks before changing performance claims. Keep older
  results labeled with their measured revision. Regenerate affected figures
  from their source data and run `python benchmarks/verify_figures.py`.
- Keep usage examples in `examples/README.md` and benchmark commands in
  `benchmarks/README.md`. Check links and Python syntax with
  `python tools/check_docs.py` and test changed examples. Preserve reproducible
  measurements and source records when tidying documentation.
