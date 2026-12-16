#!/usr/bin/env bash
set -euo pipefail

# The fabric EDM bandwidth and all-ethernet-links microbenchmarks this script ran
# (tests/tt_metal/microbenchmarks/ethernet, perf_microbenchmark/ethernet) were removed.
# Kept because .github/workflows/upstream-tests.yaml invokes it by path.
echo "[upstream-profiler-tests] Skipping WH 6U fabric/ethernet profiler tests: their benchmarks were removed"
