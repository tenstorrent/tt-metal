#!/usr/bin/env bash
set -euo pipefail

# The TT-NN python tests and the all-ethernet-links microbenchmarks this script used to run
# were removed; only the PCIe bandwidth benchmark remains.

echo "[upstream-profiler-tests] Running BH PCIe bandwidth tests"
build/tools/mem_bench --benchmark_filter="Device (Reading|Writing) Host"
