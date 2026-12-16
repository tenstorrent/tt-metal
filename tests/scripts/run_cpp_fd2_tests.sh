#!/bin/bash

set -eo pipefail

# The FD2 prefetcher/dispatcher microbenchmarks
# (perf_microbenchmark/dispatch/test_prefetcher and test_dispatcher) were removed.
# This script is kept because it is still invoked by name
# (dockerfile/upstream_test_images/run_upstream_tests_vanilla.sh).
echo "run_cpp_fd2_tests.sh: skipped - perf_microbenchmark/dispatch/test_prefetcher and test_dispatcher were removed"
