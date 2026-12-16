#! /usr/bin/env bash

set -x

source scripts/tools_setup_common.sh

set -eo pipefail

# The tests/ttnn/tracy, tests/ttnn/distributed and tests/nightly/t3000/ccl workloads were removed with ttnn.
# Functions that only ran them are kept (CI's matrix calls them by name) and report that there is nothing
# left to run.
skip_removed_ttnn_test() {
    echo "Skipping $1: its workload was a ttnn test, removed with ttnn"
}

run_mid_run_data_dump() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_ccl_T3000_test() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_tracy_wasm_gui_http_integration() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_multi_host_tracy_smoke() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_device_profiler_test() {
    remove_default_log_locations
    TT_METAL_DEVICE_PROFILER=1 pytest $PROFILER_TEST_SCRIPTS_ROOT/test_device_profiler.py --noconftest --timeout 360
}

run_perf_op_report_test() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_process_ops_logs_test() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

# Umbrella that runs every individual test in sequence. Kept for callers that
# don't pass a function name (CI invokes individual functions via the matrix).
run_profiling_test() {
    run_ccl_T3000_test
    run_mid_run_data_dump
    run_multi_host_tracy_smoke
    run_device_profiler_test
    run_perf_op_report_test
    run_process_ops_logs_test
    run_tracy_wasm_gui_http_integration
}

main() {
    cd $TT_METAL_HOME

    if [[ -z "$ARCH_NAME" ]]; then
        echo "Must provide ARCH_NAME in environment" 1>&2
        exit 1
    fi

    echo "Make sure this test runs in a build with cmake option ENABLE_TRACY=ON"

    if [[ -z "$DONT_USE_VIRTUAL_ENVIRONMENT" ]]; then
        source python_env/bin/activate
    fi

    # If a function name is provided as first argument, run that function
    if [[ -n "$1" ]]; then
        if [[ "$(type -t "$1")" != "function" ]]; then
            echo "Unknown test function: $1" 1>&2
            exit 1
        fi
        echo "Running function: $1"
        "$@"
    else
        # Otherwise run all tests
        run_profiling_test
    fi
}

main "$@"
