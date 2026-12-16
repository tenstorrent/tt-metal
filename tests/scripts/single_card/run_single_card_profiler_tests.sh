#! /usr/bin/env bash

set -x

source scripts/tools_setup_common.sh

set -eo pipefail

usage() {
    cat <<'EOF'
Usage: run_profiler_regressions.sh [options]

Options:
  --post-commit                Post-commit mode: exclude tests marked with @pytest.mark.skip_post_commit (default)
  --full                       Full mode: include tests marked with @pytest.mark.skip_post_commit
  --include-skip-post-commit   Alias for --full (backwards compatible)
  -h, --help                   Show this help
EOF
}

# Default to post-commit behavior to preserve existing CI behavior.
MODE="post_commit" # or "full"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --post-commit)
            MODE="post_commit"
            break
            ;;
        --full)
            MODE="full"
            break
            ;;
        --include-skip-post-commit)
            MODE="full"
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" 1>&2
            usage 1>&2
            exit 2
            ;;
    esac
done

# The tests/ttnn/tracy workloads were removed with ttnn. Functions that only ran them are kept (CI's matrix calls them
# by name; an unknown name would run every test) and report that there is nothing left to run.
skip_removed_ttnn_test() {
    echo "Skipping $1: its workload was a ttnn test (tests/ttnn/tracy), removed with ttnn"
}

run_mid_run_data_dump() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_device_profiler_test() {
    remove_default_log_locations
    device_profiler_marker_args=()
    if [[ "$MODE" == "post_commit" ]]; then
        device_profiler_marker_args=(-m "not skip_post_commit")
    fi

    TT_METAL_DEVICE_PROFILER=1 pytest $PROFILER_TEST_SCRIPTS_ROOT/test_device_profiler.py --noconftest --timeout 360 "${device_profiler_marker_args[@]}"
}

run_perf_op_report_test() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_accumulate_profiler_test() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_realtime_profiler_test() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_streaming_profiler_test() {
    remove_default_log_locations
    # Host-only unit tests. The on-device workload and Tracy capture were ttnn tests, removed with ttnn.
    ./build/test/tt_metal/tools/profiler/test_streaming_profiler_decode
    ./build/test/tt_metal/tools/profiler/test_streaming_profiler_fetch
}

run_sync_events_test() {
    skip_removed_ttnn_test "${FUNCNAME[0]}"
}

run_perf_counter_analysis_test() {
    # Offline post-processing tests: they build their own counter frames, so no device.
    pytest $PROFILER_TEST_SCRIPTS_ROOT/test_perf_counter_analysis.py --noconftest
}

# Umbrella that runs every individual test in sequence. Kept for callers that
# don't pass a function name (CI invokes individual functions via the matrix).
run_profiling_test() {
    run_mid_run_data_dump
    run_device_profiler_test
    run_perf_op_report_test
    run_realtime_profiler_test
    run_accumulate_profiler_test
    run_streaming_profiler_test
    run_sync_events_test
    run_perf_counter_analysis_test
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

    # If a function name is provided as last argument, run that function
    if [[ -n "${!#}" ]] && [[ "$(type -t "${!#}")" == "function" ]]; then
        echo "Running function: ${!#}"
        "${!#}"
    else
        # Otherwise run all tests
        run_profiling_test
    fi
}

main "$@"
