#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# CI-ONLY (LLK 2.0 regen trace branch, not for merge).
# usage: profile_run.sh PROFILER_DIR RAW_DIR SUPPORT_COUNT CAPTURE_MIN REPORT_MIN -- <tracy target args...>
#   e.g. profile_run.sh generated/profiler/x generated/test_reports/x/raw 40000 150 45 -- -m "pytest test.py -k k"
#
# Runs the target under tracy with the device profiler, like `python -m tracy -r`, but without tracy's own report step,
# and in an order that keeps the device data when a later step dies:
# 1. capture (at most CAPTURE_MIN minutes). --dump-device-data-mid-run: without it a ReadDeviceProfiler only moves
#    the device markers to host memory, where they stay until the device closes (about 460 B per marker: the test
#    process grew to 10.3 GB over 20k single-chip programs, linearly); with it every read turns them into
#    cpp_device_perf_report.csv rows (one per program and device) and frees them. Device markers are neither pushed to
#    tracy nor written to profile_log_device.csv: the ops report reads the cpp report, and the per-marker log and
#    zones are what made tracy -r's post-processing take ~20 GB and ~10 min for those 20k programs;
# 2. RAW_DIR gets, gzipped, cpp_device_perf_report.csv (runtime id, op, device kernel duration per program and device)
#    and tracy_ops_data.csv (the op messages: runtime id -> op, compute kernel names), before anything else runs;
# 3. the ops report (tools/tracy/process_ops_logs.py, what tracy -r runs), at most REPORT_MIN minutes, with an
#    address-space cap (LLK2_REPORT_MEM_GB, default half of MemTotal), from a tracy_ops_times.csv without the
#    readDeviceMarkerData rows (one host zone per device marker; the report only reads TT_DNN/TT_METAL zones and
#    zones under an op id).
# Every step prints LLK2_PROFILE_STEP name=.. rc=.. seconds=.. max_rss_kb=.. (largest process of the step).
# Exit status: the capture's. A failed report prints LLK2_PROFILE_REPORT_FAILED and does not change the status.
set -u
if [ $# -lt 6 ] || [ "$6" != "--" ]; then
    sed -n '6,7p' "$0" >&2
    exit 2
fi
P=$1 RAW=$2 N=$3 CAP_MIN=$4 REP_MIN=$5
shift 6
L=$P/.logs
BIN=$(python -c 'from tracy.common import PROFILER_BIN_DIR; print(PROFILER_BIN_DIR)') ||
    BIN=${TT_METAL_HOME:-$PWD}/build/tools/profiler/bin
TRACY_FILE=$L/tracy_profile_log_host.tracy
mkdir -p "$P" "$RAW"

# step NAME CMD...: run CMD, print its exit status, wall time and the peak RSS of its largest process
step() {
    local name=$1
    shift
    python3 -c '
import resource, subprocess, sys, time
t = time.time()
rc = subprocess.call(sys.argv[2:])
print("LLK2_PROFILE_STEP name=%s rc=%d seconds=%d max_rss_kb=%d" % (sys.argv[1], rc, time.time() - t,
      resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss), flush=True)
sys.exit(rc)' "$name" "$@"
}

# 1. capture; what tracy -r sets for the workload, without -r
export TTNN_OP_PROFILER=1 TT_METAL_PROFILER_TRACE_TRACKING=1
step capture timeout -k 120 "${CAP_MIN}m" python -m tracy -v --no-op-info-cache --no-web-server \
    --op-support-count "$N" --dump-device-data-mid-run --disable-device-data-push-to-tracy \
    --disable-device-data-dump-to-files -o "$P" "$@"
rc=$?
unset TTNN_OP_PROFILER TT_METAL_PROFILER_TRACE_TRACKING

# 2. raw device data and op messages
if [ -f "$L/cpp_device_perf_report.csv" ]; then
    gzip -c "$L/cpp_device_perf_report.csv" >"$RAW/cpp_device_perf_report.csv.gz"
else
    echo "LLK2_PROFILE_NO_DEVICE_REPORT $L/cpp_device_perf_report.csv"
fi
if [ ! -f "$TRACY_FILE" ]; then
    echo "LLK2_PROFILE_NO_TRACY_FILE $TRACY_FILE"
    exit $rc
fi
step ops_data sh -c 'timeout 15m "$1" -m -s ";" "$2" >"$3"' _ "$BIN/tracy-csvexport" "$TRACY_FILE" \
    "$L/tracy_ops_data.csv" && gzip -c "$L/tracy_ops_data.csv" >"$RAW/tracy_ops_data.csv.gz"
ls -l "$RAW"

# 3. ops report (CI-ONLY rtexp: REPORT_MIN 0 skips it)
if [ "$REP_MIN" = 0 ]; then
    echo "LLK2_PROFILE_REPORT_SKIPPED"
    exit $rc
fi
CHILD=$(python -c 'from tracy import DEFAULT_CHILD_CALLS; print(",".join(DEFAULT_CHILD_CALLS))') || CHILD=
step ops_times sh -c 'timeout 15m "$1" -u -t TT_ ${2:+-x "$2"} "$3" | awk '"'"'substr($0, 1, 21) != "readDeviceMarkerData,"'"'"' >"$4"' \
    _ "$BIN/tracy-csvexport" "$CHILD" "$TRACY_FILE" "$L/tracy_ops_times.csv"
MEM_KB=$(awk '/^MemTotal:/ {print int($2 / 2)}' /proc/meminfo)
[ -n "${LLK2_REPORT_MEM_GB:-}" ] && MEM_KB=$((LLK2_REPORT_MEM_GB * 1024 * 1024))
echo "LLK2_PROFILE_REPORT_CAP address_space_kb=$MEM_KB minutes=$REP_MIN"
step report sh -c 'ulimit -v "$1" && exec timeout -k 60 "$2m" python -m tracy.process_ops_logs -o "$3" --date' \
    _ "$MEM_KB" "$REP_MIN" "$P" || echo "LLK2_PROFILE_REPORT_FAILED"
exit $rc
