#!/usr/bin/env bash
# Run one test command under the ttnn op profiler and keep what a per-op analysis needs.
#
#   tests/scripts/run_op_profile.sh <label> <op-support-count> '<command>'
#
# <label>             name of this pass, [A-Za-z0-9._-]; becomes the output folder name
# <op-support-count>  programs per device the profiler buffer holds between reads. A pass that
#                     dispatches more than this without a profiler read loses device times for the
#                     excess, so keep the pass short rather than the count large: the buffer comes
#                     out of each DRAM bank.
# <command>           the test command as ONE string, e.g. "pytest path/test.py -k 'case and perf'"
#
# Optional environment, for tests too long for the profiler buffer (see op_profile_plugin.py):
#   OP_PROFILE_FLUSH_EVERY=<n>  read the device profiler every <n> ttnn op calls and after each replay
#   OP_PROFILE_MAX_REPLAYS=<k>  stop the test before the (k+1)-th replay of any one trace
#   OP_PROFILE_COPY_TO=<dir>    also copy the output folder to <dir>/op_profile/ (set by the multihost workflow)
#
# Output, under generated/op_profile/<label>/:
#   ops_perf_results_*.csv  one row per dispatched device program: op code, attributes, input and
#                           output shapes / dtypes / memory, device kernel duration
#   profiler.log            output of the profiled command and of the report step
#   manifest.json           the command, exit codes, row counts, and whether device data was dropped
#   raw_logs.tar.gz         only when no report was written: the host and device logs the report step merges
#
# The command is not run with --check-exit-code: a test that fails an assertion under the profiler
# (it runs slower) still yields a usable report. The pytest verdict is recorded in the manifest and
# this script exits non-zero only if the profiler itself fails, no report was written, or the report
# has no timed device op.
set -uo pipefail

if [ "$#" -ne 3 ]; then
    echo "usage: $0 <label> <op-support-count> '<command>'" >&2
    exit 2
fi
label="$1"
count="$2"
cmd="$3"
case "$label" in
    *[!A-Za-z0-9._-]* | "") echo "bad label: $label" >&2; exit 2 ;;
esac

root="${TT_METAL_HOME:-$(pwd)}"
out="$root/generated/op_profile/$label"
prof="$root/generated/profiler/op_profile_$label"
mkdir -p "$out"

# Host call-stack sampling adds minutes to Tracy teardown and nothing to the per-op report.
export TRACY_NO_SYS_TRACE=1
export TRACY_NO_INVARIANT_CHECK=1
# One unpaired device-profiler marker aborts the whole report (run 51096693954, Qwen3.6-35B-A3B: an end marker
# whose start never reached the host). This branch's profiler skips such markers with a warning instead; the
# manifest counts them.
export OP_PROFILE_TOLERATE_UNPAIRED=1
# The report step reads the device-side log (one row per zone of every core) for sub-device ids and counter
# reports this analysis does not use. On the Llama 3.3-70B Galaxy demo (run 51157300780) that took the step past
# its 150-minute limit after the test had passed in 41 minutes. tools/tracy/process_ops_logs.py skips it.
export OP_PROFILE_LEAN_REPORT=1

# Long tests: OP_PROFILE_FLUSH_EVERY / OP_PROFILE_MAX_REPLAYS switch on tests/scripts/op_profile_plugin.py,
# which reads the device profiler during the run and stops the test after a few trace replays.
if [ -n "${OP_PROFILE_FLUSH_EVERY:-}${OP_PROFILE_MAX_REPLAYS:-}" ]; then
    export PYTHONPATH="$root/tests/scripts${PYTHONPATH:+:$PYTHONPATH}"
    export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:-} -p op_profile_plugin"
fi

echo "=== op profile '$label': $cmd"
start=$(date +%s)
# Device times reach the report through the device log files, so the device event stream is kept
# out of the Tracy capture (it is large on multi-chip systems). No web UI in CI.
python3 -m tracy -p -r --no-web-server --disable-device-data-push-to-tracy \
    -o "$prof" --op-support-count "$count" -m "$cmd" 2>&1 | tee "$out/profiler.log"
rc=${PIPESTATUS[0]}
end=$(date +%s)

find "$prof" -name 'ops_perf_results_*.csv' -exec cp {} "$out/" \; 2>/dev/null

python3 - "$out" "$label" "$count" "$rc" "$((end - start))" "$cmd" <<'EOF'
import csv, glob, json, os, re, sys

out, label, count, rc, seconds, cmd = sys.argv[1:7]
csv.field_size_limit(sys.maxsize)
log = open(os.path.join(out, "profiler.log"), errors="replace").read()
verdicts = re.findall(r"=+ (.*?(?:passed|failed|error|no tests ran).*?) in [\d.]+s", log)
reports = []
for path in sorted(glob.glob(os.path.join(out, "ops_perf_results_*.csv"))):
    rows = device_rows = timed = 0
    devices = set()
    with open(path, newline="", errors="replace") as f:
        for row in csv.DictReader(f):
            rows += 1
            if row.get("OP TYPE") == "tt_dnn_device":
                device_rows += 1
                devices.add(row.get("DEVICE ID"))
                if (row.get("DEVICE KERNEL DURATION [ns]") or "").strip() not in ("", "nan"):
                    timed += 1
    reports.append({"file": os.path.basename(path), "rows": rows, "device_op_rows": device_rows,
                    "device_op_rows_with_kernel_time": timed, "devices": len(devices)})
manifest = {
    "label": label,
    "command": cmd,
    "op_support_count": int(count),
    "profiler_exit_code": int(rc),
    "wall_seconds": int(seconds),
    "pytest_verdicts": verdicts,
    "dropped_marker_warnings": log.count("markers were dropped"),
    "unpaired_marker_warnings": log.count("op profile: skipped an end marker") + log.count("start markers without end markers"),
    "flush_every": os.environ.get("OP_PROFILE_FLUSH_EVERY", ""),
    "max_replays": os.environ.get("OP_PROFILE_MAX_REPLAYS", ""),
    "plugin_summary": re.findall(r"\[op-profile\] profiler reads: .*", log)[-1:] ,
    "commit": os.environ.get("GITHUB_SHA", ""),
    "run_id": os.environ.get("GITHUB_RUN_ID", ""),
    "job": os.environ.get("GITHUB_JOB", ""),
    "reports": reports,
}
json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
print("=== op profile manifest:", json.dumps(manifest))
# a report without a single timed device op is no profile: the test stopped before it ran the model
sys.exit(3 if reports and not any(r["device_op_rows_with_kernel_time"] for r in reports) else 0)
EOF
empty=$?

# The report step can run out of memory on a long pass (run 51096693954, Qwen3.8-27B: killed while it merged
# the host and device logs). Without a report, keep the three logs it merges, so it can be run elsewhere.
if ! ls "$out"/ops_perf_results_*.csv >/dev/null 2>&1 && [ -d "$prof/.logs" ]; then
    raw=()
    for f in tracy_ops_times.csv tracy_ops_data.csv cpp_device_perf_report.csv; do
        if [ -f "$prof/.logs/$f" ]; then
            raw+=("$f")
        fi
    done
    if [ "${#raw[@]}" -gt 0 ] && tar -C "$prof/.logs" -czf "$out/raw_logs.tar.gz" "${raw[@]}"; then
        echo "=== op profile '$label': no report; kept ${raw[*]} in raw_logs.tar.gz ($(du -h "$out/raw_logs.tar.gz" | cut -f1))"
    fi
fi

# A multihost leg runs this script on an MPI rank whose working tree the upload step cannot see:
# the workflow names a shared directory in OP_PROFILE_COPY_TO, and the output folder is copied there.
if [ -n "${OP_PROFILE_COPY_TO:-}" ]; then
    mkdir -p "$OP_PROFILE_COPY_TO/op_profile" && cp -r "$out" "$OP_PROFILE_COPY_TO/op_profile/" \
        || echo "::warning::op profile '$label': copying the output to $OP_PROFILE_COPY_TO failed"
fi

if [ "$rc" -ne 0 ]; then
    echo "::error::op profile '$label': the profiler exited with code $rc"
    exit "$rc"
fi
if ! ls "$out"/ops_perf_results_*.csv >/dev/null 2>&1; then
    echo "::error::op profile '$label': no ops_perf_results CSV was written"
    exit 1
fi
if [ "$empty" -eq 3 ]; then
    echo "::error::op profile '$label': the report has no device op with a kernel time; the test stopped before it ran the model"
    exit 1
fi
if grep -q "markers were dropped" "$out/profiler.log"; then
    echo "::warning::op profile '$label': the device profiler dropped markers; shorten the pass or raise the op-support-count"
fi
exit 0
