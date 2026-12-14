#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# CI-ONLY (LLK 2.0 rtexp, not for merge). Device-time op profile of the Wan 2.2 480p T2V perf test on the QB2 2x2 mesh
# for several configs of one build, one after the other in this job, as the LLK 2.0 regen's device-perf entry
# (d8846811ef) did for one: WAN_PERF_STEPS=3 (plus the pipeline's own 2-step warm-up), the device profiler drained
# after each load / step / VAE chunk (WAN_PERF_READ_PROFILER=1), tracy with mid-run dumps (profile_run.sh). Per config,
# the raw per-launch device report (cpp_device_perf_report.csv: op name and device kernel duration per program and
# device) goes gzipped to generated/test_reports/rtexp_devperf/<config>/raw.
# usage: wan_devperf.sh CONFIG...   (configs: base1 c1 c2on c2off base2, see rtexp_leg_env.sh)
set -u
. tools/rtexp/rtexp_leg_env.sh
unset HF_HUB_OFFLINE TT_LLK2_KEEP_1_0 TT_LLK2_TRACE_DIR
export NO_PROMPT=1 TT_DIT_CACHE_DIR=/tmp/TT_DIT_CACHE TRACY_NO_SYS_TRACE=1 WAN_PERF_STEPS=3 WAN_PERF_READ_PROFILER=1
rtexp_compiler_banner
OUT=generated/test_reports/rtexp_devperf
T=models/tt_dit/tests/models/wan2_2/test_performance_wan.py
K="resolution_480p and t2v"
fails=""
for cfg in "$@"; do
    lab=$(rtexp_leg_label "$cfg")
    P=generated/profiler/rtexp-$cfg
    mkdir -p "$OUT/$cfg"
    echo "REGEN_LEG" "$lab-devperf3"
    echo "REGEN_T" "$(date -u +%H:%M:%S)" "devperf_$cfg"
    # tracy joins its arguments and runs them through a shell: pytest goes in one -m string with -k quoted inside.
    # Capture at most 70 minutes; no ops report (REPORT_MIN 0: with mid-run dumps it holds only the model load).
    rc=0
    rtexp_leg_env "$cfg" bash tools/llk2_regen/profile_run.sh "$P" "$OUT/$cfg/raw" 40000 70 0 -- \
        -m "pytest --timeout 4000 $T -k \"$K\"" || rc=$?
    echo "REGEN_STEP devperf_$cfg rc=$rc"
    # The perf test's timing band fails at 3 steps by design; a missing device report is the real failure.
    if [ ! -f "$OUT/$cfg/raw/cpp_device_perf_report.csv.gz" ]; then fails="$fails devperf_$cfg"; fi
    python3 tools/rtexp/devperf_steps.py "$OUT/$cfg/raw/cpp_device_perf_report.csv.gz" "$lab" --json "$OUT/$cfg/devperf_steps.json" || true
    if [ -n "$fails" ] && command -v tt-smi >/dev/null; then timeout 300 tt-smi -r >/dev/null 2>&1 || true; fi
done
rm -rf generated/benchmark_data
ls -lR "$OUT"
echo "REGEN_DONE devperf failed=[${fails# }]"
[ -z "$fails" ]
