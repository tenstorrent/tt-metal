#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# CI-ONLY (LLK 2.0 rtexp, not for merge). Final e2e measurement of the rtexp combined tree against the f71aabd8dc
# baseline, one build, all legs in this job (same runner), the LLK Study protocol as the LLK 2.0 regen ran it (ABBA
# job 49052742253, entry of cee669106d): per leg 2 processes of the 480p T2V perf test (81 frames, 40 steps, 2x2
# sp0tp1, seed 42), each 1 untimed full-length warm-up video + 3 timed videos, no VBench, printing
# "REGEN_FINAL <leg> proc=<n> run=<i> encoder= denoising= vae= total=" per timed video; processes in the given
# (ABBA) order, "REGEN_LEG <leg>-p<n>" and "REGEN_T <utc> ..." before each.
# Then: optional single-video processes (one timed video, latent only), the pipeline test with its CLIP gate per listed
# leg ("REGEN_LEG <leg>-clip"; CLIP scores line), and LATENT_COMPARE of the timed final latents and frames (seed 42)
# for the listed pairs (measured, never gated). Each leg's first process saves its last timed video's final latent;
# the latents (without frames) go to generated/test_reports/rtexp_latents/ for comparisons across jobs.
# usage: wan_e2e_abba.sh --order "base1:1 c2on:1 c2on:2 base1:2" [--single "base2"] [--clip "base1 c2on"]
#                        [--compare "c2on:base1 c2on:base2"]
# 1.0 on Ivan's compiler renders a broken video (1.0 transpose miscompile, regen knowledge compiler.md; regen ckab Ivan
# 48999113570 CLIP 26.5): a failed CLIP gate on an llk1-ivan leg is reported, not counted as a job failure.
set -u
ORDER="" SINGLE="" CLIP="" COMPARE=""
while [ $# -gt 0 ]; do
    case $1 in
        --order) ORDER=$2; shift 2 ;;
        --single) SINGLE=$2; shift 2 ;;
        --clip) CLIP=$2; shift 2 ;;
        --compare) COMPARE=$2; shift 2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
. tools/rtexp/rtexp_leg_env.sh
unset HF_HUB_OFFLINE TT_LLK2_KEEP_1_0 TT_LLK2_TRACE_DIR
export NO_PROMPT=1 TT_DIT_CACHE_DIR=/tmp/TT_DIT_CACHE
rtexp_compiler_banner
echo "REGEN_PLAN order=[$ORDER] single=[$SINGLE] clip=[$CLIP] compare=[$COMPARE]"
T=models/tt_dit/tests/models/wan2_2
LAT=${RTEXP_LAT_DIR:-/tmp/rtexp_latents}
REP=generated/test_reports/rtexp_latents
mkdir -p "$LAT" "$REP"
fails=""
# run NAME CMD...: run CMD, print its status, remember a failure; never stops the script.
run() { local n=$1 rc=0; shift; "$@" || rc=$?; echo "REGEN_STEP $n rc=$rc"; if [ $rc != 0 ]; then fails="$fails $n"; fi; }
# Before a device step that follows a failure not yet reset for, reset the devices (tt-metal#57706).
reset_fails=""
reset_if_failed() {
    if [ "$fails" != "$reset_fails" ] && command -v tt-smi >/dev/null; then
        reset_fails=$fails
        timeout 300 tt-smi -r >/dev/null 2>&1 && echo "REGEN_RESET before $1 rc=0" || echo "REGEN_RESET before $1 rc=$?"
    fi
}
save_latent_only() {  # keep the latent (not the frames) for comparisons across jobs
    python3 -c "import sys, torch; d = torch.load(sys.argv[1]); torch.save({'seed': d['seed'], 'latent': d['latent']}, sys.argv[2])" \
        "$1" "$2" && echo "REGEN_LATENT saved $2" || echo "REGEN_LATENT missing $1"
}
# 1. final measurement processes, in the given order
for LP in $ORDER; do
    cfg=${LP%:*}
    P=${LP#*:}
    lab=$(rtexp_leg_label "$cfg")
    step="final_${lab}_p$P"
    lat=()
    if [ "$P" = 1 ]; then lat=(WAN_SAVE_LATENT=$LAT/$cfg.pt); fi
    reset_if_failed "$step"
    echo "REGEN_LEG" "$lab-p$P"
    echo "REGEN_T" "$(date -u +%H:%M:%S)" "$step"
    run "$step" rtexp_leg_env "$cfg" env ${lat[@]+"${lat[@]}"} RUN_VBENCH=0 WAN_PERF_WARMUP_RUNS=1 WAN_PERF_RUNS=3 \
        WAN_FINAL_LABEL="$lab" WAN_FINAL_PROC="$P" pytest --timeout 5400 $T/test_performance_wan.py \
        -k "resolution_480p and t2v"
    if [ "$P" = 1 ]; then save_latent_only "$LAT/$cfg.pt" "$REP/$lab.pt"; fi
done
# 2. single-video processes (pipeline warm-up + one timed video), latent only
for cfg in $SINGLE; do
    lab=$(rtexp_leg_label "$cfg")
    step="single_${lab}"
    reset_if_failed "$step"
    echo "REGEN_LEG" "$lab-single"
    echo "REGEN_T" "$(date -u +%H:%M:%S)" "$step"
    run "$step" rtexp_leg_env "$cfg" env WAN_SAVE_LATENT=$LAT/$cfg.pt RUN_VBENCH=0 WAN_PERF_WARMUP_RUNS=0 \
        WAN_PERF_RUNS=1 WAN_FINAL_LABEL="$lab" WAN_FINAL_PROC=single pytest --timeout 5400 \
        $T/test_performance_wan.py -k "resolution_480p and t2v"
    save_latent_only "$LAT/$cfg.pt" "$REP/$lab.pt"
done
# 3. pipeline test with its CLIP gate (RUN_VBENCH=0 as main runs it on Blackhole; on QB2 only the 2x2 480p id runs)
for cfg in $CLIP; do
    lab=$(rtexp_leg_label "$cfg")
    step="pipeline_${lab}"
    reset_if_failed "$step"
    echo "REGEN_LEG" "$lab-clip"
    echo "REGEN_T" "$(date -u +%H:%M:%S)" "$step"
    rc=0
    rtexp_leg_env "$cfg" env RUN_VBENCH=0 pytest --timeout 3500 $T/test_pipeline_wan.py \
        -k "t2v and ((4x8sp1tp0nl4_ring_is_fsdp1 and resolution_720p) or (2x2sp0tp1nl2_linear_is_fsdp1 and resolution_480p))" ||
        rc=$?
    if [ $rc != 0 ] && [ "$C" = ivan ] && [ "${lab#*-llk1-}" != "$lab" ]; then
        echo "REGEN_STEP $step rc=$rc known_compiler_fault_llk1_ivan"
    else
        echo "REGEN_STEP $step rc=$rc"
        if [ $rc != 0 ]; then fails="$fails $step"; fi
    fi
done
# 4. final latent and frames, test against reference (same seed 42): reported, never gated
for pair in $COMPARE; do
    t=${pair%:*}
    r=${pair#*:}
    python3 tools/llk2_regen/latent_compare.py "$LAT/$r.pt" "$LAT/$t.pt" "$(rtexp_leg_label "$t")-vs-$(rtexp_leg_label "$r")" || true
done
echo "REGEN_T" "$(date -u +%H:%M:%S)" end
rm -rf generated/benchmark_data
ls -l "$REP"
echo "REGEN_DONE compiler=$C failed=[${fails# }]"
[ -z "$fails" ]
