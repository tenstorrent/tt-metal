#!/bin/bash
# GL.1 (OWNER 2026-12-16): the CPU golden of a long-history rung of layers 0-2 (spec ladder: s524288_l02; the smoke
# s16384_l02 is the same form over 2 chunks). CPU only, no device.
#   1. both reference passes CONCURRENTLY, each on 16 physical cores + their SMT siblings at nice 19:
#        native   (fp32, the target; F128)               taskset -c 0-15,32-47
#        official (bf16, the shipped arithmetic; margin) taskset -c 16-31,48-63
#   2. after both: generate_golden --set (verifies the native golden, writes drift-<rung>.json: with a plain layer range
#      from 0 drift.py reads the official golden instead of replaying it, GL.1) and syncs the node-local mirror (F260).
# A pass whose golden already exists is reused, not recomputed (F75); a failed pass leaves <dir>.partial and exits 1.
#
#   RUNG=s524288_l02 bash models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.1_golden.sh
#   RUNG=s16384_l02  bash .../GL.1_golden.sh        # the smoke (2 chunks)
# Logs, pids and rcs: $GL1_LOG_DIR/<rung>/{native,official,set}.{log,pid,rc} (default under /scratch/$USER/bringup).
# Waiting from elsewhere (agent rule 25): on the rc files, never on a pgrep pattern.
set -u
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
cd "$REPO" || exit 2
# shellcheck disable=SC1091
source python_env/bin/activate
export PYTHONPATH=$REPO
SPEC=models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml
RUNG=${RUNG:-s524288_l02}
LOG=${GL1_LOG_DIR:-/scratch/$USER/bringup/deepseek_v41_flash_d_p/runs/galaxy_8x4-full/gl1}/$RUNG
mkdir -p "$LOG"
rm -f "$LOG"/*.rc
# the reference's fp32 sums depend on the thread count (DS41-241): 16 for every pass of this golden
export BRINGUP_CPU_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
GG=(python -m models.demos.common.bringup.reference.generate_golden --spec "$SPEC" --rung "$RUNG")
TASK=${BRINGUP_TASK:-GL.1}

echo "GL.1 golden $RUNG: native + official concurrently; logs in $LOG"
t0=$(date +%s)
# (each pass records its metrics under its own name: two processes must not rewrite one metrics file)
BRINGUP_RECORD_TASK=${TASK}_native nice -n 19 taskset -c 0-15,32-47 "${GG[@]}" --numerics native >"$LOG/native.log" 2>&1 &
P1=$!
BRINGUP_RECORD_TASK=${TASK}_official nice -n 19 taskset -c 16-31,48-63 "${GG[@]}" --numerics official >"$LOG/official.log" 2>&1 &
P2=$!
echo $P1 >"$LOG/native.pid"
echo $P2 >"$LOG/official.pid"
wait $P1
R1=$?
echo $R1 >"$LOG/native.rc"
wait $P2
R2=$?
echo $R2 >"$LOG/official.rc"
t1=$(date +%s)
echo "native rc $R1, official rc $R2, $((t1 - t0)) s"
grep -h "^chunk \|^done in" "$LOG/native.log" | sed 's/^/  native   /' | tail -n 4
grep -h "^chunk \|^done in" "$LOG/official.log" | sed 's/^/  official /' | tail -n 4
if [ $R1 -ne 0 ] || [ $R2 -ne 0 ]; then
    tail -n 30 "$LOG/native.log" "$LOG/official.log"
    exit 1
fi

nice -n 19 taskset -c 0-15,32-47 "${GG[@]}" --set >"$LOG/set.log" 2>&1
R3=$?
echo $R3 >"$LOG/set.rc"
tail -n 5 "$LOG/set.log"
[ $R3 -eq 0 ] || exit 1
nice -n 19 python -m models.demos.common.bringup.reference.golden sync --spec "$SPEC" --rung "$RUNG" >>"$LOG/set.log" 2>&1
echo "sync rc $? (shared copy -> node-local mirror)"
echo "GL.1 golden $RUNG done in $(($(date +%s) - t0)) s"
