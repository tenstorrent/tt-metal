#!/bin/bash
# t794 blx04 broker job: does the K-gather barrier make the 10 s Sol clip repeat on blx04, where task 773 first saw
# two gens of one seed differ, and is the 6 s clip still the same? One model load, one seed, the gens of T794_PLAN
# (test_t794_drive.py). Argument: clip length in frames (none: 243; `158`: the 6 s check, results in out/t794-158).
# One length per job: with LTX_TRACED=1 the audio decoder refuses a second shape in one model load (job 796).
# Built tree (read only): worktrees/t764 (dd353bb06b04: ttnn and tt_metal equal f5a3c0431f34).
# Python under test: worktrees/t794 at HEAD 9142aca30618. Kernel cache: a hard-link copy of t773's (warm at both
# lengths). Disk is checked before the submit (chain794.sh), not here. The job ends itself before 600 s; a resubmit
# after a preempt goes on where it stopped (out/t794/progress.json).
# Exit 0: plan complete. 7: plan open, entries done in this job. Anything else: failed, see out/run-<n>.log.
set -o pipefail
R=/home/smarton/fasth3/data/t794; D=/home/smarton/fasth3/tt-metal/tt-project/t794
B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t794
T0=$(date +%s); END=$((T0 + ${T794_BUDGET:-570}))
have=$(git -C $W rev-parse HEAD)
case $have in 9142aca30618*) ;; *) false;; esac || { echo "[t794] $W at $have, expected 9142aca30618"; exit 3; }
git -C $W diff --quiet HEAD -- models || { echo "[t794] $W/models differs from its HEAD"; exit 3; }
git -C $B diff --quiet dd353bb06b04 -- ttnn tt_metal || { echo "[t794] build tree $B differs from dd353bb06b04"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID
export H3_SOL_ATTN=1 MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
OUT=$R/out; export T794_FRAMES=${1:-243} T794_DEADLINE=$((END - 45)) T794_OUT=$OUT/t794${1:+-$1}
export T794_HASH_FWDS=${T794_HASH_FWDS:-1}
if [ -n "$1" ]; then DEF=sync,plain,fix,fix,plain,fix; else DEF=sync,plain,fix,fix,synchash,hash; fi
export T794_PLAN=${T794_PLAN:-$DEF}
T=$W/models/tt_dit/tests/models/minimax_h3; DRV=$T/test_t794_drive.py
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE \
    $H3_TRANSFORMER_FILE.sha256ok $TT_METAL_CACHE $TT_DIT_CACHE_DIR; do
  [ -r $f ] || { echo "[t794] missing $f"; exit 3; }; done
mkdir -p $OUT/home $R/tmp $T794_OUT; cd $OUT || exit 3
export HOME=$OUT/home
done_n() { python -c "import json; print(json.load(open('$T794_OUT/progress.json'))['done'])" 2>/dev/null || echo 0; }
d0=$(done_n); LOG=run-$(ls run-*.log 2>/dev/null | wc -l).log
cp $D/test_t794_drive.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t794] plan=$T794_PLAN host=$(hostname) commit=$have built=dd353bb06b04 $(date -u '+%F %T') UTC, $left s, plan at $d0" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T794|PYTHONPATH)' | sort >> $LOG
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t794_eros 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
grep -E 'denoise breakdown|t794 (gen|md5|plan|stopping)' $LOG | sed 's/^.*| *//' | cut -c1-700 | tail -40
d1=$(done_n); echo "[t794] rc=$prc plan $d0 -> $d1" | tee -a $LOG
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG && ! grep -qE "^=+ .*(failed|error|skipped)" $LOG; then
  grep -q "t794 plan complete" $LOG && { echo "T794_EXIT=0"; exit 0; }
  [ "$d1" -gt "$d0" ] && { echo "T794_EXIT=7"; exit 7; }
fi
echo "T794_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
