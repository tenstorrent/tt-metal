#!/bin/bash
# h3-794.sh: exabox device job script for tt-project/exabox/submit.sh (runs on the node inside fh-job.sbatch).
# t794: is the 10 s Sol output repeatable, and where do two gens of one seed part? 10Eros-Max as sulphur serves
# it, driven by test_t794_drive.py (pass it with --with): one model load, one seed, the gens of T794_PLAN.
# Settings (submit.sh --env K=V): T794_FRAMES (243 = 10 s, 158 = 6 s), T794_PLAN, T794_HASH_FWDS.
# The plan is one batch cut into 10 min jobs: a job goes on where the last one stopped (t794/progress.json).
# Exit 0: the plan is complete. Exit 75: out of time with progress kept (plan entries done, or the kernel cache
# of a cold tree grew): submit.sh --repeat runs the next part. Anything else: failed, see the log.
# Log: h3-<job id>.log in the run folder; results in t794/result-<job id>.json and t794/hashes-<job id>.json.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[h3-794] tree or weights not ready"; exit 3; }
export H3_SOL_ATTN=1  # fh_h3_env unsets it; the driver switches it off only for its dense gens
export T794_FRAMES=${T794_FRAMES:-243} T794_DEADLINE=$((FH_DEADLINE - 75)) T794_OUT=$FH_OUT/t794
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_drive.py
[ -r $FH_OUT/test_t794_drive.py ] || { echo "[h3-794] no test_t794_drive.py in the run folder (submit with --with tt-project/t794/test_t794_drive.py)"; exit 3; }
cp $FH_OUT/test_t794_drive.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
cd $FH_OUT || exit 3
LOG=h3-${SLURM_JOB_ID:-$$}.log; mkdir -p $TT_DIT_CACHE_DIR $TT_METAL_CACHE
caches() { timeout 20 du -sm $TT_DIT_CACHE_DIR $TT_METAL_CACHE 2>/dev/null | awk '{s += $1} END {print s + 0}'; }  # weight + kernel cache, M
done_n() { python -c "import json; print(json.load(open('$T794_OUT/progress.json'))['done'])" 2>/dev/null || echo 0; }
c0=$(caches); d0=$(done_n)
left=$((FH_DEADLINE - $(date +%s)))
echo "[h3-794] frames=$T794_FRAMES plan=${T794_PLAN:-default} host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s, caches ${c0} M" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T794|PYTHONPATH)' | sort >> $LOG
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t794_eros 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
echo "[h3-794] frames $T794_FRAMES rc=$prc aiclk=$(fh_aiclk)" | tee -a $LOG
grep -E 'denoise breakdown|t794 (gen|first|md5|plan|stopping|pre-pass)' $LOG | sed 's/^.*| *//' | cut -c1-600 | tail -40
c1=$(caches); d1=$(done_n)
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG && ! grep -qE "^=+ .*(failed|error|skipped)" $LOG; then
  if grep -q "t794 plan complete" $LOG; then echo "H3_794_EXIT=0"; exit 0; fi
  rc=6; [ "$d1" -gt "$d0" ] && rc=75  # the plan is open: the next job goes on, if this one got anywhere
  echo "[h3-794] plan open, $d0 -> $d1 entries done" | tee -a $LOG; echo "H3_794_EXIT=$rc"; exit $rc
fi
rc=${prc/#0/6}
if [ "$(date +%s)" -ge $((FH_DEADLINE - 75)) ] && { [ "$c1" -gt $((c0 + 100)) ] || [ "$d1" -gt "$d0" ]; }; then rc=75; fi  # out of time with progress
echo "[h3-794] did not pass (pytest rc $prc; caches ${c0} M -> ${c1} M; plan $d0 -> $d1)$([ $rc = 75 ] && echo ': out of time with progress kept, run it again')" | tee -a $LOG
echo "H3_794_EXIT=$rc"; exit $rc
