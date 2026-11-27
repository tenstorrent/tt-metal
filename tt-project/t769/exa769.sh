#!/bin/bash
# exa769.sh: exabox device job script for tt-project/exabox/submit.sh (runs on the node inside fh-job.sbatch).
# 10Eros-Max as sulphur serves it (bucketed, untraced, 1344x768, 8 forwards), driven by t769's batched A/B driver
# test_t769_batch.py: one model load, every arm of the A/B in this job on this node. Pass with --with:
# tt-project/t769/test_t769_batch.py and /home/smarton/fasth3/data/t769/cases/cases.json. Setting (--env):
# T769_PLAN, the driver's JSON list of phases. Results: out/gen_*.json, out/diag_*.json, out/arm_*.json, out/*.mp4
# in the run folder; out/complete once nothing is left. Resumable: a job that stopped for time with new results (or
# with the kernel cache grown) exits 75, and submit.sh --repeat N runs it again.
# Log: exa769-<job id>.log in the run folder (also the job's whole output in job-<job id>.out).
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[exa769] tree or weights not ready"; exit 3; }
unset LTX_TRACED  # sulphur serves 10Eros untraced; the driver asserts it
[ -n "$T769_PLAN" ] || { echo "[exa769] no T769_PLAN (submit with --env T769_PLAN=<json>)"; exit 3; }
# the last clip ends 100 s before the deadline: the mesh closes in the test's teardown, before pytest's timeout
export T769_PLAN T769_OUT=$FH_OUT/out T769_CASES=$FH_OUT T769_END=$((FH_DEADLINE - 100))
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR $T769_OUT; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_drive.py
for f in test_t769_batch.py cases.json; do
  [ -r $FH_OUT/$f ] || { echo "[exa769] no $f in the run folder (submit with --with)"; exit 3; }
done
cp $FH_OUT/test_t769_batch.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
cd $FH_OUT || exit 3
LOG=exa769-${SLURM_JOB_ID:-$$}.log; mkdir -p $TT_DIT_CACHE_DIR $TT_METAL_CACHE
caches() { timeout 20 du -sm $TT_DIT_CACHE_DIR $TT_METAL_CACHE 2>/dev/null | awk '{s += $1} END {print s + 0}'; }  # weight + kernel cache, M
results() { find out -maxdepth 1 \( -name 'gen_*.json' -o -name 'diag_*.json' \) | wc -l; }
c0=$(caches); n0=$(results)
left=$((FH_DEADLINE - $(date +%s)))
echo "[exa769] host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s, caches ${c0} M, results $n0, plan $T769_PLAN" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T769|PYTHONPATH)' | sort >> $LOG
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t769_batch 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
c1=$(caches); n1=$(results)
echo "[exa769] rc=$prc results $n0 -> $n1, caches ${c0} M -> ${c1} M, aiclk=$(fh_aiclk)" | tee -a $LOG
grep -E '^\[t769\] (gen|diag|done|no room)' $LOG | cut -c1-200 | tail -40
if [ "$prc" = 0 ] && [ -e out/complete ] && grep -qE "^=+ 1 passed" $LOG && ! grep -qE "^=+ .*(failed|error|skipped)" $LOG; then echo "EXA769_EXIT=0"; exit 0; fi
rc=${prc/#0/6}
# run again only with progress kept: the driver stopped for time (pytest passed, work left) or the job ran out
if [ "$prc" = 0 ] || [ "$(date +%s)" -ge $((FH_DEADLINE - 110)) ]; then
  if [ "$n1" -gt "$n0" ] || [ "$c1" -gt $((c0 + 100)) ]; then rc=75; fi
fi
echo "[exa769] not complete (pytest rc $prc)$([ $rc = 75 ] && echo ': out of time with progress kept, run it again')" | tee -a $LOG
echo "EXA769_EXIT=$rc"; exit $rc
