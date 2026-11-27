#!/bin/bash
# t790 exabox device job script for tt-project/exabox/submit.sh (runs on the node inside fh-job.sbatch).
# 10Eros-Max as sulphur serves it at 4 forwards (5 grid points), dense attention, driven by test_t790_drive.py
# (pass it with --with): 1344x768, text to video, one model load for every clip length in T790_FRAMES
# (158 = 6 s, 243 = 10 s), per length one cold gen then T790_REPS timed gens (seed = rep), each saved as mp4.
# Tree: the built base tree (worktrees/t764tip = the ltx-rt tip): this model needs none of #790's code.
# FastH3 itself does not run here yet: its 64 G converted transformer cannot be written inside one 600 s job
# (NOTES.md), so only eros4 is accepted.
# Output: out/eros4_f<frames>/ (results.jsonl, seed<k>.mp4, done.r<reps>) and x790-<job id>.log in the run folder.
# A rerun resumes. Exit 0: every length done; 75: out of time with progress kept (submit.sh --repeat N runs it
# again); 3: not ready; else failed.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[x790] tree or weights not ready"; exit 3; }
export T790_MODEL=${T790_MODEL:-eros4} T790_FRAMES=${T790_FRAMES:-158,243} T790_REPS=${T790_REPS:-5}
[ "$T790_MODEL" = eros4 ] || { echo "[x790] only eros4 runs on exabox"; exit 3; }
ls -d $TT_DIT_CACHE_DIR/minimax-h3/transformer*/TP4_* > /dev/null 2>&1 || { echo "[x790] no converted 10Eros-Max weights under the eros cache folder (this job converts none)"; exit 3; }
export T790_OUT=$FH_OUT/out T790_DEADLINE=$((FH_DEADLINE - 70))
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $T790_OUT $TMPDIR; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_drive.py
[ -r $FH_OUT/test_t790_drive.py ] || { echo "[x790] no test_t790_drive.py in the run folder (submit with --with tt-project/t790/test_t790_drive.py)"; exit 3; }
cp $FH_OUT/test_t790_drive.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
cd $FH_OUT || exit 3
LOG=x790-${SLURM_JOB_ID:-$$}.log
gens() { cat out/*/results.jsonl 2>/dev/null | wc -l; }
kernels() { timeout 20 du -sm $TT_METAL_CACHE 2>/dev/null | cut -f1; }
alldone() { local n; for n in ${T790_FRAMES//,/ }; do [ -e out/${T790_MODEL}_f$n/done.r$T790_REPS ] || return 1; done; }
alldone && { echo "[x790] every length already done"; echo "X790_EXIT=0"; exit 0; }
g0=$(gens); k0=$(kernels); left=$((FH_DEADLINE - $(date +%s)))
echo "[x790] model=$T790_MODEL frames=$T790_FRAMES reps=$T790_REPS host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s, $g0 gens so far" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T790|PYTHONPATH)' | sort >> $LOG
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t790 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
g1=$(gens); k1=$(kernels)
echo "[x790] rc=$prc gens $g0 -> $g1, kernel cache ${k0:-?} M -> ${k1:-?} M, aiclk=$(fh_aiclk)" | tee -a $LOG
grep -E 'Cache does not exist|Writing cache' $LOG | sed 's/^.*| *//' | head -4
md5sum out/*/seed*.mp4 2>/dev/null | tee -a $LOG
if alldone && [ "$prc" = 0 ]; then echo "X790_EXIT=0"; exit 0; fi
rc=${prc/#0/6}
# out of time (the driver stopped itself, or a cold gen ran into the timeout while kernels compiled): progress is kept
if [ "$g1" -gt "$g0" ] || [ "${k1:-0}" -gt $((${k0:-0} + 20)) ]; then
  if [ "$prc" = 0 ] || [ "$(date +%s)" -ge $((FH_DEADLINE - 75)) ]; then rc=75; fi
fi
echo "[x790] not complete (pytest rc $prc)$([ $rc = 75 ] && echo ': out of time with progress kept, run it again')" | tee -a $LOG
echo "X790_EXIT=$rc"; exit $rc
