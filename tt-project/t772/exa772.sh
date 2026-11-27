#!/bin/bash
# exa772.sh: t772 exabox device job script for tt-project/exabox/submit.sh (runs on the node inside fh-job.sbatch).
# Sol-Attn arms of 10Eros-Max cells, batched: one model load per job runs every arm, task and seed that fits, in the
# order given (test_t772_drive.py in its T772_CELLS mode; pass it and the two key frames with --with). All arms of a
# run share its node when the run names one (--node); <arm>/box names the node and job of every pass.
# Settings (submit.sh --env): T772_CELLS=<model>:<frames>:<arm>+<arm>...[,<cell>...] (model eros8 or eros4: only
# 10Eros-Max is staged on exabox; arms as in the driver's SOL table), T772_TASKS (t2v,fl2v), T772_SEEDS (0,1).
# Output: /data/smarton/fasth3/t772/out/<model>_f<frames>/<arm>/ in the layout of blx04's run772.sh (a later job or
# run resumes it: timed gens already in results.jsonl are skipped), copied into the run folder's out/ for
# `submit.sh fetch`.
# Exit: 0 every arm done; 75 progress kept and arms left (submit.sh --repeat runs it again); else failed.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[exa772] tree or weights not ready"; exit 3; }
CELLS=${T772_CELLS:?cells}; TASKS=${T772_TASKS:-t2v,fl2v}; SEEDS=${T772_SEEDS:-0,1}
R=$F/t772; MARK=done.${TASKS//,/+}.${SEEDS//,/+}
for f in test_t772_drive.py key_first.png key_last.png; do
  [ -r $FH_OUT/$f ] || { echo "[exa772] no $f in the run folder (submit with --with)"; exit 3; }; done
for cell in ${CELLS//,/ }; do case $cell in eros8:*:*|eros4:*:*) ;; *) echo "[exa772] $cell: only 10Eros-Max (eros8, eros4) is staged on exabox"; exit 3;; esac; done
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR $R/out; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_drive.py
cp $FH_OUT/test_t772_drive.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
kernels() { timeout 20 du -sm $TT_METAL_CACHE 2>/dev/null | awk '{s += $1} END {print s + 0}'; }  # kernel cache, M
timed() { cat $R/out/*/*/results.jsonl 2>/dev/null | grep -c '"kind": "timed"'; }
arms_left() {
  local cell model frames arms arm n=0
  for cell in ${CELLS//,/ }; do IFS=: read -r model frames arms <<<"$cell"
    for arm in ${arms//+/ }; do [ -e $R/out/${model}_f$frames/$arm/$MARK ] || n=$((n + 1)); done; done
  echo $n
}
[ "$(arms_left)" != 0 ] || { echo "[exa772] every arm is done already"; echo "T772_EXIT=0"; exit 0; }
n0=$(timed); k0=$(kernels); left=$((FH_DEADLINE - $(date +%s)))
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS  # the driver sets them per arm
export T772_CELLS=$CELLS T772_ROOT=$R/out T772_TASKS=$TASKS T772_SEEDS=$SEEDS T772_KEYS=$FH_OUT T772_DEADLINE=$((FH_DEADLINE - 90))
export T772_BOX="exabox:$(hostname -s) job=${SLURM_JOB_ID:-} aiclk=$(fh_aiclk)"
cd $FH_OUT || exit 3
echo "[exa772] cells=$CELLS tasks=$TASKS seeds=$SEEDS host=$(hostname -s) job=${SLURM_JOB_ID:-} commit=$(git -C $W rev-parse HEAD) $(date -u '+%F %T') UTC, $left s"
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T772|PYTHONPATH)' | sort
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t772 2>&1 | tee run.${SLURM_JOB_ID:-0}.log; prc=${PIPESTATUS[0]}
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.${SLURM_JOB_ID:-0}.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.${SLURM_JOB_ID:-0}.log && ok=1
for cell in ${CELLS//,/ }; do IFS=: read -r model frames arms <<<"$cell"
  for arm in ${arms//+/ }; do d=$R/out/${model}_f$frames/$arm; [ -d $d ] || continue
    mkdir -p $FH_OUT/out/${model}_f$frames/$arm; (cd $d && cp -p results.jsonl box done.* *.mp4 *.npy $FH_OUT/out/${model}_f$frames/$arm/ 2>/dev/null); done; done
n1=$(timed); k1=$(kernels); todo=$(arms_left)
echo "[exa772] pytest rc=$prc passed=$ok, timed gens $n0 -> $n1, kernel cache $k0 M -> $k1 M, arms left: $todo, aiclk=$(fh_aiclk)"
if [ $ok = 1 ] && [ "$todo" = 0 ]; then echo "T772_EXIT=0"; exit 0; fi
# a failed pytest after new gens is rerun too (the next job resumes after them); the line below keeps it visible
[ $ok = 1 ] || echo "T772_PYTEST_FAIL rc=$prc job=${SLURM_JOB_ID:-}: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.${SLURM_JOB_ID:-0}.log | cut -c1-200)"
if [ "$n1" -gt "$n0" ] || [ "$k1" -gt $((k0 + 10)) ]; then echo "[exa772] progress kept, arms left: run it again"; echo "T772_EXIT=75"; exit 75; fi
echo "[exa772] no progress in this job (no new timed gen, no new kernels): failed"; echo "T772_EXIT=6"; exit 6
