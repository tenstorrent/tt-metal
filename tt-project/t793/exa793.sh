#!/bin/bash
# exa793.sh: t793 exabox device job script for tt-project/exabox/submit.sh (runs on the node inside fh-job.sbatch).
# Scoreboard cells of 10Eros-Max at 4 forwards, batched: one model load per job runs every cell that fits, both arms
# of a cell interleaved in the same process (test_t793_alt.py; pass it and the two key frames with --with).
# Settings (submit.sh --env): T793_CELLS=<frames>:<task>[:<arm>+<arm>],... (arms dense, sol, solall; default
# dense+sol), T793_MODEL (eros4; only 10Eros-Max is staged on exabox), T793_CYCLES (3).
# Output: /data/smarton/fasth3/t793/out/<model>_f<frames>_<task>/<arm>+<arm>/ (results.jsonl, done, one mp4), copied
# into the run folder's out/ for `submit.sh fetch`. A cell with a `done` file is skipped by a later job.
# Exit: 0 every cell done; 75 progress kept and cells left (submit.sh --repeat runs it again); else failed.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[exa793] tree or weights not ready"; exit 3; }
CELLS=${T793_CELLS:?cells}; MODEL=${T793_MODEL:-eros4}; CYCLES=${T793_CYCLES:-3}
R=$F/t793
case $MODEL in eros4|eros8) ;; *) echo "[exa793] $MODEL: only 10Eros-Max (eros4, eros8) is staged on exabox"; exit 3;; esac
for f in test_t793_alt.py key_first.png key_last.png; do
  [ -r $FH_OUT/$f ] || { echo "[exa793] no $f in the run folder (submit with --with)"; exit 3; }; done
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR $R/out; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_alt.py
cp $FH_OUT/test_t793_alt.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
kernels() { timeout 20 du -sm $TT_METAL_CACHE 2>/dev/null | awk '{s += $1} END {print s + 0}'; }  # kernel cache, M
cell_dir() { local frames task arms; IFS=: read -r frames task arms <<<"$1"; echo $R/out/${MODEL}_f${frames}_$task/${arms:-dense+sol}; }
cells_left() { local c n=0; for c in ${CELLS//,/ }; do [ -e $(cell_dir $c)/done ] || n=$((n + 1)); done; echo $n; }
[ "$(cells_left)" != 0 ] || { echo "[exa793] every cell is done already"; echo "T793_EXIT=0"; exit 0; }
c0=$(cells_left); k0=$(kernels); left=$((FH_DEADLINE - $(date +%s)))
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS  # the driver sets them per arm
export T793_CELLS=$CELLS T793_MODEL=$MODEL T793_CYCLES=$CYCLES T793_ROOT=$R/out T793_KEYS=$FH_OUT T793_DEADLINE=$((FH_DEADLINE - 90))
export T793_BOX="exabox:$(hostname -s) job=${SLURM_JOB_ID:-} aiclk=$(fh_aiclk)"
cd $FH_OUT || exit 3
LOG=run.${SLURM_JOB_ID:-0}.log
echo "[exa793] model=$MODEL cells=$CELLS cycles=$CYCLES host=$(hostname -s) job=${SLURM_JOB_ID:-} commit=$(git -C $W rev-parse HEAD) $(date -u '+%F %T') UTC, $left s"
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T793|PYTHONPATH)' | sort
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t793_alt 2>&1 | tee $LOG; prc=${PIPESTATUS[0]}
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG && ! grep -qE "^=+ .*(failed|error|skipped)" $LOG && ok=1
for c in ${CELLS//,/ }; do d=$(cell_dir $c); [ -d $d ] || continue
  o=$FH_OUT/out/$(basename $(dirname $d))/$(basename $d); mkdir -p $o; (cd $d && cp -p results.jsonl done *.mp4 $o/ 2>/dev/null); done
c1=$(cells_left); k1=$(kernels)
echo "[exa793] pytest rc=$prc passed=$ok, cells left $c0 -> $c1, kernel cache $k0 M -> $k1 M, aiclk=$(fh_aiclk)"
if [ "$c1" = 0 ]; then echo "T793_EXIT=0"; exit 0; fi
# a failed pytest after a finished cell is rerun too (the next job starts at the next cell); this line keeps it visible
[ $ok = 1 ] || echo "T793_PYTEST_FAIL rc=$prc job=${SLURM_JOB_ID:-}: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' $LOG | cut -c1-200)"
if [ "$c1" -lt "$c0" ] || [ "$k1" -gt $((k0 + 10)) ]; then echo "[exa793] progress kept, cells left: run it again"; echo "T793_EXIT=75"; exit 75; fi
echo "[exa793] no progress in this job (no cell finished, no new kernels): failed"; echo "T793_EXIT=6"; exit 6
