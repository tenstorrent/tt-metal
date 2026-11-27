#!/bin/bash
# exa-start.sh: exabox device job of task #847 for tt-project/exabox/submit.sh (runs on the node inside
# fh-job.sbatch): the stage-start experiment of test_t847_start.py (follow-up of #789: where the 0.2-1.5 s at every
# stage start goes when gens alternate arms). Pattern of tt-project/t789/h3-789.sh, one pytest, no resume.
# Submit with --with tt-project/t847/test_t847_start.py. Settings (submit.sh --env K=V): T847_FRAMES (158 = 6 s),
# T847_ARM (dense | sol: H3_SOL_ATTN=1 at full resolution).
# Results: <run folder>/start/results.jsonl (one line per gen) and start/done when every phase ran; the clips the
# export phases write are deleted. Exit 0: every phase ran; 6: not all (the lines so far are kept).
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[t847] tree or weights not ready"; exit 3; }
unset MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE H3_SOL_ATTN
export T847_FRAMES=${T847_FRAMES:-158} T847_ARM=${T847_ARM:-dense}
case $T847_ARM in dense) ;; sol) export H3_SOL_ATTN=1;; *) echo "[t847] T847_ARM is dense or sol"; exit 3;; esac
OUT=$FH_OUT/start; mkdir -p $OUT $FH_OUT/home
export T847_OUT=$OUT T847_DEADLINE=$((FH_DEADLINE - 75))
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $TMPDIR; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_start.py
[ -r $FH_OUT/test_t847_start.py ] || { echo "[t847] no test_t847_start.py in the run folder (submit with --with)"; exit 3; }
cp $FH_OUT/test_t847_start.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR $OUT/clips' EXIT
cd $FH_OUT || exit 3
LOG=$OUT/run.log; rm -f $OUT/done; left=$((FH_DEADLINE - $(date +%s)))
echo "[t847] start f$T847_FRAMES $T847_ARM host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T847|PYTHONPATH)' | sort >> $LOG
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t847_start 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
echo "[t847] start pytest rc=$prc gens $(cat $OUT/results.jsonl 2>/dev/null | wc -l) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC" | tee -a $LOG
grep -E 't847 (out of time|done)' $LOG | sed 's/^.*| *//' | tail -3
if [ -e $OUT/done ] && [ "$prc" = 0 ]; then echo "T847_EXIT=0"; exit 0; fi
echo "T847_EXIT=6"; exit 6
