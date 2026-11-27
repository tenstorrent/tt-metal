#!/bin/bash
# h3-789.sh: t789's exabox device job script for tt-project/exabox/submit.sh (runs on the node inside
# fh-job.sbatch; pass the driver with --with tt-project/t789/test_t789_drive.py). 10Eros-Max as sulphur serves
# it, one clip length per job, the model loaded once, every low-res step count k and the default alternating
# gen by gen in that one process (the A/B shares the node and the job).
# Settings (submit.sh --env K=V): T789_FRAMES (158 = 6 s, 243 = 10 s), T789_ARM (dense | sol: H3_SOL_ATTN=1 at
# full resolution, the low-res stage is always dense), T789_FORWARDS ("8" or "8,4"), T789_KS ("0,1,2"),
# T789_SEEDS (5), T789_REPS (1).
# Results live in $F/t789/f<frames>_<arm> (kept across jobs and runs, so a later run resumes) and are hard-linked
# into the run folder's out/ for `submit.sh fetch`. Exit 0: every cell timed; 75: out of time with progress kept
# (new gens, or new kernels in the tree's kernel cache): submit.sh --repeat runs it again; anything else: failed.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[t789] tree or weights not ready"; exit 3; }
unset MINIMAX_H3_LOWRES_STEPS
export T789_FRAMES=${T789_FRAMES:-158} T789_ARM=${T789_ARM:-dense} T789_FORWARDS=${T789_FORWARDS:-8}
export T789_KS=${T789_KS:-0,1,2} T789_SEEDS=${T789_SEEDS:-5} T789_REPS=${T789_REPS:-1}
case $T789_ARM in dense) ;; sol) export H3_SOL_ATTN=1;; *) echo "[t789] T789_ARM is dense or sol"; exit 3;; esac
PH=f${T789_FRAMES}_$T789_ARM; STORE=$F/t789/$PH; mkdir -p $STORE $FH_OUT/out/$PH $FH_OUT/home
export T789_OUT=$STORE T789_DEADLINE=$((FH_DEADLINE - 75))
use=$(df --output=pcent $F | tail -1 | tr -dc 0-9)
[ "${use:-0}" -le 97 ] || { echo "[t789] the data disk is $use% full: not writing clips"; exit 5; }
mb=$(timeout 60 du -sm $F/t789 | cut -f1)
[ "${mb:-0}" -le 30000 ] || { echo "[t789] $F/t789 holds $mb M: clean it first"; exit 5; }
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $TMPDIR; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_drive.py
[ -r $FH_OUT/test_t789_drive.py ] || { echo "[t789] no test_t789_drive.py in the run folder (submit with --with)"; exit 3; }
cp $FH_OUT/test_t789_drive.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
cd $FH_OUT || exit 3
LOG=h3-${SLURM_JOB_ID:-$$}.log; rm -f $STORE/done; : > $STORE/.t0
lines() { cat $STORE/results.jsonl 2>/dev/null | wc -l; }
n0=$(lines); left=$((FH_DEADLINE - $(date +%s)))
echo "[t789] $PH forwards=$T789_FORWARDS ks=$T789_KS seeds=$T789_SEEDS reps=$T789_REPS host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s, $n0 gens so far" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T789|PYTHONPATH)' | sort >> $LOG
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t789 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
n1=$(lines)
for f in $STORE/*; do [ -f "$f" ] && ln -f "$f" $FH_OUT/out/$PH/; done
echo "[t789] $PH pytest rc=$prc gens $n0 -> $n1 aiclk=$(fh_aiclk)" | tee -a $LOG
grep -E 't789 (out of time|done)' $LOG | sed 's/^.*| *//' | tail -3
if [ -e $STORE/done ] && [ "$prc" = 0 ]; then echo "T789_EXIT=0"; exit 0; fi
rc=${prc/#0/6}
if grep -qE 'WARNING .*t789 out of time' $LOG; then rc=75
elif [ "$(date +%s)" -ge $((FH_DEADLINE - 90)) ]; then
  if [ "$n1" -gt "$n0" ] || [ -n "$(timeout 8 find $TT_METAL_CACHE -newer $STORE/.t0 -type f -print -quit 2>/dev/null)" ]; then rc=75; fi
fi
echo "[t789] not done (pytest rc $prc)$([ $rc = 75 ] && echo ': out of time with progress kept, run it again')" | tee -a $LOG
echo "T789_EXIT=$rc"; exit $rc
