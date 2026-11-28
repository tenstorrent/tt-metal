#!/bin/bash
# exa871clip.sh: t871's exabox clip job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch): one 10 s
# 10Eros-Max clip (243 frames, 1344x768, 9 steps, seed 0) with Sol on (H3_SOL_ATTN=1), before and after t871's two
# sparse ring commits, on one node, one process per block (tt-project/exabox/jobs/test_fh_batch.py, arm sol).
# Trees: FH_TREE_DIR = t871 (the landing head), FH_TREE2_DIR = t764tip (f5a3c0431f34: the C++ and kernels of
# ltx-rt's tip 98bac7b10f3; only Python under models/tt_dit differs between the two).
#   before = tree 2's build, ttnn and kernels, with tree 1's models/ (t871 changes nothing under models/, so that
#            is the tip's Python); kernel cache: the node's shared one for tree 2's build key.
#   after  = tree 1 all through; kernel cache on the node's own disk (/data is short of inodes), kept over exit 75.
# Phases (markers in the run folder):
#   warm   one process per arm, one cold generation and one clip each: compiles the after arm's kernels (about
#          1200, cold) and checks the before arm's cache is warm for this shape. Its rows are not timing rows.
#   timed  blocks before, after, before2 in timed.j<job>/<block>: model load, one untimed generation, then
#          T871_REPS timed ones (batch-rows.jsonl) and the clip (mp4/). All three run in one job or none counts.
# Exit 75 = phases left (submit.sh --repeat runs it again on the same node); 0 = timed done; 1 = a phase failed twice.
# --with tt-project/exabox/jobs/test_fh_batch.py; --tree2 <the t764tip worktree>.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W1=$FH_TREE_DIR; W2=$FH_TREE2_DIR; J=${SLURM_JOB_ID:-$$}; REPS=${T871_REPS:-4}; JOB_DEADLINE=$FH_DEADLINE; RUN=$FH_OUT
[ -n "$W2" ] || { echo "[t871clip] no second tree"; exit 3; }
[ -r $RUN/test_fh_batch.py ] || { echo "[t871clip] no test_fh_batch.py in the run folder"; exit 3; }
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $RUN/home $TMPDIR; export TMPDIR HOME=$RUN/home
L=/tmp/fh-$USER-$(basename $RUN); mkdir -p $L || exit 3
DRV=$W1/models/tt_dit/tests/models/minimax_h3/test_fh${J}_drive.py
cp $RUN/test_fh_batch.py $DRV || exit 3
trap 'rc=$?; rm -f $DRV; rm -rf "${TMPDIR:?}"; [ $rc = 75 ] || rm -rf "${L:?}"' EXIT
trap 'exit 143' TERM INT
cd $RUN || exit 3
left() { echo $((JOB_DEADLINE - $(date +%s))); }
log() { echo "[t871clip] $*" | tee -a $RUN/exa871clip.log; }

block() {  # block <folder> <before|after> <reps>: one process; 0 = every row of the block is in
  local d=$1 a=$2 reps=$3 lf prc n
  mkdir -p $d
  log "block $d arm=$a reps=$reps left=$(left) s aiclk=$(fh_aiclk)"
  (
    if [ $a = before ]; then
      export FH_SHARE_KERNELS=1; fh_h3_env $W2 || exit 3
      export PYTHONPATH=$W1:$W2/ttnn:$W2/tools; T=$W2
    else
      unset FH_SHARE_KERNELS; fh_h3_env $W1 || exit 3
      export TT_METAL_CACHE=$L/jit-after; mkdir -p $TT_METAL_CACHE; T=$W1
    fi
    export FH_OUT=$RUN/$d FH_DEADLINE=$JOB_DEADLINE FH_BATCH_ARMS=sol FH_BATCH_SEEDS=0 FH_BATCH_REPS=$reps \
      FH_BATCH_FRAMES=243 FH_BATCH_STEPS=9 FH_BATCH_CLIPS=1
    cd $FH_OUT || exit 3
    env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|FH_BATCH|FH_SHARE|PYTHONPATH|LD_LIBRARY)' | sort > env.txt
    # the arm really is what its name says: ttnn (and through it the libraries) from tree T, models/ from tree 1
    python - $T $W1 <<'EOF' 2>&1 | tee -a h3.log || exit 3
import importlib.util, os, sys
import ttnn
t, w1 = (os.path.realpath(p) for p in sys.argv[1:3])
tt = os.path.realpath(ttnn.__file__)
mm = os.path.realpath(importlib.util.find_spec("models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3").origin)
print(f"[t871clip] preflight ttnn={tt} models={mm}")
sys.exit(0 if tt.startswith(t + "/") and mm.startswith(w1 + "/") else 3)
EOF
    lf=$(( JOB_DEADLINE - $(date +%s) ))
    # pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
    timeout --foreground -k 10 $((lf - 25)) python -u -m pytest -c $W1/pytest.ini --rootdir=$W1 -sv -p no:cacheprovider \
      --timeout=$((lf - 60)) "$DRV" -k test_fh_batch 2>&1 | tee -a h3.log
    exit ${PIPESTATUS[0]}
  ); prc=$?
  n=$(grep -c . $d/batch-rows.jsonl 2>/dev/null)
  log "block $d arm=$a pytest rc=$prc rows=${n:-0}/$reps aiclk=$(fh_aiclk) $(md5sum $d/mp4/*.mp4 2>/dev/null | tr '\n' ' ')"
  grep -oE 'fh-batch (model load|cold generation|row|plan|out of time).*' $d/h3.log | cut -c1-600 | tail -8 >> $RUN/exa871clip.log
  [ "$prc" = 0 ] && [ "${n:-0}" -ge "$reps" ]
}

phase() {  # phase <name> <command...>: 0 done, 75 later, 1 failed twice
  local p=$1 rc; shift
  [ ! -e done.$p ] || return 0
  "$@"; rc=$?
  if [ $rc = 0 ]; then echo j$J > done.$p; log "phase $p done"; return 0; fi
  [ $rc != 75 ] && [ "$(left)" -ge 90 ] || { log "phase $p out of time (rc $rc)"; return 75; }
  echo "rc=$rc job=$J" >> try.$p
  [ "$(grep -c . try.$p)" -lt 2 ] || { mv try.$p fail.$p; log "phase $p FAILED twice (rc $rc)"; return 1; }
  log "phase $p failed rc=$rc: one more try"; return 75
}

timed() {  # the blocks in this job's own folder; sized by the warm phase's kernel-warm first generation
  local d=timed.j$J c per need b blocks="before after before2"
  c=$(grep -oE 'fh-batch cold generation arm=sol [0-9]+' warm/before/h3.log 2>/dev/null | tail -1 | awk '{print $NF}')
  per=$(( ${c:-260} + 70 + REPS * 16 )); need=$(( 3 * per + 30 ))
  [ $need -le 1650 ] || { blocks="before after"; need=$(( 2 * per + 30 )); log "three blocks do not fit one job: before and after only"; }
  [ "$(left)" -ge $need ] || { log "timed needs $need s, $(left) s left: the next job"; return 75; }
  for b in $blocks; do block $d/$b ${b%2} $REPS || return 1; done
  echo "$d $blocks" > timed.dir
}

log "job $J host=$(hostname -s) tree1=$(basename $W1) tree2=$(basename $W2) reps=$REPS aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $(left) s"
rc=0
phase warm.after block warm/after after 1 || rc=$?
# the after arm's kernels come first: a job that ran out of time on them goes on in the next job
if [ $rc = 0 ]; then
  if [ "$(left)" -ge 420 ]; then phase warm.before block warm/before before 1 || rc=$?; else rc=75; fi
fi
[ $rc != 0 ] || phase timed timed || rc=$?
log "job $J ends rc=$rc: done [$(ls done.* 2>/dev/null | tr '\n' ' ')] failed [$(ls fail.* 2>/dev/null | tr '\n' ' ')] aiclk=$(fh_aiclk)"
echo "T871CLIP_EXIT=$rc"; exit $rc
