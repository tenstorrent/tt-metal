#!/bin/bash
# t939 re-check of the fixed head b87c0f5f5f0 (kept host tensors dropped at each decode's end; the head before it aborted at the mesh close, rc 134): as run939.sh, output in out/fix<seconds>. run939b.sh <seconds: 6 or 10>. 10Eros-Max as served (beta7, t648's converted cache), one
# clip length, two processes on the snapshot prep903.sh made of the task head (test_t903_drive.py): first one whose
# clips read back with the kept host tensors (new; its first decode is the "after" of the first-decode cell), then
# one that reads back as the base does (old: the "before", run second so the base has the warmer file cache) and
# then decodes the same latents in blocks old/new. Output: /home/smarton/fasth3/data/t903/out/len<seconds>
# (results.jsonl, run.log, new.ok, old.ok, done). A rerun resumes: a process that passed is skipped.
# Ends itself before 600 s. Exit 0: both processes passed; 7: out of time, progress kept; else failed.
set -o pipefail
SEC=${1:?seconds}
R=/home/smarton/fasth3/data/t903; D=/home/smarton/fasth3/tt-metal/tt-project/t903
W=$R/tree; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764
HEAD_SHA=b87c0f5f5f0ead917df152d9520ddd48d527e14f
T0=$(date +%s); END=$((T0 + 570))
[ "$(cat $W/COMMIT 2>/dev/null)" = $HEAD_SHA ] || { echo "[t903] $W is not a snapshot of $HEAD_SHA"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t903_drive.py
cmp -s $D/test_t903_drive.py $DRV || { echo "[t903] driver in the snapshot is stale: run prep939b.sh"; exit 3; }
git -C $B diff --quiet dd353bb06b04 -- ttnn tt_metal || { echo "[t903] built tree $B differs from dd353bb06b04"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok; do
  [ -r $f ] || { echo "[t903] missing $f"; exit 3; }; done
OUT=$R/out/fix$SEC
mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
[ -e done ] && { echo "[t903] $SEC s already passed"; echo "T903_EXIT=0"; exit 0; }
echo "[t903] host=$(hostname) head=$HEAD_SHA seconds=$SEC $(date -u '+%F %T') UTC" | tee -a run.log
RC=0
for first in new old; do
  [ -e $first.ok ] && continue
  left=$((END - $(date +%s)))
  # a process needs its model load, two clips and its decodes: about 110 s (new) to 200 s (old) at 10 s
  [ $left -ge $([ $first = new ] && echo 170 || echo 260) ] || { echo "[t903] $left s left: not enough for $first" | tee -a run.log; RC=7; break; }
  plan=new:time:3
  [ $first = new ] || plan=old:time:4,new:time:4,old:time:3,new:time:3,old:trace:2,new:trace:2,old:sync:2,new:sync:2
  ( export HOME=$OUT/home T903_OUT=$OUT T903_SECONDS=$SEC T903_FIRST=$first T903_PLAN=$plan T903_JOB=$T0
    env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T903|PYTHONPATH)' | sort >> run.log
    timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
      --timeout=$((left - 15)) "$DRV" -k test_t903 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
  cat run.last.log >> run.log
  echo "[t903] first=$first rc=$prc ok=$([ -e $first.ok ] && echo 1 || echo 0) lines=$(cat results.jsonl 2>/dev/null | wc -l) job_s=$(($(date +%s) - T0))" | tee -a run.log
  [ -e $first.ok ] && continue
  # a slow first run on cold kernel caches, or a preempt, ends in a timeout or a kill: caches stay, a rerun goes on
  if [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; then RC=7; break; fi
  RC=6  # this process failed; the other one still runs
done
[ -e new.ok ] && [ -e old.ok ] && { date -u '+%F %T UTC' > done; RC=0; }
echo "T903_EXIT=$RC"; exit $RC
