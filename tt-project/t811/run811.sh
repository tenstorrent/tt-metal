#!/bin/bash
# t811 blx04 broker job: the repo's H3 e2e test (test_t2va_e2e_wall, the 4x8 ring row, unmodified) with Sol off (the
# default) on the landing head of task 794's fix, then the same test on its base (origin/ltx-rt db64696263a9) and a
# byte compare of the two arms' files. 10Eros-Max as sulphur serves it: 6 s (158 frames), 1344x768, 9 steps, seed 0,
# 2 measured runs per arm, each arm its own model load.
# The test is picked with -k, not by id: the id starts with the arch the box reports (blackhole-4x8 on a device
# job, NOTSET-4x8 in a shell with no device), so a fixed id collects nothing on one of the two (jobs 819 and 827).
# Built tree (read only): worktrees/t764 (dd353bb06b04: ttnn and tt_metal equal db64696263a9).
# Python under test: worktrees/t811-land (tree ae2c5ed282a4: db64696263a9 plus task 794's two commits) and
# worktrees/t811-base (db64696263a9). Kernel cache: $R/jit, hard links of t794's and t764's.
# Disk is checked before the submit, not here. The job ends itself before 600 s; a resubmit after a preempt skips
# an arm that has its out/<arm>.ok. The base arm starts only if the time left covers it.
# Exit 0: head passed, and base (if it ran) passed with the same bytes. 8: the bytes differ. Anything else: failed,
# see out/run-<arm>.<n>.log.
set -o pipefail
R=/home/smarton/fasth3/data/t811; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764
WL=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t811-land
WB=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t811-base
LAND_TREE=ae2c5ed282a42c05d7fd770ecd8863d1a9e3f3b9; BASE=db64696263a9df4e32f72cee51e6ea8b4281a564
T0=$(date +%s); END=$((T0 + ${T811_BUDGET:-570}))
[ "$(git -C $WL rev-parse 'HEAD^{tree}')" = $LAND_TREE ] || { echo "[t811] $WL is not at tree $LAND_TREE"; exit 3; }
[ "$(git -C $WB rev-parse HEAD)" = $BASE ] || { echo "[t811] $WB is not at $BASE"; exit 3; }
for w in $WL $WB; do
  git -C $w diff --quiet HEAD -- models || { echo "[t811] $w/models differs from its HEAD"; exit 3; }
  git -C $w diff --quiet dd353bb06b04 HEAD -- ttnn tt_metal || { echo "[t811] $w: ttnn or tt_metal differ from the built tree"; exit 3; }
done
git -C $B diff --quiet dd353bb06b04 -- ttnn tt_metal || { echo "[t811] build tree $B differs from dd353bb06b04"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_E2E_PROMPT RUN_VBENCH H3_VAE_ASSEMBLE_BESIDE_DECODE
for v in $(env | grep -oE '^H3_SOL_[A-Z0-9_]*'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export H3_E2E_STEPS=9 H3_E2E_DURATION_S=6 H3_E2E_SEED=0 H3_E2E_RUNS=2 H3_E2E_INIT_WARMUP=0 H3_E2E_WARMUP_STEPS=0
CLIP=/home/smarton/.cache/clip
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE \
    $H3_TRANSFORMER_FILE.sha256ok $TT_METAL_CACHE $TT_DIT_CACHE_DIR $CLIP/ViT-B-32.pt; do
  [ -r $f ] || { echo "[t811] missing $f"; exit 3; }; done
OUT=$R/out; mkdir -p $OUT $R/tmp; cd $OUT || exit 3

arm() {  # <label> <worktree>: one pytest process, the e2e test at that worktree's Python
  local L=$1 W=$2 H=$OUT/home-$1 left prc LOG
  [ -e $OUT/$L.ok ] && { echo "[t811] $L: passed in an earlier job"; return 0; }
  LOG=$OUT/run-$L.$(ls $OUT/run-$L.*.log 2>/dev/null | wc -l).log
  rm -rf $H/h3_e2e_wall $OUT/rows-$L.jsonl; mkdir -p $H/.cache; ln -sfn $CLIP $H/.cache/clip
  export HOME=$H PYTHONPATH=$W:$B/ttnn:$B/tools H3_E2E_LABEL=$L H3_E2E_OUT=$OUT/rows-$L.jsonl
  left=$((END - $(date +%s)))
  echo "[t811] arm=$L host=$(hostname) commit=$(git -C $W rev-parse HEAD) built=dd353bb06b04 $(date -u '+%F %T') UTC, $left s" | tee $LOG
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|PYTHONPATH|HOME)' | sort >> $LOG
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) -k "test_t2va_e2e_wall and 4x8 and not line and not WH" \
    $W/models/tt_dit/tests/models/minimax_h3/test_e2e_wall_minimax_h3.py \
    2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
  grep -E 'H3_E2E \{' $LOG | sed 's/^.*H3_E2E //' | cut -c1-900
  echo "[t811] $L rc=$prc" | tee -a $LOG
  if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG && ! grep -qE "^=+ .*(failed|error|skipped)" $LOG; then
    (cd $H/h3_e2e_wall && md5sum run*/video.y4m run*/audio.wav) > $OUT/md5-$L.txt || return 6
    [ $L = head ] && mv "$(ls $H/h3_e2e_wall/run*/video.y4m | head -1)" $OUT/head-run0.y4m  # kept for the seam look
    rm -f $H/h3_e2e_wall/run*/video.y4m; touch $OUT/$L.ok; return 0
  fi
  return ${prc/#0/6}
}

t1=$(date +%s); arm head $WL; rc=$?; took=$(($(date +%s) - t1))
[ $rc = 0 ] || { echo "T811_EXIT=$rc (head arm)"; exit $rc; }
left=$((END - $(date +%s))); need=$(((took > 150 ? took : 150) + 40))
if [ ! -e $OUT/base.ok ] && [ $left -lt $need ]; then
  echo "[t811] base arm skipped: $left s left, it needs $need s"; echo "T811_EXIT=0"; exit 0
fi
# The base arm is the ltx-rt tip without the fix, assembling the clip after the decode (the path before #824).
export H3_VAE_ASSEMBLE_BESIDE_DECODE=0
arm base $WB; rc=$?
[ $rc = 0 ] || { echo "T811_EXIT=$rc (base arm)"; exit $rc; }
if cmp -s $OUT/md5-head.txt $OUT/md5-base.txt; then
  echo "[t811] head (defaults) and base (tip, clip assembled after decode) wrote the same bytes:"; cat $OUT/md5-head.txt; echo "T811_EXIT=0"; exit 0
fi
echo "[t811] head and base files differ:"; diff $OUT/md5-head.txt $OUT/md5-base.txt; echo "T811_EXIT=8"; exit 8
