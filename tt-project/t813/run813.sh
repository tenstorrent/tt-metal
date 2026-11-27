#!/bin/bash
# t813 blx04 broker job (review of #792, coordinator steer 3077.3): the ONE two-arm whole-clip job, test_t813_ab.py.
#   run813.sh <commit>
# Code under test: <commit>, unpacked once to $R/snap/<sha> (conftest.py, pytest.ini, models/tt_dit). C++ and the rest
# of the Python tree are #764's build (worktrees/t764 at dd353bb06b04: the same C++ as ltx-rt f5a3c0431f34), the build
# and kernel cache #792's whole-clip job 800 ran on (/home/smarton/fasth3/data/t792/jit, warm for this model and size).
# Output: $R/out/ab/ (results.jsonl, summary.json, run.log, done). A rerun after a preempt starts the A/B over (one
# model load holds both arms) and keeps the cut-off rows as results.try<N>.jsonl.
# Ends itself before 600 s (budget 570). Exit 0: done; 7: out of time or preempted before two pairs; else failed.
set -o pipefail
SHA=${1:?commit}
R=/home/smarton/fasth3/data/t813; D=/home/smarton/fasth3/tt-metal/tt-project/t813
B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764; G=/home/smarton/fasth3/tt-metal
T0=$(date +%s); END=$((T0 + 570))
git -C $B diff --quiet dd353bb06b04 -- models ttnn tt_metal || { echo "[t813] build tree $B differs from dd353bb06b04"; exit 3; }
S=$R/snap/$SHA
if [ ! -e $S/.ok ]; then
  rm -rf $S; mkdir -p $S && git -C $G archive $SHA conftest.py pytest.ini models/tt_dit | tar -x -C $S && touch $S/.ok || { echo "[t813] no snapshot of $SHA"; exit 3; }
fi
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$S:$B:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=/home/smarton/fasth3/data/t792/jit MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros  # #764's and #792's runs on this build loaded from it
unset H3_VAE_TILE_OVERLAP H3_VAE_ASSEMBLE_BESIDE_DECODE
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/vae/config.json $H3_TRANSFORMER_FILE $TT_DIT_CACHE_DIR $TT_METAL_CACHE; do
  [ -r $f ] || { echo "[t813] missing $f"; exit 3; }; done
mkdir -p $R/tmp
T=$S/models/tt_dit/tests/models/minimax_h3
cp $D/test_t813_ab.py $T/test_t813_ab.py
OUT=$R/out/ab; mkdir -p $OUT/home; cd $OUT || exit 3
[ -e done ] && { echo "[t813] already done"; echo "T813_EXIT=0"; exit 0; }
[ -s results.jsonl ] && mv results.jsonl results.try$(ls results.try*.jsonl 2>/dev/null | wc -l).jsonl
rm -f summary.json done.ab
left=$((END - $(date +%s))); A0=$(date +%s)
echo "[t813] ab host=$(hostname) code=$SHA build=$(git -C $B rev-parse HEAD) $(date -u '+%F %T') UTC" | tee -a run.log
( export HOME=$OUT/home T813_OUT=$OUT T813_DEADLINE=$((END - 75))
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|T813|LTX_|PYTHONPATH)' | sort >> run.log
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
    --timeout=$((left - 15)) $T/test_t813_ab.py -k test_t813_ab 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
cat run.last.log >> run.log
RC=6
if [ "$prc" = 0 ] && [ -e done.ab ]; then touch done; RC=0; elif [ "$prc" = 0 ]; then RC=7; fi
echo "[t813] ab rc=$prc exit=$RC rows=$(cat results.jsonl 2>/dev/null | wc -l) s=$(($(date +%s) - A0))" | tee -a run.log
echo "T813_EXIT=$RC"; exit $RC
