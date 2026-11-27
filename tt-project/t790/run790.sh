#!/bin/bash
# t790 blx04 broker job: one H3 model at 4 forwards with dense attention, loaded once for every clip length of a
# comma list (test_t790_drive.py).
#   run790.sh <fasth3|fasth3sol|eros4> <frames[,frames]> [reps=5]
# fasth3sol: fasth3 with this tree's training-free Sol attention on every forward (H3_SOL_ATTN=1, tau 1.0): the
#         sparse step of the same tree and checkpoint (not the trained VSA mask, whose backend TT does not have).
# fasth3: FastVideo FastH3 Preview v1, the bundle's dense-datafree adapter on base H3, on the bundle's own rungs
#         (code: worktrees/t790 at COMMIT.t790). eros4: 10Eros-Max as sulphur serves it, on 5 grid points.
# Python comes from worktrees/t790; the binaries from a built tree whose ttnn and tt_metal equal the ltx-rt tip
# (worktrees/t764, else t772): no new build. Kernel cache: #772's (as #793 uses it).
# Converted weights: /home/smarton/fasth3/cache-t790/dit, links to #772's cache entries plus the adapter's merged
# transformer (about 64G), which the first fasth3 job writes from merge790.py's merged file ($K/merged, 62G, made on
# CPU: the base load and merge took 330 s of jobs 745 and 755, which then ran out of time inside the cache write);
# the merged file is deleted once that cache entry is there. It is outside ~/fasth3/data on purpose: that folder is
# at 690G and every other chain's job refuses to run above 700G. Delete the folder when this task's device work ends.
# Output: /home/smarton/fasth3/data/t790/out/<model>_f<frames>/ (results.jsonl, seed<k>.mp4, done.r<reps>) per length,
# logs in out/<model>_log/.
# A rerun resumes: timed reps already in results.jsonl are skipped.
# Ends itself before 600 s (T790_BUDGET 570). Exit 0: done; 7: out of time, progress kept; else failed.
set -o pipefail
MODEL=${1:?model}; FRAMES=${2:?frames}; REPS=${3:-5}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t790; C=/home/smarton/fasth3/data/t772; D=$P/t790
K=/home/smarton/fasth3/cache-t790; W=$P/worktrees/t790; TIP=f5a3c0431f34
T0=$(date +%s); END=$((T0 + ${T790_BUDGET:-570}))
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "$free" -ge 1000 ] || { echo "[t790] /home has ${free}G free"; exit 5; }
gb=$(timeout 60 du -sxBG $K 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 150 ] || { echo "[t790] $K ${gb}G"; exit 5; }
# the worktree must hold the model code this task measures (its notes may move HEAD)
want=$(cat $D/COMMIT.t790); have=$(git -C $W rev-parse HEAD) || { echo "[t790] no tree at $W"; exit 3; }
git -C $W diff --quiet $want -- models || { echo "[t790] models differ from $want (HEAD $have)"; exit 3; }
B=
for b in $P/worktrees/t764 $P/worktrees/t772; do
  if [ -r $b/ttnn/ttnn/_ttnn.so ] && [ -r $b/build_Release/lib/_ttnncpp.so ] && git -C $b diff --quiet $TIP -- ttnn tt_metal 2>/dev/null; then B=$b; break; fi
done
[ -n "$B" ] || { echo "[t790] no built tree with the tip's ttnn and tt_metal"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$K/dit MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
NEED="$MINIMAX_H3_MODEL_PATH/transformer $C/dit_cache/all/minimax-h3/text_encoder"
case $MODEL in
  eros4) export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
    export H3_TRANSFORMER_LAYOUT=comfy_pruned; NEED="$NEED $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok";;
  fasth3|fasth3sol) F=/home/smarton/models/fasth3-preview-v1-lora; NEED="$NEED $F/adapter_manifest.json $F/dense-datafree/adapter_model.safetensors";;
  *) echo "[t790] bad model $MODEL"; exit 3;; esac
[ $MODEL = fasth3sol ] && export H3_SOL_ATTN=1 H3_SOL_TAU=1.0
for f in $NEED; do [ -r $f ] || { echo "[t790] missing $f"; exit 3; }; done
mkdir -p $R/tmp $TT_METAL_CACHE $K/dit/minimax-h3
for e in $C/dit_cache/all/minimax-h3/*/; do
  n=$(basename $e); mkdir -p $K/dit/minimax-h3/$n
  for c in $e*; do [ -e $K/dit/minimax-h3/$n/$(basename $c) ] || ln -s "$(readlink -f $c)" $K/dit/minimax-h3/$n/$(basename $c); done
done
rm -rf $K/dit/minimax-h3/transformer_resident_adaln_adapter_model_*/.*.staging-*  # what a killed cold fill leaves
MG=$K/merged/fasth3_dense_datafree_merged.safetensors
filled() { ls -d $K/dit/minimax-h3/transformer_resident_adaln_adapter_model_*/TP4_* > /dev/null 2>&1; }
if [ ${MODEL%sol} = fasth3 ]; then
  if filled; then rm -f $MG $MG.sha256; elif [ -r $MG ]; then export T790_MERGED=$MG; fi
fi
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t790_drive.py
cp $D/test_t790_drive.py $DRV; trap 'rm -f $DRV' EXIT
OUT=$R/out/${MODEL}_log; mkdir -p $OUT/home; cd $OUT || exit 3
alldone() { local n; for n in ${FRAMES//,/ }; do [ -e $R/out/${MODEL}_f$n/done.r$REPS ] || return 1; done; }
gens() { local n; for n in ${FRAMES//,/ }; do cat $R/out/${MODEL}_f$n/results.jsonl 2>/dev/null; done | wc -l; }
alldone && { echo "[t790] $MODEL f$FRAMES: already done"; echo "T790_EXIT=0"; exit 0; }
left=$((END - $(date +%s))); A0=$(date +%s)
echo "[t790] model=$MODEL frames=$FRAMES reps=$REPS host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
( export HOME=$OUT/home T790_OUT=$R/out T790_MODEL=$MODEL T790_FRAMES=$FRAMES T790_REPS=$REPS T790_DEADLINE=$((END - 40))
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T790|PYTHONPATH)' | sort >> run.log
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t790 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
cat run.last.log >> run.log
echo "[t790] $MODEL f$FRAMES rc=$prc done=$(alldone && echo 1 || echo 0) gens=$(gens) run_s=$(($(date +%s) - A0))" | tee -a run.log
RC=0
if alldone && [ "$prc" = 0 ]; then :
elif [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log; then RC=7; echo "[t790] out of time, progress kept" | tee -a run.log
# a cold weight-cache fill or cold kernels end in pytest's timeout: what was written stays, a rerun goes on
elif [ $(($(date +%s) - A0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t790] timed out after a long run, caches kept" | tee -a run.log
else echo "[t790] $MODEL f$FRAMES did not pass" | tee -a run.log; RC=${prc/#0/6}; fi
# a fasth3 job that ran out of time must at least have written the merged transformer's cache, or a rerun repeats it
if [ $RC = 7 ] && [ ${MODEL%sol} = fasth3 ] && ! filled; then
  RC=8; echo "[t790] the merged transformer's cache was not written within one job: no rerun" | tee -a run.log; fi
echo "T790_EXIT=$RC"; exit $RC
