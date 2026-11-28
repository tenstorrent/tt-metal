#!/bin/bash
# t923 blx04 broker job (from t916's run916.sh and t790's run790.sh): one model load of FastH3 Preview v1 (base
# MiniMax-H3 with the bundle's dense-datafree adapter merged, the bundle's own 4 rungs, shifts 12 and 3), 243 frames
# at 1344x768, one ring attention matmul fidelity per process: dense and NVIDIA's Sol policy as blocks, the text job
# and the first-frame image job (drive_t923.py; the Sol arm switches per request).
#   run923.sh <fill|hifi|lofi> [seeds=0,1,2,3,4]
# fill: only builds the pipeline, which writes the adapter's merged transformer (about 64 G) into the device weight
#   cache from merge923.py's merged file (base load plus merge do not fit a job beside the cache write: #790's jobs
#   745 and 755); the merged file is deleted once the entry is there. hifi: the default fidelity (HiFi2); lofi:
#   MINIMAX_H3_SDPA_MM_FIDELITY=LoFi (Sol blocks only).
# Python: the tree snapshot /home/smarton/fasth3/data/t923/tree (git archive of the commit in its COMMIT file:
# ltx-rt 006e48b30d3 plus #821's Sol schedule, as #916 measures); binaries: #772's built tree, whose ttnn and
# tt_metal equal that commit: no new build. Kernel cache: #772's. Converted weights:
# /home/smarton/fasth3/cache-t923/dit_cache (links to #772's entries plus the merged transformer's own).
# Output: /home/smarton/fasth3/data/t923/out/<arm>/; job logs in its batch/.
# Ends itself before 600 s (T923_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (clips may be left: the chain reads the done marker and submits it again); else failed.
set -o pipefail
ARM=${1:?arm}; SEEDS=${2:-0,1,2,3,4}
case $ARM in fill|hifi|lofi) ;; *) echo "[t923] bad arm $ARM"; exit 3;; esac
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t923; C=/home/smarton/fasth3/data/t772; D=$P/t923
K=/home/smarton/fasth3/cache-t923; W=$R/tree; B=$P/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T923_BUDGET:-570}))
want=$(cat $W/COMMIT) || { echo "[t923] no tree snapshot at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t923] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_LOWRES_STEPS \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT T923_MERGED
[ $ARM != lofi ] || export MINIMAX_H3_SDPA_MM_FIDELITY=LoFi
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$K/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$K/dit_cache/minimax-h3
export T923_LORA=/home/smarton/models/fasth3-preview-v1-lora/dense-datafree/adapter_model.safetensors
MG=$K/merged/fasth3_dense_datafree_merged.safetensors
filled() { ls $E/transformer_resident_adaln_adapter_model_*/TP4_*/cache_dict.json > /dev/null 2>&1; }
NEED="$T923_LORA ${T923_LORA%/*/*}/adapter_manifest.json $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so"
NEED="$NEED $MINIMAX_H3_MODEL_PATH/transformer $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower"
NEED="$NEED $R/keys/key_first.png $D/drive_t923.py $D/fasth3_ab.py"
for f in $NEED; do [ -r $f ] || { echo "[t923] missing $f"; exit 3; }; done
O=$R/out/$ARM
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
[ ! -e $O/done ] || { echo "[t923] $ARM is done already"; echo "T923_EXIT=0"; exit 0; }
if filled; then
  rm -f $MG $MG.sha256
  [ $ARM != fill ] || { mkdir -p $O; echo "the cache entry was there" > $O/done; echo "T923_EXIT=0"; exit 0; }
elif [ $ARM = fill ] && [ -r $MG ] && [ -r $MG.sha256 ]; then
  rm -rf $E/transformer_resident_adaln_adapter_model_*/.*.staging-*  # what a killed fill leaves
  export T923_MERGED=$MG
else echo "[t923] $ARM: no merged transformer in the weight cache$([ $ARM = fill ] && echo ' and no merged file')"; exit 3; fi
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T923_ARM=$ARM T923_ROOT=$O T923_SEEDS=$SEEDS T923_KEYS=$R/keys
export T923_DIR=$D T923_DEADLINE=$((END - 40)) T923_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t923_$ARM.py
cp $D/drive_t923.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t923] arm=$ARM seeds=$SEEDS job=$T923_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T923|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t923 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
if [ $ARM = fill ]; then
  if filled; then echo "$(date -u '+%F %T') UTC" > $O/done; rm -f $MG $MG.sha256; else ok=0; fi
  echo "[t923] fill rc=$prc filled=$(filled && echo yes || echo no) run_s=$(($(date +%s) - T0))" | tee -a run.log
fi
g1=$(gens)
echo "[t923] $ARM rc=$prc passed=$ok gens $g0 -> $g1 done=$([ -e $O/done ] && echo yes || echo no)" | tee -a run.log
# a passed pytest with clips left is a clean end (out of time): the chain reads the done marker and submits again
if [ $ok = 1 ]; then echo "T923_EXIT=0"; exit 0; fi
echo "T923_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T923_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
