#!/bin/bash
# t1046 blx04 broker job (t927's run927.sh plus a cases folder and the pipeline's own warm-up): one model load of base MiniMax H3 as sulphur
# serves it on 4x8 (50 steps, bucketed: MINIMAX_H3_DYNAMIC_LENGTH=0, untraced, dense ladder), then each pair of
# <pairs> once per arm, back to back (drive1046.py), mp4 saved.
#   run1046.sh <tree sha12> <name> <frames> <pairs> <arms> [<cases folder> [<warm-up rungs, joined by `,`>]]
# <pairs>: mode:case:seed,... (mode t2v, i2v = a start frame, or fl2v; cases of the folder's cases.json, t769's by default). <arms>: joined by `:`, each `off`
# (MINIMAX_H3_STEP_CACHE=0), `on` (=0.06276), `default` (the variable unset) or a MINIMAX_H3_STEP_CACHE value.
# Python: the tree snapshot /home/smarton/fasth3/data/t927/tree-<sha12> (t927/prep927.sh); binaries: #889's built tree,
# whose ttnn and tt_metal equal that commit: no new build. Kernel cache: our own copy of task 959's. Converted weights: our own folder
# per component, each variant a link to #772's entry (a cache hit only reads).
# <warm-up rungs>: the first job of an out folder runs the pipeline's own warm-up on these denoise rungs before its
# clips (drive1046.py `_warmup`; record gen_warmup.json).
# Output: /home/smarton/fasth3/data/t927/out_<name>_f<frames>/ (gen_<tag>.json, <tag>.mp4, run.log, `complete`).
# Ends itself before 600 s (T1046_BUDGET 570); resumes from its out folder. Disk is checked by device-lint before
# the submit, not here (#804).
# Exit 0: pytest passed (clips may be left: the chain reads `complete` and submits it again); else failed.
set -o pipefail
SNAP=${1:?tree sha12}; NAME=${2:?name}; FRAMES=${3:?frames}; PAIRS=${4:?pairs}; ARMS=${5:?arms}
CASES=${6:-/home/smarton/fasth3/data/t769/cases}; WARM=${7:-}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t927; C=/home/smarton/fasth3/data/t772; D=$P/t1046
W=$R/tree-$SNAP; B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
T0=$(date +%s); END=$((T0 + ${T1046_BUDGET:-570}))
A='(off|on|default|[0-9.e+-]+(,[0-9-]+){0,2})'; [[ $ARMS =~ ^$A(:$A)*$ ]] || { echo "[t1046] bad arms $ARMS"; exit 3; }
want=$(cat $W/COMMIT) || { echo "[t1046] no tree snapshot at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t1046] ttnn or tt_metal in $B differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "[t1046] the build ($BUILD) differs from $want in host code"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0
export TT_DIT_CACHE_DIR=$R/dit_cache/all MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
for f in $MINIMAX_H3_MODEL_PATH/transformer $CASES/cases.json $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so \
  $D/drive1046.py $D/fasth3_ab.py $TT_METAL_CACHE; do [ -r $f ] || { echo "[t1046] missing $f"; exit 3; }; done
X=$C/dit_cache/all/minimax-h3; Y=$TT_DIT_CACHE_DIR/minimax-h3
for c in text_encoder transformer_resident_adaln vae_decoder_t7_h16_w16_pxdenorm \
  vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower; do
  mkdir -p $Y/$c
  for v in $Y/$c/*; do [ ! -L "$v" ] || [ -e "$v" ] || rm -f "$v"; done  # a link whose target was cleaned up
  for v in $X/$c/*; do [ -d "$v" ] || continue; n=$(basename "$v"); [ -e $Y/$c/$n ] || ln -s "$(readlink -f "$v")" $Y/$c/$n; done
done
[ -r $Y/transformer_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/audio_proj_in.bias.tensorbin ] || { echo "[t1046] the base transformer's converted weights are not readable under $Y"; exit 3; }
OUT=$R/out_${NAME}_f$FRAMES; ID="$SNAP $NAME $FRAMES arms=$ARMS"
mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
# an out folder belongs to one tree and one set of arms
if [ -e ARM ]; then [ "$(cat ARM)" = "$ID" ] || { echo "[t1046] $OUT holds '$(cat ARM)', this job is '$ID'"; exit 3; }; else echo "$ID" > ARM; fi
[ ! -e complete ] || { echo "[t1046] $OUT/complete exists: nothing to do"; echo "T1046_EXIT=0"; exit 0; }
export HOME=$OUT/home T1046_OUT=$OUT T1046_END=$((END - 45)) T1046_FRAMES=$FRAMES T1046_PAIRS=$PAIRS T1046_ARMS=$ARMS
export T1046_CASES=$CASES T1046_DIR=$D T1046_SAVE=1 T1046_WARM_RUNGS=$WARM
got=$(python -c 'import models.tt_dit.pipelines.minimax_h3.policy as a; print(a.__file__)' 2>&1 | tail -1)
case "$got" in $W/*) ;; *) echo "[t1046] model code is not the snapshot's: $got"; exit 3;; esac
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1046_$NAME.py
cp $D/drive1046.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1046] $ID job=${TT_DEVICE_MCP_JOB_TAG%%-*} host=$(hostname) code=$want build=$B $(date '+%F %T %Z')" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T1046|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1046 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t1046] $ID rc=$prc passed=$ok complete=$([ -e complete ] && echo yes || echo no) $(date '+%F %T %Z')" | tee -a run.log
if [ $ok = 1 ]; then echo "T1046_EXIT=0"; exit 0; fi
echo "T1046_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1046_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
