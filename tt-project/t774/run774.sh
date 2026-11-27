#!/bin/bash
# t774 blx04 broker job: one config per job, ends itself before 600 s (T774_BUDGET 570), resumes from its out folder.
#   run774.sh <snap> pick <frames>                         the cache's device checks, block 0's change per step on two
#                                                          prompts, one clip per candidate threshold -> $R/pick_f<frames>/
#   run774.sh <snap> arm <name> <frames> <quality|speed> <cache>   e2e clips -> $R/out_<name>_f<frames>/, complete_<set>
# <snap>: a models/tt_dit snapshot from t769's snap769.sh (same worktree and build). <cache>: off, or a
# MINIMAX_H3_STEP_CACHE value such as 0.08. quality: ex1,ex2 x seeds 0-4, t2v, mp4 saved; speed: ex1 x seeds 0,1, t2v.
# Base MiniMax H3 as sulphur serves it on 4x8: 50 steps, bucketed (MINIMAX_H3_DYNAMIC_LENGTH=0), untraced, dense ladder.
set -o pipefail
SNAP=${1:?snapshot}; MODE=${2:?pick|arm}; shift 2
R=/home/smarton/fasth3/data/t774; D=/home/smarton/fasth3/tt-metal/tt-project/t774; D9=/home/smarton/fasth3/tt-metal/tt-project/t769
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t769; R9=/home/smarton/fasth3/data/t769; S=$R9/snap/$SNAP
T0=$(date +%s); END=$((T0 + ${T774_BUDGET:-570}))
mkdir -p $R/tmp
# README rule: /home at most 85% used and 150 GB free; this task's own data at most 20 GB
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "[t774] /home at ${use}%"; exit 5; }
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 150 ] || { echo "[t774] /home ${free}G free"; exit 5; }
gb=$(timeout 60 du -sxBG $R 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 20 ] || { echo "[t774] $R ${gb}G"; exit 5; }
[ -d $S/models/tt_dit ] || { echo "[t774] no snapshot $S"; exit 3; }
[ -r $S/models/tt_dit/models/transformers/minimax_h3/step_cache.py ] || { echo "[t774] snapshot $SNAP has no step cache"; exit 3; }
[ "$(cat $S/SNAP_BUILD)" = "$(cat $D9/COMMIT.build)" ] || { echo "[t774] snapshot $SNAP is of build $(cat $S/SNAP_BUILD), the tree is built at $(cat $D9/COMMIT.build)"; exit 3; }
git -C $W diff --quiet $(cat $S/SNAP_HEAD) -- . ':!models/tt_dit' ':!NOTES.md' || { echo "[t774] the worktree differs from snapshot $SNAP outside models/tt_dit"; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so; do [ -r $f ] || { echo "[t774] missing $f"; exit 3; }; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$S:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R9/jit
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_AGMM_MODE \
  MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 \
  MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY \
  TT_DIT_CACHE_RECLAIM_SUPERSEDED
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0
export TT_DIT_CACHE_DIR=$R/dit_cache/all MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
for f in $MINIMAX_H3_MODEL_PATH/transformer $R9/cases/cases.json; do [ -r $f ] || { echo "[t774] missing $f"; exit 3; }; done
# Converted weights: our own folder per component, each variant a link to the folder t772's tree names (sulphur's
# base transformer, t648's encoders and decoders). A cache hit only reads; a variant we lack is written in ours.
A=/home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3; B=$TT_DIT_CACHE_DIR/minimax-h3
for c in text_encoder transformer_resident_adaln vae_decoder_t7_h16_w16_pxdenorm \
  vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower; do
  mkdir -p $B/$c
  for v in $A/$c/*; do [ -d "$v" ] || continue; n=$(basename "$v"); [ -e $B/$c/$n ] || ln -s "$(readlink -f "$v")" $B/$c/$n; done
done
[ -r $B/transformer_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/audio_proj_in.bias.tensorbin ] || { echo "[t774] the base transformer's converted weights are not readable under $B"; exit 3; }
T=$S/models/tt_dit/tests/models/minimax_h3; SRC=test_t774_drive.py
case $MODE in
  pick) FRAMES=${1:?frames}; OUT=$R/pick_f$FRAMES; KEXPR=test_t774_pick; DONE=complete; ID="$SNAP pick $FRAMES"
    export T774_FRAMES=$FRAMES T774_CASES=$R9/cases;;
  arm) NAME=${1:?name}; FRAMES=${2:?frames}; SET=${3:?quality|speed}; CACHE=${4:?off or a MINIMAX_H3_STEP_CACHE value}
    [[ $CACHE =~ ^(off|[0-9.e+-]+(,[0-9-]+){0,2})$ ]] || { echo "[t774] bad cache $CACHE"; exit 3; }
    OUT=$R/out_${NAME}_f$FRAMES; KEXPR=test_t774_arm; DONE=complete_$SET; ID="$SNAP arm $NAME $FRAMES cache=$CACHE"
    case $SET in quality) export T774_CASE_NAMES=ex1,ex2 T774_SEEDS=0,1,2,3,4 T774_SAVE=1;;
      speed) export T774_CASE_NAMES=ex1 T774_SEEDS=0,1 T774_SAVE=0;; *) echo "[t774] bad set $SET"; exit 3;; esac
    export T774_FRAMES=$FRAMES T774_MODES=t2v T774_CACHE=$CACHE T774_CASES=$R9/cases;;
  *) echo "[t774] bad mode $MODE"; exit 3;;
esac
mkdir -p $OUT/home $TT_METAL_CACHE; cd $OUT || exit 3
# an out folder belongs to one snapshot and one cache setting
if [ -e ARM ]; then [ "$(cat ARM)" = "$ID" ] || { echo "[t774] $OUT holds '$(cat ARM)', this job is '$ID'"; exit 3; }; else echo "$ID" > ARM; fi
[ ! -e $DONE ] || { echo "[t774] $OUT/$DONE exists: nothing to do"; echo "T774_EXIT=0"; exit 0; }
export HOME=$OUT/home T774_OUT=$OUT T774_END=$((END - 45))
got=$(python -c 'import models.tt_dit.models.transformers.minimax_h3.step_cache as a; print(a.__file__)' 2>&1 | tail -1)
case "$got" in $S/*) ;; *) echo "[t774] model code is not the snapshot's: $got"; exit 3;; esac
DRV=$T/$SRC; cp $D/$SRC $DRV; trap 'rm -f $DRV' EXIT
rm -f complete
left=$((END - $(date +%s)))
echo "[t774] $ID host=$(hostname) head=$(cat $S/SNAP_HEAD) $(date '+%F %T %Z')" | tee -a run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k $KEXPR 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
[ "$DONE" = complete ] || [ ! -e complete ] || mv complete $DONE
echo "[t774] $ID rc=$prc done=$([ -e $DONE ] && echo yes || echo no) $(date '+%F %T %Z')" | tee -a run.log
echo "T774_EXIT=$prc"; exit $prc
