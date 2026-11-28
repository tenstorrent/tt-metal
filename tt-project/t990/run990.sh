#!/bin/bash
# t990 blx04 broker job (from #979's run979.sh): one model load on a ref2va pipeline as sulphur's F3 worker has it,
# one plan of drive_t990.py: clips for the background-stability sheet (user msg 1532).
#   run990.sh <m6|s6|m10|b6> <commit> [budget seconds, default 570]
#   m6, m10: 10Eros-Max Mystic (/home/sulphur/models/v1/v1tm.safetensors, read in place), 8 steps, start-frame and
#            reference jobs at 6 s / 10 s: dense (H3_SOL_ATTN=0) beside the default (no switch set), fixture 4 first.
#            Job 190 (m6) showed the default equals dense on this ref2va pipeline (same md5 on all 14 clips): the
#            10Eros-Max Sol default holds on a t2va pipeline only. So s6 adds the Sol arm (H3_SOL_ATTN=1, the same
#            preset) to m6's dense clips, and m10 runs dense beside Sol.
#   b6:      base H3, 50 steps (49 forwards), step cache off, start-frame and reference jobs at 6 s, seed 42
#   ch6:     camera-motion text clips (cases-cam.json: t940's pan and tracking prompts, seeds 0-5) on HyperFlow 6 s,
#            8 steps, a t2va pipeline as t884 ran it: dense beside the low-res default alone (H3_SOL_ATTN=0: what is
#            served today), then the default with no switch set (low-res and Sol)
#   cb6:     the same camera cases on base H3 6 s text, 50 steps, untraced as t927 ran it: MINIMAX_H3_STEP_CACHE=0
#            beside the default (no switch set: the step cache at 0.06276)
# Python comes from the tree snapshot prep990.sh made of <commit>; the binaries from #889's built landing worktree,
# whose ttnn and tt_metal equal that commit: no new build. Kernel cache and converted weights: prep990.sh.
# Output: /home/smarton/fasth3/data/t990/out/<cell>/; job logs in out/batch-<label>/.
# Ends itself before the broker's limit (the budget). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: every clip of the plan is there; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
LABEL=${1:?label}; SHA=${2:?commit}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t990; D=$P/t990
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t990] $*"; echo "T990_EXIT=3"; exit 3; }
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
T0=$(date +%s); END=$((T0 + BUDGET))
O=$R/out; STEM=v1tm; SEEDS=; CASES=$R/fixtures/cases-m.json; TASK=ref2va; LORA=
[ ! -e $O/done_$LABEL ] || { echo "[t990] $LABEL is done already: nothing to do"; echo "T990_EXIT=0"; exit 0; }
plan() {  # plan <arms> <cell,cell> <N>...: one group per N, so the pairs of the first cases are whole before the next
  local arms=$1 cells=$2 n out=; shift 2
  for n in "$@"; do out="$out${out:+;}$arms=${cells//,//$n,}/$n"; done; echo "$out"
}
case $LABEL in
  m6) PLAN=$(plan dense,default mystic-i2v-6s-8,mystic-r2v-6s-8 2 4 7) ;;
  m10) PLAN=$(plan dense,sol mystic-i2v-10s-8,mystic-r2v-10s-8 2 4) ;;
  s6) PLAN=$(plan sol mystic-i2v-6s-8,mystic-r2v-6s-8 2 4 7) ;;
  b6) PLAN=$(plan full base-i2v-6s-49,base-r2v-6s-49 1 3 4 5); STEM=; SEEDS=42; CASES=$R/fixtures/cases.json ;;
  ch6) PLAN="$(plan dense,lowres hf-t2v-6s-8 2 4 6);$(plan default hf-t2v-6s-8 6)"; STEM=; CASES=$D/cases-cam.json; TASK=t2va
    LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors ;;
  cb6) PLAN=$(plan full,default base-t2v-6s-49 1 2 3 4); STEM=; CASES=$D/cases-cam.json; TASK=t2va ;;
  *) die "unknown label $LABEL" ;;
esac
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || die "no tree snapshot of $SHA at $W"
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
# the op's device kernels are compiled from $B when the job runs: the host build needs only the rest to be equal
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_POOLED H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT \
  MINIMAX_H3_AUDIO_SHIFT TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0
K=$R/dit_cache
export TT_DIT_CACHE_DIR=$K MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$K/minimax-h3
if [ -n "$STEM" ]; then  # the Mystic file as #979 ran it (traced); the base model as #927 ran it
  export LTX_TRACED=1 H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
  LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
  NEED="$H3_TRANSFORMER_FILE $LEAF/cache_dict.json"
elif [ -n "$LORA" ]; then  # HyperFlow as #884 ran it (traced)
  export LTX_TRACED=1
  NEED="$LORA $E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
else
  NEED="$E/transformer_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/audio_proj_in.bias.tensorbin"
fi
NEED="$NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7"
NEED="$NEED $CASES $D/drive_t990.py $D/fasth3_ab.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
rm -f $O/stopped
OUT=$O/batch-$LABEL; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T990_ROOT=$O T990_PLAN=$PLAN T990_CASES=$CASES T990_DIR=$D T990_LABEL=$LABEL T990_SEEDS=$SEEDS
export T990_EXPORT=1 T990_DEADLINE=$((END - 40)) T990_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*} T990_TASK=$TASK T990_LORA=$LORA
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t990.py
cp $D/drive_t990.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t990] label=$LABEL plan=$PLAN budget=$BUDGET job=$T990_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T990|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t990 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t990] $LABEL rc=$prc passed=$ok done=$([ -e $O/done_$LABEL ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no)" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done_$LABEL ]; then echo "T990_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || grep -q "KeyboardInterrupt" run.last.log; then echo "T990_EXIT=7 (a rerun resumes)"; exit 7; fi
echo "T990_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T990_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
