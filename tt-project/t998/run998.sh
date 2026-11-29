#!/bin/bash
# t998 blx04 broker job (from t990's run990.sh, label ch6): the landing check of the commit that takes the low-res
# default for HyperFlow 6 s text out. One model load of HyperFlow on a t2va pipeline as t884 ran it, no switch set:
# text clips at 8 steps of one length, 6 or 10 s (t990's cases-cam.json, seeds 0-2; the first clip is untimed).
# One length a process: with warm-up off a second length meets the first one's live audio trace and the vocoder
# raises (job 234, as #809 and #828 found; a served worker's guard catches it).
# The log must show no low-res line at 6 s and 'low-res first stage: 2 of 8 forwards' at 10 s (check998.py).
# Driver, cases and A/B helper are t990's, read in place; no clip is exported.
#   run998.sh <commit> <6|10> [budget seconds, default 570]
# Python comes from the tree snapshot prep998.sh made of <commit>; the binaries from #889's built landing worktree,
# whose ttnn and tt_metal equal that commit: no new build. Kernel cache and converted weights: prep998.sh.
# Output: /home/smarton/fasth3/data/t998/out/<cell>/results.jsonl; job logs in out/batch-land<N>/ (job 234, both lengths: out/batch-land/).
# Ends itself before the broker's limit (the budget). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: every clip of the plan is there; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
SHA=${1:?commit}; LEN=${2:?6 or 10}; BUDGET=${3:-570}; LABEL=land$LEN
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t998; D=$P/t990
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t998] $*"; echo "T998_EXIT=3"; exit 3; }
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
T0=$(date +%s); END=$((T0 + BUDGET))
O=$R/out; PLAN="default=hf-t2v-${LEN}s-8/3"; CASES=$D/cases-cam.json
LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
[ ! -e $O/done_$LABEL ] || { echo "[t998] $LABEL is done already: nothing to do"; echo "T998_EXIT=0"; exit 0; }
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
export TT_DIT_CACHE_DIR=$K MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 LTX_TRACED=1  # HyperFlow as #884 ran it (traced)
E=$K/minimax-h3
NEED="$LORA $E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
NEED="$NEED $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7"
NEED="$NEED $CASES $D/drive_t990.py $D/fasth3_ab.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
rm -f $O/stopped
OUT=$O/batch-$LABEL; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T990_ROOT=$O T990_PLAN=$PLAN T990_CASES=$CASES T990_DIR=$D T990_LABEL=$LABEL T990_SEEDS=
export T990_EXPORT=0 T990_DEADLINE=$((END - 40)) T990_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*} T990_TASK=t2va T990_LORA=$LORA
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t990.py
cp $D/drive_t990.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t998] plan=$PLAN budget=$BUDGET job=$T990_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T990|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t990 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t998] rc=$prc passed=$ok done=$([ -e $O/done_$LABEL ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no)" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done_$LABEL ]; then echo "T998_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || grep -q "KeyboardInterrupt" run.last.log; then echo "T998_EXIT=7 (a rerun resumes)"; exit 7; fi
echo "T998_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T998_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
