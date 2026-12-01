#!/bin/bash
# t1072 blx04 broker job (from t1066's run1066.sh): one model load of Mystic 0.25 as sulphur serves it
# (/home/sulphur/models/v1/v1tm025.safetensors, read in place), then the stream clips of drive_t1072.py for the
# label: 1344x768, 4 forwards, start + last-frame jobs with sound, with and without a low-res first stage asked
# for by the request, exported in the pipeline's own preset (x264 ultrafast crf 20, no sharpen: the /v1 export)
# and as raw yuv420 frames.
#   run1072.sh <commit> <label> [budget seconds, default 570 | check]
#   l10: 10 s clips (243 frames): control (ddds), 1 and 2 low-res first forwards (2/3 size), 2 and 1 with
#        H3_SOL_COUNT_LOWRES=1
#   l4:  the same arms on 4 s clips (107 frames)
#   check: the input checks only, on the host, no device (run before every submit; exit 0 = ready).
# Worker switches as sulphur's h3.py SOL_ENV: H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3
# MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160. The low-res stage is the per-request pair MINIMAX_H3_LOWRES_STEPS /
# MINIMAX_H3_LOWRES_SCALE (and H3_SOL_COUNT_LOWRES), set by the driver around each call.
# Python: this task's own snapshot of <commit> (/home/smarton/fasth3/data/t1072/tree-<sha12>); binaries: #889's
# built tree, whose ttnn and tt_metal equal that commit. Converted weights: this task's own cache folder (its
# leaves link to the leaves tasks 979 and 828 hold; the check restores a broken link as a copy). Kernel cache: task 1030's,
# read in place. Output: /home/smarton/fasth3/data/t1072/out/<sha12>-<label>/ (results.jsonl, setup.jsonl,
# progress.jsonl, the clips); job logs in its batch/. Ends itself before the broker's 600 s limit. Disk is checked
# by device-lint, not here.
# Exit 0: every clip of the label is on disk; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1072; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1072] $*"; echo "T1072_EXIT=3"; exit 3; }
CHECK=0; [ "$BUDGET" = check ] && { CHECK=1; BUDGET=570; }
W=$(ls -d $R/tree-${SHA:0:12}* 2>/dev/null | head -1); [ -n "$W" ] || die "no tree copy of $SHA under $R"
SHA=${W##*/tree-}
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
case $LABEL in
  l10|l4) FILE=v1tm025 ;;
  *) die "label $LABEL: l10 | l4" ;;
esac
# a label switched off after a result made it moot: `touch skip-<label>` beside this script (the chain then ends there)
[ ! -e "$D/skip-$LABEL" ] || die "label $LABEL is switched off ($D/skip-$LABEL): $(head -1 "$D/skip-$LABEL")"
T0=$(date +%s); END=$((T0 + BUDGET))
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || die "no tree copy of $SHA at $W"
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
grep -q '^SAMPLER_ENV = "MINIMAX_H3_SAMPLER"' $W/models/tt_dit/pipelines/minimax_h3/policy.py || die "the tree copy lacks the sampler switch"
grep -q '^SOL_DENSE_JOB_ENV = "H3_SOL_DENSE_JOB"' $W/models/tt_dit/pipelines/minimax_h3/policy.py || die "the tree copy lacks the per-request dense switch"
grep -q 'lowres_condition_rows' $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py || die "the tree copy lacks the low-res stage for start and last-frame jobs"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=/home/smarton/fasth3/data/t1030/jit
unset CI H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT \
  LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB MINIMAX_H3_REFINE_STEPS
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$FILE.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_${FILE}_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
# the weight cache links (spec): a broken link is replaced by a copy of the leaf from sulphur's cache (read only)
S=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3
for l in $(find $R/dit_cache -maxdepth 4 -xtype l); do
  src=$S/${l#$E/}
  [ -d "$src" ] || die "broken link $l and no leaf at $src"
  rm -f "$l" && cp -a --reflink=auto "$src" "$l" || die "could not restore $l from $src"
  echo "[t1072] restored $l from $src"
done
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de"
NEED="$NEED $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32"
NEED="$NEED $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1"
NEED="$NEED $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7"
for c in c4-s42 c4-s43 c1-s42 ca-s6; do for f in 0 106 242; do NEED="$NEED $R/frames/$c-f$f.png"; done; done
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $D/cases.json $D/drive_t1072.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
bad=$(find $R/dit_cache -maxdepth 4 -xtype l | head -3)
[ -z "$bad" ] || die "broken links in $R/dit_cache: $bad"
[ -w $R/tmp ] && [ -w $R/out ] || die "$R/tmp or $R/out not writable"
O=$R/out/${SHA:0:12}-$LABEL
if [ $CHECK = 1 ]; then echo "[t1072] inputs ok for $LABEL at $want (out: $O)"; exit 0; fi
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1072_ROOT=$O T1072_CASES=$D/cases.json T1072_LABEL=$LABEL T1072_FRAMES=$R/frames
export T1072_DEADLINE=$((END - 30)) T1072_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1072_job.py
cp $D/drive_t1072.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1072] job=$T1072_JOB label=$LABEL host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX_H3_|H3_|LTX_|T1072_|TT_DIT_|TT_METAL_|HF_HUB_OFFLINE=|PYTHONPATH=)' | grep -viE '^[^=]*(TOKEN|SECRET|PASSWORD|KEY)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1072 2>&1 | tee run.last.log | tee -a run.log; prc=${PIPESTATUS[0]}
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
gens=$(ls $O/*.mp4 2>/dev/null | grep -vc tmp)
echo "[t1072] rc=$prc passed=$ok clips=$gens done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no) job_s=$(($(date +%s) - T0))" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1072_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || [ "$prc" = 124 ] || [ "$prc" = 130 ] || [ "$prc" = 143 ]; then echo "T1072_EXIT=7"; exit 7; fi
echo "T1072_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1072_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
