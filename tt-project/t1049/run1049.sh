#!/bin/bash
# t1049 blx04 broker job (from t1048's run1048.sh): one model load of a Mystic fuse of 10Eros-Max v1 Turbo, then the
# 4 slow-camera clips of drive_t1049.py for the label (10 s, 1344x768, text jobs with sound, 8 forwards, Euler,
# dense attention, shift 12 video / 3 audio, served math), exported in the pipeline's own preset (x264 ultrafast
# crf 20, no sharpen: the /v1 path).
#   run1049.sh <commit> <label> [budget seconds, default 570 | check]
#   s025: /home/sulphur/models/v1/v1tm025.safetensors (the served file, read in place; its converted weights link
#         to sulphur's cache, read only)
#   s020: /home/smarton/fasth3/data/t1049/w/v1tm020.safetensors (this task's fuse at 0.20)
#   s015: /home/smarton/fasth3/data/t1049/w/v1tm015.safetensors (this task's fuse at 0.15)
#   check: the input checks only, on the host, no device (run before every submit; exit 0 = ready).
# A test file's converted weights do not exist before its first job: the pipeline load converts them on the device
# and publishes them into this task's own cache folder (about 4 min in all, t1007's blx04 job 316; the folder appears
# whole or not at all), and a later job of the label reads them. What a killed conversion of ours left is removed
# before the load. No math switch is set (served math). The sampler (MINIMAX_H3_SAMPLER) and dense attention
# (H3_SOL_DENSE_JOB=1) are set by the driver per request (unset here).
# Python: this task's own snapshot of <commit> (/home/smarton/fasth3/data/t1049/tree-<sha12>); binaries: #889's
# built tree, whose ttnn and tt_metal equal that commit. Kernel cache: task 1030's, read in place. Output:
# /home/smarton/fasth3/data/t1049/out/<sha12>-<label>/ (results.jsonl, setup.jsonl, progress.jsonl, the clips); job
# logs in its batch/. Ends itself before the broker's 600 s limit. Disk is checked by device-lint, not here.
# Exit 0: every clip of the label is on disk; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1049; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1049] $*"; echo "T1049_EXIT=3"; exit 3; }
CHECK=0; [ "$BUDGET" = check ] && { CHECK=1; BUDGET=570; }
W=$R/tree-${SHA:0:12}; [ -d "$W" ] || die "no tree copy of $SHA under $R"
SHA=${SHA:0:12}
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
case $LABEL in
  s025) FILE=v1tm025; H3F=/home/sulphur/models/v1/v1tm025.safetensors; OWN=0 ;;
  s020) FILE=v1tm020; H3F=$R/w/v1tm020.safetensors; OWN=1 ;;
  s015) FILE=v1tm015; H3F=$R/w/v1tm015.safetensors; OWN=1 ;;
  *) die "label $LABEL: s025, s020 or s015" ;;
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
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=/home/smarton/fasth3/data/t1030/jit
unset CI H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT \
  LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export H3_TRANSFORMER_FILE=$H3F H3_TRANSFORMER_LAYOUT=comfy_pruned
[ -r $H3F ] || die "missing $H3F"
[ "$(stat -Lc %s $H3F)" = 40222982784 ] || die "$H3F is not 40222982784 bytes"
LEAF=$E/comfy_pruned_${FILE}_$(stat -Lc %s $H3F)_resident_adaln
# the two linked leaves (sulphur's cache, read only): a broken link is replaced by a copy of the leaf
for l in $(find $R/dit_cache -maxdepth 4 -xtype l); do
  src=; for s in /home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3 /home/sulphur/tt_dit_cache/minimax-h3/minimax-h3; do
    [ -d "$s/${l#$E/}" ] && { src=$s/${l#$E/}; break; }
  done
  [ -n "$src" ] || die "broken link $l and no leaf in sulphur's cache"
  rm -f "$l" && cp -a --reflink=auto "$src" "$l" || die "could not restore $l from $src"
  echo "[t1049] restored $l from $src"
done
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json"
NEED="$NEED $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de/cache_dict.json"
NEED="$NEED $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32/cache_dict.json"
NEED="$NEED $D/cases.json $D/drive_t1049.py $TT_METAL_CACHE"
[ $OWN = 1 ] || NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
[ -w $R/tmp ] && [ -w $R/out ] || die "$R/tmp or $R/out not writable"
O=$R/out/$SHA-$LABEL
CACHE=warm; [ -e $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || CACHE=cold
if [ $CHECK = 1 ]; then echo "[t1049] inputs ok for $LABEL at $want (out: $O; converted weights: $CACHE)"; exit 0; fi
if [ $OWN = 1 ] && [ $CACHE = cold ]; then  # what a killed conversion of ours left (only under this task's own folder)
  case $LEAF in
    /home/smarton/fasth3/data/t1049/dit_cache/minimax-h3/comfy_pruned_v1tm0*)
      for s in $LEAF/.TP4_0_SP8_1_mesh4x8_bf16.staging-*; do
        [ -d "$s" ] && [ ! -L "$s" ] || continue
        echo "[t1049] removing a killed conversion's folder: $s ($(ls "$s" | wc -l) files)"; rm -rf "$s"
      done ;;
    *) die "unexpected cache folder $LEAF" ;;
  esac
fi
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1049_ROOT=$O T1049_CASES=$D/cases.json T1049_LABEL=$LABEL
export T1049_DEADLINE=$((END - 30)) T1049_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1049_job.py
cp $D/drive_t1049.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1049] job=$T1049_JOB label=$LABEL converted_weights=$CACHE host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX_H3_|H3_|LTX_|T1049_|TT_DIT_|TT_METAL_|HF_HUB_OFFLINE=|PYTHONPATH=)' | grep -viE '^[^=]*(TOKEN|SECRET|PASSWORD|KEY)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1049 2>&1 | tee run.last.log | tee -a run.log; prc=${PIPESTATUS[0]}
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
gens=$(ls $O/*.mp4 2>/dev/null | grep -vc tmp)
now=cold; [ -e $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] && now=warm
echo "[t1049] rc=$prc passed=$ok clips=$gens converted_weights=$now done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no) job_s=$(($(date +%s) - T0))" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1049_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || [ "$prc" = 124 ] || [ "$prc" = 130 ] || [ "$prc" = 143 ]; then echo "T1049_EXIT=7"; exit 7; fi
echo "T1049_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1049_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
