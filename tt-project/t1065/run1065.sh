#!/bin/bash
# t1065 blx04 runner (from t979/run979.sh and t1048/run1048.sh): one broker job = one model load = one clip length of
# drive_t1065.py (the Mystic stream clip: v1tm025, 4 forwards, Sol, start + last frame, 1344x768; arms d3, d2, d1).
#   run1065.sh <commit> <s10|s4> [budget seconds, default 570 | check]
#   check: the input checks only, on the host, no device (run before every submit; exit 0 = ready).
# Code: the tree copy $R/tree-<commit> (models/ of ltx-rt at that commit) on the binaries of tt-project/worktrees/t889
# (checked: no host-code difference between the build and the commit). Switches: sulphur's serving set (H3_SOL_ATTN=1,
# H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160); the driver sets H3_SOL_DENSE_STEPS per
# request. Weight cache: $R/dit_cache (links to t979's leaves, read only). Kernel cache: $R/jit. Output:
# $R/out/<commit12>-<label>/ (results.jsonl, events.jsonl, the clips, frames/, audio/, batch/ logs). Ends itself before
# the broker's 600 s limit (never more: user msg #945). Disk is checked by device-lint, not here.
# Exit 0: every clip of the label is on disk; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1065; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1065] $*"; echo "T1065_EXIT=3"; exit 3; }
CHECK=0; [ "$BUDGET" = check ] && { CHECK=1; BUDGET=570; }
case $LABEL in s10|s4) ;; *) die "label $LABEL: s10 or s4" ;; esac
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
W=$R/tree-${SHA:0:12}; O=$R/out/${SHA:0:12}-$LABEL
T0=$(date +%s); END=$((T0 + BUDGET))
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || die "no tree copy of $SHA at $W"
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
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
# sulphur's serving switches for Sol attention (the worker's defaults; the driver sets the dense forwards per request)
export H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
H3_TRANSFORMER_FILE=$(bash $P/t997/where025.sh v1tm025) || die "the Mystic 0.25 file is not readable now"
export H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_v1tm025_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $LEAF/cache_dict.json"
NEED="$NEED $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de"
NEED="$NEED $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32"
NEED="$NEED $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7"
NEED="$NEED $D/cases.json $D/drive_t1065.py $D/fasth3_ab.py $TT_METAL_CACHE"
NEED="$NEED $(python3 -c 'import json, sys; print(" ".join(c[k] for c in json.load(open(sys.argv[1]))["clips"] for k in ("first", "last")))' $D/cases.json)" || die "cases.json unreadable"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || die "broken weight cache link: $(find $R/dit_cache -maxdepth 4 -xtype l | head -1)"
if [ $CHECK = 1 ]; then echo "[t1065] check ok: $LABEL at $want, file $H3_TRANSFORMER_FILE"; exit 0; fi
rm -f $O/stopped
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1065_ROOT=$O T1065_CASES=$D/cases.json T1065_DIR=$D T1065_LABEL=$LABEL
export T1065_DEADLINE=$((END - 40)) T1065_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1065_$LABEL.py   # not named test_*.py; removed after the job
cp $D/drive_t1065.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1065] label=$LABEL job=$T1065_JOB host=$(hostname) code=$want build=$B budget=$BUDGET $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T1065|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1065 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1065_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || grep -q "KeyboardInterrupt" run.last.log; then echo "T1065_EXIT=7 (a rerun resumes)"; exit 7; fi
echo "T1065_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1065_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
