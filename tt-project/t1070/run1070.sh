#!/bin/bash
# t1070 blx04 broker job (from t1057's run1057.sh): one model load of Mystic 0.25
# (/home/sulphur/models/v1/v1tm025.safetensors, read in place) on a t2va pipeline with sulphur's worker switches
# (ltx_server/h3.py SOL_ENV: H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160),
# then drive_t1070.py: one start + last frame request (10 s, 1344x768, 4 forwards, one seed) six times: two warm-up
# clips, then H3_SOL_DENSE_STEPS_JOB unset, 2, 1, unset. The switch is set by the driver per request (unset here).
# Labels reuse10 and reuse4 (drive_t1070_reuse.py, RULE-reuse.txt): the same request at 10 s or at 4 s, one length a
# job, in blocks with MINIMAX_H3_PROMPT_REUSE off and on (a first request, a second, repeats); set per request.
#   run1070.sh <commit> sw|reuse10|reuse4 [budget seconds, default 570 | check]
#   check: the input checks only, on the host, no device (run before every submit; exit 0 = ready).
# Python: this task's own snapshot of <commit> (/home/smarton/fasth3/data/t1070/tree-<sha12>, prep1070.sh); binaries:
# #889's built tree, whose ttnn and tt_metal equal that commit. Converted weights: this task's folder of links
# (read only). Kernel cache: task 1030's, read in place. Output: /home/smarton/fasth3/data/t1070/out/<sha12>-sw/
# (results.jsonl, setup.json, verdict.json, the clips); job logs in its batch/. Ends itself before the broker's 600 s
# limit. Disk is checked by device-lint, not here.
# Exit 0: all six clips ran and verdict.json is written (pass or fail is in it); 7: out of time or preempted, a rerun
# starts over; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1070; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1070] $*"; echo "T1070_EXIT=3"; exit 3; }
CHECK=0; [ "$BUDGET" = check ] && { CHECK=1; BUDGET=570; }
case $LABEL in sw) DRIVE=drive_t1070.py;; reuse10) DRIVE=drive_t1070_reuse.py; export T1070_LENGTH=10s;;
  reuse4) DRIVE=drive_t1070_reuse.py; export T1070_LENGTH=4s;; *) die "label $LABEL: sw, reuse10 or reuse4";; esac
W=$(ls -d $R/tree-${SHA:0:12}* 2>/dev/null | head -1); [ -n "$W" ] || die "no tree copy of $SHA under $R"
SHA=${W##*/tree-}
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
T0=$(date +%s); END=$((T0 + BUDGET))
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || die "no tree copy of $SHA at $W"
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
grep -q '^SOL_DENSE_STEPS_JOB_ENV = "H3_SOL_DENSE_STEPS_JOB"' $W/models/tt_dit/pipelines/minimax_h3/policy.py || die "the tree copy lacks the switch"
[ $LABEL = sw ] || grep -q '^_PROMPT_REUSE_ENV = "MINIMAX_H3_PROMPT_REUSE"' $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py \
  || die "the tree copy lacks the prompt reuse"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=/home/smarton/fasth3/data/t1030/jit
unset CI H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT \
  LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS MINIMAX_H3_SAMPLER MINIMAX_H3_REFINE_STEPS MINIMAX_H3_PROMPT_REUSE
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
# sulphur's worker switches (ltx_server/h3.py SOL_ENV), set before the load as its worker start does
export H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
E=$R/dit_cache/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1tm025.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_v1tm025_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
CASE=$R/fixture/case.json
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de"
NEED="$NEED $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32"
NEED="$NEED $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7"
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $CASE $D/$DRIVE $D/fasth3_ab.py $TT_METAL_CACHE"
for f in $NEED $(sed -n 's/^ *"\(first\|last\)": "\(.*\)",\?$/\2/p' $CASE); do [ -r $f ] || die "missing $f"; done
bad=$(find $R/dit_cache -maxdepth 4 -xtype l | head -3)
[ -z "$bad" ] || die "broken links in $R/dit_cache: $bad"
[ -w $R/tmp ] && [ -w $R/out ] || die "$R/tmp or $R/out not writable"
O=$R/out/${SHA:0:12}-$LABEL
if [ $CHECK = 1 ]; then echo "[t1070] inputs ok for $LABEL at $want (out: $O)"; exit 0; fi
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
# a rerun starts over: an earlier, partial run's rows and files are set aside, not mixed in
if [ -e $O/results.jsonl ]; then old=$O/earlier-$(date +%s); mkdir $old && mv $O/results.jsonl $O/*.json $O/*.mp4 $O/stopped $O/done $old/ 2>/dev/null; fi
export HOME=$OUT/home T1070_ROOT=$O T1070_CASE=$CASE T1070_DIR=$D
export T1070_DEADLINE=$((END - 30)) T1070_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1070_job.py
cp $D/$DRIVE $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1070] job=$T1070_JOB label=$LABEL host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX_H3_|H3_|LTX_|T1070_|TT_DIT_|TT_METAL_|HF_HUB_OFFLINE=|PYTHONPATH=)' | grep -viE '^[^=]*(TOKEN|SECRET|PASSWORD|KEY)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1070 2>&1 | tee run.last.log | tee -a run.log; prc=${PIPESTATUS[0]}
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t1070] rc=$prc passed=$ok clips=$(grep -c . $O/results.jsonl 2>/dev/null) done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no) verdict=$(grep -m1 -o '"pass": [a-z]*' $O/verdict.json 2>/dev/null) job_s=$(($(date +%s) - T0))" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1070_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || [ "$prc" = 124 ] || [ "$prc" = 130 ] || [ "$prc" = 143 ]; then echo "T1070_EXIT=7"; exit 7; fi
echo "T1070_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1070_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
