#!/bin/bash
# t1045 blx04 broker job (from t1037's run1037.sh): one model load of 10Eros-Max v1.0 Turbo, the file sulphur serves
# (/home/sulphur/models/v1/v1t.safetensors, read in place), then the clips of drive_t1045.py (10 s, 1344x768, text
# to video, served math): the single pass of 8 and of 6 forwards and a 3-forward refine pass at the same size after
# each, Euler and LCM, on the three cases of cases.json.
#   run1045.sh <commit> <label: dense | served> [budget seconds, default 570 | check]
#   dense:  H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0: 12 controls and 12 arms.
#   served: the cross-check only (case 4's 8-forward Euler control and its 8+3 arm) with serving's switches
#           H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160.
#   check:  the input checks only, on the host, no device (run before every submit; exit 0 = ready).
# Python: this task's own copy of the snapshot of <commit> (/home/smarton/fasth3/data/t1045/tree-<sha12>, a reflink
# copy of task 1037's, with task 1030's guarded sampler edit); binaries: #889's built tree, whose ttnn and tt_metal
# equal that commit. Converted weights: this task's own cache folder (its two big leaves link to sulphur's cache,
# read only; the check restores a missing leaf as a copy). Kernel cache: task 1030's, read in place. Output:
# /home/smarton/fasth3/data/t1045/out/<sha12>/ (results.jsonl, setup.jsonl, progress.jsonl, rows, clips); job logs
# in its batch-<label>/. Ends itself before the broker's 600 s limit. Disk is checked by device-lint, not here.
# Exit 0: every clip of the label is on disk; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1045; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1045] $*"; echo "T1045_EXIT=3"; exit 3; }
CHECK=0; [ "$BUDGET" = check ] && { CHECK=1; BUDGET=570; }
W=$(ls -d $R/tree-${SHA:0:12}* 2>/dev/null | head -1); [ -n "$W" ] || die "no tree copy of $SHA under $R"
SHA=${W##*/tree-}
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
case $LABEL in dense|served) ;; *) die "label $LABEL: dense or served" ;; esac
T0=$(date +%s); END=$((T0 + BUDGET))
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || die "no tree copy of $SHA at $W"
git -C $B diff --quiet $want -- ttnn tt_metal || die "ttnn or tt_metal in $B differ from $want"
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' \
  || die "the build ($BUILD) differs from $want in host code"
grep -q _t1030_sampler $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py || die "the tree copy lacks the t1030 sampler edit"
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
  LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS T1045_SWITCHES
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
if [ $LABEL = served ]; then  # serving's switches: the table size before the load, the attention switches after it
  export MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160
  export T1045_SWITCHES='{"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3"}'
fi
E=$R/dit_cache/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_v1t_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
# the weight cache links: a broken link is replaced by a copy of the leaf from sulphur's cache (read only)
S=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3
for l in $(find $R/dit_cache -maxdepth 4 -xtype l); do
  src=$S/${l#$E/}
  [ -d "$src" ] || die "broken link $l and no leaf at $src"
  rm -f "$l" && cp -a --reflink=auto "$src" "$l" || die "could not restore $l from $src"
  echo "[t1045] restored $l from $src"
done
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de"
NEED="$NEED $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32"
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $D/cases.json $D/drive_t1045.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
bad=$(find $R/dit_cache -maxdepth 4 -xtype l | head -3)
[ -z "$bad" ] || die "broken links in $R/dit_cache: $bad"
[ -w $R/tmp ] && [ -w $R/out ] || die "$R/tmp or $R/out not writable"
O=$R/out/${SHA:0:12}
if [ $CHECK = 1 ]; then echo "[t1045] inputs ok for $LABEL at $want (out: $O)"; exit 0; fi
rm -f $O/done-$LABEL $O/stopped-$LABEL
OUT=$O/batch-$LABEL; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1045_ROOT=$O T1045_CASES=$D/cases.json T1045_LABEL=$LABEL
export T1045_DEADLINE=$((END - 30)) T1045_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1045_job.py
cp $D/drive_t1045.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1045] job=$T1045_JOB label=$LABEL host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX_H3_|H3_|LTX_|T1045_|TT_DIT_|TT_METAL_|HF_HUB_OFFLINE=|PYTHONPATH=)' | grep -viE '^[^=]*(TOKEN|SECRET|PASSWORD|KEY)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1045 2>&1 | tee run.last.log | tee -a run.log; prc=${PIPESTATUS[0]}
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
gens=$(ls $O/*.mp4 2>/dev/null | grep -vc tmp)
echo "[t1045] rc=$prc passed=$ok clips=$gens done=$([ -e $O/done-$LABEL ] && echo yes || echo no) stopped=$([ -e $O/stopped-$LABEL ] && cat $O/stopped-$LABEL || echo no) job_s=$(($(date +%s) - T0))" | tee -a run.log
# every clip of the label is on disk: what came after (the mesh close) does not fail the job
if [ -e $O/done-$LABEL ]; then [ $ok = 1 ] || echo "[t1045] done-$LABEL is written; pytest ended rc=$prc after it" | tee -a run.log; echo "T1045_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || [ "$prc" = 124 ] || [ "$prc" = 130 ] || [ "$prc" = 143 ]; then echo "T1045_EXIT=7"; exit 7; fi
echo "T1045_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1045_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
