#!/bin/bash
# t1030 blx04 broker job (from t1026's run1026.sh): one model load of 10Eros-Max v1.0 Turbo, the file sulphur serves
# (/home/sulphur/models/v1/v1t.safetensors, read in place), then the dense arm D clips of drive_t1030.py (10 s,
# 1344x768, with sound; seed 6 and old case 4 at 4, 8 and 12 forwards, plus extras), exported lossless.
#   run1030.sh <commit> <label: shift | exact | served> [budget seconds, default 570 | check]
#   exact:  every fidelity switch at its most exact: MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=hifi4,
#           MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4, MINIMAX_H3_SDPA_MM_FIDELITY=hifi4, H3_VAE_DECODER_MM_FIDELITY=HiFi4.
#           If the first load or clip fails before any clip is kept, the same job tries once more without the SDPA
#           and VAE switches (the two no served path has run) and says so in <out>/fallback; later jobs keep that.
#   served: no fidelity switch (the control).
#   shift:  no fidelity switch and the default export (crf 20, as arm D's clip): the shift table (drive_t1030.py).
#   check:  the input checks only, on the host, no device (run before every submit; exit 0 = ready).
# A correctness check, no timing study. Python: this task's own copy of the snapshot of <commit>
# (/home/smarton/fasth3/data/t1030/tree-<sha12>, with the guarded sampler edit of this task); binaries: #889's built
# tree, whose ttnn and tt_metal equal that commit. Kernel cache and converted weights: this task's own reflink copies
# under /home/smarton/fasth3/data/t1030 (no link leaves that folder). Output:
# /home/smarton/fasth3/data/t1030/out/<sha12>-<label>/ (results.jsonl, setup.jsonl, progress.jsonl, the clips);
# job logs in its batch/. Ends itself before the broker's 600 s limit. Disk is checked by device-lint, not here.
# Exit 0: every clip of the label is on disk; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1030; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1030] $*"; echo "T1030_EXIT=3"; exit 3; }
CHECK=0; [ "$BUDGET" = check ] && { CHECK=1; BUDGET=570; }
W=$(ls -d $R/tree-${SHA:0:12}* 2>/dev/null | head -1); [ -n "$W" ] || die "no tree copy of $SHA under $R"
SHA=${W##*/tree-}
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
case $LABEL in shift|exact|served) ;; *) die "label $LABEL: shift, exact or served" ;; esac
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
export TT_METAL_CACHE=$R/jit
unset CI H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT \
  LTX_EXPORT_PRESET LTX_EXPORT_CRF T1030_FALLBACK
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
[ $LABEL = shift ] || export LTX_EXPORT_LOSSLESS=1  # the shift table's clips are measured against arm D's crf 20 clip
E=$R/dit_cache/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_v1t_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de"
NEED="$NEED $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32"
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $D/cases.json $D/drive_t1030.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
# no link may leave this task's cache: a cleanup of another task's folder took job 529's weights (20:42 PST 11-29)
bad=$(find $R/dit_cache -maxdepth 4 -xtype l | head -3)  # broken links; the two big leaves link to sulphur's cache (read only)
[ -z "$bad" ] || die "links in $R/dit_cache: $bad"
[ -w $R/tmp ] && [ -w $R/out ] || die "$R/tmp or $R/out not writable"
O=$R/out/${SHA:0:12}-$LABEL
if [ $CHECK = 1 ]; then echo "[t1030] inputs ok for $LABEL at $want (out: $O)"; exit 0; fi
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1030_ROOT=$O T1030_CASES=$D/cases.json T1030_LABEL=$LABEL
export T1030_DEADLINE=$((END - 40)) T1030_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1030_job.py
cp $D/drive_t1030.py $DRV; trap 'rm -f $DRV' EXIT
switches() {
  unset MINIMAX_H3_AGMM_MODE MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY H3_VAE_DECODER_MM_FIDELITY
  [ $LABEL = exact ] || return 0
  export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4
  if [ -e $O/fallback ]; then export T1030_FALLBACK=1; else export MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 H3_VAE_DECODER_MM_FIDELITY=HiFi4; fi
}
attempt() {
  switches
  left=$((END - $(date +%s)))
  echo "[t1030] job=$T1030_JOB label=$LABEL fallback=$([ -e $O/fallback ] && echo yes || echo no) host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T1030|PYTHONPATH)' | grep -viE '^[^=]*(TOKEN|SECRET|PASSWORD|KEY)' | sort >> run.log
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t1030 2>&1 | tee run.last.log | tee -a run.log; prc=${PIPESTATUS[0]}
  ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
}
attempt
if [ $ok = 0 ] && [ $LABEL = exact ] && [ ! -e $O/fallback ] && [ "$prc" != 124 ] && [ "$prc" != 130 ] && [ "$prc" != 143 ] \
   && ! ls $O/exact_*.mp4 > /dev/null 2>&1 && [ $((END - $(date +%s))) -gt 240 ] \
   && grep -qE 'TT_FATAL|TT_THROW|RuntimeError|Out of Memory' run.last.log; then  # a device or op error, not a driver slip
  { echo "job $T1030_JOB: with every switch at its most exact the run failed before any clip was kept:"
    grep -m3 -E 'Error|FAILED|FATAL|Traceback' run.last.log | cut -c1-300; echo "retried without MINIMAX_H3_SDPA_MM_FIDELITY and H3_VAE_DECODER_MM_FIDELITY"; } > $O/fallback
  cp run.last.log run.exact-failed.log
  attempt
fi
gens=$([ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0)
echo "[t1030] rc=$prc passed=$ok clips=$gens done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no) job_s=$(($(date +%s) - T0))" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1030_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || [ "$prc" = 124 ] || [ "$prc" = 130 ] || [ "$prc" = 143 ]; then echo "T1030_EXIT=7"; exit 7; fi
echo "T1030_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1030_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
