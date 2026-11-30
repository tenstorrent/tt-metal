#!/bin/bash
# t1048 blx04 broker job (from t1039's run1039.sh): one model load of a 10Eros-Max v1 file sulphur serves (read in
# place), then the slow-camera switch clips of drive_t1048.py for the label (10 s, 1344x768, text jobs with sound,
# 8 forwards, shift 12 video / 3 audio), exported in the pipeline's own preset (x264 ultrafast crf 20).
#   run1048.sh <commit> <label> [budget seconds, default 570 | check]
#   turbo-served, turbo-exact, turbo-exactsol:    /home/sulphur/models/v1/v1t.safetensors (10Eros-Max v1.0 Turbo)
#   mystic-served, mystic-exact, mystic-exactsol: /home/sulphur/models/v1/v1tm025.safetensors (Mystic 0.25)
#   turbo6-served: the Turbo file at 6 forwards, Sol against dense (message id 1905), loaded with sulphur's serving
#     switches (H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160); the
#     decoded frames of every clip are also kept raw (<out>/frames/<clip>.yuv, yuv420p) for the pairs and the web export.
#   check: the input checks only, on the host, no device (run before every submit; exit 0 = ready).
# served: no math switch set (what origin/ltx-rt runs). exact, exactsol: MINIMAX_H3_AGMM_MODE=accurate, the QKV,
# FF-up and SDPA matmuls at hifi4 and the VAE decoder matmuls at HiFi4, set here before the load. The sampler
# (MINIMAX_H3_SAMPLER) and dense attention (H3_SOL_DENSE_JOB=1) are set by the driver per request (unset here).
# Python: this task's own snapshot of <commit> (/home/smarton/fasth3/data/t1048/tree-<sha12>); binaries: #889's
# built tree, whose ttnn and tt_metal equal that commit. Converted weights: this task's own cache folder (its big
# leaves link to sulphur's cache, read only; the check restores a missing leaf as a copy). Kernel cache: task 1030's,
# read in place. Output: /home/smarton/fasth3/data/t1048/out/<sha12>-<label>/ (results.jsonl, setup.jsonl,
# progress.jsonl, the clips); job logs in its batch/. Ends itself before the broker's 600 s limit. Disk is checked
# by device-lint, not here.
# Exit 0: every clip of the label is on disk; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1048; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1048] $*"; echo "T1048_EXIT=3"; exit 3; }
CHECK=0; [ "$BUDGET" = check ] && { CHECK=1; BUDGET=570; }
W=$(ls -d $R/tree-${SHA:0:12}* 2>/dev/null | head -1); [ -n "$W" ] || die "no tree copy of $SHA under $R"
SHA=${W##*/tree-}
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
case $LABEL in
  turbo-served|turbo-exact|turbo-exactsol|turbo6-served) FILE=v1t ;;
  mystic-served|mystic-exact|mystic-exactsol|mystic-subset) FILE=v1tm025 ;;
  turbo-split_agmm|turbo-split_qkv|turbo-split_ffup|turbo-split_sdpa|turbo-split_vae) FILE=v1t ;;
  turbo-cq_base|turbo-cq_qkv) FILE=v1t ;;
  mystic-cq_base|mystic-cq_qkv) FILE=v1tm025 ;;
  turbo-lr|turbo-r4) FILE=v1t ;;      # the low-resolution row and row 4 (drive_lr1048.py, cases-lr.json)
  mystic-lr) FILE=v1tm025 ;;
  *) die "label $LABEL: <turbo|mystic>-<served|exact|exactsol|cq_base|cq_qkv> or turbo6-served" ;;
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
case $LABEL in *-exact|*-exactsol|turbo-r4)
  export MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4
  export MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 H3_VAE_DECODER_MM_FIDELITY=HiFi4 ;;
esac
# the exact-math split (SPLIT-RULE.txt): one switch alone, or the switches of $R/subset.pick (e.g. "sdpa,vae")
one() { case $1 in agmm) export MINIMAX_H3_AGMM_MODE=accurate ;; qkv) export MINIMAX_H3_QKV_MM_FIDELITY=hifi4 ;;
  ffup) export MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 ;; sdpa) export MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 ;;
  vae) export H3_VAE_DECODER_MM_FIDELITY=HiFi4 ;; *) die "no exactness switch named $1" ;; esac; }
case $LABEL in *-split_*|*-subset)
  unset MINIMAX_H3_AGMM_MODE MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY H3_VAE_DECODER_MM_FIDELITY ;;
esac
case $LABEL in
  *-split_*) one ${LABEL##*-split_} ;;
  *-subset) T1048_SUBSET=$(head -1 $R/subset.pick 2>/dev/null); [ -n "$T1048_SUBSET" ] || die "no pick in $R/subset.pick"
    export T1048_SUBSET; for x in ${T1048_SUBSET//,/ }; do one $x; done ;;
esac
# the QKV confirm (CONFIRM-RULE.txt): cq_base is the served math, cq_qkv adds QKV hifi4 alone
case $LABEL in *-cq_qkv) one qkv ;; esac
# turbo6: arm S is the attention as serving runs this job, so sulphur's serving switches are set before the load
case $LABEL in turbo6-*)
  export H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160 ;;
esac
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
  echo "[t1048] restored $l from $src"
done
DRIVER=drive_t1048.py; CASES=cases.json
case $LABEL in *-lr|*-r4) DRIVER=drive_lr1048.py; CASES=cases-lr.json ;; esac
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de"
NEED="$NEED $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32"
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $D/$CASES $D/$DRIVER $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
bad=$(find $R/dit_cache -maxdepth 4 -xtype l | head -3)
[ -z "$bad" ] || die "broken links in $R/dit_cache: $bad"
[ -w $R/tmp ] && [ -w $R/out ] || die "$R/tmp or $R/out not writable"
O=$R/out/${SHA:0:12}-$LABEL
if [ $CHECK = 1 ]; then echo "[t1048] inputs ok for $LABEL at $want (out: $O)"; exit 0; fi
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1048_ROOT=$O T1048_CASES=$D/$CASES T1048_LABEL=$LABEL
export T1048_DEADLINE=$((END - 30)) T1048_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1048_job.py
cp $D/$DRIVER $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1048] job=$T1048_JOB label=$LABEL host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX_H3_|H3_|LTX_|T1048_|TT_DIT_|TT_METAL_|HF_HUB_OFFLINE=|PYTHONPATH=)' | grep -viE '^[^=]*(TOKEN|SECRET|PASSWORD|KEY)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1048 2>&1 | tee run.last.log | tee -a run.log; prc=${PIPESTATUS[0]}
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
gens=$(ls $O/*.mp4 2>/dev/null | grep -vc tmp)
echo "[t1048] rc=$prc passed=$ok clips=$gens done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no) job_s=$(($(date +%s) - T0))" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1048_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || [ "$prc" = 124 ] || [ "$prc" = 130 ] || [ "$prc" = 143 ]; then echo "T1048_EXIT=7"; exit 7; fi
echo "T1048_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1048_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
