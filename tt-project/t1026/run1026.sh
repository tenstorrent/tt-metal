#!/bin/bash
# t1026 copy of t1022's run1022.sh: the same job on the user's old test cases (this folder's cases.json, 4 prompts x
# seeds 42-44) with this folder's drive_t1026.py. One label, oldcases: arms D, F, T, S (drive_t1026.py), clips
# <arm>_ex<case>_s<seed>.mp4 in /home/smarton/fasth3/data/t1022/out/<sha12>-oldcases/. The snapshot, binaries, kernel
# cache and converted weights are t1022's, read as they are. The rest of this text is t1022's.
#   run1026.sh <commit> [label, default oldcases] [budget seconds, default 570]
#
# t1022 blx04 broker job (from t1020's run1020.sh): one model load of 10Eros-Max v1.0 Turbo, the file sulphur serves
# (/home/sulphur/models/v1/v1t.safetensors, read in place), with warmup=False, then the 10 s text clip at 4 forwards
# on the camera-move prompts of cases.json (seed N with prompt N), each arm one untimed clip and then its seeds timed
# and exported as mp4 (drive_t1022.py).
#   run1022.sh <commit> [label, default first2] [budget seconds, default 570]
#   first2: A (every switch unset: the head's default, 2 low-res forwards and 2 dense full-resolution ones) on seeds
#           0, 1, 2, 3, 5, 7, 8, 16, then S (H3_SOL_COUNT_LOWRES=1 only: forward 4 sparse) on seeds 0-19.
#   sol:    P (every switch unset on the head whose default runs forward 4 sparse) on seeds 0, 1, 2, 3, 5, 7, 8, 16:
#           the default path of that head, to set beside arm S's clips of the first2 job.
# Python comes from the tree snapshot prep1022.sh made of <commit> (/home/smarton/fasth3/data/t1022/tree-<sha12>); the
# binaries from #889's built tree, whose ttnn and tt_metal equal that commit: no new build. Kernel cache: a copy of
# t1020's. Converted weights: /home/smarton/fasth3/data/t1022/dit_cache (links to the ones #828 converted; nothing
# is converted here).
# Output: /home/smarton/fasth3/data/t1022/out/<sha12>-<label>/ (results.jsonl and setup.jsonl are appended to, clips
# <arm>_s<seed>.mp4); job logs in its batch/. Ends itself before the broker's 600 s limit (the budget). Disk is
# checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed and every arm is on disk; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:-oldcases}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1022; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1022] $*"; echo "T1022_EXIT=3"; exit 3; }
# the snapshot is named by 12 characters of the commit; a shorter <commit> finds it by prefix (job 259 died on an 11-character one)
W=$(ls -d $R/tree-${SHA:0:12}* 2>/dev/null | head -1); [ -n "$W" ] || die "no tree snapshot of $SHA under $R"
SHA=${W##*/tree-}
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
T0=$(date +%s); END=$((T0 + BUDGET))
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
unset CI H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE T1022_ARMS H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
# 10Eros-Max v1.0 Turbo: the file task 951's clips were scored on (t875's run875.sh) and the one sulphur serves
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_v1t_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $D/cases.json $D/drive_t1026.py $D/fasth3_ab.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
# chain1026.sh runs this check on the host before each resubmit (job 529 died on it after half an hour of queue)
[ -z "$T1026_CHECK_ONLY" ] || { echo "[t1026] inputs ok"; exit 0; }
O=$R/out/${SHA:0:12}-$LABEL
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1022_ROOT=$O T1022_CASES=$D/cases.json T1022_DIR=$D
case $LABEL in
  oldcases) export T1022_ARMS=D,T ;;  # F and S dropped (coordinator update of 21:18 PST 11-29, message id 1761)
  *) die "label $LABEL: oldcases" ;;
esac
export T1022_DEADLINE=$((END - 40)) T1022_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1026_job.py
cp $D/drive_t1026.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1022] job=$T1022_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T1022|PYTHONPATH)' | grep -viE '^[^=]*(TOKEN|SECRET|PASSWORD|KEY)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1022 2>&1 | tee run.last.log | tee -a run.log; prc=${PIPESTATUS[0]}  # run.log line by line: a stopped job leaves its lines too (the path proof reads them)
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
gens=$([ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0)
echo "[t1022] rc=$prc passed=$ok clips=$gens done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no) job_s=$(($(date +%s) - T0))" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1022_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || [ "$prc" = 124 ] || [ "$prc" = 130 ] || [ "$prc" = 143 ]; then echo "T1022_EXIT=7"; exit 7; fi
echo "T1022_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1022_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
