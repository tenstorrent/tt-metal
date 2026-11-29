#!/bin/bash
# t1007 blx04 broker job (#997's run997.sh): one model load on a ref2va pipeline as sulphur's F3 worker has it (a t2va
# one for a plan of t2va- cells) with Mystic as served (/home/sulphur/models/v1/v1tm.safetensors, fuse 0.75, read
# only), one plan of drive_t1007.py, clips exported.
#   run1007.sh <label> <commit> [budget seconds, default 570]
# Label qconv is the one job that converts the 0.25 file's weights (coordinator update 23:05 PST 11-28: sulphur's
# converted folder reaches blx04 last, so we convert once ourselves, for task 997's rows too): the pipeline is
# built, no clip rendered. The weights are written on the device (models/tt_dit/utils/cache.py: no CPU route), and
# the write alone took sulphur's worker 501 s and 527 s for its two Mystic folders, so it cannot fit a 600 s job:
# this label alone has a 900 s job and an 860 s budget (never 1200: user msg 945). It holds
# flock /home/smarton/fasth3/data/shared/v1tm025.lock from before the build until CONVERTED.ok is written.
#   plan: <label>.plan beside this script; cases: /home/smarton/fasth3/data/t1007/fixtures/cases.json
# Python comes from the tree snapshot prep1007.sh made of <commit>; the binaries from #889's built landing worktree,
# whose ttnn and tt_metal equal that commit: no new build. Data root, kernel cache, converted-weight links and
# fixtures are our own (/home/smarton/fasth3/data/t1007). Output: out-<sha12>/ there; job log in batch-<label>/.
# Ends itself before the broker's 600 s limit. Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: every clip of the plan is there; 7: out of time or preempted, a rerun resumes; else failed.
set -o pipefail
LABEL=${1:?label}; SHA=${2:?commit}
CAPB=570; CONVERT=0; case $LABEL in qconv) CAPB=860; CONVERT=1 ;; esac
BUDGET=${3:-$CAPB}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1007; D=$P/t1007
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
die() { echo "[t1007] $*"; echo "T1007_EXIT=3"; exit 3; }
[ "$BUDGET" -le $CAPB ] || die "budget $BUDGET over $CAPB"
T0=$(date +%s); END=$((T0 + BUDGET))
PLAN=$(cat $D/$LABEL.plan) || die "no $LABEL.plan"
STEM=v1tm; O=$R/out-${SHA:0:12}; EXPORT=1; PROOF=0
CASES=$R/fixtures/cases.json
SIZE=40222982784; WHAT="the 0.75-fused Mystic file the first rows are for"
# q* labels: Mystic fused at 0.25, as sulphur serves it from 11-29 (user msg 1613); prepq1007.sh records its size,
# links its converted weights and writes the cases with portrait first frames. Output: out025-<sha12>/.
case $LABEL in q*) STEM=v1tm025; O=$R/out025-${SHA:0:12}; CASES=$R/fixtures/cases025.json
  SIZE=$(cat $R/fixtures/v1tm025.size 2>/dev/null) || die "no fixtures/v1tm025.size: prepq1007.sh has not run"
  WHAT="the 0.25-fused Mystic file prepq1007.sh recorded" ;; esac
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
unset CI H3_SOL_ATTN H3_SOL_POOLED H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
K=$R/dit_cache
export TT_DIT_CACHE_DIR=$K MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$K/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$STEM.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
if [ $STEM = v1tm025 ]; then  # sulphur may move the file between its two folders: resolved again at each job start
  source $D/file025.sh
  file025 || die "v1tm025.safetensors is in neither folder as a whole file (${PART025:-no .part})"
  H3_TRANSFORMER_FILE=$FILE025
  [ "$(header025 $FILE025)" = "$(cut -d' ' -f1 $R/fixtures/v1tm025.digest)" ] || die "$FILE025 has another header hash than prepq1007.sh recorded"
fi
[ "$(stat -Lc %s $H3_TRANSFORMER_FILE)" = "$SIZE" ] || die "$H3_TRANSFORMER_FILE is not $WHAT"
LEAF=$E/comfy_pruned_${STEM}_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
SH=/home/smarton/fasth3/data/shared/v1tm025
if [ $CONVERT = 1 ]; then
  [ "$(readlink -f $(dirname $LEAF))" = $SH/$(basename $(dirname $LEAF)) ] || die "$(dirname $LEAF) is no link into $SH: prepq1007.sh has not run"
  exec 9>> $SH.lock
  flock -w 20 9 || { echo "[t1007] $SH.lock is held: another conversion runs"; echo "T1007_EXIT=7 (a rerun resumes)"; exit 7; }
  if [ -s $SH/CONVERTED.ok ] && [ -e $LEAF/cache_dict.json ]; then echo "[t1007] already converted: $(head -1 $SH/CONVERTED.ok)"; echo "T1007_EXIT=0"; exit 0; fi
  rm -rf $SH/$(basename $(dirname $LEAF))/.$(basename $LEAF).staging-*  # what a killed try of ours left: the lock is held
else NEED="$NEED $LEAF/cache_dict.json"; fi
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7"
NEED="$NEED $CASES $D/drive_t1007.py $D/fasth3_ab.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || die "missing $f"; done
rm -f $O/stopped $O/done_$LABEL
OUT=$O/batch-$LABEL; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T1007_ROOT=$O T1007_PLAN=$PLAN T1007_CASES=$CASES T1007_DIR=$D T1007_LABEL=$LABEL
export T1007_CONVERT=$CONVERT T1007_EXPORT=$EXPORT T1007_TRACE_PROOF=$PROOF T1007_DEADLINE=$((END - 40)) T1007_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1007.py
cp $D/drive_t1007.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1007] label=$LABEL plan=$PLAN budget=$BUDGET job=$T1007_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T1007|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1007 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t1007] $LABEL rc=$prc passed=$ok done=$([ -e $O/done_$LABEL ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no)" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done_$LABEL ] && [ $CONVERT = 1 ]; then
  n=$(ls $LEAF | wc -l)
  [ -e $LEAF/cache_dict.json ] && [ "$n" -ge 500 ] || { echo "[t1007] no whole converted folder at $LEAF ($n files)" | tee -a run.log; echo "T1007_EXIT=8"; exit 8; }
  printf 'source sha256 %s  %s  %s bytes\nfiles %s  size %s  folder %s\nwritten %s by FastH3 task 1007, blx04 job %s, code %s\nuse: link <TT_DIT_CACHE_DIR>/minimax-h3/%s to %s (one copy: never copy it)\n' \
    "$(cut -d' ' -f1 $R/fixtures/v1tm025.sha256)" $H3_TRANSFORMER_FILE $SIZE $n "$(timeout 60 du -sh $LEAF | cut -f1)" $(readlink -f $LEAF) \
    "$(TZ=America/Los_Angeles date '+%F %H:%M %Z')" "$T1007_JOB" ${want:0:12} $(basename $(dirname $LEAF)) $(readlink -f $(dirname $LEAF)) > $SH/CONVERTED.ok.new
  mv $SH/CONVERTED.ok.new $SH/CONVERTED.ok; echo "[t1007] $(head -2 $SH/CONVERTED.ok | tr '\n' ' ')" | tee -a run.log
fi
if [ $ok = 1 ] && [ -e $O/done_$LABEL ]; then echo "T1007_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || grep -q "KeyboardInterrupt" run.last.log; then echo "T1007_EXIT=7 (a rerun resumes)"; exit 7; fi
echo "T1007_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1007_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
