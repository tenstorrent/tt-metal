#!/bin/bash
# Task 2058: one blx04 broker job = one arm and one phase of the matched Sol A/B (his tree beside ours).
#   job2058.sh <arm> <phase> <budget seconds>
# Arms: hfs/hfd his tree Flash Sol/dense, hhs/hhd his tree HyperFlow Sol/dense (his tree = tt-metal main
# a1a797985f28, unchanged: the labelled proxy for Console), ofd/ofc ours Flash as served / with his Sol settings,
# ohd/ohc/ohk ours HyperFlow as served / with his Sol settings / with the card's set-up.
# Phases: p4 = the 4 s pilots (hedgehog seed 44, then three text cases seed 42), p4x = their seeds 43-44, p10 = the 10 s tracker cases. A clip on disk is skipped, so a resend resumes.
# Exit 0 = the phase is complete, 7 = more to do (send again), 6 = failed.
set -uo pipefail
START=$(date +%s)
ARM=${1:?arm}; PHASE=${2:?phase}; BUDGET=${3:?budget}
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "job2058: budget 150..570, got $BUDGET"; exit 2; }
Q=/home/smarton/fasth3/data/t2058; D=$Q/job; O=$Q/out/$ARM
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; MP=/home/smarton/models/minimax-h3; F=/home/smarton/fasth3/data/flash
AD=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
CASES=$D/cases1762t.json; PIC=/home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607
FRAME=$PIC/ex4-first.png; END=$PIC/ex4-last.png; VOICE=; TASK=t2va
VO=/home/smarton/fasth3/data/flash-voice-authors/in/voice   # task 2064: first.png, last.png, voice.wav, prompt.txt
case $ARM in
  hfs) STACK=his; MODEL=flash; SOL=his;;
  hfd) STACK=his; MODEL=flash; SOL=none;;
  hhs) STACK=his; MODEL=hf; SOL=his;;
  hhd) STACK=his; MODEL=hf; SOL=none;;
  ofd) STACK=ours; MODEL=flash; SOL=none;;
  ofc) STACK=ours; MODEL=flash; SOL=console;;
  ohd) STACK=ours; MODEL=hf; SOL=none;;
  ohc) STACK=ours; MODEL=hf; SOL=console;;
  ohk) STACK=ours; MODEL=hf; SOL=card;;
  # pair arms (pairjob2058.sh): both in one broker job, fresh rows of that submit; the digit is the submit's try
  phs[1-3]) STACK=his; MODEL=hf; SOL=his;;
  poc[1-3]) STACK=ours; MODEL=hf; SOL=console;;
  # 10 at once (update of 04:34 PST): ours, loaded as served; the driver sets the arm's Sol keys per request
  bh) STACK=ours; MODEL=hf; SOL=none;;
  bf) STACK=ours; MODEL=flash; SOL=none;;
  # task 2064 (the modes left of task 2058), the voice scene: hvs his tree with server change 5712's six switches,
  # ovd ours as served, ovc ours with his Sol settings
  hvs) STACK=his; MODEL=flash; SOL=his;;
  ovd) STACK=ours; MODEL=flash; SOL=none;;
  ovc) STACK=ours; MODEL=flash; SOL=console;;
  *) echo "job2058: unknown arm $ARM"; exit 2;;
esac
case $ARM:$PHASE in ?v?:v?) ;; ?v?:*|*:v?) echo "job2058: arm $ARM and phase $PHASE do not go together"; exit 2;; esac
[ $ARM:$PHASE = hvs:vv ] && { echo "job2058: unsupported: the proxy's tree has no anchored reference picture and refuses keyframes with references"; exit 2; }
case $ARM:$PHASE in b?:b?) ;; b*|*:b?) echo "job2058: arm $ARM and phase $PHASE do not go together"; exit 2;; esac
case $ARM:$PHASE in bh:br|bh:bw) echo "job2058: the reference batches br and bw are Flash only (arm bf)"; exit 2;; esac
case $PHASE in
  # p4 = ltx-rt-mac's contract of 02:22 PST: (a) hedgehog ex4 start picture seed 44, then (b) cafe, library, doorstep text seed 42
  p4) PLAN="ex4-n107-i-s41,ex4-n107-i-s44,st1-n107-t-s41,st1-n107-t-s42,st2-n107-t-s42,st3-n107-t-s42";;
  # p4x = seeds 43-44 of the text pilots: only for a case that told the arms apart (not in the chain by default)
  p4x) PLAN="st1-n107-t-s41,st1-n107-t-s43,st1-n107-t-s44,st2-n107-t-s43,st2-n107-t-s44,st3-n107-t-s43,st3-n107-t-s44";;
  p10) PLAN="st1-n243-t-s41,st1-n243-t-s42,st1-n243-t-s43,st1-n243-t-s44,ex4-n243-e-s41,ex4-n243-e-s42,ex4-n243-e-s43,ex4-n243-e-s44";;
  # pt / pe = the 10 s text / first + last cases alone, for the same-submit pair
  pt) PLAN="st1-n243-t-s41,st1-n243-t-s42,st1-n243-t-s43,st1-n243-t-s44";;
  pe) PLAN="ex4-n243-e-s41,ex4-n243-e-s42,ex4-n243-e-s43,ex4-n243-e-s44";;
  # bt / be = 10 requests at once, text / first + last: as served, then with his Sol settings, one model load
  bt) PLAN="st1-n243-t-s42"; BATCH=10; [ $MODEL = hf ] && EST=19.9,13.2 || EST=14.2,9.5;;
  be) PLAN="ex4-n243-e-s42"; BATCH=10; [ $MODEL = hf ] && EST=23.3,14.6 || EST=15.2,11.2;;
  # task 2064, 10 s on the voice scene, seed 41 untimed: vr = picture references (ref2va weights), vv = first + last
  # with a voice (ref2va weights, ours only), vt = the text twin, vb = the text twin and the first + last twin
  # task 2064, 10 requests at once on the voice scene (arm bf, ref2va weights; estimates = the single-clip rows of
  # jobs 413 / 410 and 415 / 414): br = picture references, bw = first + last with a voice
  br) PLAN="vo-n243-r-s42"; BATCH=10; TASK=ref2va; EST=17.3,13.5;;
  bw) PLAN="vo-n243-v-s42"; BATCH=10; TASK=ref2va; VOICE=$VO/voice.wav; EST=17.2,13.0;;
  vr) PLAN="vo-n243-r-s41,vo-n243-r-s42,vo-n243-r-s43,vo-n243-r-s44"; TASK=ref2va;;
  vv) PLAN="vo-n243-v-s41,vo-n243-v-s42,vo-n243-v-s43,vo-n243-v-s44"; TASK=ref2va; VOICE=$VO/voice.wav;;
  vt) PLAN="vo-n243-t-s41,vo-n243-t-s42,vo-n243-t-s43,vo-n243-t-s44";;
  vb) PLAN="vo-n243-t-s41,vo-n243-t-s42,vo-n243-t-s43,vo-n243-t-s44,vo-n243-e-s41,vo-n243-e-s42,vo-n243-e-s43,vo-n243-e-s44";;
  *) echo "job2058: unknown phase $PHASE"; exit 2;;
esac
case $PHASE in v?|br|bw) CASES=$D/cases2064.json; FRAME=$VO/first.png; END=$VO/last.png;; esac
MAXT=4; MAXTO=3; [ $ARM = hvs ] && { MAXT=10; MAXTO=10; }   # hvs: a cold ref2va build over several jobs of 570 s (5712: 2812 s cold boot)
if [ $STACK = his ]; then
  W=$Q/tree-a1a797985f28; B=/home/smarton/fasth3/data/builds/1494da6f215e; CACHE=$Q/dit_his; SHA=a1a797985f28
else
  W=$Q/tree-0f426385c2fe; B=/home/smarton/fasth3/data/builds/91b739f8f40b; CACHE=$Q/dit_ours; SHA=0f426385c2fe
fi
DRV=$D/drive2058.py
for f in $W/pytest.ini $B/build_Release/lib $CACHE/minimax-h3 $DRV $CASES $FRAME $END $MP $F/fl2va_bf16 $AD ${VOICE:+$VOICE}; do
  [ -e $f ] || { echo "job2058: missing $f"; exit 3; }
done
[ $TASK = t2va ] || [ -e $F/ref2va_bf16 ] || { echo "job2058: missing $F/ref2va_bf16"; exit 3; }
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
unset MINIMAX_H3_SOL_ATTN MINIMAX_H3_SOL_TAU MINIMAX_H3_SOL_SINK MINIMAX_H3_SOL_PREFIX MINIMAX_H3_SOL_LENGTH_TENSOR \
  MINIMAX_H3_SOL_K_CHUNK MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED H3_SOL_DENSE_BLOCKS \
  TT_METAL_OPERATION_TIMEOUT_SECONDS MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_WARMUP_SKIP_DECODE_WARM \
  MINIMAX_H3_DIT_FSDP
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE MINIMAX_H3_FLASH_PATH=$F
LEAF_NOTE=
if [ $STACK = his ]; then
  # as his server change 5712 sets it (Flash runner): ring, Sol on, tau 1.25, length tensor; dense = Sol keys unset
  export MINIMAX_H3_TOPOLOGY=ring
  [ $SOL = his ] && export MINIMAX_H3_SOL_ATTN=1 MINIMAX_H3_SOL_TAU=1.25 MINIMAX_H3_SOL_LENGTH_TENSOR=1
  # the other two keys 5712 sets for its Flash runner (they bear on reference jobs)
  [ $ARM = hvs ] && export MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 MINIMAX_H3_DIT_FSDP=0
else
  # as served on today's tip (task 2056's job env), then the arm's Sol keys
  export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
  export MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
  [ $SOL = console ] && export H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0 H3_SOL_DENSE_LAYERS=0
  [ $SOL = card ] && export H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=2
fi
mkdir -p $Q/cwd $Q/tmp $O /home/smarton/fasth3/private/t2058/$ARM
rm -f $O/stop
[ -e $O/complete-$PHASE ] && { echo "job2058: $ARM $PHASE complete already"; exit 0; }
[ -e $O/failed-$PHASE ] && { echo "job2058: $ARM $PHASE failed earlier: $(head -c 300 $O/failed-$PHASE)"; exit 6; }
TRIES=$(( $(cat $O/tries-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TRIES > $O/tries-$PHASE
LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
if [ $STACK = his ] && [ $MODEL = hf ] && [ $TRIES -gt 2 ] && [ ! -s $O/setup.jsonl ] && [ ! -e $Q/hh-leaf-borrowed ] \
   && [ ! -e $CACHE/minimax-h3/$LEAF ] && ! ls $CACHE/minimax-h3/*hyperflow*/*/cache_dict.json >/dev/null 2>&1; then
  # his tree did not finish its own HyperFlow weight leaf in two jobs: take our tree's leaf of the same name (labelled)
  cp -al /home/smarton/fasth3/data/t2028/dit_cache/minimax-h3/$LEAF $CACHE/minimax-h3/ && echo "try $TRIES of $ARM" > $Q/hh-leaf-borrowed
fi
[ -e $Q/hh-leaf-borrowed ] && [ $STACK = his ] && [ $MODEL = hf ] && LEAF_NOTE="HyperFlow leaf borrowed from our tree's cache, unverified"
if [ $TRIES -gt $MAXT ] && [ ! -s $O/setup.jsonl ]; then
  echo "the pipeline of $ARM was not built in $MAXT jobs of 570 s (cold weight or kernel build does not fit)" > $O/failed-$PHASE
  cat $O/failed-$PHASE; exit 6
fi
JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2058 AICLK $1 $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ') load $(cut -d' ' -f1-3 /proc/loadavg) $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
aiclk "start $ARM $PHASE try $TRIES job $JOB"
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "job2058: only $left s left"; exit 7; }
RUNLOG=$O/run-$PHASE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  export T2058_STACK=$STACK T2058_MODEL=$MODEL T2058_LABEL=$ARM T2058_JOB=$JOB T2058_PLAN=$PLAN T2058_ROOT=$O
  export T2058_KEEP=/home/smarton/fasth3/private/t2058/$ARM T2058_DEADLINE=$JDL T2058_STOP_FILE=$O/stop T2058_CASES=$CASES
  export T2058_TASK=$TASK T2058_VOICE=$VOICE
  export T2058_FRAME=$FRAME T2058_END=$END T2058_ADAPTER=$AD T2058_FLASH=$F T2058_SHA=$SHA
  export T2058_NO_LEAF=0 T2058_LEAF_NOTE="$LEAF_NOTE"
  export T2058_BATCH=${BATCH:-0} T2058_BATCH_ARMS=served,hissol T2058_BATCH_EST=${EST:-0,0}
  exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W \
    -p conftest -sv -p no:cacheprovider $DRV -k test_t2058 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
wait $PID; rc=$?
[ -e $O/stop ] && { wait $PID; rc=$?; }
aiclk "end rc $rc"
grep -n -m 3 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300
grep -E "^T2058 " $RUNLOG | cut -c1-900 | tail -n 40
grep -E "^T2058 BATCH " $RUNLOG | cut -c1-1500
if [ -e $O/done ] && [ $rc = 0 ] && [ ${BATCH:-0} -gt 0 ]; then
  n=$(grep -c -E "\"row\": \"batch\", \"tag\": \"$ARM-${PLAN%-s*}\", \"arm\": \"[a-z]+\", \"job\": \"$JOB\"" $O/batch.jsonl)
  [ "$n" = 2 ] && { echo "$JOB" > $O/complete-$PHASE; echo "job2058: $ARM $PHASE complete, both arms in job $JOB"; exit 0; }
elif [ -e $O/done ] && [ $rc = 0 ]; then
  n=0; for t in ${PLAN//,/ }; do [ -e $O/$ARM-$t.json ] && n=$((n + 1)); done
  want=$(echo $PLAN | tr ',' '\n' | wc -l)
  [ $n = $want ] && { echo "$JOB" > $O/complete-$PHASE; echo "job2058: $ARM $PHASE complete, $n clips"; exit 0; }
fi
echo "---- last 20 lines of $RUNLOG"; tail -n 20 $RUNLOG | cut -c1-400
if [ -e $O/stopped ] && [ $rc = 0 ]; then exit 7; fi
if grep -q -E "Failed: Timeout \(>" $RUNLOG; then   # a cold clip that did not fit (kernels now on disk): send again, at most 3 times
  TO=$(( $(cat $O/timeouts-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TO > $O/timeouts-$PHASE
  [ $TO -lt $MAXTO ] && exit 7
  echo "$MAXTO jobs ran into the job's time limit inside one clip (cold build of $ARM does not fit in 570 s)" > $O/failed-$PHASE
  exit 6
fi
ERRS=$(( $(cat $O/errors-$PHASE 2>/dev/null || echo 0) + 1 )); echo $ERRS > $O/errors-$PHASE
if [ $ERRS -ge 2 ]; then
  { echo "two jobs ended with an error; first error line of the last:"; grep -n -m 1 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300; } > $O/failed-$PHASE
  exit 6
fi
exit 7
