#!/bin/bash
# Task 1949, body of one blx04 broker job: bash run1949.sh <budget s> <label> <plain arms> <voice arms> [check]
# ErosMax fast (v1t) on the ltx-rt tip tree c43101b15110 (build 91b739f8f40b), the Momo start+end picture job (10 s
# 1344x768), seeds 42-44. Two processes one after the other in this job (a pipeline's task is a load-time property:
# plain arms on t2va, voice arms on ref2va), one label folder per job series; a saved clip is not rendered again.
# A 6th argument names another voice file (5th: check, - or plan=<letters>).
# plan=<letters> is the timing job (drive1949.py T1949_PLAN): both arms in this one job, in a folder of this job's own
# (<label>-j<job>), so a job sent again measures both arms again rather than going on after the other job's clips.
# A voice arm whose name ends in 8 (vs8) gets a third process, voice8, built with MINIMAX_H3_AUDIO_T_SHARD=1 (the voice
# encoder's time split, a load-time key); the other voice arms run with it at 0, as serving pins it. Order: plain,
# voice8, voice; the two voice processes keep 330 s, the last one 170 s. The plain process skips the plan's b clips (it has no voice).
# On yyz2-c21u08 (a broker box; the command of templates/broker-box/job.sh, sent with BROKER_BOX_QUIET=1) the kit is in
# <lane folder>/t1949; task 1946's staged tree, build, model folder and v1t are read only, the kernel cache is a copy.
# Exit: 0 every clip is saved, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 2 usage, 75 nothing opened.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; PARMS=${3:?plain arms or -}; VARMS=${4:?voice arms or -}; CHECK=${5:--}; VOICEFILE=${6:-}
case $(hostname -s) in
bh-glx-803-c21u08) source "$(dirname "$0")/c21u08.inc" ;;  # the second box: its own paths, in a file that is only on that box
*)
  Q=/home/smarton/fasth3/data/t1949; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$Q/tree; IN=/home/smarton/fasth3/data/t1912/in
  V1T=/home/sulphur/models/v1/v1t.safetensors; UPS=/home/sulphur/models/v1/upscaler.safetensors; DIT=$Q/dit_cache
  VOICE0=/home/smarton/fasth3/data/t1905/kit/in/voices/male3.wav; MP_PLAIN=/home/smarton/models/minimax-h3; MP_VOICE=$MP_PLAIN
  PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10" ;;
esac
DRV=$Q/job/drive1949.py; VOICE=${VOICEFILE:-$VOICE0}
LEAF=$DIT/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1949: budget $BUDGET is outside 150..570"; exit 2; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $IN/home.png $IN/prompt.txt $V1T $UPS $VOICE $PYBIN/python \
    $LEAF/proj_in.weight.tensorbin $DIT/minimax-h3/text_encoder $Q/job/unset.inc $MP_PLAIN/transformer $MP_VOICE/transformer_ref; do
  [ -e $f ] || { echo "T1949: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
case $CHECK in plan=*) L=$L-j$JOB; export T1949_PLAN=${CHECK#plan=} ;; esac
mkdir -p $Q/cwd $Q/tmp $Q/out/$L $Q/home
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1949: $Q/cwd holds a tree"; exit 3; }
[ -n "$KILL" ] && source $PYBIN/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$DIT H3_TRANSFORMER_FILE=$V1T H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$UPS H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
DL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $DL ] || DL=$((BROKER_JOB_DEADLINE - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools T1949_IN=$IN T1949_VOICE=$VOICE T1949_DEADLINE=$DL T1949_SEEDS=42,43,44
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1949"
if [ "$CHECK" = check ]; then cd $Q/cwd && T1949_ROOT=$Q/out/$L/check T1949_PROC=plain T1949_ARMS=p83 exec $PYT --collect-only -q; fi
# a broker box hides its chips from every run that is not a broker job: nothing is opened then (the check above runs on host cores)
if [ -z "$KILL" ] && [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then echo "T1949: the chips are masked, not a broker job"; exit 75; fi
STOP=0; PID=
trap 'STOP=1; for p in plain voice voice8; do touch $Q/out/$L/$p/stop 2>/dev/null; done' TERM INT
run_proc() {  # <proc> <arms> <deadline>
  local P=$1 A=$2 D=$3 O=$Q/out/$L/$1
  [ "$A" = - ] && return 0
  mkdir -p $O; [ -e $O/done ] && [ -z "$(for a in ${A//,/ }; do for s in 42 43 44; do [ -e $O/done-$a-s$s.json ] || echo x; done; done)" ] && return 0
  rm -f $O/stop $O/failed $O/done
  local left=$((D - $(date +%s)))
  [ $left -ge 120 ] || { touch $O/stopped; return 7; }
  echo "T1949 $L/$P: arms $A, tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  local WARM=
  case ",$A," in *,vs,*|*,vs8,*) WARM="MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=3" ;; esac
  [ $P = plain ] && WARM=
  local SH=0 MP=$MP_VOICE PL=${T1949_PLAN:-}
  [ $P = voice8 ] && SH=1
  [ $P = plain ] && { MP=$MP_PLAIN; PL=${PL//,b/}; }
  local RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && export T1949_ROOT=$O T1949_PROC=${P%8} T1949_ARMS=$A T1949_DEADLINE=$D T1949_PLAN=$PL MINIMAX_H3_MODEL_PATH=$MP \
      MINIMAX_H3_AUDIO_T_SHARD=$SH MINIMAX_H3_WARMUP_SPLIT_VOICE="$WARM" && exec ${KILL:+$KILL $((left + 25))} $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; local r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  echo "T1949 $L/$P: pytest rc $r, $(grep -c . $O/rows.jsonl 2>/dev/null || echo 0) rows, clips $(ls $O 2>/dev/null | grep -c '^clip-.*[0-9]\.mp4$'), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  tail -n 12 $RUNLOG | cut -c1-300
  [ -e $O/done ] && return 0
  { [ $r = 0 ] || [ $r = 124 ] || [ -e $O/stopped ]; } && return 7
  [ ! -e $O/failed ] && grep -qE 'Timeout >|\+\+\+ Timeout' $RUNLOG && return 7
  return 6
}
# one voice process: the plain process gets the time up to the point where it still has its 300 s; two: 330 s for both, 170 s for the last
V0=; V8=
for a in ${VARMS//,/ }; do case $a in -) ;; *8) V8=${V8:+$V8,}$a ;; *) V0=${V0:+$V0,}$a ;; esac; done
KEEP=0; [ -n "$V0$V8" ] && KEEP=300; LAST=0; [ -n "$V0" ] && [ -n "$V8" ] && { KEEP=330; LAST=170; }
run_proc plain "$PARMS" $((DL - KEEP)); r1=$?
r2=0; [ $STOP = 1 ] || { run_proc voice8 "${V8:--}" $((DL - LAST)); r2=$?; }
r3=0; [ $STOP = 1 ] || { run_proc voice "${V0:--}" $DL; r3=$?; }
echo "T1949 end after $(($(date +%s) - START)) s, plain rc $r1, voice8 rc $r2, voice rc $r3"
{ [ $r1 = 6 ] || [ $r2 = 6 ] || [ $r3 = 6 ]; } && exit 6
[ $r1 = 0 ] && [ $r2 = 0 ] && [ $r3 = 0 ] && exit 0
exit 7
