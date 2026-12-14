#!/bin/bash
# t1831, box side for yyz2-d30u08 (from tt-project/t1818/job1818.sh and job1831.sh). One device job = one arm = one
# model load, sent through the box's broker (tt-device-mcp run-bg, preemptable, at most 600 s) while the sender holds
# the shared box lock, on ltx-rt b5fe2096ada7's Python tree over build
# a29b7b89691c, the tree and build arms a, e and w ran on: LightX2V, reference sheet + anchored start picture as it is,
# seeds 42-44, 8 forwards.
#   jobb1831.sh <arm e6|s7|v11|ep> <budget s 150..570> <job tag>   (log and exit code: $T/jobs/job-<tag>.{log,rc})
#   e6   ref2v 8-step v1.0 file, strength 1.0, shifts 6 / 3       s7  the same file, strength 0.7, shifts 12 / 3
#   v11  ref2v 8-step v1.1 file, strength 1.0, shifts 12 / 3      ep  the v1.0 file, strength 1.0, shifts 12 / 3,
#                                                                     H3_SOL_ATTN=1 (the lightx2v-ref schedule values)
# e6 and ep load the device weights arm e of task 1818 built (v1.0 at strength 1.0); s7 and v11 build theirs on their
# first load (about 6 min on this box), so their first job may end before the last clip: it is then sent once more.
# Exit: 0 all clips of the arm done   7 stopped at a clip boundary or by the budget (send again)
#       75 box or lock not free, nothing opened   3 a file is missing   4 chips not all there   6 the run failed
set -uo pipefail
ARM=${1:?arm}; BUDGET=${2:?budget}; JT=${3:?job tag}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1831; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7
DRV=$Q/drive1831.py; O=$Q/out; C=$T/cache/dit
mkdir -p $T/jobs; exec > >(tee $T/jobs/job-$JT.log) 2>&1; trap 'echo $? > $T/jobs/job-$JT.rc' EXIT
SOL=
case $ARM in
e6 | s7) AD=$T/models/lightx2v-h3-turbo; ADF=$AD/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors ;;
v11) AD=$Q/models-v11; ADF=$AD/minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors ;;
ep) AD=$T/models/lightx2v-h3-turbo; ADF=$AD/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors; SOL="H3_SOL_ATTN=1" ;;
*) echo "arm e6, s7, v11 or ep"; exit 3 ;;
esac
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "jobb1831: not yyz2-d30u08"; exit 3; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 3; }
{ [ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ]; } || { echo "no READY, or HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $Q/in/sheet.png $Q/in/first.png $Q/in/prompt.txt $O/sharp-a.json $ADF \
  $W/COMMIT $W/pytest.ini $B/build_Release/lib $T/models/minimax-h3/transformer_ref \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
[ "$(stat -c %s $ADF)" = 1383677808 ] || { echo "adapter size"; exit 3; }
[ "$(cut -c1-12 $W/COMMIT)" = b5fe2096ada7 ] || { echo "tree"; exit 3; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "jobb1831: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; echo "device mask from the broker: set"
else
  MASK=; echo "device mask from the broker: not set"
fi
mkdir -p $Q/cwd $O $T/tmp/job $T/cache/jit $C $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || echo "chips open in: $H" | head -n 4
H=$(echo "$H" | grep -v -E "tt-device|broker" | grep open); [ -z "$H" ] || { echo "chips held by a process that is not the broker: nothing opened"; exit 75; }
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1831"
echo "jobb1831 arm $ARM budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST, raid free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
echo "device weights of the 8-step files before the run: $(ls $C/minimax-h3 2> /dev/null | grep -E 'ref2v_turbo_8step_v1' | tr '\n' ' ')"
S=$O/st-$ARM; mkdir -p $S; [ ! -e $O/stop ] || mv $O/stop $O/stop.old
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
{ [ -e $S/done ] || [ -e $S/failed ]; } && { echo "jobb1831: arm $ARM already $(ls $S | grep -E '^(done|failed)$' | head -1)"; exit 0; }
left=$((DL - $(date +%s)))
[ $left -ge 120 ] || { echo "jobb1831: $left s left, not started"; exit 7; }
RUNLOG=$O/run-$ARM-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$C $SOL $MASK \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  T1831_ROOT=$O T1831_IN=$Q/in T1831_ADAPTERS=$AD T1831_DEADLINE=$DL T1831_ARM=$ARM T1831_REF_A=$T/t1810/out/a \
  T1831_SHA=b5fe2096ada7 T1831_BUILD=a29b7b89691c \
  nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!
while kill -0 $PID 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
  sleep 20 > /dev/null 2>&1 < /dev/null &
  wait $!
  echo "hb $(($(date +%s) - START)) s: $(tail -n 1 $RUNLOG 2> /dev/null | cut -c1-140)"
done
wait $PID; rc=$?
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1831 (ROW|LEVEL|loaded|stops|FAILED|SHARP-A)|packed sequence|turbo adapter .*merged|Cache does not exist|Writing cache" $RUNLOG | cut -c1-900 | head -n 40
tail -n 20 $RUNLOG | cut -c1-300
echo "jobb1831 run rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg), raid free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' '), stop asked $STOP"
# a build that the time limit cut leaves a hidden staging folder inside its entry (never read as whole): removed here,
# only in the 8-step reference entries this task and task 1818 made, while our run is over and job.lock is still ours
for d in $C/minimax-h3/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_8step_v1.*_x*/.*.staging-*; do
  [ -d "$d" ] && { echo "cut build left $(du -s -BG "$d" 2> /dev/null | cut -f1) in $(basename "$(dirname "$d")"): removed"; rm -rf "$d"; }
done
{ [ -e $S/done ] || [ -e $S/failed ]; } && exit 0
{ [ $rc = 0 ] || [ -e $S/stopped ]; } && exit 7
exit 6
