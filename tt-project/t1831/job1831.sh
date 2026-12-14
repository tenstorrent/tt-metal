#!/bin/bash
# t1831, box side (yyz2-d35u02; from tt-project/t1818/job1818.sh). One device job = one arm = one model load, through
# the box's broker (tt-device-mcp run-bg, preemptable, at most 600 s), on ltx-rt b5fe2096ada7's Python tree over build
# 7521c0d87053: LightX2V, reference sheet + anchored start picture as it is, seeds 42-44, 8 forwards.
#   job1831.sh <arm e6|s7|v11|ep> <budget s 150..570> <job tag>
#   e6   ref2v 8-step v1.0 file, strength 1.0, shifts 6 / 3       s7  the same file, strength 0.7, shifts 12 / 3
#   v11  ref2v 8-step v1.1 file, strength 1.0, shifts 12 / 3      ep  the v1.0 file, strength 1.0, shifts 12 / 3,
#                                                                     H3_SOL_ATTN=1 (the lightx2v-ref schedule values)
# A new file or strength builds its device weights on its first load, so the first job of e6, s7 and v11 may end with
# no clip. The weights go to our own cache folder ($Q/cache/dit: links to the lane's shared parts, our transformers).
# The host process is pinned to CPUs 0-7,56-63 (tasks 1825 and 1792 render on 8-55).
# State (written to $Q/jobs/job-<tag>.rc; the broker gets 0 unless the run itself failed):
#   0 all clips of the arm done   7 stopped at a clip boundary or by the budget (send again)
#   75 box or lock not free, nothing opened   3 a file is missing   4 chips not all there   6 the run failed
set -uo pipefail
ARM=${1:?arm}; BUDGET=${2:?budget}; JT=${3:?job tag}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d35u02; Q=/mnt/raid/smarton/fasth3-t1831; B=$T/build-7521c0d87053; W=$Q/tree-b5fe2096ada7
DRV=$Q/drive1831.py; AD=$Q/models; O=$Q/out; C=$Q/cache/dit
mkdir -p $Q/jobs; LOG=$Q/jobs/job-$JT.log; RCF=$Q/jobs/job-$JT.rc
exec > >(tee -a $LOG) 2>&1
fin() { echo "job1831 state $1 after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg)"; echo $1 > $RCF; [ $1 = 6 ] && exit 6; exit 0; }
SOL=
case $ARM in
e6 | s7) ADF=$AD/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors ;;
v11) ADF=$AD/minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors ;;
ep) ADF=$AD/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors; SOL="H3_SOL_ATTN=1" ;;
*) echo "arm e6, s7, v11 or ep"; fin 3 ;;
esac
[ "$(hostname -s)" = bh-glx-803-d35u02 ] || { echo "job1831: not yyz2-d35u02"; fin 3; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; fin 3; }
{ [ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ]; } || { echo "no READY, or HOLD or NOT-USABLE"; fin 75; }
for f in $DRV $Q/in/sheet.png $Q/in/first.png $Q/in/prompt.txt $O/sharp-a.json $ADF \
  $W/COMMIT $W/pytest.ini $B/build_Release/lib $T/models/minimax-h3/transformer_ref \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python \
  $C/minimax-h3/text_encoder; do
  [ -e $f ] || { echo "missing $f"; fin 3; }
done
[ "$(stat -c %s $ADF)" = 1383677808 ] || { echo "adapter size"; fin 3; }
[ "$(cut -c1-12 $W/COMMIT)" = b5fe2096ada7 ] || { echo "tree"; fin 3; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1831: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; fin 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; echo "device mask from the broker: set"
else
  MASK=; echo "device mask from the broker: not set"
fi
mkdir -p $Q/cwd $O $Q/tmp/job
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; fin 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; fin 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; fin 75; }
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1831"
echo "job1831 arm $ARM budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST, raid free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' ')"
S=$O/st-$ARM; mkdir -p $S; [ ! -e $O/stop ] || mv $O/stop $O/stop.old
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
{ [ -e $S/done ] || [ -e $S/failed ]; } && { echo "job1831: arm $ARM already $(ls $S | grep -E '^(done|failed)$' | head -1)"; fin 0; }
left=$((DL - $(date +%s)))
[ $left -ge 120 ] || { echo "job1831: $left s left, not started"; fin 7; }
RUNLOG=$O/run-$ARM-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$C $MASK $SOL \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  T1831_ROOT=$O T1831_IN=$Q/in T1831_ADAPTERS=$AD T1831_DEADLINE=$DL T1831_ARM=$ARM \
  T1831_SHA=b5fe2096ada7 T1831_BUILD=7521c0d87053 \
  taskset -c 0-7,56-63 nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!
while kill -0 $PID 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
  sleep 20 > /dev/null 2>&1 < /dev/null &
  wait $!
  echo "hb $(($(date +%s) - START)) s: $(tail -n 1 $RUNLOG 2> /dev/null | cut -c1-140)"
done
wait $PID; rc=$?
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1831 (ROW|LEVEL|loaded|stops|FAILED|SHARP-A)|packed sequence|turbo adapter .*merged" $RUNLOG | cut -c1-900 | head -n 40
tail -n 20 $RUNLOG | cut -c1-300
echo "job1831 run rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg), raid free $(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' '), stop asked $STOP"
ls -d $C/minimax-h3/*/ 2> /dev/null | while read -r d; do [ -L "${d%/}" ] || echo "own cache entry: $(basename $d) $(du -s -BG $d 2> /dev/null | cut -f1)"; done
{ [ -e $S/done ] || [ -e $S/failed ]; } && fin 0
{ [ $rc = 0 ] || [ -e $S/stopped ]; } && fin 7
fin 6
