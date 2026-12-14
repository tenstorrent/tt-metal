#!/bin/bash
# t1808, box side (yyz2-d30u08; from tt-project/t1793/job1793.sh).
# One device job = one process = one task of HyperFlow H3 Flash (one model load) and its arms, on the tip's Python
# tree over build a29b7b89691c:
#   vref : task ref2va, arms a (the voice alone) and b (the voice + a start picture only)
#   vpic : task ref2va, arm a2 (the voice + the picture as a plain reference, no start or last picture; RULE-a2.txt)
#   vfl  : task t2va,   arms at (the prompt only) and bt (the prompt + the start picture), the plain twins
#   sheet: task ref2va, arm sm (marked sheet + start + last pictures)
# Built as task 1793 built Flash: ref2va takes MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0, t2va the tree's defaults;
# fsdp off in both (the driver).
#   job1808.sh <vref|vfl|sheet> <budget s 150..570>
# Exit 0: all arms done (an arm that raised counts as done: its row is the error). 7: stopped at a clip boundary, in
# the leaf writer or by the budget (send again). 75: box not free. Else: failed.
set -uo pipefail
SET=${1:?set}; BUDGET=${2:?budget}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=/mnt/raid/smarton/fasth3-t1793; B=$T/build-a29b7b89691c; W=$T/tree-b5fe2096ada7
DRV=$Q/bin/drive1808.py; F=$Q/flash; SHEET=$Q/in/t1808/sheet.png
HARD=1797217740 # 19:09 PST 12-13: no FastH3 job on this box after 19:10 PST
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1808: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
case $SET in
vref) TASK=ref2va; ARMS=a,b; NEED="$Q/in/voice/voice.wav $Q/in/voice/first.png $Q/in/voice/prompt.txt"; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0" ;;
vpic) TASK=ref2va; ARMS=a2; NEED="$Q/in/voice/voice.wav $Q/in/voice/first.png $Q/in/voice/prompt.txt"; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0" ;;
vfl) TASK=t2va; ARMS=at,bt; NEED="$Q/in/voice/first.png $Q/in/voice/prompt.txt"; extra="" ;;
sheet) TASK=ref2va; ARMS=sm; NEED="$SHEET $Q/in/pics/first.png $Q/in/pics/last.png $Q/in/pics/prompt.txt"; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0" ;;
*) echo "set vref|vpic|vfl|sheet"; exit 2 ;;
esac
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $NEED $F/ref2va_bf16/config.json $F/fl2va_bf16/config.json $W/COMMIT $W/pytest.ini $B/build_Release/lib \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = b5fe2096ada7 ] || { echo "tree"; exit 3; }
O=$Q/out/t1808/$SET
mkdir -p $Q/cwd $O $Q/home $T/tmp/job $T/cache/jit $T/cache/dit
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30)); [ $DL -le $HARD ] || DL=$HARD
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1808"
echo "job1808 set $SET task $TASK arms $ARMS budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
[ ! -e "$O/stop" ] || mv "$O/stop" "$O/stop.old"
{ [ -e $O/done ] || [ -e $O/failed ]; } && { echo "job1808 $SET: already $(ls $O | grep -E '^(done|failed)$' | head -1)"; exit 0; }
left=$((DL - $(date +%s)))
[ $left -ge 120 ] || { echo "job1808 $SET: $left s left, not started"; exit 7; }
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 $extra \
  MINIMAX_H3_FLASH_PATH=$F T1808_FLASH=$F T1808_ARMS=$ARMS T1808_TASK=$TASK T1808_ROOT=$O T1808_IN_VOICE=$Q/in/voice \
  T1808_IN_PICS=$Q/in/pics T1808_SHEET=$SHEET T1808_DEADLINE=$DL T1808_SHA=b5fe2096ada7 T1808_BUILD=a29b7b89691c \
  nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; rc=$?
[ $STOP = 1 ] && { wait $PID; rc=$?; }
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1808 (ROW|loaded|stops|FAILED|leaf)|packed sequence" $RUNLOG | cut -c1-520 | head -n 30
tail -n 20 $RUNLOG | cut -c1-300
echo "job1808 $SET rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg)"
{ [ -e $O/done ] || [ -e $O/failed ]; } && exit 0
{ [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
exit 6
