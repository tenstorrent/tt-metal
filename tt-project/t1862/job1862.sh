#!/bin/bash
# t1862, box side (yyz2-d30u08; from tt-project/t1842/job1842.sh): the check before the landing of cfce12888e58.
# One device job, two processes of HyperFlow H3 Flash on a staged Python tree over build a29b7b89691c
# (drive1862.py; 10 s 1344x768, start + last, seed 42), each clip set against the earlier clip of the same request:
#   ref   task ref2va, one model load: s4 s6 v4, three rounds (sheet 4 forwards, sheet 6 forwards, voice 4 forwards).
#         Round 1 compiles, round 2 captures the traces, round 3 runs with every trace at rung 79872 alive.
#   plain task t2va, a model load of its own (a Flash worker holds one task): p4 three times (plain twin, 4 forwards).
# The reference process runs as the serving project's rule builds Flash: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0.
# Not a timing job: the rows carry the chips' clock and the 1-minute host load, and no seconds row comes from it.
#   job1862.sh <tree folder name under the lane folder> <budget s 150..570> [ref] [plain]
# Exit 0: all parts ended. 7: stopped at a clip boundary or by the budget (send again). 75: box not free. Else: failed.
set -uo pipefail
TREE=${1:?tree}; BUDGET=${2:?budget}; shift 2
[ $# -ge 1 ] || set -- ref plain
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1842; S=/mnt/raid/smarton/fasth3-t1793; B=$T/build-a29b7b89691c; W=$T/$TREE
DRV=$Q/bin/drive1862.py; F=$S/flash; E=$Q/out
CMP="s4=$E/tree-cfce12888e58/cs4 s6=$E/tree-cfce12888e58/cs v4=$E/tree-cfce12888e58/c4 p4=$E/tree-721c4cfd08d2/as4"
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1862: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $Q/bin/drive1842.py $S/in/voice/voice.wav $S/in/voice/first.png $S/in/pics/sheet.png $S/in/pics/first.png \
  $E/tree-cfce12888e58/cs4/s42/frames.yuv $E/tree-cfce12888e58/cs/s42/frames.yuv $E/tree-cfce12888e58/c4/s42/frames.yuv \
  $E/tree-721c4cfd08d2/as4/s42/frames.yuv \
  $F/ref2va_bf16/config.json $F/fl2va_bf16/config.json $W/COMMIT $W/pytest.ini $B/build_Release/lib \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
SHA=$(cut -c1-12 $W/COMMIT)
mkdir -p $Q/cwd $Q/out/$TREE $Q/home $T/tmp/job $T/cache/jit $T/cache/dit
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); w=0  # another project's soak on this box yields to the holder of the box lock within about 2 minutes
while [ -n "$H" ] && [ $w -lt 12 ]; do sleep 15; w=$((w + 1)); H=$(holders); done
[ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1862: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; echo "device mask from the broker: set"
else
  MASK=; echo "device mask from the broker: not set"
fi
START=$(date +%s)
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1862"
clock() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '; }
echo "job1862 tree $TREE ($SHA) parts $* budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) clock $(clock)at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
case " $* " in *" plain "*) KEEPS=130 ;; *) KEEPS=0 ;; esac  # the reference process leaves this much for the plain one
STOP=0; O=; trap 'STOP=1; [ -z "$O" ] || touch $O/stop' TERM INT HUP; trap ':' PIPE
for PART in "$@"; do
  case $PART in
  ref) MODE=ref; REQS="s4 s6 v4 s4 s6 v4 s4 s6 v4"; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0"; PDL=$((DL - KEEPS)) ;;
  plain) MODE=fl; REQS="p4 p4 p4"; extra=; PDL=$DL ;;
  *) echo "unknown part $PART"; exit 2 ;;
  esac
  O=$Q/out/$TREE/mx-$PART; mkdir -p $O; rm -f $O/stop
  [ -e $O/done ] && { echo "mx-$PART: done before"; continue; }
  [ -e $O/failed ] && { echo "mx-$PART: failed before"; continue; }
  [ $STOP = 0 ] || exit 7
  left=$((PDL - $(date +%s)))
  [ $left -ge 100 ] || { echo "mx-$PART: $left s left, not started"; exit 7; }
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 $extra \
    MINIMAX_H3_FLASH_PATH=$F T1809_FLASH=$F T1809_CELL=pics T1809_ROOT=$O T1809_IN=$S/in/pics T1809_MODE=$MODE T1809_ARM=mx-$PART \
    T1809_OVR= T1809_DEADLINE=$PDL T1809_SHA=$SHA T1809_JOB=${T1809_JOB:-job} T1862_IN=$S/in "T1862_REQS=$REQS" "T1862_CMP=$CMP" \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T1809 (ROW|loaded|stops|FAILED|traces)|packed sequence" $RUNLOG | cut -c1-500 | head -n 30
  tail -n 20 $RUNLOG | cut -c1-300
  echo "job1862 $PART rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg) clock $(clock)"
  { [ -e $O/done ] || [ -e $O/failed ]; } && continue
  { [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
  exit 6
done
exit 0
