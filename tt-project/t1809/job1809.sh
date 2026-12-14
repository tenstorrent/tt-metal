#!/bin/bash
# t1809, box side (yyz2-d30u08; from tt-project/t1793/job1793.sh).
# One device job of HyperFlow H3 Flash arms, each arm a model load of its own (the table settings are fixed at build),
# on a staged Python tree over build a29b7b89691c. Arms (drive1809.py):
#   a twin as is | b twin, tables off | a79 twin at rung 79872 | b79 twin at 79872, tables off
#   c voice reference as is | d voice + floor table at 79872 (driver override) | d2 voice + floor + pins | d2s sheet + floor + pins
#   ck4 voice reference with the key MINIMAX_H3_FLASH_STEPS_JOB=4 (4 forwards by the key, not by the driver)
#   as sheet twin | cs sheet reference as is | ds sheet + floor table at 79872 (driver override)
# Reference arms run as the serving project's rule builds Flash: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0.
#   job1809.sh <tree folder name under the lane folder> <budget s 150..570> <arm> [<arm> ...]
# Exit 0: all arms ended. 7: stopped at a clip boundary or by the budget (send again). 75: box not free. Else: failed.
set -uo pipefail
TREE=${1:?tree}; BUDGET=${2:?budget}; shift 2
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1809; S=/mnt/raid/smarton/fasth3-t1793; B=$T/build-a29b7b89691c; W=$T/$TREE
BASE=tree-13e7d49f9579
DRV=$Q/bin/drive1809.py; F=$S/flash
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1809: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $S/in/voice/voice.wav $S/in/voice/first.png $S/in/pics/sheet.png \
  $F/ref2va_bf16/config.json $F/fl2va_bf16/config.json $W/COMMIT $W/pytest.ini $B/build_Release/lib \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
SHA=$(cut -c1-12 $W/COMMIT)
mkdir -p $Q/cwd $Q/out/$TREE $Q/home $T/tmp/job $T/cache/jit $T/cache/dit
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1809"
echo "job1809 tree $TREE ($SHA) arms $* budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
STOP=0; O=; trap 'STOP=1; [ -z "$O" ] || touch $O/stop' TERM INT HUP; trap ':' PIPE
for ARM in "$@"; do
  CELL=voice; MODE=ref; OVR=; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0"; same=c
  case $ARM in
  a) MODE=fl; extra=; same=a ;;
  b) MODE=fl; extra="MINIMAX_H3_AGMM_TABLE_FLOOR=0"; same=a ;;
  a79) MODE=fl; extra=; OVR=r79; same=a ;;
  b79) MODE=fl; extra="MINIMAX_H3_AGMM_TABLE_FLOOR=0"; OVR=r79; same=a ;;
  c) ;;
  c4) extra="$extra T1809_FORWARDS=4" ;;
  a4) MODE=fl; extra="T1809_FORWARDS=4"; same=a ;;
  d) OVR=floor ;;
  d2) OVR=floor,pins ;;
  d2s) CELL=pics; OVR=floor,pins; same=cs ;;
  ck4) extra="$extra MINIMAX_H3_FLASH_STEPS_JOB=4" ;;
  as) CELL=pics; MODE=fl; extra=; same=as ;;
  cs) CELL=pics; same=cs ;;
  ds) CELL=pics; OVR=floor; same=cs ;;
  *) echo "arm $ARM?"; exit 2 ;;
  esac
  O=$Q/out/$TREE/$ARM; mkdir -p $O; rm -f $O/stop
  { [ -e $O/done ] || [ -e $O/failed ]; } && { echo "job1809 $ARM: already $(ls $O | grep -E '^(done|failed)$' | head -1)"; continue; }
  left=$((DL - $(date +%s)))
  [ $left -ge 120 ] || { echo "job1809 $ARM: $left s left, not started"; exit 7; }
  # the clips this arm is set against: task 1793's of today, and the base tree's arms of the same noise
  CMP="t1793=$S/out/$CELL/$MODE"
  for other in $same d ds; do
    case $other in d) [ $same = c ] || continue ;; ds) [ $same = cs ] || continue ;; esac
    X=$Q/out/$BASE/$other; [ $X != $O ] && [ -e $X/done ] && CMP="$CMP base_$other=$X"
  done
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 $extra \
    MINIMAX_H3_FLASH_PATH=$F T1809_FLASH=$F T1809_CELL=$CELL T1809_ROOT=$O T1809_IN=$S/in/$CELL T1809_MODE=$MODE T1809_ARM=$ARM \
    T1809_OVR=$OVR T1809_DEADLINE=$DL T1809_SHA=$SHA T1809_JOB=${T1809_JOB:-job} "T1809_CMP=$CMP" ${T1809_FORWARDS:+T1809_FORWARDS=$T1809_FORWARDS} \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T1809 (ROW|loaded|stops|FAILED)|packed sequence" $RUNLOG | cut -c1-700 | head -n 24
  tail -n 20 $RUNLOG | cut -c1-300
  echo "job1809 $ARM rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg)"
  { [ -e $O/done ] || [ -e $O/failed ]; } && continue
  { [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
  exit 6
done
exit 0
