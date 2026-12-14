#!/bin/bash
# t1842, box side (yyz2-d30u08; from tt-project/t1809/job1809.sh).
# One device job of HyperFlow H3 Flash arms, each arm a model load of its own (the table settings are fixed at build),
# on a staged Python tree over build a29b7b89691c. Arms (drive1842.py), 10 s 1344x768 first + last, seeds 42-44:
#   a twin of the voice cell | as twin of the sheet cell | c voice reference | cs sheet reference   (6 forwards)
#   co, cso: c, cs with the block table's floor off (MINIMAX_H3_AGMM_TABLE_FLOOR=0)
#   a4, as4, c4, cs4: the same at 4 forwards | c4o, cs4o: c4, cs4 with the floor off
#   ap, cp: twin and voice with a short prompt (the voice job pads to 77824) | cpf: cp + a floor line at 77824 (driver override)
# Reference arms run as the serving project's rule builds Flash: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0.
#   job1842.sh <tree folder name under the lane folder> <budget s 150..570> <arm> [<arm> ...]
# Exit 0: all arms ended. 7: stopped at a clip boundary or by the budget (send again). 75: box not free. Else: failed.
set -uo pipefail
TREE=${1:?tree}; BUDGET=${2:?budget}; shift 2
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1842; Q9=$T/t1809; S=/mnt/raid/smarton/fasth3-t1793; B=$T/build-a29b7b89691c; W=$T/$TREE
SHORT=A_woman_speaks_to_the_camera.  # arms ap, cp, cpf: a short prompt, underscores for spaces (no blank in the env line)
DRV=$Q/bin/drive1842.py; F=$S/flash
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1842: not yyz2-d30u08"; exit 2; }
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
H=$(holders); w=0  # another project's soak on this box yields to the holder of the box lock within about 2 minutes
while [ -n "$H" ] && [ $w -lt 12 ]; do sleep 15; w=$((w + 1)); H=$(holders); done
[ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "job1842: TT_VISIBLE_DEVICES is set empty inside the job (devices hidden); nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"; echo "device mask from the broker: set"
else
  MASK=; echo "device mask from the broker: not set"
fi
START=$(date +%s)
DL=$((START + BUDGET - 30))
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1809"
echo "job1842 tree $TREE ($SHA) arms $* budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
STOP=0; O=; trap 'STOP=1; [ -z "$O" ] || touch $O/stop' TERM INT HUP; trap ':' PIPE
for ARM in "$@"; do
  CELL=voice; MODE=ref; OVR=; extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0"; pair=
  F4="T1809_FORWARDS=4"; OFF="MINIMAX_H3_AGMM_TABLE_FLOOR=0"
  case $ARM in
  a) MODE=fl; extra= ;;
  as) CELL=pics; MODE=fl; extra= ;;
  c) ;;
  cs) CELL=pics ;;
  co) extra="$extra $OFF"; pair=c ;;
  cso) CELL=pics; extra="$extra $OFF"; pair=cs ;;
  a4) MODE=fl; extra="$F4" ;;
  as4) CELL=pics; MODE=fl; extra="$F4" ;;
  c4) extra="$extra $F4" ;;
  cs4) CELL=pics; extra="$extra $F4" ;;
  c4o) extra="$extra $F4 $OFF"; pair=c4 ;;
  cs4o) CELL=pics; extra="$extra $F4 $OFF"; pair=cs4 ;;
  ap) MODE=fl; extra="T1842_PROMPT=$SHORT" ;;
  cp) extra="$extra T1842_PROMPT=$SHORT" ;;
  cpf) extra="$extra T1842_PROMPT=$SHORT T1842_RUNG=77824"; OVR=floor; pair=cp ;;
  *) echo "arm $ARM?"; exit 2 ;;
  esac
  O=$Q/out/$TREE/$ARM; mkdir -p $O; rm -f $O/stop
  { [ -e $O/done ] || [ -e $O/failed ]; } && { echo "job1842 $ARM: already $(ls $O | grep -E '^(done|failed)$' | head -1)"; continue; }
  left=$((DL - $(date +%s)))
  [ $left -ge 120 ] || { echo "job1842 $ARM: $left s left, not started"; exit 7; }
  # the clips this arm is set against, from the same noise: task 1809's arm of the same name, and this tree's pair arm
  CMP=
  X=$Q9/out/tree-4065f4f71152/$ARM; [ -e $X/done ] && CMP="t1809=$X"
  [ -n "$pair" ] && [ -e $O/../$pair/done ] && CMP="$CMP pair_$pair=$Q/out/$TREE/$pair"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  ( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 $extra \
    MINIMAX_H3_FLASH_PATH=$F T1809_FLASH=$F T1809_CELL=$CELL T1809_ROOT=$O T1809_IN=$S/in/$CELL T1809_MODE=$MODE T1809_ARM=$ARM \
    T1809_OVR=$OVR T1809_DEADLINE=$DL T1809_SHA=$SHA T1809_JOB=${T1809_JOB:-job} "T1809_CMP=$CMP" ${T1809_FORWARDS:+T1809_FORWARDS=$T1809_FORWARDS} \
    nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T1809 (ROW|loaded|stops|FAILED)|packed sequence" $RUNLOG | cut -c1-700 | head -n 24
  tail -n 20 $RUNLOG | cut -c1-300
  echo "job1842 $ARM rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg) clock $(cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ')"
  { [ -e $O/done ] || [ -e $O/failed ]; } && continue
  { [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
  exit 6
done
exit 0
