#!/bin/bash
# t1922, box side (yyz2-d30u08): tt-project/t1919/box/job1919.sh with task 1922's driver, sums list and env names, and
# two processes one after the other in the one broker job, because the two kinds are two loads of HyperFlow H3 Flash:
#   1. task t2va   (fl2va_bf16): plain-s42, plain-s43     the plain start-picture kind
#   2. task ref2va (ref2va_bf16): ref-novoice-s43          the reference kind, no voice
# It runs in task 1918's folder, on the Python tree c1386094baad over build a29b7b89691c (the pair tasks 1901, 1906,
# 1918 and 1919 ran). Switches: those of tasks 1918 and 1919, which are the off keys serving gives its Flash reference
# worker (MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0; MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_AUDIO_T_SHARD=0), the tree's
# own 4x8 ring mesh row, fsdp off. A process whose cells are all closed (done, failed or refused) is not started.
# No device lock, reset or tt-smi here: the broker owns the device and its mask is passed on as the broker set it.
#   job1922.sh <tag> <forwards, comma separated: 6> [KEY=VALUE ...]
#   KEY=VALUE: an UPPER_CASE key goes into the render processes' environment (after the switches above, so it can
#   replace one), a lower_case key goes to the pipeline call.
# Exit 0: every clip is written. 7: stopped on time or asked to stop (send the same tag again: it goes on).
# 75: nothing opened. 6: a load or a clip failed (rows.jsonl and error-*.txt in the clip folder say which).
set -uo pipefail
TAG=${1:-} FW=${2:-}
[ $# -ge 2 ] || { echo "job1922: <tag> <forwards> [KEY=VALUE ...]: nothing opened"; exit 75; }
shift 2
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1918 # task 1918's folder on the box (machine ledger #10658): its inputs, job.env and clip folder are used as they are
B=$T/build-a29b7b89691c
W=$T/tree-c1386094baad
F=/mnt/raid/smarton/fasth3-t1793/flash
DRV=$Q/bin/drive1922.py
O=$Q/out/$TAG
say() { echo "job1922: $*"; }
case $TAG in *[!a-z0-9-]* | '') say "tag '$TAG': nothing opened"; exit 75 ;; esac
[[ $FW =~ ^[0-9]+(,[0-9]+)*$ ]] || { say "forwards '$FW': nothing opened"; exit 75; }
ENVX=() ENVN= KWX=
for kv in "$@"; do
  [[ $kv =~ ^[A-Za-z_][A-Za-z0-9_]*=[A-Za-z0-9_.,:/+-]*$ ]] || { say "extra key '$kv': nothing opened"; exit 75; }
  k=${kv%%=*}
  case $k in
    T1922_* | T1919_* | T1918_* | PATH | HOME | TMPDIR | LANG | LD_* | PYTHON* | TT_* | HF_* | MINIMAX_H3_MODEL_PATH | MINIMAX_H3_FLASH_PATH)
      say "extra key $k is the job's own: nothing opened"; exit 75 ;;
  esac
  if [[ $k =~ ^[A-Z][A-Z0-9_]*$ ]]; then ENVX+=("$kv"); ENVN="$ENVN $k"; else KWX="$KWX $kv"; fi
done
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { say "not yyz2-d30u08: nothing opened"; exit 75; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { say "the lane has HOLD or NOT-USABLE: nothing opened"; exit 75; }
for f in $DRV $Q/in/ex1-first.png $Q/in/ex1-prompt.txt \
  $Q/job1922.sha256 $F/fl2va_bf16/config.json $F/ref2va_bf16/config.json $W/COMMIT $W/pytest.ini $B/build_Release/lib \
  $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e "$f" ] || { say "missing $f: nothing opened"; exit 75; }
done
[ "$(cut -c1-12 $W/COMMIT)" = c1386094baad ] || { say "$W is not c1386094baad: nothing opened"; exit 75; }
sha256sum -c --quiet $Q/job1922.sha256 || { say "a staged file differs from job1922.sha256: nothing opened"; exit 75; }
mkdir -p "$O" $Q/home $Q/cwd $T/tmp/job || exit 75
NOW=$(date +%s)
exec > >(tee -a "$O/job-$NOW.log") 2>&1
if [ -e "$O/done" ] && ! ls "$O"/*.failed > /dev/null 2>&1; then say "$TAG is done already: nothing opened"; exit 0; fi
exec 9> $T/job.lock
flock -n 9 || { say "another job holds job.lock: nothing opened"; exit 75; }
# the device mask is the broker's: it is passed on as the broker set it, never changed here
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { say "the devices are hidden here (not the broker's job): nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
  echo "device mask from the broker: set"
else
  MASK=
  echo "device mask from the broker: not set"
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "$N chips in /dev/tenstorrent, 32 wanted: nothing opened"; exit 75; }
DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
left=$((DL - NOW - 15))
[ "$left" -le 555 ] || { DL=$((NOW + 570)); left=555; }
[ "$left" -ge 150 ] || { say "$left s left, 150 wanted: nothing opened"; exit 75; }
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1922"
STOP=0
PID=
trap 'STOP=1; touch "$O/stop" 2> /dev/null; [ -z "$PID" ] || kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ':' PIPE
hb() { # <run log>: a line every 20 s while the run lives (the broker ends a job that stays silent)
  while kill -0 $PID 2> /dev/null; do
    sleep 20 &
    wait $! 2> /dev/null
    echo "hb $(($(date +%s) - NOW)) s: $(tail -n 1 "$1" 2> /dev/null | cut -c1-140)"
  done
}
rm -f "$O/stop" "$O/stopped"
say "$TAG starts $(date -u +%FT%TZ): tree c1386094baad on $(basename $B), forwards $FW, extra env '${ENVN# }', extra call keys '${KWX# }', load1 $(cut -d' ' -f1 /proc/loadavg), $left s"
cd $Q/cwd || exit 75
closed() { # <clip>...: 0 when every clip of every forwards count has its done, failed or refused file
  local c f
  for f in ${FW//,/ }; do
    for c in "$@"; do
      [ -e "$O/$c-f$f.done" ] || [ -e "$O/$c-f$f.failed" ] || [ -e "$O/$c-f$f.refused" ] || return 1
    done
  done
}
run_task() { # <task> <clip>...: one process, one load
  local task=$1 t rc
  shift
  if closed "$@"; then say "task $task: its clips are closed already, not started"; return 0; fi
  if [ $STOP = 1 ] || [ -e "$O/stop" ]; then return 7; fi
  t=$(date +%s)
  left=$((DL - t - 15))
  if [ "$left" -lt 150 ]; then
    say "task $task: $left s left, 150 wanted: not started"
    echo "before task $task: $left s left" > "$O/stopped"
    return 7
  fi
  RUNLOG=$O/run-$NOW-$task.log
  say "task $task starts at $((t - NOW)) s, $left s left"
  env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" LANG=C.UTF-8 \
    LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" $MASK MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" MINIMAX_H3_FLASH_PATH="$F" \
    MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0 \
    MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 ${ENVX[@]+"${ENVX[@]}"} \
    T1922_ROOT="$O" T1922_IN="$Q/in" T1922_TASK="$task" T1922_FLASH="$F" T1922_FWDS="${FW//,/ }" \
    T1922_EXTRA="${KWX# }" T1922_EXTRA_ENV="${ENVN# }" T1922_DEADLINE=$((DL - 40)) T1922_SHA=c1386094baad \
    T1922_BUILD=a29b7b89691c \
    nice -n 5 timeout --foreground -k 10 "$left" $PYT --timeout=$((left - 5)) > "$RUNLOG" 2>&1 &
  PID=$!
  hb "$RUNLOG"
  wait $PID
  rc=$?
  PID=
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" "$RUNLOG" | cut -c1-300
  grep -E "T1922 (ROW|LINE|loaded|stops|FAILED|REFUSED|leaf)|packed sequence" "$RUNLOG" | cut -c1-700 | head -n 60
  tail -n 12 "$RUNLOG" | cut -c1-300
  say "task $task rc $rc at $(($(date +%s) - NOW)) s, load1 $(cut -d' ' -f1 /proc/loadavg), clips written: $(ls "$O" | grep -c '\.done$')"
  return $rc
}
run_task t2va plain-s42 plain-s43
r1=$?
r2=-
if [ ! -e "$O/stopped" ] && [ ! -e "$O/stop" ] && [ $STOP = 0 ]; then
  run_task ref2va ref-novoice-s43
  r2=$?
fi
say "$TAG rc $r1 $r2 after $(($(date +%s) - NOW)) s, load1 $(cut -d' ' -f1 /proc/loadavg), clips written: $(ls "$O" | grep -c '\.done$')"
if ls "$O"/*.failed > /dev/null 2>&1; then exit 6; fi
if [ -e "$O/done" ]; then exit 0; fi
if [ -e "$O/stopped" ] || [ -e "$O/stop" ] || [ $STOP = 1 ]; then exit 7; fi
exit 6
