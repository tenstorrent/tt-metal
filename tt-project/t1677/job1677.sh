#!/bin/bash
# job1677.sh (lane job body, yyz2-d30u08): task 1677's ONE device job. The author's tree as task 1672 put it on this lane
# (t1672/: tree-4bf18ea1f153 on its build main-87a83b29395d, with task 1672's kernel cache jit/ and weight cache dit/, so
# what is warm there stays warm), at its own defaults: no H3_, MINIMAX_H3_, TT_DIT_ or LTX_ switch beyond the model and
# cache paths. Flash first + last, 768x1344, 243 frames, 6 forwards, seeds 49, 52, 51 in one process, no warm-up clip.
#   job1677.sh <tag> [budget in s, 150..570]
# Exit: 0 DONE, 7 STOPPED on time (finished clips stay), 6 FAILED: the device was opened (jobs/<tag>/OPENED), the job is spent.
#       2, 3, 4, 75, 76, 77: nothing opened; such a send is not the job (RULE-1677.txt).
# Parts: tt-project/t1672/abjob1672.sh (checks, stop path of commit 610bb9728a6a), tt-project/t1667/job1667.sh (soak gate).
# Writes only under t1677/ of the lane, plus: new kernel files in t1672/jit (the cache his tree already uses there), and
# the driver as one file in the tree's test folder for the run, removed after it. No tree file is changed.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); X=$T/t1672; M=$T/t1677
START=$(date +%s)
say() { echo "job1677 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
case $T in */fasth3-[a-z0-9]*) ;; *) echo "job1677: $T is no lane folder"; exit 2 ;; esac
case $(hostname -s) in *-"${T##*/fasth3-}") ;; *) echo "job1677: this is $(hostname -s), not the box of $T"; exit 2 ;; esac
JOB=${1:?usage: job1677.sh <tag> [budget]}; BUDGET=${2:-570}
case $JOB in *[!A-Za-z0-9_-]*) echo "job1677: bad tag $JOB"; exit 2 ;; esac
case $BUDGET in *[!0-9]*|'') echo "job1677: bad budget $BUDGET"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "job1677: budget $BUDGET is outside 150..570"; exit 2; }
LABEL=fl1677a
PLAN=ex4s-z768x1344-n243-f6-e-s49,ex4s-z768x1344-n243-f6-e-s52,ex4s-z768x1344-n243-f6-e-s51
W=$X/tree-4bf18ea1f153; B=$X/main-87a83b29395d
ROOT=$M/out/$LABEL; J=$M/jobs/$JOB

holders() {  # read only: a process with a chip open (same account: by open file), or a chip tool by its name
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-110)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
    else
      case $c in *tt-smi*|*tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;; esac
    fi
  done
  return 0
}

for f in DONE-venv DONE-flash DONE-base t1677/in/cases.json in/frames/ex4-first-z768x1344.png in/frames/ex4-last-z768x1344.png \
  models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json t1672/DONE-stage1672 t1672/tree-4bf18ea1f153/COMMIT \
  t1672/main-87a83b29395d/ttnn/ttnn/_ttnn.so t1672/main-87a83b29395d/build_Release/lib t1672/main-87a83b29395d/runtime/sfpi \
  t1672/dit/minimax-h3 t1672/in/dit-manifest.txt t1672/CACHE-OK t1677/in/drive_flash1677.py t1677/in/SHA256SUMS \
  t1677/in/IN-SHA256SUMS t1672/tree-4bf18ea1f153/models/tt_dit/tests/models/minimax_h3 venv/bin/python; do
  [ -e $T/$f ] || { say "missing: $T/$f; nothing opened"; exit 3; }
done
[ "$(cat $W/COMMIT | cut -c1-12)" = 4bf18ea1f153 ] || { say "the tree's COMMIT is $(cat $W/COMMIT | cut -c1-40), not 4bf18ea1f153; nothing opened"; exit 3; }
(cd $M/in && sha256sum -c --quiet SHA256SUMS) > /dev/null 2>&1 || { say "the driver differs from its SHA256SUMS; nothing opened"; exit 3; }
(cd $T && sha256sum -c --quiet $M/in/IN-SHA256SUMS) > /dev/null 2>&1 || { say "the pictures or cases.json differ from task 1668's (IN-SHA256SUMS); nothing opened"; exit 3; }
LEFT=$(LC_ALL=C comm -23 <(LC_ALL=C sort $X/in/dit-manifest.txt) <(cd $X/dit/minimax-h3 && find -L . -type f -printf '%s %P\n' | LC_ALL=C sort) | wc -l)
[ "$LEFT" = 0 ] || { say "his weight cache lacks $LEFT of $(wc -l < $X/in/dit-manifest.txt) files; nothing opened"; exit 3; }
ls $ROOT/$LABEL-*.json > /dev/null 2>&1 && { say "$ROOT already holds a clip: the one job was run; nothing opened"; exit 3; }
ls $M/jobs/*/OPENED > /dev/null 2>&1 && { say "an earlier send opened the device ($(ls $M/jobs/*/OPENED | head -n 1)): the one job is spent; nothing opened"; exit 3; }

mkdir -p $J $ROOT $T/home $T/tmp/job || exit 3
cd $M/out || exit 3
rm -f $J/result $J/OPENED
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() { local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null); [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]; }
nap() { sleep $1 & wait $!; }
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|[Tt]imed? ?out' $1 | head -n 4 | cut -c1-300; }
STOPF=$J/stop-request; rm -f $STOPF; echo $$ > $J/pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE

# Quad's tray-test soak on this box (reliability.sh in a traytest-land folder; Quad's files are read only) resets the
# chips at each step. A live soak must have handed the box over before the device opens: YIELDED for this task, or
# YIELDED kept for 150 s of this hold. Waited for under the lock, at most 300 s, with nothing opened; then 76.
soak() {  # the log folder of each live soak run
  local d p
  for d in ${T%/*}/traytest-land-*/relwork/log; do
    [ -s $d/reliability.pid ] || continue
    p=$(head -n 1 $d/reliability.pid | cut -d' ' -f1 | tr -dc 0-9); [ -n "$p" ] && [ -d /proc/$p ] || continue
    case "$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)" in *reliability.sh*) echo $d ;; esac
  done
}
G0=$(date +%s); SEEN=0; SOAKD=
while :; do
  SOAKD=$(soak | head -n 1); [ -n "$SOAKD" ] || break
  now=$(date +%s)
  if [ -e $SOAKD/YIELDED ]; then
    [ $SEEN != 0 ] || SEEN=$now
    case "$(sed -n 's/^who=//p' $SOAKD/YIELDED 2> /dev/null | head -n 1)" in *1677*) break ;; esac
    [ $((now - SEEN)) -lt 150 ] || break
  else SEEN=0; fi
  [ -z "$TERMED" ] || { say "a signal while waiting for the soak; nothing opened"; exit 77; }
  if [ $((now - G0)) -ge 300 ]; then
    say "SOAK not handed over after $((now - G0)) s: $SOAKD has no YIELDED for this hold ($(tail -n 1 $SOAKD/reliability.log 2> /dev/null | cut -d'|' -f4,5 | cut -c1-140)); nothing opened"
    exit 76
  fi
  sleep 5
done
[ -z "$SOAKD" ] || say "soak gate: $SOAKD handed the box over ($(tr '\n' ' ' < $SOAKD/YIELDED 2> /dev/null | cut -c1-120)) after $(($(date +%s) - G0)) s of this hold"
START=$(date +%s)   # the budget runs from the gate's end

H=$(holders)
[ -z "$H" ] || { say "a process holds a chip or is a chip tool: $(echo "$H" | head -n 3 | tr '\n' ';' | cut -c1-300); nothing opened"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "the box shows $N chips, not 32 (told to Quad, never reset from here); nothing opened"; exit 4; }
[ -z "$TERMED" ] || { say "a signal before the open; nothing opened"; exit 77; }

DL=$((START + BUDGET - 30))   # the driver's deadline; the stop file follows 25 s later
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_${JOB//-/_}.py
cp $M/in/drive_flash1677.py $DRV || { say "could not put the driver into the tree's test folder; nothing opened"; exit 3; }
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
say "start: tag $JOB, label $LABEL, plan $PLAN, tree $(cut -c1-12 $W/COMMIT), budget $BUDGET s, $left s to the driver's deadline, load $(cut -d' ' -f1 /proc/loadavg)"
echo "start=$START" > $J/OPENED
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 LD_LIBRARY_PATH=$B/build_Release/lib \
  TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TMPDIR=$T/tmp/job TT_METAL_KERNEL_PATH=$W \
  PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_CACHE=$X/jit TT_DIT_CACHE_DIR=$X/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_FLASH_PATH=$T/models/flash \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$M/in/cases.json T1205_FRAME=$T/in/frames/ex4-first-z{size}.png \
  T1205_END=$T/in/frames/ex4-last-z{size}.png T1205_PLAN=$PLAN T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1205_STOP_FILE=$STOPF \
  nice -n 5 \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!

# waits for $PID; a signal to this body or the budget's end stops the driver by its stop file (it closes the device
# itself), SIGTERM 4 s later if the driver catches it, SIGUSR1 for a stack dump at 8 s, never SIGKILL
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0; DUE=$((DL + 25))
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ $now -ge $DUE ]; then WHY="STOPPED the deadline in the budget of $BUDGET s"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && say "running $((now - START)) s"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $DRV
H=$(holders)
[ -z "$H" ] || say "after the run a process still holds a chip: $(echo "$H" | head -n 3 | tr '\n' ';' | cut -c1-300)"

passed=$(grep -acE '^=+ 1 (passed|skipped)' $J/flash.log)
clips=$(ls $ROOT/$LABEL-*.json 2> /dev/null | wc -l)
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
  OUT=0; say "DONE: $clips clips in $(($(date +%s) - START)) s"
elif [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
  OUT=7; say "STOPPED on time: $clips clips finished in $(($(date +%s) - START)) s ($(cat $ROOT/stopped 2> /dev/null | head -n 1 | cut -c1-200))"
else
  OUT=6; say "FAILED: the driver ended rc $rc, $clips clips finished; first error lines and the log's last 20 lines:"
  errs $J/flash.log
  tail -n 20 $J/flash.log | cut -c1-300
fi
echo "rc=$OUT clips=$clips start=$START end=$(date +%s)" > $J/result
exit $OUT
