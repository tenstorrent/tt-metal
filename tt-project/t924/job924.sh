#!/bin/bash
# t924, box side (a lane of harness/bin/fasth3-lanes.txt): one device job of the Sol-H3-VAE decode stage
# (RULE-924.md). Made from t1675/job1675.sh (arms, stop path, the read-only wait for Quad's live soak). A job runs
# its arms one after the other, each its own process with the device closed in between, under one budget:
#   l = Flash 10 s text 1344x768 from the stock path of tree-606bbb2b9876 (t1675's driver unchanged): warm-up clip,
#       then seeds 44 and 42; saves each clip's final rows (.rows.npy) and its served yuv frames. Skipped when both
#       seeds' rows are there.
#   c, s, t = the stages pcc, sol, time of drive924.py, in ONE process: PCC per layer against the CPU reference on
#       a latent crop; Sol-H3-VAE's whole-clip decode of both seeds with frames saved; decode seconds of both
#       decoders in alternating blocks. A finished stage is skipped by a later job.
# The caller holds the lane's lock, on the project host:
#   ttp lock <lane> -- ssh -o BatchMode=yes <lane> <lane folder>/bin/job924.sh <tag> <budget s> <arms: l?c?s?t?>
# A stop (a signal to this body, or the budget) goes to the driver as its stop file, SIGTERM 4 s later if it is
# caught, a stack dump at 8 s, never SIGKILL: the driver closes the device itself. No reset, no chip write, no sudo.
# Budget 150..570 s, counted from the end of the soak wait (at most 300 s, no device open in it).
# Exit: 0 every arm done, 7 an arm stopped on time (its files stay), 75 busy, 76 Quad's soak did not hand over,
# 4 fewer than 32 chips, 6 failed (a later arm is then not started), 3 input missing, 2 bad use.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); O=$T/out; Y=$T/t924
say() { echo "job924 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
case $T in */fasth3-[a-z0-9]*) ;; *) echo "job924: $T is no lane folder"; exit 2 ;; esac
case $(hostname -s) in *-"${T##*/fasth3-}") ;; *) echo "job924: this is $(hostname -s), not the box of $T"; exit 2 ;; esac
if [ "${1:-}" = --stop ]; then   # job924.sh --stop <tag>: SIGTERM to that job's own body, by the pid it wrote, if it still is one
  case ${2:-} in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
  p=$(tr -dc 0-9 < $T/jobs/$2/pid 2> /dev/null)
  [ -n "$p" ] && [ -d /proc/$p ] || { echo "job924: no live job body for $2"; exit 0; }
  case "$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)" in
  *job924.sh*) kill -TERM $p; echo "job924: SIGTERM to the job body $p of $2" ;;
  *) echo "job924: pid $p is no job body" ;;
  esac
  exit 0
fi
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
JOB=${1:-}; BUDGET=${2:-570}; ARMS=${3:-}
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
[[ -n $ARMS && $ARMS =~ ^l?c?s?t?$ ]] || { echo "arms: l, c, s, t in that order, e.g. c, lt, s"; exit 2; }
STAGES=; case $ARMS in *c*) STAGES=pcc ;; esac
case $ARMS in *s*) STAGES=${STAGES:+$STAGES,}sol ;; esac
case $ARMS in *t*) STAGES=${STAGES:+$STAGES,}time ;; esac
PLAN_L=wex4s-n243-f6-t-s44,ex4s-n243-f6-t-s44,ex4s-n243-f6-t-s42
W=$T/tree-606bbb2b9876; B=$T/build-a29b7b89691c; LL=t924l; RL=$O/$LL; RV=$O/t924v
for f in DONE-check-a29b7b89691c DONE-build-a29b7b89691c DONE-venv DONE-base models/minimax-h3/model_index.json \
  t924/DONE-stage924 t924/in/drive924.py t924/in/drive_flash924.py t924/in/fasth3_ab.py t924/in/SHA256SUMS \
  tree-606bbb2b9876/COMMIT build-a29b7b89691c/ttnn/ttnn/_ttnn.so t924/weights/sol_h3_vae.safetensors \
  t924/ref/idx.pt t924/ref/done t924/lat/c14_s0.pt; do
  [ -e $T/$f ] || { say "missing: $f; nothing opened"; exit 3; }
done
case $ARMS in l*)
  for f in DONE-small DONE-flash in/cases.json in/frames/ex4-first.png in/frames/ex4-last.png models/flash/fl2va_bf16/config.json; do
    [ -e $T/$f ] || { say "missing: $f; nothing opened"; exit 3; }
  done ;;
esac
(cd $Y/in && sha256sum -c --quiet SHA256SUMS) || { say "a staged file is not whole; nothing opened"; exit 3; }
[ ! -e $B/KERNELS-1652 ] || { say "$B carries another task's kernel files: not the tip; nothing opened"; exit 3; }
rows() {  # are the Flash rows of both seeds here (the l arm's own, or copied from the other lane)?
  local s d ok
  for s in 44 42; do
    ok=; for d in $RL $Y/rows; do ls $d/*-ex4s-n243-f6-t-s$s.rows.npy > /dev/null 2>&1 && ok=1; done
    [ -n "$ok" ] || return 1
  done
}
case $ARMS in l*) ;; *s*|*t*) rows || { say "missing: the Flash rows of seeds 44 and 42 (arm l, or $Y/rows); nothing opened"; exit 3; } ;; esac
J=$T/jobs/$JOB
mkdir -p $J $T/home $T/tmp/job $T/cache/jit $T/cache/dit $RL $RV || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|[Tt]imed? ?out' $1 | head -n 4 | cut -c1-300; }
STOPF=$J/stop-request; echo $$ > $J/pid
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# Quad's live soak (read only, as t1667/job1667.sh): a reliability.sh whose pid file is live holds the chips between
# its cycles; it hands over by writing YIELDED. Wait for that file at most 300 s with no device open, else exit 76.
soak() {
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
    case "$(sed -n 's/^who=//p' $SOAKD/YIELDED 2> /dev/null | head -n 1)" in *924*) break ;; esac
    [ $((now - SEEN)) -lt 150 ] || break
  else SEEN=0
  fi
  [ -z "$TERMED" ] || { say "STOPPED on time, send it again: a stop was asked in the soak wait; nothing opened"; exit 7; }
  if [ $((now - G0)) -ge 300 ]; then say "SOAK not handed over in 300 s ($SOAKD); nothing opened"; exit 76; fi
  nap 5
done
[ -z "$SOAKD" ] || say "Quad's soak handed over ($SOAKD) after $(($(date +%s) - G0)) s"
# quiet box (RULE-924.md: no timing while the host is loaded): the lock's last holder has just ended, so let the
# 1-minute load settle for at most 90 s, no device open; past that the arms run and their rows carry the load
Q0=$(date +%s)
while [ -z "$TERMED" ] && [ $(($(date +%s) - Q0)) -lt 90 ] && awk '{exit !($1 >= 8)}' /proc/loadavg; do nap 5; done
say "load $(cut -d' ' -f1-3 /proc/loadavg) after a settle wait of $(($(date +%s) - Q0)) s"
START=$(date +%s)
stoploop() {  # stoploop <the second the budget stop is due> <its name>: waits for $PID, the driver; sets rc and WHY
  WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
  while kill -0 $PID 2> /dev/null; do
    nap 0.25; i=$((i + 1)); now=$(date +%s)
    if [ -z "$WHY" ]; then
      if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
      elif [ $now -ge $1 ]; then WHY="STOPPED $2"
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
}
END=$((START + BUDGET - 30))   # the last arm's deadline; the budget stop follows 25 s later
arm() {  # arm <l|v> <deadline second>: one process; sets ARC (0 done, 7 stopped on time, 6 failed, 75 busy, 4 chips)
  local a=$1 DL=$2 DRV SRC TEST left H N passed t0 l0 s
  local -a SW
  H=$(holders)
  if [ -n "$H" ]; then say "arm $a not started, the chips are held:"; echo "$H" | head -n 8; ARC=75; return; fi
  # all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
  N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
  [ "$N" = 32 ] || { say "arm $a not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; ARC=4; return; }
  left=$((DL - $(date +%s)))
  [ $left -ge 60 ] || { say "arm $a not started: $left s to its deadline"; ARC=7; return; }
  if [ $a = l ]; then
    # the stock Flash path as task 1675 ran it: task 1652's four switches and prompt reuse off, the rest at the tree's default
    SRC=$Y/in/drive_flash924.py; TEST=test_t1205
    DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LL}_${JOB//-/_}.py
    SW=(MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_PROMPT_REUSE=0 T1205_OPT=
      T1205_FIRST=flash T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
      T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
      MINIMAX_H3_FLASH_PATH=$T/models/flash T1205_ROOT=$RL T1205_LABEL=$LL T1205_CASES=$T/in/cases.json
      T1205_FRAME=$T/in/frames/ex4-first.png T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN_L
      T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL T1205_JOB=$JOB T1205_STOP_FILE=$STOPF)
    rm -f $RL/stopped $RL/done
  else
    SRC=$Y/in/drive924.py; TEST=test_t924
    DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t924_${JOB//-/_}.py
    SW=(T924_OUT=$RV T924_REF=$Y/ref T924_LAT=$Y/lat T924_ROWS=$RL:$Y/rows T924_DIR=$Y/in T924_STAGES=$STAGES
      T924_SOL_WEIGHTS=$Y/weights/sol_h3_vae.safetensors T924_DEADLINE=$DL T924_JOB=$JOB T924_STOP_FILE=$STOPF)
    rm -f $RV/done
  fi
  cp $SRC $DRV || { ARC=6; return; }
  rm -f $STOPF
  t0=$(date +%s); l0=$(cut -d' ' -f1 /proc/loadavg)
  say "start arm $a of $JOB: ${STAGES:+stages $STAGES, }$left s to its deadline, tree $(cut -c1-12 $W/COMMIT), ${B##*/}, jit $(ls $T/cache/jit 2> /dev/null | wc -l) entries, load $(cut -d' ' -f1-3 /proc/loadavg)"
  # env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
  # TT_METAL_KERNEL_PATH: the build copy has no models/; the tree's own kernels are in $W.
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 LD_LIBRARY_PATH=$B/build_Release/lib \
    TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TMPDIR=$T/tmp/job TT_METAL_KERNEL_PATH=$W \
    PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 "${SW[@]}" \
    nice -n 5 \
    $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
    "$DRV" -k $TEST > $J/arm-$a.log 2>&1 &
  PID=$!
  stoploop $((DL + 25)) "arm $a's deadline in the budget of $BUDGET s"
  rm -f $DRV
  cat $J/arm-$a.log >> $O/run924-$a.log
  passed=$(grep -acE '^=+ 1 (passed|skipped)' $J/arm-$a.log)
  grep -aE 'T1205 load|T1205 stopped|T1205 clip|T1205 warm|t924 (built|pcc pixels|sol seed|out of time|job)' $J/arm-$a.log | tail -n 10 | cut -c1-240
  echo "$a start=$t0 load1_start=$l0 end=$(date +%s) load1_end=$(cut -d' ' -f1 /proc/loadavg) rc=$rc passed=$passed stages=$STAGES" >> $J/arms.txt
  say "end arm $a of $JOB after $(($(date +%s) - t0)) s, rc $rc"
  if [ $rc = 0 ] && [ "$passed" -ge 1 ]; then
    if [ $a = l ]; then
      if [ -e $RL/done ] && rows; then say "DONE arm l: $(cd $RL && ls *.rows.npy 2> /dev/null | wc -l) clips' rows, $(ls $RL/frames/*.yuv 2> /dev/null | wc -l) clips' frames"; ARC=0; return; fi
      say "STOPPED arm l on time: $(head -c 300 $RL/stopped 2> /dev/null | tr '\n' ' ')"; ARC=7; return
    fi
    ARC=0; for s in ${STAGES//,/ }; do [ -e $RV/done.$s ] || ARC=7; done
    [ $ARC = 7 ] || { say "DONE arm v: stages $STAGES"; return; }
    say "STOPPED arm v on time: done so far: $(cd $RV && ls done.* 2> /dev/null | tr '\n' ' ')"; return
  fi
  say "FAILED arm $a rc $rc; first error lines, then the last 20 lines"; errs $J/arm-$a.log; tail -n 20 $J/arm-$a.log | cut -c1-300
  ARC=6
}
cd $O || exit 3
: > $J/arms.txt; rm -f $J/result
say "start $JOB: arms $ARMS, budget $BUDGET s, load $(cut -d' ' -f1-3 /proc/loadavg), $(nproc) cpus"
OUT=0; ARC=0
closed() { local i; for i in 1 2 3 4 5 6 7 8 9 10; do [ -z "$(holders)" ] && break; nap 1; done; }   # the earlier arm's device close
case $ARMS in l*)
  if rows && [ -e $RL/done ]; then say "arm l skipped: the rows of both seeds are here"
  else   # load, warm-up and 2 kept clips took about 100 s in task 1675's jobs on a warm cache
    if [ -n "$STAGES" ]; then arm l $((START + 300)); else arm l $END; fi
    OUT=$ARC
  fi ;;
esac
if [ -n "$STAGES" ]; then
  LOUT=$OUT
  if [ $OUT != 0 ] && [ $OUT != 7 ]; then say "arm v not started: arm l ended with $OUT"
  elif [ -n "$TERMED" ]; then say "arm v not started: a stop was asked"; OUT=7
  else
    if ! rows; then   # arm l did not get both seeds' rows: only the stage that needs none
      case $STAGES in pcc*) STAGES=pcc; say "no rows of both seeds yet: arm v runs the pcc stage only" ;; *) STAGES= ;; esac
    fi
    if [ -n "$STAGES" ]; then
      closed; arm v $END; OUT=$ARC
      [ $LOUT = 0 ] || [ $OUT != 0 ] || OUT=7   # arm l is still owed: the same arms go again
    fi
  fi
fi
say "end $JOB after $(($(date +%s) - START)) s, exit $OUT"
echo "rc=$OUT start=$START end=$(date +%s)" > $J/result   # the chain reads it back when its ssh was cut mid-job
exit $OUT
