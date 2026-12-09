#!/bin/bash
# t1652, box side (a lane of harness/bin/fasth3-lanes.txt that holds build-<key> copies): one device job as a direct
# run. There is no broker on a lane: the caller holds the lane's lock, on the project host:
#   ttp lock <lock> -- ssh -o BatchMode=yes <lane> <lane folder>/bin/job1652.sh unit  <tag> <budget s> <env file>
#   ttp lock <lock> -- ssh -o BatchMode=yes <lane> <lane folder>/bin/job1652.sh flash <tag> <budget s> <label> <plan> <env file>
#   ... job1652.sh check <env file>   (the import check of the build with the tree: CPU only, the chips hidden)
#   ... job1652.sh holders            (read only: who has a chip open)
#   ... job1652.sh stop <tag>         (stops that running job: SIGTERM to its job body only, which stops its driver)
# The env file is under tasks/: T1652_TREE=tree-<12 hex> and T1652_BUILD=build-<12 hex key> (both needed: the commit
# changes ttnn C++), any switch of the run (MINIMAX_H3_FLASH_SOFTMAX_SHIFT=0|1), and for `unit` T1652_TEST=<test file in
# the tree> and T1652_K=<pytest -k expression>.
# No reset, no chip write, no sudo. 150..570 s: `flash` is job1593.sh's run (the driver stops at its deadline, exit 7 =
# send it again, the clips done and the caches stay); `unit` is stopped 30 s before the budget ends.
# Stop path (task 1658's recipe, the loop of t1593/job1593.sh): a stop (a signal to this body, `stop <tag>`, the
# budget) goes to the driver as its stop file (T1205_STOP_FILE), SIGTERM follows 4 s later if the driver still runs
# and catches it, a stack dump (SIGUSR1) at 8 s, never SIGKILL: this body waits for the driver's own device close.
# `unit` has the same loop: its pytest run is started by a few lines of Python that take the stop file and SIGTERM as
# the driver does (kept while a fixture opens or closes the device, an interrupt inside a test body), so the test's
# fixture closes the mesh device. Only this job's own driver or test run, and by `stop` its own job body, is ever
# signalled, by pid.
# Exit: 0 done, 7 stopped on time, 75 busy, 4 fewer than 32 chips, 5 no test matched, 6 failed, 3 input missing, 2 bad use.
set -uo pipefail
MODE=${1:?unit, flash, check, stop or holders}
T=$(cd "$(dirname "$0")/.." && pwd); O=$T/out
START=$(date +%s)
say() { echo "job1652 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
case $T in */fasth3-[a-z0-9]*) ;; *) echo "job1652: $T is no lane folder"; exit 2 ;; esac
case $(hostname -s) in *-"${T##*/fasth3-}") ;; *) echo "job1652: this is $(hostname -s), not the box of $T"; exit 2 ;; esac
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
if [ $MODE = holders ]; then
  H=$(holders); echo "${H:-holders: none}" | head -n 8
  say "chips $(ls /dev/tenstorrent | grep -c '^[0-9]'), load $(cut -d' ' -f1-3 /proc/loadavg), DONE $(ls $T | grep '^DONE-' | tr '\n' ' ')"
  exit 0
fi
if [ $MODE = stop ]; then  # the caller's stop: SIGTERM to that job's body only; its loop below stops the driver
  JOB=${2:-}
  case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
  p=$(cat $T/jobs/$JOB/pid 2> /dev/null); case $p in ''|*[!0-9]*) say "stop $JOB: no such job"; exit 3 ;; esac
  c=$( { tr '\0' ' ' < /proc/$p/cmdline; } 2> /dev/null)
  case $c in *"${0##*/} flash $JOB "*|*"${0##*/} unit $JOB "*) ;; *) say "stop $JOB: not running (pid $p is not that job)"; exit 3 ;; esac
  kill -TERM $p || exit 3
  say "stop $JOB: SIGTERM to its job body, pid $p; it ends once its driver has closed the device"; exit 0
fi
case $MODE in
unit) JOB=${2:-}; BUDGET=${3:-570}; MORE=${4:-}; LABEL=unit; PLAN=x ;;
flash) JOB=${2:-}; BUDGET=${3:-570}; LABEL=${4:-}; PLAN=${5:-}; MORE=${6:-} ;;
check) JOB=check; BUDGET=570; MORE=${2:-}; LABEL=check; PLAN=x ;;
*) echo "unit, flash, check, stop or holders"; exit 2 ;;
esac
case $JOB in ''|*[!A-Za-z0-9_-]*) echo "job tag: letters, digits, _ and - only"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
case $MORE in ''|*..*|/*|*[!A-Za-z0-9_./-]*) echo "env file: a file under $T/tasks"; exit 2 ;; esac
[ -f $T/tasks/$MORE ] || { say "missing: tasks/$MORE"; exit 3; }
EXTRA=(); W=; B=; TEST=; K=
while IFS= read -r l; do
  case $l in
  T1652_TREE=tree-[0-9a-f]*) W=$T/${l#T1652_TREE=} ;;
  T1652_BUILD=build-[0-9a-f]*) B=$T/${l#T1652_BUILD=} ;;
  T1652_TEST=*) TEST=${l#T1652_TEST=} ;;
  T1652_K=*) K=${l#T1652_K=} ;;
  [A-Z]*=*) EXTRA+=("$l") ;;
  esac
done < $T/tasks/$MORE
[[ ${W##*/} =~ ^tree-[0-9a-f]{12}$ ]] && [ -s $W/COMMIT ] || { say "no staged tree '$W' (T1652_TREE in tasks/$MORE)"; exit 3; }
[[ ${B##*/} =~ ^build-[0-9a-f]{12}$ ]] && [ -e $T/DONE-$(basename "$B") ] && [ -s $B/ttnn/ttnn/_ttnn.so ] ||
  { say "no finished build '$B' (T1652_BUILD in tasks/$MORE)"; exit 3; }
KEY=${B##*/build-}
# kernel files written into the build copy after its build (kstage1652.sh kernels): the stamp names their commit
STAMP=$(head -n 1 $B/KERNELS-1652 2> /dev/null | cut -c1-12)
BASE=(PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 LD_LIBRARY_PATH=$B/build_Release/lib
  TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1)

if [ $MODE = check ]; then
  [ -s $T/bin/imp.py ] && [ -e $T/DONE-venv ] || { say "missing: bin/imp.py or DONE-venv"; exit 3; }
  mkdir -p $T/home $T/tmp/check-$KEY/jit || exit 3
  nice -n 19 env -i "${BASE[@]}" TMPDIR=$T/tmp TT_VISIBLE_DEVICES= W=$W B=$B TT_METAL_CACHE=$T/tmp/check-$KEY/jit \
    $T/venv/bin/python -I -B $T/bin/imp.py > $T/tmp/check-$KEY/imp.log 2>&1
  rc=$?; grep -a IMPORT_OK $T/tmp/check-$KEY/imp.log | cut -c1-200 || tail -n 12 $T/tmp/check-$KEY/imp.log | cut -c1-240
  [ $rc = 0 ] && grep -aq IMPORT_OK $T/tmp/check-$KEY/imp.log && echo "$(cat $W/COMMIT) $(date -u '+%F %T')" > $T/DONE-check-$KEY
  exit $rc
fi

[ -e $T/DONE-check-$KEY ] && [ -e $T/DONE-venv ] || { say "missing: DONE-check-$KEY or DONE-venv; nothing opened"; exit 3; }
if [ $MODE = flash ]; then
  for f in DONE-small DONE-flash DONE-base in/drive_flash.py in/cases.json in/frames/ex4-first.png in/frames/ex4-last.png \
    models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json; do
    [ -e $T/$f ] || { say "missing: $f; nothing opened"; exit 3; }
  done
  grep -q '# READY1205' $T/in/drive_flash.py || { say "the driver copy is not whole"; exit 3; }
else
  case $TEST in ''|*..*|/*|*[!A-Za-z0-9_./-]*) say "T1652_TEST: a test file in the tree"; exit 2 ;; esac
  [ -f $W/$TEST ] && [ -n "$K" ] || { say "missing: $TEST in ${W##*/}, or no T1652_K line"; exit 3; }
fi
J=$T/jobs/$JOB; ROOT=$O/$LABEL
mkdir -p $J $T/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
exec 9> $T/job.lock
flock -n 9 || { say "another FastH3 job holds $T/job.lock; nothing opened"; exit 75; }
H=$(holders)
if [ -n "$H" ]; then say "not started, the chips are held:"; echo "$H" | head -n 8; exit 75; fi
# all 32 chips or no job: fewer is told to Quad by note, never reset or repaired by us
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "not started: $N of 32 chips in /dev/tenstorrent; nothing opened"; exit 4; }
DL=$((START + BUDGET - 30))
KD=$B/ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
WHAT="tree $(cut -c1-12 $W/COMMIT), ${B##*/}${STAMP:+ with the kernel files of $STAMP}, load $(cut -d' ' -f1 /proc/loadavg)"
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $1 | head -n 4 | cut -c1-300; }
STOPF=$J/stop; rm -f $STOPF; echo $$ > $J/pid
# SIGPIPE caught (children keep the default): with the caller's ssh gone this body still waits for the driver and cleans up.
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# after 4 s, a stack dump (SIGUSR1) after 8 s. This body never sends SIGKILL: the driver closes the device itself
# and this body waits for that close, however long it takes (nobody may reset this box for us).
stoploop() {  # stoploop <the second the budget stop is due> <its name>: waits for $PID, the driver (flash) or the test run (unit); sets rc and WHY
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

if [ $MODE = unit ]; then
  cd $J || exit 3
  left=$((DL - $(date +%s)))
  say "start $JOB: unit $TEST -k '$K', $left s to the deadline, $WHAT"
  # the kernel text this job compiles from (the JIT reads the build copy's sources)
  (cd $KD/compute && sha256sum compute_streaming.hpp sdpa_streaming_common.hpp compute_common.hpp ring_joint_sdpa.cpp 2> /dev/null |
    cut -c1-12,65- | tr '\n' ' '); echo
  # The driver's stop path for a plain pytest run (after drive_flash1593.py of commit 610bb9728a6a): the stop file is
  # read by a thread and handed to the main thread without a kernel signal; SIGTERM, SIGINT and SIGHUP take the same
  # route. A stop only records while a fixture sets up or tears down (the device open and the device close are never
  # interrupted); inside a test body it is an interrupt, so pytest ends the run and the fixture closes the mesh device.
  # A stop that is there before a test's fixtures ends the run before the device opens. SIGUSR1 dumps every stack.
  RUN='import _thread, faulthandler, os, signal, sys, threading, time
S = {"why": None, "armed": False, "raised": 0.0}
F = os.environ.get("T1205_STOP_FILE", "")
def say(m):
    try:
        sys.__stderr__.write("T1652 " + m + "\n")
        sys.__stderr__.flush()
    except Exception:
        pass
def _term(signum, frame):
    now = time.time()
    if S["why"] is None:
        S["why"] = "signal %d" % signum + (", the stop file is there" if F and os.path.exists(F) else "")
        say("stop taken: " + S["why"])
    if S["armed"] and now - S["raised"] >= 0.5:
        S["raised"] = now
        raise KeyboardInterrupt("T1652 stop: " + S["why"])
def _watch():
    while True:
        if F and os.path.exists(F) and (S["why"] is None or S["armed"]):
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:  # Python < 3.10: only SIGINT can be simulated
                _thread.interrupt_main()
            time.sleep(0.5)
        time.sleep(0.1)
for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(_s, _term)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1})
faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
threading.Thread(target=_watch, name="t1652-stop-file", daemon=True).start()
import pytest
class Gate:
    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item):
        if S["why"] is not None:
            say("stopped before the fixtures of " + item.nodeid + ": " + S["why"])
            raise KeyboardInterrupt("T1652 stop: " + S["why"] + ", before the fixtures")
        say("gate: no stop, the fixtures open next")
        yield
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        S["armed"] = True
        try:
            if S["why"] is not None:
                raise KeyboardInterrupt("T1652 stop: " + S["why"] + ", before the test body")
            yield
        finally:
            S["armed"] = False
        say("body ends: the fixtures close next")
sys.exit(pytest.main(sys.argv[1:], plugins=[Gate()]))'
  # env execs nice, nice execs python: $! is the test run itself (no `timeout` in between: its -k was a SIGKILL)
  env -i "${BASE[@]}" TMPDIR=$T/tmp/job TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_CACHE=$T/cache/jit \
    T1205_STOP_FILE=$STOPF "${EXTRA[@]}" nice -n 5 \
    $T/venv/bin/python -u -c "$RUN" -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 15)) \
    --junitxml=$J/unit.xml "$W/$TEST" -k "$K" > $J/unit.log 2>&1 &
  PID=$!
  stoploop $DL "the deadline of the unit job, 30 s before its budget of $BUDGET s ends"
  grep -aE 'T1652 (stop|gate|body)' $J/unit.log | tail -n 6 | cut -c1-200
  grep -aE '(PASSED|FAILED|ERROR|SKIPPED)( |$)' $J/unit.log | cut -c1-200 | tail -n 40
  grep -aE '^=+ .*(passed|failed|error|skipped|deselected|no tests ran).* =+$' $J/unit.log | tail -n 1 | cut -c1-200
  say "end $JOB after $(($(date +%s) - START)) s, rc $rc"
  case $rc in
  0) say "DONE unit"; exit 0 ;;
  5) say "NO TEST matched -k '$K' in $TEST"; exit 5 ;;
  esac
  # rc 2: pytest's interrupted run; the stop line says it was this stop path (a collection error has no such line)
  if [ $rc = 2 ] && grep -aq 'T1652 stop' $J/unit.log; then
    say "STOPPED on time, send it again: ${WHY:+$WHY; }the kernels compiled so far stay in the cache"; exit 7
  fi
  say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 25 lines"; errs $J/unit.log; tail -n 25 $J/unit.log | cut -c1-300
  exit 6
fi

mkdir -p $ROOT || exit 3
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL//-/_}_${JOB//-/_}.py
cp $T/in/drive_flash.py $DRV || exit 3
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
say "start $JOB: label $LABEL, plan $PLAN, $left s to the deadline, $WHAT, switches ${EXTRA[*]:-none}"
# env execs nice, nice execs python: $! is the driver itself (no `timeout` in between: its -k was a SIGKILL).
# TT_METAL_KERNEL_PATH: the build copy has no models/; the tree's own kernels (models/tt_dit/.../kernels/*.cpp) are in $W
env -i "${BASE[@]}" TMPDIR=$T/tmp/job TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1205_FIRST=flash T1205_STOP_FILE=$STOPF \
  T1205_LIGHTX2V=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  T1205_ADAPTER=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors "${EXTRA[@]}" \
  nice -n 5 $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 20)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
stoploop $((START + BUDGET - 5)) "the budget of $BUDGET s"
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $J/flash.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/flash.log); fi
grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1205 clip|T1205 warm|T1588 ' $J/flash.log | tail -n 12 | cut -c1-240
say "end $JOB after $(($(date +%s) - START)) s, rc $rc"
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ] && [ -e $ROOT/done ]; then
  say "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"; exit 0
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"; exit 7
fi
say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs $J/flash.log; tail -n 20 $J/flash.log | cut -c1-300
exit 6
