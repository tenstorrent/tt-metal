#!/bin/bash
# FastH3 task 1467, ON a lane box (yyz2-d26u02 or yyz2-d35u08), inside a broker job: the HyperFlow Flash twin of
# blx04's clip mdevb1-ex4s-n243-f6-e-s44 (task 1463, job 716). It is staged as tasks/t1467/flash.sh and started by
#   job1467.sh own TAG 570 t1467/flash.sh        (which gives T1467_T, T1467_JOB, T1467_JOBDIR, T1467_DEADLINE)
# Recipe: tt-project/t1463/run1463.sh arm mdevb, with the port's land head ddc859a8060c laid over the box's built
# 74d30a3909cd (tree-ddc859a8060c) and the driver copy drive_flash1467.py with T1467_BUILD=1: a weight leaf that is
# not in the cache yet is converted and written, tensor by tensor, and the write stops before the deadline; the next
# job goes on. It calls no reset and ends by itself before the job's limit.
# Output: out/flash/bdev1/ (bdev1-<token>.json last, frames/, setup.jsonl, done or stopped), log JOBDIR/flash.log.
# Exit 0 the plan's clips exist; 7 stopped on time, send it again (a new tag); 3 inputs missing; 6 failed;
# 129..159 the command died by a signal.
set -uo pipefail
T=${T1467_T:?}; JOB=${T1467_JOB:?}; J=${T1467_JOBDIR:?}; DL=${T1467_DEADLINE:?}
LABEL=bdev1; PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44
B=$T/tt-metal-74d30a3909cd; W=$T/tree-ddc859a8060c; O=$T/out; ROOT=$O/flash/$LABEL
say() { echo "flashtask $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)? An uncaught one would kill it.
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
nap() { sleep $1 & wait $!; }   # a trapped signal ends the wait at once: a SIGTERM to this body is seen without delay
for f in DONE-venv DONE-check DONE-parts DONE-port-ddc859a8060c DONE-flash-fl2va_bf16 tree-ddc859a8060c/COMMIT bin/drive_flash1467.py \
  in/cases.json in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json; do
  [ -e $T/$f ] || { say "missing: $f"; exit 3; }
done
grep -q '# READY1205' $T/bin/drive_flash1467.py || { say "the driver copy is not whole"; exit 3; }
mkdir -p $ROOT $O/home $T/tmp/job $T/cache/jit $T/cache/dit || exit 3
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${LABEL}_${JOB//-/_}.py
cp $T/bin/drive_flash1467.py $DRV || exit 3
cd $O || exit 3
rm -f $ROOT/stopped $ROOT/done
left=$((DL - $(date +%s)))
[ $left -ge 60 ] || { say "only $left s left: nothing started"; rm -f $DRV; exit 7; }
# Stop path (t1658, commit 610bb9728a6a): a stop goes to the driver as its stop file, SIGTERM follows 4 s later, a
# stack dump (SIGUSR1) at 8 s; this script never sends SIGKILL and waits for the driver's own device close. A TERM
# of the job's own timer reaches python as well: outside the test body the driver only records it.
STOPF=$J/stop; rm -f $STOPF
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
  T1205_ROOT=$ROOT T1205_LABEL=$LABEL T1205_CASES=$T/in/cases.json T1205_FRAME=$T/in/frames/ex4-first.png \
  T1205_END=$T/in/frames/ex4-last.png T1205_PLAN=$PLAN T1205_OPT= T1205_SHA=$(cat $W/COMMIT) T1205_DEADLINE=$DL \
  T1205_JOB=$JOB T1467_BUILD=1 T1205_STOP_FILE=$STOPF \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((left + 45)) \
  "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
PID=$!
# Stop path: the stop goes to the driver as a stop file, which it takes without a kernel signal; SIGTERM follows
# after 4 s, a stack dump (SIGUSR1) after 8 s. This body never sends SIGKILL: the driver closes the device itself
# and this body waits for that close, however long it takes (nobody may reset this box for us).
WHY=; SENT=0; TERMSENT=; DUMPED=; i=0
while kill -0 $PID 2> /dev/null; do
  nap 0.25; i=$((i + 1)); now=$(date +%s)
  if [ -z "$WHY" ]; then
    if [ -n "$TERMED" ]; then WHY="TERMED a signal to this job body"
    elif [ $now -ge $((DL + 25)) ]; then WHY="STOPPED 25 s past the driver's deadline"
    fi
    if [ -n "$WHY" ]; then SENT=$(ms); echo "$WHY" > $STOPF; say "stopping the driver by its stop file: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' ')"; fi
    [ $((i % 240)) = 0 ] && say "running, $((DL - now)) s to the deadline"
  elif [ -z "$TERMSENT" ] && [ $(($(ms) - SENT)) -ge 4000 ] && caught $PID 0x4000; then
    say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=1
  elif [ -z "$DUMPED" ] && [ $(($(ms) - SENT)) -ge 8000 ] && caught $PID 0x200; then
    say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=1
  fi
done
wait $PID; rc=$?
if [ -n "$WHY" ]; then d=$(($(ms) - SENT)); say "the driver ended $((d / 1000)).$((d % 1000 / 100)) s after the stop, rc $rc: it closed the device itself"; fi
rm -f $DRV
cat $J/flash.log >> $ROOT/run.log
passed=$(grep -acE '^=+ 1 passed' $J/flash.log)
# a stop that was there before the device open: the driver's gate skips the test, the device was never opened
skipped=0; if grep -aqF 'T1205 stopped before the device open' $J/flash.log; then skipped=$(grep -acE '^=+ 1 skipped' $J/flash.log); fi
grep -aE 'T1205 load|T1205 stop|T1205 gate|T1205 body|T1467 ' $J/flash.log | tail -n 14 | cut -c1-240
tail -n 40 $ROOT/setup.jsonl 2> /dev/null | grep -a "\"$JOB\"" | grep -aE 'leaf built|build stopped' | cut -c1-300
errs() { grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; }
if [ $rc = 0 ] && [ "$passed" -ge 1 ] && [ -e $ROOT/done ]; then
  say "DONE flash: $(cd $ROOT && ls $LABEL-*.json 2> /dev/null | tr '\n' ' ')"
  exit 0
fi
if [ $rc -ge 129 ] && [ $rc -le 159 ]; then
  say "FAILED: the command died by signal $((rc - 128))"; errs; tail -n 20 $J/flash.log | cut -c1-300
  exit $rc
fi
if [ $rc = 0 ] && [ $((passed + skipped)) -ge 1 ]; then
  say "STOPPED on time, send it again: ${WHY:+$WHY; }$(head -c 300 $ROOT/stopped 2> /dev/null | tr '\n' ' ')"
  exit 7
fi
say "FAILED rc $rc${WHY:+ (after: $WHY)}; first error lines, then the last 20 lines"; errs; tail -n 20 $J/flash.log | cut -c1-300
exit 6
