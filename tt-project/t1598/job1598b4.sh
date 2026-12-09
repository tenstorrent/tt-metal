#!/bin/bash
# t1598, blx04 side: the stop-path proof of the f202 job body (job1598.sh) and its driver (drive_flash1598.py), as ONE
# job of blx04's device broker (chain1598b4.sh sends it through blx04-submit.sh, preemptable, 600 s at most):
#   job1598b4.sh <budget s, 150..550> <tag> [<tests, default D,B,A,C; also G, L, F, H>]
# Each test starts the driver as job1598.sh does and stops it with the same loop (stop file, SIGTERM 4 s later when the
# driver catches it, SIGUSR1 stack dump at 8 s, never SIGKILL, wait for the driver's own exit):
#   D  the stop is there before the driver starts: its gate fixture ends the test before the device open
#   B  the stop comes right after the device open (line 'T1205 body: the device is open')
#   A  the stop comes 5 s into the text-encoder weight conversion (line 'converting weights to device')
#   C  the stop comes 1 s after the gate, while the fixture opens the device
#   G  the stop comes at the gate line, as the device open starts (the open cannot be interrupted: the longest case)
#   L  the stop comes 3 s into the load of the converted text encoder (no conversion: the leaf is linked)
#   F  the stop comes 25 s after the load, in the warm clip;  H  45 s after the load, later in the warm clip
# Only test A converts (T1588_BUILD=1, no text-encoder leaf); every other test loads the linked leaf, as a lane job does.
# One line per test: STOPTEST <t>: ok|miss, the seconds from the stop to the driver's exit (the broker gives 10 s
# between SIGTERM and SIGKILL), rc, and whether a process of ours still has a chip open. The broker's own SIGTERM and
# the budget go through the same loop. No reset, no chip write, no sudo; only this job's own driver pid is signalled.
# Exit 0 only when every driver ended cleanly (device closed by its own code); else 6.
set -uo pipefail
BUDGET=${1:-550}; TAG=${2:-sp}; TESTS=${3:-D,B,A,C}
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t1598
B=/home/smarton/fasth3/data/builds/f1d42f712847
S=/home/smarton/fasth3/data/t1598/stage; W=$S/tree-ba296b215de6
C0=/home/smarton/fasth3/data/t1444/dit_cache/minimax-h3
Q=/home/smarton/fasth3/data/t1598/b4
PY=$P/python_env/bin/python
START=$(date +%s)
say() { echo "job1598b4 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
ms() { echo $(($(date +%s%N) / 1000000)); }
[ "$(hostname -s)" = g15blx04 ] || { echo "job1598b4: this is $(hostname -s), not blx04"; exit 2; }
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 550 ] || { echo "budget 150..550 s, never more"; exit 2; }
case $TAG in ''|*[!a-z0-9]*) echo "tag: a-z and 0-9"; exit 2 ;; esac
case $TESTS in ''|*[!ABCDFGHL,]*) echo "tests: A, B, C, D, F, G, H, L joined by commas"; exit 2 ;; esac
# where a masking variable hides the chips, this is not a broker job: nothing is opened (it is never unset here)
if [ "${TT_VISIBLE_DEVICES+set}" = set ] && [ -z "${TT_VISIBLE_DEVICES}" ]; then say "NOTSTARTED the chips are masked: not a broker job"; exit 0; fi
for f in $B/.fh-build-ok $W/COMMIT $W/pytest.ini $D/drive_flash1598.py $S/in/cases.json $S/in/frames/ex4-first.png \
  $S/in/frames/ex4-last.png /home/smarton/models/minimax-h3/model_index.json /home/smarton/fasth3/data/flash/fl2va_bf16/config.json $PY; do
  [ -e $f ] || { say "NOTSTARTED missing: $f"; exit 0; }
done
grep -q '# READY1205' $D/drive_flash1598.py && grep -q '_stop_gate' $D/drive_flash1598.py || { say "NOTSTARTED the driver is not the one with the gate"; exit 0; }
mkdir -p $Q/jobs $Q/out $Q/tmp $Q/home $Q/jit $Q/dit/minimax-h3 || exit 3
exec 9> $Q/job.lock
flock -n 9 || { say "NOTSTARTED another job holds $Q/job.lock"; exit 0; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { say "NOTSTARTED $N of 32 chips in /dev/tenstorrent"; exit 0; }
# our own cache folder: a real folder per leaf with a link per config subfolder. The text encoder's folder is set per
# test: linked like the others (the driver loads it), or left out for test A, where the driver converts it into a
# folder of ours, which is deleted again below. rm -rf on it removes links, never what they point to.
link_leaf() {  # link_leaf <leaf name>
  local n=$1 c
  mkdir -p $Q/dit/minimax-h3/$n
  for c in $C0/$n/*/; do [ -d "$c" ] && ln -sfn "$(readlink -f ${c%/})" $Q/dit/minimax-h3/$n/$(basename $c); done
  return 0
}
rm -rf $Q/dit/minimax-h3/text_encoder
for l in $C0/*/; do n=$(basename $l); [ "$n" = text_encoder ] || link_leaf $n; done
say "start $TAG: tests $TESTS, budget $BUDGET s, tree $(cut -c1-12 $W/COMMIT), driver $(sha256sum $D/drive_flash1598.py | cut -c1-16), leaves $(ls $Q/dit/minimax-h3 | wc -l), load $(cut -d' ' -f1 /proc/loadavg)"
holders() {  # read only: processes of this account with a chip open
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    [ -r $d/fd ] || continue
    ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent || continue
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-90)
    echo "open $p $c"
  done
  return 0
}
caught() {  # caught <pid> <mask>: does the driver catch that signal now (SigCgt of /proc/<pid>/status)?
  local c; c=$(awk '/^SigCgt/ {print $2}' /proc/$1/status 2> /dev/null)
  [ -n "$c" ] && [ $((0x$c & $2)) != 0 ]
}
TERMED=; trap 'TERMED=1' TERM HUP INT
DRV=; BAD=0; RAN=
trap '[ -z "$DRV" ] || rm -f "$DRV"' EXIT
cd $Q/out || exit 3
run_test() {
  local t=$1 J=$Q/jobs/$TAG-$t ROOT=$Q/out/$TAG-$t trig delay what need build=
  case $t in
    D) trig=; delay=0; need=45; what="the stop was there before the driver started" ;;
    B) trig='T1205 body: the device is open'; delay=0; need=110; what="right after the device open" ;;
    C) trig='T1205 gate: no stop, the device opens next'; delay=1; need=110; what="1 s after the gate, while the device opens" ;;
    A) trig='converting weights to device'; delay=5; need=130; build=T1588_BUILD=1; what="5 s into the text-encoder weight conversion" ;;
    G) trig='T1205 gate: no stop, the device opens next'; delay=0; need=60; what="at the gate line, as the device open starts" ;;
    L) trig='text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP'; delay=3; need=120; what="3 s into the load of the converted text encoder" ;;
    F) trig='T1205 loaded in'; delay=25; need=190; what="25 s after the load, in the warm clip" ;;
    H) trig='T1205 loaded in'; delay=45; need=210; what="45 s after the load, later in the warm clip" ;;
  esac
  local left=$((START + BUDGET - 25 - $(date +%s)))
  if [ -n "$TERMED" ] || [ $left -lt $need ]; then echo "STOPTEST $t: not run ($left s left, it needs $need${TERMED:+; the SIGTERM of the broker came})"; return 0; fi
  RAN="$RAN$t"
  rm -rf $J $ROOT $Q/dit/minimax-h3/text_encoder; mkdir -p $J $ROOT
  [ $t = A ] || link_leaf text_encoder
  local STOPF=$J/stop T0; T0=$(date +%s)
  [ $t != D ] || echo "TEST D: $what" > $STOPF
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_stopb4_${TAG}_$t.py
  cp $D/drive_flash1598.py $DRV || { echo "STOPTEST $t: miss, the driver could not be placed"; BAD=1; return 0; }
  say "test $t ($what): $left s left"
  # env execs nice, nice execs python: $! is the driver itself. The broker's own TT_VISIBLE_DEVICES, if it sets one, is kept.
  env -i PATH=$P/python_env/bin:/usr/local/bin:/usr/bin:/bin HOME=$Q/home TMPDIR=$Q/tmp LANG=C.UTF-8 \
    ${TT_VISIBLE_DEVICES+TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES} \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$Q/jit TT_DIT_CACHE_DIR=$Q/dit \
    MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
    MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
    T1205_ROOT=$ROOT T1205_LABEL=stopb4 T1205_CASES=$S/in/cases.json T1205_FRAME=$S/in/frames/ex4-first.png \
    T1205_END=$S/in/frames/ex4-last.png T1205_PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44 T1205_OPT= T1205_SHA=$(cat $W/COMMIT) \
    T1205_DEADLINE=$((START + BUDGET - 20)) T1205_JOB=$TAG-$t T1205_FIRST=flash T1205_STOP_FILE=$STOPF ${build:+$build} \
    nice -n 5 $PY -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$((BUDGET + 40)) \
    "$DRV" -k test_t1205 > $J/flash.log 2>&1 &
  local PID=$! WHY= SENT=0 TERMSENT=no DUMPED=no SEEN= TRIG=no now nowms i=0
  [ $t != D ] || { WHY="TEST D: $what"; SENT=$(ms); TRIG=yes; }
  while kill -0 $PID 2> /dev/null; do
    if [ -z "$WHY" ]; then
      sleep 0.5; i=$((i + 1)); now=$(date +%s)
      if [ -z "$SEEN" ] && grep -aqF "$trig" $J/flash.log 2> /dev/null; then SEEN=$now; fi
      if [ -n "$TERMED" ]; then WHY="TERMED the broker's SIGTERM"
      elif [ $now -ge $((START + BUDGET - 25)) ]; then WHY="STOPPED the budget of $BUDGET s"
      elif [ -n "$SEEN" ] && [ $((now - SEEN)) -ge $delay ]; then WHY="TEST $t: $what"; TRIG=yes
      fi
      if [ -n "$WHY" ]; then
        SENT=$(ms); echo "$WHY" > $STOPF
        say "stopping the driver by its stop file, $((now - T0)) s into the test: $WHY; $(grep -E '^Sig(Blk|Ign|Cgt)' /proc/$PID/status 2> /dev/null | tr -s '\t\n' ' '); last log line: $(tail -c 600 $J/flash.log | tail -n 1 | cut -c1-24,50-210)"
      fi
      [ $((i % 120)) = 0 ] && say "test $t runs $((now - T0)) s"
    else
      sleep 0.2; nowms=$(ms)
      if [ $TERMSENT = no ] && [ $((nowms - SENT)) -ge 4000 ] && caught $PID 0x4000; then
        say "the driver still runs 4 s after the stop file: SIGTERM to pid $PID"; kill -TERM $PID 2> /dev/null; TERMSENT=yes
      elif [ $DUMPED = no ] && [ $((nowms - SENT)) -ge 8000 ] && caught $PID 0x200; then
        say "the driver still runs 8 s after the stop: SIGUSR1 for a stack dump, no SIGKILL from here"; kill -USR1 $PID 2> /dev/null; DUMPED=yes
      fi
    fi
  done
  local rc=0 end dur=- in10=-; wait $PID || rc=$?; end=$(ms)
  rm -f $DRV; DRV=
  if [ $SENT != 0 ]; then
    dur=$(((end - SENT) / 1000)).$((((end - SENT) % 1000) / 100))
    in10=no; [ $((end - SENT)) -gt 10000 ] || in10=yes
  fi
  [ $t != D ] || { dur=$(((end - T0 * 1000) / 1000)); in10="n/a, the whole run"; }
  local sum opened stopped ends gate H v=ok
  sum=$(grep -aE '^=+ .*(passed|skipped|failed|error)' $J/flash.log | tail -n 1 | tr -d '=' | cut -c1-70)
  opened=$(grep -acF 'T1205 body: the device is open' $J/flash.log)
  stopped=$(grep -acE 'T1205 stopped: ' $J/flash.log)
  ends=$(grep -acF 'T1205 body ends: the fixture closes the device' $J/flash.log)
  gate=$(grep -acF 'T1205 stopped before the device open' $J/flash.log)
  H=$(holders)
  [ $rc = 0 ] || v="miss (rc $rc)"
  [ -z "$H" ] || v="miss (a process of ours has a chip open)"
  if [ $t = D ]; then
    { [ "$gate" -ge 1 ] && [ "$opened" = 0 ] && grep -aqE '^=+ .*1 skipped' $J/flash.log; } || v="miss (no clean skip before the open)"
  else
    { [ "$stopped" -ge 1 ] && [ "$ends" -ge 1 ] && grep -aqE '^=+ .*1 passed' $J/flash.log; } || v="miss (no clean stop in the test body)"
    [ $TRIG = yes ] || v="miss (the point was not reached: ${WHY:-the driver ended by itself})"
  fi
  [ "$v" = ok ] || BAD=1
  echo "STOPTEST $t: $v; $what; stop to exit $dur s (within the broker's 10 s: $in10); rc $rc; pytest:$sum; device opened $opened, stopped line $stopped, close line $ends, gate skip $gate; SIGTERM sent $TERMSENT, stack dump $DUMPED; chip holders of ours after: ${H:-none}; test took $(($(date +%s) - T0)) s"
  echo "STOPTEST $t raises: $(grep -a 'T1205 stop raised' $J/flash.log | tail -n 1 | sed 's/.*T1205 stop raised //' | cut -c1-900)"
  grep -aE 'T1205 (gate|body|stopped|load)|converting weights|T1588 |[Cc]los(e|ing) .*(device|mesh)' $J/flash.log | tail -n 8 | cut -c1-220
  if [ $rc != 0 ]; then
    say "first error lines, then the last 20 lines of test $t"
    grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus' $J/flash.log | head -n 3 | cut -c1-300; tail -n 20 $J/flash.log | cut -c1-300
  fi
  [ $t != A ] || rm -rf $Q/dit/minimax-h3/text_encoder
  return 0
}
for t in ${TESTS//,/ }; do run_test $t; done
rm -rf $Q/dit/minimax-h3/text_encoder
say "end $TAG after $(($(date +%s) - START)) s: ran ${RAN:-none}, ${TERMED:+the SIGTERM of the broker came, }load $(cut -d' ' -f1 /proc/loadavg)"
if [ $BAD = 0 ]; then echo "STOPRESULT $TAG: clean, ran ${RAN:-none} of $TESTS"; exit 0; fi
echo "STOPRESULT $TAG: a driver did not end cleanly, ran ${RAN:-none} of $TESTS"; exit 6
