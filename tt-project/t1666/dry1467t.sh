#!/bin/bash
# t1666, blx04 side, CPU only: a dry run of t1467/flashtask1467.sh's stop loop with stand-ins, no device and no lane
# host. The same as t1666/dry1526d.sh (read its header for the cases), for the other body that runs inside a job of
# job1467.sh: it takes no arm, needs 60 s to its deadline, and writes under out/flash/bdev1. The body runs as it is
# (0 lines changed) against a throw-away folder /home/smarton/fasth3/data/t1666/dry-1467t.
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1666/dry1467t.sh [cases, default "A B C D E G F"]
set -uo pipefail
CASES=${1:-A B C D E G F}
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1666/dry-1467t; BODY=${DRY_BODY:-$P/t1467/flashtask1467.sh}
W=$D/tree-ddc859a8060c; ROOT=$D/out/flash/bdev1
rm -rf $D
echo "DRY: 1467t body $BODY sha256 $(sha256sum < $BODY | cut -c1-12)"
miss=0
if grep -nE 'kill +-(9|KILL|s +KILL)|timeout +-|p[k]ill|kill[a]ll' $BODY; then miss=1; echo "DRY: miss 1467t static: a SIGKILL or timeout line";
elif [ "$(grep -cE 'kill -(TERM|USR1) \$PID' $BODY)" != 2 ]; then miss=1; echo "DRY: miss 1467t static: signal lines to the driver";
else echo "DRY: ok 1467t static: no SIGKILL, no timeout, the driver gets TERM and USR1 only"; fi
mkdir -p $W/models/tt_dit/tests/models/minimax_h3 $D/bin $D/in/frames $D/models/minimax-h3 $D/venv/bin $D/jobs || exit 3
echo ddc859a8060c > $W/COMMIT
for f in DONE-venv DONE-check DONE-parts DONE-port-ddc859a8060c DONE-flash-fl2va_bf16 tree-ddc859a8060c/pytest.ini in/cases.json \
  in/frames/ex4-first.png in/frames/ex4-last.png models/minimax-h3/model_index.json; do : > $D/$f; done
echo '# READY1205' > $D/bin/drive_flash1467.py
# task 1649's stand-in driver; the body starts it under env -i, so its mode comes from a file beside it
sed -n "/^cat > \$D\/venv\/bin\/python <<'EOF'/,/^EOF/p" $P/t1649/dry1649.sh | sed -e '1d;$d' -e '2a . "$(dirname "$0")/dry.env"' > $D/venv/bin/python
grep -q '^m=\${DRY_MODE:-file}' $D/venv/bin/python || { echo "DRY: miss 1467t the stand-in of dry1649.sh was not found"; exit 1; }
chmod +x $D/venv/bin/python
run() {  # run <case> <mode> <driver's run s> <tenths of a second after the driver's start> <term|none> <rc> <log has> <log has not> [pipe] [s to the deadline]
  local c=$1 pid rc t0=$(date +%s) i=0 x=ok o=$D/$1.out J=$D/jobs/dry$1 l=$D/jobs/dry$1/flash.log drv
  mkdir -p $J; printf 'DRY_MODE=%s\nDRY_RUN_S=%s\n' $2 $3 > $D/venv/bin/dry.env
  if [ "${9:-}" = pipe ]; then T1467_T=$D T1467_JOB=dry$c T1467_JOBDIR=$J T1467_DEADLINE=$((t0 + ${10:-150})) bash $BODY > >(while [ ! -e $l ]; do sleep 0.2; done; sleep 1) 2> $o &   # the reader goes away 1 s after the driver's start
  else T1467_T=$D T1467_JOB=dry$c T1467_JOBDIR=$J T1467_DEADLINE=$((t0 + ${10:-150})) bash $BODY > $o 2>&1 &
  fi
  pid=$!
  while [ ! -e $l ] && [ $i -lt 600 ] && kill -0 $pid 2> /dev/null; do sleep 0.1; i=$((i + 1)); done   # the driver runs: the traps are set
  i=0; while [ $i -lt $4 ]; do sleep 0.1; i=$((i + 1)); done
  [ $5 != term ] || kill -TERM $pid
  wait $pid; rc=$?
  drv=$(ls $W/models/tt_dit/tests/models/minimax_h3 | grep -c drive_t1205)
  [ $rc = $6 ] || x="rc $rc, not $6"
  [ "$drv" = 0 ] || x="the driver copy was left"
  grep -qE '^=+ 1 (passed|skipped)' $l 2> /dev/null && grep -qF "$(tail -n 1 $l)" $ROOT/run.log || x="the driver's own end is not in run.log"
  if [ "${9:-}" != pipe ]; then grep -qE "$7" $o || x="the log lacks: $7"; grep -qE "$8" $o && x="the log has: $8"; fi
  if [ "$x" = ok ]; then
    echo "DRY: ok 1467t $c rc $rc, $(($(date +%s) - t0)) s; $(tail -n 1 $l | cut -c1-40); $(grep -oE 'the driver ended [0-9.]+ s after the stop' $o | head -n 1)"
  else
    miss=1; echo "DRY: miss 1467t $c: $x; rc $rc; $(tail -n 3 $o | cut -c1-200 | tr '\n' '|')"
  fi
}
SA='STOPPED on time, send it again: TERMED'
for c in $CASES; do case $c in
  A) run A file 30 30 term 7 "$SA" "SIGTERM to pid|SIGUSR1" ;;
  B) run B term 30 30 term 7 "4 s after the stop file: SIGTERM to pid" "SIGUSR1" ;;
  C) run C file 3 0 none 0 ": DONE flash:" "stopping the driver" ;;
  D) run D deaf 12 30 term 0 "SIGUSR1 for a stack dump, no SIGKILL from here" "SIGTERM to pid" ;;
  E) run E file 30 30 term 7 - - pipe ;;
  G) run G gate 30 5 term 7 "$SA" "SIGTERM to pid|SIGUSR1|FAILED" ;;
  F) run F file 200 0 none 7 "stopping the driver by its stop file: STOPPED 25 s past the driver's deadline" "SIGTERM to pid|SIGUSR1|FAILED" "" 62 ;;
  *) echo "DRY: miss 1467t unknown case $c"; miss=1 ;;
esac; done
echo "DRY: 1467t $([ $miss = 0 ] && echo all ok || echo MISS)"
[ $miss != 0 ] || rm -rf $D
exit $miss
