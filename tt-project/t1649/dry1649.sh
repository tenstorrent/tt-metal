#!/bin/bash
# t1649, blx04 side, CPU only: a dry run of a Beanfield lane job body's stop loop with stand-ins, no device and no
# lane host. After t1598/dry1598.sh. A throw-away lane folder /home/smarton/fasth3/data/t1649/dry-<n> gets a copy of
# t<n>/job<n>.sh and a stand-in "python" that plays the driver (it opens nothing). The copy differs from the body only
# by its folder (T=) and by the box-bound checks taken out: the host name, the chip holders and the chip count.
# Cases: A `stop <tag>` and a driver that takes the stop file -> exit 7, no signal to the driver; B SIGTERM to the body
# and a driver that does not take the stop file -> SIGTERM after 4 s, exit 7; C the driver ends by itself -> DONE,
# exit 0; D a driver that ignores SIGTERM -> the body sends no SIGTERM (not caught), a SIGUSR1 at 8 s, never SIGKILL,
# and waits for the driver (DONE); E the caller's pipe is gone (a lost ssh) and a stop -> the body still waits and
# cleans up, exit 7; G a stop before the driver's gate -> 1 skipped counts as stopped, exit 7; F the budget (150 s)
# ends -> the stop file at 145 s, exit 7. Every case must end with the driver's own exit.
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1649/dry1649.sh <1588|1593|1594> [cases, default "A B C D E G F"]
set -uo pipefail
n=${1:?1588, 1593 or 1594}; CASES=${2:-A B C D E G F}
case $n in 1588|1593|1594) ;; *) echo "1588, 1593 or 1594"; exit 2 ;; esac
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1649/dry-$n; BODY=$P/t$n/job$n.sh
case $D in /home/smarton/fasth3/data/t1649/dry-1588|/home/smarton/fasth3/data/t1649/dry-1593|/home/smarton/fasth3/data/t1649/dry-1594) rm -rf $D ;; esac
miss=0
# static: nothing in the body can send SIGKILL, and the driver is signalled in two places only (TERM, USR1)
if grep -nE 'kill +-(9|KILL|s +KILL)|timeout +-|p[k]ill|kill[a]ll' $BODY; then miss=1; echo "DRY: miss $n static: a SIGKILL or timeout line";
elif [ "$(grep -cE 'kill -(TERM|USR1) \$PID' $BODY)" != 2 ]; then miss=1; echo "DRY: miss $n static: signal lines to the driver";
else echo "DRY: ok $n static: no SIGKILL, no timeout, the driver gets TERM and USR1 only"; fi
for w in tree-ba296b215de6 tt-metal; do mkdir -p $D/$w/models/tt_dit/tests/models/minimax_h3 || exit 3; echo ba296b215de60000 > $D/$w/COMMIT; done
mkdir -p $D/bin $D/in/frames $D/models/minimax-h3 $D/models/flash/fl2va_bf16 $D/venv/bin $D/tasks \
  $D/build-f1d42f712847/ttnn/ttnn $D/tt-metal/ttnn/ttnn || exit 3
echo stub > $D/build-f1d42f712847/ttnn/ttnn/_ttnn.so; echo stub > $D/tt-metal/ttnn/ttnn/_ttnn.so
sed -E -e "s#^T=[^;]*;#T=$D;#" -e '/^\[ "\$\(hostname -s\)" = /d' -e '/not started, the chips are held:/d' \
  -e '/^\[ "\$N" = 32 \] \|\| /d' -e '/^n=\$\(chips\); \[ "\$n" -ge 32 \] \|\| /d' $BODY > $D/bin/job$n.sh
gone=$(diff $BODY $D/bin/job$n.sh | grep -c '^<'); new=$(diff $BODY $D/bin/job$n.sh | grep -c '^>')
case $n:$gone:$new in 1588:3:1|1593:4:1|1594:4:1) ;; *) echo "DRY: miss $n the copy differs by $gone/$new lines"; exit 1 ;; esac
for f in DONE-small DONE-build DONE-venv DONE-check DONE-flash DONE-base in/cases.json in/frames/ex4-first.png \
  in/frames/ex4-last.png models/minimax-h3/model_index.json models/flash/fl2va_bf16/config.json; do : > $D/$f; done
echo '# READY1205' > $D/in/drive_flash.py
cat > $D/venv/bin/python <<'EOF'
#!/bin/bash
# stand-in for the driver: DRY_MODE file = takes the stop file; term = only SIGTERM; deaf = ignores SIGTERM;
# gate = 2 s of "imports", then the driver's gate: a stop that is there skips the test before the device open
end() { echo "T1205 stop: $1"; echo "===== 1 passed in 1.00s ====="; exit 0; }
m=${DRY_MODE:-file}
case $m in deaf) trap '' TERM ;; gate) trap ':' TERM ;; *) trap 'end SIGTERM' TERM ;; esac
trap 'echo "stand-in: stack dump asked"' USR1
if [ $m = gate ]; then
  n=0; while [ $n -lt 10 ]; do sleep 0.2 & wait $!; n=$((n + 1)); done
  if [ -e "$T1205_STOP_FILE" ]; then
    echo "T1205 stopped before the device open: $(head -c 80 "$T1205_STOP_FILE")"; echo "===== 1 skipped in 0.10s ====="; exit 0
  fi
  m=file
fi
n=0
while [ $n -lt $((${DRY_RUN_S:-30} * 5)) ]; do
  sleep 0.2 & wait $!; n=$((n + 1))
  [ $m = file ] && [ -e "$T1205_STOP_FILE" ] && end "stop file: $(head -c 80 "$T1205_STOP_FILE")"
done
: > "$T1205_ROOT/done"; echo "===== 1 passed in 1.00s ====="; exit 0
EOF
chmod +x $D/bin/job$n.sh $D/venv/bin/python
printf 'DRY_MODE=file\n' > $D/tasks/dry-file; printf 'DRY_MODE=term\n' > $D/tasks/dry-term
printf 'DRY_MODE=file\nDRY_RUN_S=3\n' > $D/tasks/dry-done; printf 'DRY_MODE=deaf\nDRY_RUN_S=12\n' > $D/tasks/dry-deaf
printf 'DRY_MODE=gate\n' > $D/tasks/dry-gate; printf 'DRY_MODE=file\nDRY_RUN_S=200\n' > $D/tasks/dry-long
run() {  # run <case> <tasks file> <tenths of a second after the driver's start> <stop|term|none> <rc> <log has> <log has not> [pipe]
  local c=$1 pid rc t0=$(date +%s) i=0 x=ok o=$D/$1.out l=$D/jobs/dry$1/flash.log drv
  if [ "${8:-}" = pipe ]; then bash $D/bin/job$n.sh flash dry$c 150 dry-${c,,} wex,ex $2 > >(head -n 1 > $o.pipe) 2> $o &
  else bash $D/bin/job$n.sh flash dry$c 150 dry-${c,,} wex,ex $2 > $o 2>&1 &
  fi
  pid=$!
  while [ ! -e $l ] && [ $i -lt 600 ] && kill -0 $pid 2> /dev/null; do sleep 0.1; i=$((i + 1)); done   # the driver runs: the traps are set
  i=0; while [ $i -lt $3 ]; do sleep 0.1; i=$((i + 1)); done
  case $4 in
    stop) bash $D/bin/job$n.sh stop dry$c >> $o.stop 2>&1 || x="the stop call failed" ;;
    term) kill -TERM $pid ;;
  esac
  wait $pid; rc=$?
  drv=$(ls $D/tree-ba296b215de6/models/tt_dit/tests/models/minimax_h3 $D/tt-metal/models/tt_dit/tests/models/minimax_h3 | grep -c drive_t1205)
  [ $rc = $5 ] || x="rc $rc, not $5"
  [ "$drv" = 0 ] || x="the driver copy was left"
  grep -qE '^=+ 1 (passed|skipped)' $l 2> /dev/null && grep -qF "$(tail -n 1 $l)" $D/out/dry-${c,,}/run.log || x="the driver's own end is not in run.log"
  if [ "${8:-}" != pipe ]; then
    grep -qE "$6" $o || x="the log lacks: $6"; grep -qE "$7" $o && x="the log has: $7"
    [ $4 != stop ] || { bash $D/bin/job$n.sh stop dry$c > /dev/null 2>&1; [ $? = 3 ] || x="a second stop did not say 'not running'"; }
  fi
  if [ "$x" = ok ]; then
    echo "DRY: ok $n $c rc $rc, $(($(date +%s) - t0)) s; $(tail -n 1 $l | cut -c1-40); $(grep -oE 'the driver ended [0-9.]+ s after the stop' $o | head -n 1)"
  else
    miss=1; echo "DRY: miss $n $c: $x; rc $rc; $(tail -n 3 $o | cut -c1-200 | tr '\n' '|')"
  fi
}
for c in $CASES; do case $c in
  A) run A dry-file 30 stop 7 "stopping the driver by its stop file: TERMED.*STOPPED on time, send it again: TERMED|STOPPED on time, send it again: TERMED" "SIGTERM to pid|SIGUSR1" ;;
  B) run B dry-term 30 term 7 "4 s after the stop file: SIGTERM to pid" "SIGUSR1" ;;
  C) run C dry-done 0 none 0 "DONE flash" "stopping the driver" ;;
  D) run D dry-deaf 30 term 0 "SIGUSR1 for a stack dump, no SIGKILL from here" "SIGTERM to pid" ;;
  E) run E dry-file 30 term 7 - - pipe ;;
  G) run G dry-gate 5 term 7 "STOPPED on time, send it again: TERMED" "SIGTERM to pid|SIGUSR1|FAILED" ;;
  F) run F dry-long 0 none 7 "stopping the driver by its stop file: STOPPED the budget of 150 s" "SIGTERM to pid|SIGUSR1|FAILED" ;;
  *) echo "DRY: miss $n unknown case $c"; miss=1 ;;
esac; done
echo "DRY: $n $([ $miss = 0 ] && echo all ok || echo MISS)"
exit $miss
