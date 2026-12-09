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
# t1658 added the bodies that jobs really run: t1597/job1597.sh (f201; its exit code is 0 for all but FAILED, so its
# verdict is read from jobs/<tag>/result), t1591/job1591.sh, t1612/job1612.sh and t1637/job1637.sh.
# DRY_BODY=<file> checks a candidate file in place of t<n>/job<n>.sh.
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1649/dry1649.sh <1588|1593|1594|1597|1591|1612|1637|1603|1622|1644|1633|1654|1660|1653> [cases, default "A B C D E G F"]
set -uo pipefail
n=${1:?1588, 1593, 1594, 1597, 1591, 1612, 1637, 1603, 1622, 1644, 1633, 1654, 1660 or 1653}; CASES=${2:-A B C D E G F}
TREE=tree-ba296b215de6; DRVIN=in/drive_flash.py; BODYDEF=t$n/job$n.sh   # the lane's checkout and the staged driver the body copies
case $n in
  1588) DIFFS=3:1 ;;
  1593|1594|1597) DIFFS=4:1 ;;
  1591) DIFFS=5:1; DRVIN=in/drive1591.py ;;
  1612) DIFFS=3:1; TREE=tree-a29b7b89691c; DRVIN=in/drive1612.py ;;
  1637) DIFFS=3:1; TREE=tree-e6b750851e27; DRVIN=in/drive1637.py ;;
  # t1666: the bodies left in finished tasks' folders (1603, 1622, 1644, 1653) and on finished tasks' branches only
  # (1633, 1654, 1660: their ported pairs are in t1666/ported/)
  1603|1622) DIFFS=4:1; [ $n = 1603 ] || PLN=wex-z1536x672,ex-z1536x672; DRVIN=in/drive_flash$n.py; BODYDEF=t$n/lane/job$n.sh ;;
  1644) DIFFS=3:1; PLN=wex-z1536x672-n243,ex-z1536x672-n243; DRVIN=in/drive_flash$n.py; BODYDEF=t$n/lane/job$n.sh ;;
  1654|1660) DIFFS=3:1; PLN=wex-z1536x672-n243,ex-z1536x672-n243; [ $n = 1660 ] || PLN=wex-z768x1344-n243,ex-z768x1344-n243; DRVIN=in/drive_flash$n.py; BODYDEF=t1666/ported/job$n.sh ;;
  1633) DIFFS=3:1; TREE=tree-e6b750851e27; DRVIN=t1633/drive_flash1633.py; BODYDEF=t1666/ported/job$n.sh ;;
  1653) DIFFS=3:1; DRVIN=in/drive1653.py ;;
  *) echo "1588, 1593, 1594, 1597, 1591, 1612, 1637, 1603, 1622, 1644, 1633, 1654, 1660 or 1653"; exit 2 ;;
esac
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1649/dry-$n; BODY=${DRY_BODY:-$P/$BODYDEF}
case $n in 1588|1593|1594|1597|1591|1612|1637|1603|1622|1644|1633|1654|1660|1653) rm -rf /home/smarton/fasth3/data/t1649/dry-$n ;; esac
echo "DRY: $n body $BODY sha256 $(sha256sum < $BODY | cut -c1-12)"
miss=0
# static: nothing in the body can send SIGKILL, and the driver is signalled in two places only (TERM, USR1)
if grep -nE 'kill +-(9|KILL|s +KILL)|timeout +-|p[k]ill|kill[a]ll' $BODY; then miss=1; echo "DRY: miss $n static: a SIGKILL or timeout line";
elif [ "$(grep -cE 'kill -(TERM|USR1) \$PID' $BODY)" != 2 ]; then miss=1; echo "DRY: miss $n static: signal lines to the driver";
else echo "DRY: ok $n static: no SIGKILL, no timeout, the driver gets TERM and USR1 only"; fi
for w in $TREE tt-metal; do mkdir -p $D/$w/models/tt_dit/tests/models/minimax_h3 || exit 3; echo ${TREE#tree-}0000 > $D/$w/COMMIT; done
echo a29b7b89691c > $D/$TREE/BUILD
mkdir -p $D/bin $D/in/frames $(dirname $D/$DRVIN) $D/models/minimax-h3 $D/models/flash/fl2va_bf16 $D/models/lightx2v-h3-turbo $D/venv/bin $D/tasks \
  $D/build-f1d42f712847/ttnn/ttnn $D/build-f1d42f712847/build_Release/lib $D/build-a29b7b89691c/ttnn/ttnn $D/tt-metal/ttnn/ttnn || exit 3
for b in build-f1d42f712847 build-a29b7b89691c tt-metal; do echo stub > $D/$b/ttnn/ttnn/_ttnn.so; done
# 1591: its own lane check (two lines) goes; 1612 and 1637 pick the lane folder by host name: any other host gets the dry folder
sed -E -e "s#^T=[^;]*;#T=$D;#" -e '/^\[ "\$\(hostname -s( \| tr A-Z a-z)?\)" = /d' -e '/not started, the chips are held:/d' \
  -e '/^\[ "\$N" = 32 \] \|\| /d' -e '/^n=\$\(chips\); \[ "\$n" -ge 32 \] \|\| /d' \
  -e '/^case "\$\(hostname -s\):\$T" in /d' -e '/is no lane of this script/d' \
  -e "s#^HOST=\\\$\(hostname -s\); T=[^;]*;#HOST=dry; T=$D;#" -e '/^case \$HOST in bh-glx-803-/d' \
  -e "s#^ *\*\) echo \"job[0-9]+: this is .*#*) T=$D; LOAD_S=30 ;;#" $BODY > $D/bin/job$n.sh
gone=$(diff $BODY $D/bin/job$n.sh | grep -c '^<'); new=$(diff $BODY $D/bin/job$n.sh | grep -c '^>')
case $gone:$new in $DIFFS) ;; *) echo "DRY: miss $n the copy differs by $gone/$new lines, not $DIFFS"; exit 1 ;; esac
for f in DONE-small DONE-tree DONE-build DONE-build-a29b7b89691c DONE-venv DONE-check DONE-check-a29b7b89691c DONE-flash DONE-base DONE-transformer \
  in/cases.json in/prof1637.py in/frames/ex4-first.png in/frames/ex4-last.png in/frames/ex4-first-z1536x672.png in/frames/ex4-last-z1536x672.png in/frames/ex4-first-z768x1344.png in/frames/ex4-last-z768x1344.png in/frames/ex4-first-1536x672.png in/frames/ex4-last-1536x672.png models/minimax-h3/model_index.json \
  models/flash/fl2va_bf16/config.json models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors \
  models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; do : > $D/$f; done
echo '# READY1205' > $D/$DRVIN
(cd $D && sha256sum $DRVIN in/prof1637.py > DONE-stage1637 && cp DONE-stage1637 DONE-stage1612) || exit 3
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
  local c=$1 pid rc t0=$(date +%s) i=0 x=ok o=$D/$1.out l=$D/jobs/dry$1/flash.log drv want=$5 res=
  # f201's body: exit 0 for all but FAILED (a REFUSED too), so its verdict is read from the result file
  if [ $n = 1597 ]; then want=0; res=DONE; [ $5 = 7 ] && res=STOPPED; fi
  if [ "${8:-}" = pipe ]; then bash $D/bin/job$n.sh flash dry$c 150 dry-${c,,} ${PLN:-wex,ex} $2 > >(head -n 1 > $o.pipe) 2> $o &
  else bash $D/bin/job$n.sh flash dry$c 150 dry-${c,,} ${PLN:-wex,ex} $2 > $o 2>&1 &
  fi
  pid=$!
  while [ ! -e $l ] && [ $i -lt 600 ] && kill -0 $pid 2> /dev/null; do sleep 0.1; i=$((i + 1)); done   # the driver runs: the traps are set
  i=0; while [ $i -lt $3 ]; do sleep 0.1; i=$((i + 1)); done
  case $4 in
    stop) bash $D/bin/job$n.sh stop dry$c >> $o.stop 2>&1 || x="the stop call failed" ;;
    term) kill -TERM $pid ;;
  esac
  wait $pid; rc=$?
  drv=$(ls $D/$TREE/models/tt_dit/tests/models/minimax_h3 $D/tt-metal/models/tt_dit/tests/models/minimax_h3 | grep -c drive_t1205)
  [ $rc = $want ] || x="rc $rc, not $want"
  [ -z "$res" ] || [ "$(cat $D/jobs/dry$c/result 2> /dev/null)" = $res ] || x="the result file reads '$(cat $D/jobs/dry$c/result 2> /dev/null)', not $res"
  [ "$drv" = 0 ] || x="the driver copy was left"
  grep -qE '^=+ 1 (passed|skipped)' $l 2> /dev/null && grep -qF "$(tail -n 1 $l)" $D/out/dry-${c,,}/run.log || x="the driver's own end is not in run.log"
  if [ "${8:-}" != pipe ]; then
    grep -qE "$6" $o || x="the log lacks: $6"; grep -qE "$7" $o && x="the log has: $7"
    [ $4 != stop ] || { bash $D/bin/job$n.sh stop dry$c > /dev/null 2>&1; [ $? = 3 ] || x="a second stop did not say 'not running'"; }
  fi
  if [ "$x" = ok ]; then
    echo "DRY: ok $n $c rc $rc${res:+ result $res}, $(($(date +%s) - t0)) s; $(tail -n 1 $l | cut -c1-40); $(grep -oE 'the driver ended [0-9.]+ s after the stop' $o | head -n 1)"
  else
    miss=1; echo "DRY: miss $n $c: $x; rc $rc; $(tail -n 3 $o | cut -c1-200 | tr '\n' '|')"
  fi
}
SA='STOPPED on time( \(rc [0-9]+\))?, send it again: TERMED'
for c in $CASES; do case $c in
  A) run A dry-file 30 stop 7 "$SA" "SIGTERM to pid|SIGUSR1" ;;
  B) run B dry-term 30 term 7 "4 s after the stop file: SIGTERM to pid" "SIGUSR1" ;;
  C) run C dry-done 0 none 0 ": (RESULT )?DONE( |$)" "stopping the driver" ;;
  D) run D dry-deaf 30 term 0 "SIGUSR1 for a stack dump, no SIGKILL from here" "SIGTERM to pid" ;;
  E) run E dry-file 30 term 7 - - pipe ;;
  G) run G dry-gate 5 term 7 "$SA" "SIGTERM to pid|SIGUSR1|FAILED" ;;
  F) run F dry-long 0 none 7 "stopping the driver by its stop file: STOPPED the budget of 150 s" "SIGTERM to pid|SIGUSR1|FAILED" ;;
  *) echo "DRY: miss $n unknown case $c"; miss=1 ;;
esac; done
echo "DRY: $n $([ $miss = 0 ] && echo all ok || echo MISS)"
exit $miss
