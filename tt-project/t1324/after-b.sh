#!/bin/bash
# task 1324: what follows chain b, without a model run. after-b.sh <chain b's rc file>
# Waits for chain b's rc file (its post steps end before it is written), re-makes the table, the pose rows, the
# sheets and both pages with F-L in them, sends the rate lines as a RATE: note, and starts chain c (the candidate
# M-E, plan-c.txt, 1120x640) only when part 3 of RULE-RATE.txt reads SMALL DUCKS MORE. Any other reading (ALIKE,
# FULL DUCKS MORE, OPEN), a device stop of chain b or a used-up job cap (5 jobs): no job; the next model run decides.
set -u
RC=${1:?chain b rc file}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1324; X=/home/smarton/fasth3/private/head-dip-rate
CPU=$P/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
LINK="[task #1324](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1324)"
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
say() { echo "$(now) after-b: $*"; }
cd $P || exit 2
while [ ! -e "$RC" ]; do sleep 60; done
say "chain b ended, rc $(head -c 20 "$RC" | tr -d '\n')"
$CPU $PY -I $D/measure1324.py table > $D/after-b.table.log 2>&1 || say "table failed"
$CPU $PY -I $D/pose1324.py pose > $D/after-b.pose.log 2>&1 || say "pose failed"
$CPU $PY -I $D/pose1324.py sheets >> $D/after-b.pose.log 2>&1 || say "sheets failed"
$CPU $PY -I $D/pose1324.py page >> $D/after-b.pose.log 2>&1 || say "pose page failed"
$CPU $PY -I $D/measure1324.py page >> $D/after-b.table.log 2>&1 || say "page failed"
V=$(grep -m1 "verdict of part 3:" $X/table.txt | sed 's/^ *//' | cut -c1-300)
E=$(grep -m1 "^ *Euler: S-E ducks" $X/table.txt | sed 's/^ *//' | cut -c1-300)
L=$(grep -m1 "^ *LCM: S-L ducks" $X/table.txt | sed 's/^ *//' | cut -c1-300)
PF=$(grep -m1 "^v1t f8-lc" $X/pose.txt | cut -c1-200)
jobs=$(cat $D/*.ran 2>/dev/null | sort -u | wc -l)
say "$E | $L | $V | jobs so far $jobs"
go=0; next="no candidate job is submitted by this step; the next run of the task reads the table"
case "$V" in
  "verdict of part 3: SMALL DUCKS MORE"*)
    if [ -e $D/b.safety_stop ]; then next="chain b stopped on a device fault: no candidate job"
    elif [ "$jobs" -ge 5 ]; then next="the cap of 5 jobs is used up: no candidate job"
    else go=1; next="the candidate M-E (1120x640, Euler, 10 seeds, one job) is submitted now behind the broker's line"; fi ;;
  "verdict of part 3: ALIKE"*) next="by the rule no candidate arm is rendered (stop condition)" ;;
esac
ttp note "RATE: $LINK start-picture arms, one pass of 8 forwards, hedgehog ex4, 10 s, ErosMax v1t, seeds 42-51, head duck by the rule as written (D >= 3 px on the export), measured by the script after chain b, not yet read by a model run: $E. $L. ${V:-no verdict line}. Pose row of full-size LCM: ${PF:-not made}. Next: $next. Table and clips: $X/index.html; pose sheets: $X/pose.html. Sent $(now)." > $D/after-b.note.log 2>&1 || say "note failed"
if [ $go = 1 ]; then
  say "start chain c"
  bash $D/chain1324.sh c v1t "$(cat $D/plan-c.txt)" - 1
  say "chain c ended rc $?"
  $CPU $PY -I $D/pose1324.py pose >> $D/after-b.pose.log 2>&1 || true
  $CPU $PY -I $D/pose1324.py page >> $D/after-b.pose.log 2>&1 || true
  $CPU $PY -I $D/measure1324.py page >> $D/after-b.table.log 2>&1 || true
fi
say "done: $V"
