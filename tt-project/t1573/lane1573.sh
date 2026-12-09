#!/bin/bash
# t1573: the arms of the comparison on a READY yyz2 lane (order o634; the coordinator's lanes update of 22:00 PST 12-08).
# Usage (blx04 side, detached): lane1573.sh <lane alias> ["1a 1c 1d"]
# Each arm is one device job of the lane's own job script (task 1588's job1588.sh, or the lane's copy of it) under
# `ttp lock <lock name>`, 570 s at most, back to back on the one box; the floor is a load-time switch, so an arm is a job.
# An arm whose job stopped on time (exit 7) or whose timed clips saw a 1-minute load over 16 is taken again under a new
# label (the kernels are compiled by then); the label that counts is in lane1573.state. Seconds from a lane are named
# with the lane and never set beside blx04's rows: 1a is rendered on the lane too.
# Exit: 0 all arms done and the table written; 75 the lane is not READY or stayed busy; 6 a job failed; 3 staging failed.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1573; R=/home/smarton/fasth3/data/t1573
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; B0=/home/smarton/fasth3/data/builds/f1d42f712847
A=${1:?lane alias}; ARMS=${2:-1a 1c 1d}
PLAN=wex4s-n362-f6-a-s44,ex4s-n362-f6-a-s44,ex4s-n362-f6-a-s42,ex4s-n362-f6-a-s43
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
ST=$D/lane1573.state; L=$R/lane-$A; mkdir -p $L/out $D/lane
say() { echo "[lane] $(date -u '+%F %T') $*"; }
read -r _ LK F < <(awk -v a="$A" '$1 == a' $P/harness/bin/fasth3-lanes.txt)
[ -n "$F" ] || { say "no lane $A in harness/bin/fasth3-lanes.txt"; exit 2; }
H=$(cat $D/go1573.head) || exit 3; TR=tree-${H:0:12}
"${SSH[@]}" $A "test -e $F/READY" < /dev/null || { say "$A: no READY marker in $F"; exit 75; }
JS=$("${SSH[@]}" $A "ls $F/bin/job1[0-9][0-9][0-9].sh | head -n 1" < /dev/null)
[ -n "$JS" ] || { say "$A: no job script in $F/bin"; exit 3; }
# each lane's copy names its own switches (job1593.sh reads T1593_TREE, its driver T1588_BUILD): read both names there
read -r TREEV BUILDV < <("${SSH[@]}" $A "grep -o 'T1[0-9]*_TREE' $JS | head -n 1; grep -o 'T1[0-9]*_BUILD' $F/in/drive_flash.py | head -n 1" < /dev/null | tr '\n' ' ')
[ -n "$TREEV" ] && [ -n "$BUILDV" ] || { say "$A: no tree or build switch name in $JS and in/drive_flash.py"; exit 3; }
say "lane $A (lock $LK, folder $F, job script $JS, switches $TREEV $BUILDV), head $H, arms: $ARMS"

# staging: the head's Python tree (the build f1d42f712847 serves it) and one switch file an arm
git -C $B0 diff --quiet $H -- ttnn tt_metal || { say "$H changes ttnn or tt_metal against the build: it needs its own build"; exit 3; }
[ "$(cat $R/$TR/COMMIT 2> /dev/null)" = "$H" ] || { say "no tree copy $R/$TR"; exit 3; }
armenv() {  # the switches of an arm, as run1573.sh sets them by label
  echo "$TREEV=$TR"; echo "$BUILDV=1"
  case $1 in
  1a) echo MINIMAX_H3_AGMM_TABLE_FLOOR=0 ;;
  1b) echo MINIMAX_H3_AGMM_TABLE_FLOOR=0; echo T1488_LADDER=111360 ;;
  1c) ;;
  1d) echo MINIMAX_H3_AGMM_TABLE_FLOOR=0; echo T1488_LADDER=111872 ;;
  *) return 1 ;;
  esac
}
base() { case $1 in 1a) echo flashoff-f1a ;; 1b) echo flashld-f1b ;; 1c) echo flashon-f1c ;; 1d) echo flashld-f1d ;; esac; }
bucket() { case $1 in 1a) echo 111616 ;; 1b|1c) echo 111360 ;; 1d) echo 111872 ;; esac; }
for a in $ARMS; do armenv $a > $D/lane/t1573-$a.env || { say "unknown arm $a"; exit 2; }; done
if [ "$("${SSH[@]}" $A "cat $F/$TR/COMMIT 2> /dev/null" < /dev/null)" != "$H" ]; then
  nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "${SSH[*]}" $R/$TR $A:$F/ || { say "tree rsync failed"; exit 3; }
fi
rsync -a -e "${SSH[*]}" $D/lane/t1573-*.env $A:$F/tasks/ || { say "tasks rsync failed"; exit 3; }
if [ ! -e $D/lane/ledger.$A ]; then
  ttp machines change add $A "task 1573: $TR, tasks/t1573-*.env, out/flash*-f1* and jobs/t1573-* under $F (the lane's own folder; clips of the arms of order o569)" \
    --undo "ssh $A 'cd $F && rm -rf $TR tasks/t1573-*.env out/flashoff-f1a* out/flashon-f1c* out/flashld-f1* jobs/t1573-*'" --expires 6d > $D/lane/ledger.$A.tmp 2>&1 \
    && mv $D/lane/ledger.$A.tmp $D/lane/ledger.$A
  say "ledger: $(tail -n 1 $D/lane/ledger.$A $D/lane/ledger.$A.tmp 2> /dev/null | tail -n 1 | cut -c1-160)"
fi

fetch() {  # the records, clips and log of a label, to blx04
  mkdir -p $L/out/$1
  rsync -a --exclude=home --exclude=tmp -e "${SSH[*]}" $A:$F/out/$1/ $L/out/$1/
}
maxload() {  # the largest 1-minute load in the records of a label's timed clips
  $PY - "$L/out/$1" "$1" <<'PY'
import json, sys
from pathlib import Path
def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "load1" and isinstance(v, (int, float)): yield v
            else: yield from walk(v)
    elif isinstance(o, list):
        for v in o: yield from walk(v)
vals = [v for p in Path(sys.argv[1]).glob(sys.argv[2] + "-ex4s-*.json") for v in walk(json.loads(p.read_text()))]
print(f"{max(vals):.1f}" if vals else "nan")
PY
}

for a in $ARMS; do
  if grep -q "^$a .* ok$" $ST 2> /dev/null; then say "$a: done before ($(grep "^$a .* ok$" $ST | tail -n 1))"; continue; fi
  k=$(grep -c "^$a " $ST 2> /dev/null); k=${k:-0}; busy=0; ok=
  while [ "$k" -lt 5 ]; do
    k=$((k + 1)); lb=$(base $a); [ $k = 1 ] || lb=$lb-r$k
    tag=t1573-$a-$k-$(date +%H%M%S)
    w=0; while ld=$("${SSH[@]}" $A "cut -d' ' -f1 /proc/loadavg" < /dev/null); awk -v l="$ld" 'BEGIN { exit !(l > 16) }' && [ $w -lt 3 ]; do
      [ $w = 0 ] && say "$a: lane load $ld over 16: waiting up to 3 min for it to fall"; w=$((w + 1)); sleep 60
    done
    say "$a try $k: label $lb, tag $tag, lane load $ld"
    ttp lock $LK -- "${SSH[@]}" $A $JS flash $tag 570 $lb $PLAN t1573-$a.env < /dev/null > $D/lane/$tag.out 2>&1; rc=$?
    tail -n 6 $D/lane/$tag.out | cut -c1-240
    if { [ $rc = 0 ] || [ $rc = 7 ]; } && ! grep -q "tree ${H:0:12}," $D/lane/$tag.out; then
      echo "$a $lb $tag wrong-tree" >> $ST; say "$a: the job did not run tree ${H:0:12}: $(grep -m1 ' start ' $D/lane/$tag.out | cut -c1-200)"; exit 6
    fi
    case $rc in
    0)
      fetch $lb; m=$(maxload $lb)
      if awk -v m="$m" 'BEGIN { exit !(m == m + 0 && m <= 16) }'; then echo "$a $lb $tag load $m ok" >> $ST; say "$a: done, label $lb, largest load of its clips $m"; ok=1; break; fi
      if grep -q "^$a .* load .* retake$" $ST 2> /dev/null; then
        echo "$a $lb $tag load $m loaded ok" >> $ST; say "$a: load $m over 16 a second time: kept, the row says so"; ok=1; break
      fi
      echo "$a $lb $tag load $m retake" >> $ST; say "$a: load $m over 16 in its clips: taken again" ;;
    7) echo "$a $lb $tag stopped-on-time retake" >> $ST; say "$a: stopped on time (kernels compiled meanwhile): taken again under a new label" ;;
    75)
      k=$((k - 1)); busy=$((busy + 1))
      if [ $busy -gt 40 ]; then say "$a: the lane stayed busy for 40 tries"; exit 75; fi
      sleep 90 ;;
    *) echo "$a $lb $tag failed-$rc" >> $ST; say "$a: job failed, rc $rc: $D/lane/$tag.out"; exit 6 ;;
    esac
  done
  [ -n "$ok" ] || { say "$a: no valid block in 5 tries (see $ST)"; exit 6; }
  ttp progress report result --key lane-$A-$a "arm $a on lane $A: $(grep "^$a .* ok$" $ST | tail -n 1)" > /dev/null 2>&1 || true
done

# the table of the lane's own arms (seconds of lane $A, each row with its load)
arms=; for a in 1a 1b 1c 1d; do
  lb=$(grep "^$a .* ok$" $ST 2> /dev/null | tail -n 1 | cut -d' ' -f2); [ -n "$lb" ] && arms="$arms${arms:+,}$a:$lb:$(bucket $a)"
done
T1526_ROOT=$L T1573_ARMS=$arms $P/harness/bin/fasth3-cpu $PY $D/time1573.py report > $L/RESULT-1573-lane.txt 2>&1; rc=$?
say "table: $L/RESULT-1573-lane.txt (time1573.py rc $rc; arms $arms)"
grep -A 8 '^PER ARM' $L/RESULT-1573-lane.txt | cut -c1-200
exit 0
