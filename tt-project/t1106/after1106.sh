#!/bin/bash
# t1106: what follows the rows job without a model run. Started detached:
#   ttp detach after1106 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1106/after1106.sh <head of the rows job>
# 1 waits for the rows chain's end; 2 gate1106.py reads the parity (RULE.txt question 1) and its `rows-parity:` line
# goes out as a note and a notify at once; 3 the export and measures (cpu1106.sh under fasth3-cpu) when both
# 1024x768 clips exist. Exit 0: all ran and the gate passed; 31: no results of the job; 32: gate failed (CPU work
# still ran when the clips exist); else the failing step's code.
HEAD=${1:?head of the rows job}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1106; R=/home/smarton/fasth3/data/t1106
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; L=$D/after1106.log
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
say() { echo "$(now) $*" | tee -a $L; }
n=0; until [ -e $D/chain1106-rows.done ]; do n=$((n + 1)); [ $n -le 1440 ] || { say "no end of the rows chain after 8 h"; exit 30; }; sleep 20; done
say "rows chain ended: $(cat $D/chain1106-rows.done)"
[ -s $R/rows/results.jsonl ] || { say "no results of the rows job"; ttp progress report failure --key t1106-gate "rows chain ended $(cat $D/chain1106-rows.done) with no results" >> $L 2>&1; exit 31; }
RC=0
$PY -I $D/gate1106.py rows ${HEAD:0:12} > $D/after1106.gate 2>&1 || RC=32
cat $D/after1106.gate >> $L
LINE=$(grep '^NOTE ' $D/after1106.gate | cut -c6-)
if [ -n "$LINE" ] && [ ! -e $D/after1106.noted ]; then
  ttp note "$LINE" >> $L 2>&1 && ttp notify --severity normal "task #1106, parity read $(now): $LINE" >> $L 2>&1 && date > $D/after1106.noted
fi
ttp progress report $([ $RC = 0 ] && echo result || echo failure) --key t1106-gate "$(grep '^GATE ' $D/after1106.gate | cut -c1-300)" >> $L 2>&1 || true
if [ -e $R/rows/2pl-1024-fl-c4-s42.ok ] && [ -e $R/rows/2pl-1024-fl-ca-s6.ok ]; then
  $P/harness/bin/fasth3-cpu bash $D/cpu1106.sh >> $L 2>&1 || { c=$?; say "cpu work rc $c"; [ $RC != 0 ] || RC=$c; }
  ttp progress report result --key t1106-measures "$(tail -1 $R/measures/shimmer-table.txt 2>/dev/null)" >> $L 2>&1 || true
else
  say "no learned-kind clips at 1024x768: no export"; [ $RC != 0 ] || RC=33
fi
say "ends: $RC"; exit $RC
