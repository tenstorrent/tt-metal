#!/bin/bash
# t1105 follow-on for cell 1344x768, so that no model run is spent on launching fixed steps: after chain `a`'s
# reference check (m1105.py ref: the report posted, the choice written) it runs chain1105.sh again (tags b, c: one job
# each, never two of mine in the queue) until the chosen arm and dddd have their 15 clips each, then scores the cell
# with VBench (fasth3-score --list) and writes the table without the look. It stops and leaves the judging to the
# worker when the reference check is not posted, the choice names no arm (the stop condition), a chain fails or a
# device fault is recorded. Cell 1024 is NOT started here: it waits for cell 1344's report.
# Launch: ttp detach follow1105 --idle-ok "waits on the blx04 broker and on exabox Slurm jobs" -- bash follow1105.sh <commit>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1105
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
SHA=${1:?commit}; F=$D/follow1105.results
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $F; echo "$* $(now)"; }
count() { ls $R/out/$1-1344-c*.ok 2>/dev/null | grep -c . || true; }
say "follow starts"
# 1. the reference check of chain a, or chain a's end without it
n=0; until [ -e $R/measures/ref-1344.done ] || [ -e $D/chain1105-c1344-a.done ]; do
  n=$((n + 1)); [ $n -le 720 ] || { say "no reference check after 6 h: stops"; exit 31; }
  sleep 30; done
[ -e $R/measures/ref-1344.done ] || { say "chain a ended (rc $(cat $D/chain1105-c1344-a.done)) without the reference check: stops"; exit 32; }
n=0; until [ -e $D/report-ref-1344.posted ]; do n=$((n + 1)); [ $n -le 10 ] || { say "the reference report is not posted: stops"; exit 33; }; sleep 30; done
C=$R/out/choice-1344.json
[ -s $C ] || { say "no choice file: stops"; exit 34; }
if grep -q '"arm": "arm"' $C; then ARM=p4s2l672; elif grep -q '"arm": "up"' $C; then ARM=p4s2l896; else
  say "the choice names no arm (the stop condition): no further seeds; $(cat $C)"; exit 0; fi
say "reference check posted; the choice: $ARM"
# 2. the other seeds: one job a chain, at most two more for this size
for tag in b c; do
  a=$(count $ARM); d=$(count d4)
  if [ "$a" -ge 15 ] && [ "$d" -ge 15 ]; then break; fi
  ls $D/chain1105-*.safety_stop > /dev/null 2>&1 && { say "a device fault is recorded: stops"; exit 35; }
  say "chain $tag: $ARM $a of 15, dddd $d of 15; origin/ltx-rt $(git -C /home/smarton/fasth3/tt-metal log -1 --format=%h origin/ltx-rt); blx04 ledger: $(ttp machines change list blx04 2>/dev/null | grep -c . || true) lines; task #1104: $(grep -h '^head1104:' $P/state/runs/4012/progress.md 2>/dev/null | tail -1 | cut -c1-120)"
  bash $D/chain1105.sh "$SHA" c1344 $tag
  rc=$(cat $D/chain1105-c1344-$tag.done 2>/dev/null || echo none)
  say "chain $tag ended rc=$rc: $ARM $(count $ARM) of 15, dddd $(count d4) of 15"
  ttp obligation progress o379 "task #1105: 1344x768 seeds, chain $tag ended $(now) rc=$rc: arm $(count $ARM) of 15 clips, dddd $(count d4) of 15 ($D/chain1105-c1344-$tag.results)" > /dev/null 2>&1 || true
  [ "$rc" = 0 ] || { say "chain $tag did not end clean: stops for the worker"; exit 36; }
done
# 3. chain a's CPU step may still run when no further job was needed
n=0; until [ -e $D/chain1105-c1344-a.done ]; do n=$((n + 1)); [ $n -le 240 ] || { say "chain a's CPU step still runs after 2 h: stops"; exit 37; }; sleep 30; done
a=$(count $ARM); d=$(count d4)
say "seeds: $ARM $a of 15, dddd $d of 15"
# 4. VBench of the cell (the chosen arm and dddd on the same scenes and seeds), then the table without the look
rc=0
$PY $D/table1105.py vblist 1344 >> $D/follow1105.vb.log 2>&1 || rc=$?
[ $rc = 0 ] && [ -s $R/measures/vb-1344.list ] || { say "no VBench list (rc $rc): stops"; exit 38; }
say "VBench list: $(grep -c . $R/measures/vb-1344.list) rows"
vrc=0; $P/harness/bin/fasth3-score --list $R/measures/vb-1344.list >> $D/follow1105.vb.log 2>&1 || vrc=$?
say "VBench ended rc=$vrc: $(cat $R/measures/vb/*-1344-*.log 2>/dev/null | grep -c '^VB ' || true) clips scored"
ttp obligation progress o379 "task #1105: 1344x768 VBench ended $(now) rc=$vrc, $(cat $R/measures/vb/*-1344-*.log 2>/dev/null | grep -c '^VB ' || true) clips scored ($R/measures/vb/)" > /dev/null 2>&1 || true
trc=0; $P/harness/bin/fasth3-cpu $PY $D/table1105.py write >> $D/follow1105.vb.log 2>&1 || trc=$?
say "table written rc=$trc (the look is not in it yet)"
[ "$a" -ge 15 ] && [ "$d" -ge 15 ] || { say "the cell is short of its 15 + 15 clips"; exit 39; }
[ $vrc = 0 ] && [ $trc = 0 ] || exit 40
say "follow done"
