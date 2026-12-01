#!/bin/bash
# t1081: the wait check of run 3943's hand-off (read-only). Exit 0 once the detached scoring (score1081: the dddd-vs-ddds
# cells, the CPU measures, VBench, the wait for blx04 job 867) has ended, or at 07:05 PST 12-01 whatever its state (the
# orders' deadline is 08:00 PST: judge what is final then), or once a dddd-vs-ddds note failed three times (it then
# needs a hand); 1 while it runs; 4 if it died or failed.
D=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/data/t1081
if [ "$(date +%s)" -ge 1796137500 ]; then echo "t1081: 07:05 PST reached (deadline 08:00 PST): judge what is final"; exit 0; fi
for w in 4s 10s; do
  if [ ! -e $R/dddd-$w.sent ] && [ "$(cat $R/dddd-$w.tries 2>/dev/null || echo 0)" -ge 3 ] 2>/dev/null; then
    echo "t1081: the dddd-vs-ddds $w note failed three times: see $R/dddd-$w.err"; exit 0
  fi
done
echo "t1081 waits on its detached scoring (score1081): $(tail -1 $D/t1081/chain1081.hook.log 2>/dev/null | cut -c1-150)"
exec $D/harness/bin/ttp detach --check ${1:-$D/state/runs/3943/score1081.rc}
