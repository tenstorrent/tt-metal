#!/bin/bash
# t1597: the retry_when probe of the wait on the f201 chain (chain1597b, launched in run 6061) and on sulphur's answers.
# Exit 0 (a run wakes): the chain ended (any outcome), or sulphur answered note 77fbef8301b8df52 or the route question the
# chain sent (its id is in $D/chain/route-asked) and that answer has not been seen by a run yet ($D/seen-<id>).
# Exit 1 with one fixed line otherwise. It sends nothing and touches no box; it writes nothing.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 1
D=/home/smarton/fasth3/data/t1597; TTP=tt-project/harness/bin/ttp; RC=tt-project/state/runs/6061/chain1597b.rc
if [ -e $RC ]; then echo "chain1597b ended, rc $(head -n 1 $RC | tr -cd '0-9')"; exit 0; fi
for n in 77fbef8301b8df52 $(grep -aoE '\b[a-f0-9]{16}\b' $D/chain/route-asked 2> /dev/null | head -n 1); do
  [ -e $D/seen-$n ] && continue
  if $TTP ack-wait probe --from sulphur --hash $n > /dev/null 2>&1; then echo "sulphur answered note $n"; exit 0; fi
done
echo "not yet: chain1597b runs (set-up copies, Quad's run, then the f201 broker) and sulphur has not answered"
exit 1
