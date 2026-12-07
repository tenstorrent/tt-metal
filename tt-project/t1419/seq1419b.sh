#!/bin/bash
# t1419 sequencer 2 (run 5204, 06:45 PST 12-07). Chains p (Parshwa at 10 s, seeds 42 and 43) and b (base H3 at 50
# steps, seed 43 at 10 s: last, not urgent) were both retrying for the task's next free broker place. Chain b now
# starts only once chain p has its job at the broker or has ended. Stop: ttp detach --stop seq10b (the broker job stays).
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1419
PP=${1:?pid of chain p}
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
echo "seq2: start $(now), waits on chain p (pid $PP)"
while kill -0 "$PP" 2>/dev/null; do
  case "$(tail -1 $D/p.state 2>/dev/null | cut -f2)" in job | end) break ;; esac
  sleep 30
done
echo "seq2: chain p has its job at the broker or ended $(now)"
exec bash $D/chain1419.sh b h3.d ex4s-10-f49-d-s44,ex4s-10-f49-d-s42,ex4s-10-f49-d-s43 - 4
