#!/bin/bash
# t1419 sequencer (run 5187; steer of 05:35 PST 12-07). The broker takes at most 3 jobs of one task, so the order in
# which this task's waiting chains get a free place is set here: main at 10 s on seeds 42 and 43 first (chain m10),
# then the 'both' arm at 10 s (chain w10), then base H3 at 50 steps on seed 43 (chain b, not urgent). A chain is
# started only once the one before it has its job at the broker (or has ended). Chain p submits by itself.
# Stop: ttp detach --stop seq10 (ends the chains started here too; their broker jobs stay).
cd /home/smarton/fasth3/tt-metal || exit 1
D=tt-project/t1419
P10=ex4s-n243-f8-a-s44,ex4s-n243-f8-a-s42,ex4s-n243-f8-a-s43
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
at_broker() { case "$(tail -1 $D/$1.state 2>/dev/null | cut -f2)" in job | end) return 0 ;; esac; return 1; }
hold() { while kill -0 "$2" 2>/dev/null; do at_broker "$1" && break; sleep 30; done; echo "seq: chain $1 has its job at the broker or ended $(now)"; }
echo "seq: start $(now)"
bash $D/chain1419.sh m10 mhf ex4s-n243-f8-a-s42,ex4s-n243-f8-a-s43 - 3 & hold m10 $!
bash $D/chain1419.sh w10 hfvm $P10 - 2 & hold w10 $!
bash $D/chain1419.sh b h3.d ex4s-10-f49-d-s44,ex4s-10-f49-d-s42,ex4s-10-f49-d-s43 - 4 &
wait
echo "seq: every chain ended $(now)"
