#!/bin/bash
# t793 wait probe (read-only): exit 0 once the wait is over, else 1. The wait: the exabox chain (exachain793.sh,
# end marker exa.done) and the blx04 chain (chain793alt.sh alt1.plan, end marker alt1.done), both detached in run 3027.
# Passes when both have ended; or 45 min after the first one ended (its rows are judged while the other still
# waits on its box); or at the time limit in probe.limit (a chain lost in a reboot leaves no marker).
D=/home/smarton/fasth3/tt-metal/tt-project/t793; S=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3027
now=$(date +%s); n=0; old=0
for m in "$D/exa.done $S/exachain793.rc" "$D/alt1.done $S/chain793alt.rc"; do
  for f in $m; do
    if [ -e $f ]; then n=$((n + 1)); [ $((now - $(stat -c %Y $f))) -ge 2700 ] && old=1; break; fi
  done
done
st="exabox: $(tail -1 $D/exa.state 2>/dev/null), cells done $(ls /home/smarton/fasth3/data/t793/out_exa/*/*/done 2>/dev/null | wc -l) of 5; blx04: $(tail -1 $D/alt1.results 2>/dev/null | cut -c1-90), cells done $(ls /home/smarton/fasth3/data/t793/out_alt/*/*/done 2>/dev/null | wc -l) of 3"
if [ $n = 2 ]; then echo "t793: both chains ended ($st)"; exit 0; fi
if [ $n = 1 ] && [ $old = 1 ]; then echo "t793: one chain ended 45 min ago ($st)"; exit 0; fi
if [ -r $D/probe.limit ] && [ $now -ge "$(cat $D/probe.limit)" ]; then echo "t793: time limit reached ($st)"; exit 0; fi
echo "t793: waits on the exabox queue and the blx04 broker ($st)"; exit 1
