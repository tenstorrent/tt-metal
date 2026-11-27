#!/bin/bash
# t793 wait probe (read-only): exit 0 once the wait is over, else 1. The wait: the blx04 chain for the last four
# 10Eros-Max cells (chain793alt.sh alt2.plan, detached in run 3085 as chain793alt2; end marker alt2.done).
# Passes when the chain has ended (marker or rc file), or at the time limit in probe.limit (a chain lost in a
# reboot leaves no marker). The exabox run and the alt1 chain ended earlier (exa.done, alt1.done).
D=/home/smarton/fasth3/tt-metal/tt-project/t793; S=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3085
now=$(date +%s)
st="blx04 alt2: $(tail -1 $D/alt2.state 2>/dev/null | tr '\t' ' '); $(tail -1 $D/alt2.results 2>/dev/null | cut -c1-90); 10Eros-Max cells done $(ls /home/smarton/fasth3/data/t793/out_alt/eros4_*/*/done 2>/dev/null | wc -l) of 4"
if [ -e $D/alt2.done ] || [ -e $S/chain793alt2.rc ]; then echo "t793: blx04 chain alt2 ended ($st)"; exit 0; fi
if [ -r $D/probe.limit ] && [ $now -ge "$(cat $D/probe.limit)" ]; then echo "t793: time limit reached ($st)"; exit 0; fi
echo "t793: waits on the blx04 broker ($st)"; exit 1
