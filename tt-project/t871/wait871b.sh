#!/bin/bash
# wait871b.sh: t871's retry_when probe for the second round (read-only, model-free). Exit 0 once the blx04 chain
# chain871b ended (its end marker or its detach rc file) and the exabox run named in wait871.run is over too, or
# 30 min after the chain ended whatever exabox says, or at the deadline. Exit 1 while waiting.
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t871; D=$R/tt-project/state/runs/3332
now=$(date +%s)
[ $now -lt $(cat $T/wait871b.deadline 2>/dev/null || echo 0) ] || { echo "t871: deadline passed: judge what is there"; exit 0; }
if [ -e $T/chain871b.done ]; then ref=$T/chain871b.done; elif [ -e $D/chain871b.rc ]; then ref=$D/chain871b.rc
else echo "t871: waiting on the blx04 broker (chain871b: $(tail -1 $T/chain871b.state 2>/dev/null | tr '\t' ' '))"; exit 1; fi
ended="blx04 chain871b ended ($(cat $ref))"
[ $((now - $(stat -c %Y $ref))) -lt 1800 ] || { echo "t871: $ended 30 min ago: judge blx04's results"; exit 0; }
run=$(cat $T/wait871.run 2>/dev/null)
out=$(timeout 50 $R/tt-project/exabox/submit.sh status $run 2>&1); rc=$?
[ $rc != 0 ] || { echo "t871: $ended; exabox run $run is over"; exit 0; }
echo "t871: $ended; waiting on exabox run $run (status rc $rc): $(echo "$out" | grep -E '^queue:|^chain:' | tail -1 | cut -c1-160)"; exit 1
