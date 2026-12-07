#!/bin/bash
# go1418.sh: task #1418's two chains on blx04's broker, one after the other (one device, one job at a time):
# a = Mystic 0.25 (label mys): S, L, KE, KL on the start-picture job, Sk, L, KEk, KL on the first+last job, S at 4 s;
# c = Mystic 0.75 (label m75): S and Sk. Ends by writing go.done with both chains' exit codes.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/go.done
bash $D/chain1418.sh a mys "$(cat $D/plan-a.txt)" - 4; ra=$?
bash $D/chain1418.sh c m75 "$(cat $D/plan-c.txt)" - 2; rc=$?
echo "a=$ra c=$rc $(date -u +%FT%TZ)" > $D/go.done.tmp && mv $D/go.done.tmp $D/go.done
