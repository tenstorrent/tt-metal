#!/bin/bash
# t809: the A/B sets after the smoke job, then the tables. Run detached; no device of its own (jobs go through the broker).
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t809
SETS="f243 f158 f243x" RAN=1 bash $D/chain809.sh; rc=$?
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash $D/post809.sh > $R/post809.out 2>&1
exit $rc
