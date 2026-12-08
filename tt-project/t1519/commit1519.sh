#!/bin/bash
# commit1519.sh: once chain1519 ends, commit its tracked state files so none stays modified in the root.
cd /home/smarton/fasth3/tt-metal || exit 2
D=tt-project/t1519
until [ -e $D/chain1519.done ]; do sleep 30; done
sleep 10
tt-project/harness/bin/tp-commit "tt-project: t1519 chain state after its last job" $D/chain1519.results $D/chain1519.state $D/chain1519.log
