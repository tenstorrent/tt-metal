#!/bin/bash
# Task 1946: resend the served tree's one-pass run (job 972 failed on the import path, fixed in run1946.sh) after chain-b2 ends.
while [ ! -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/7799/t1946-chain-b2.rc ]; do sleep 30; done
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1946/chain1946.sh chain-c "s-served:-:1p-af:3"
