#!/bin/bash
# Task 1946: after chain-a (today's tree) ends, the served tree's run, then the 12-13 tree's run. Same voice B, woman scene, seeds 42-44.
Q=/home/smarton/fasth3/data/t1946
while [ ! -e $Q/chain-a.done ] && [ -z "${SKIPA:-}" ]; do sleep 30; done
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1946/chain1946.sh chain-b "s-served:-:1p-af,1p-al:3" "o-1213:-:6f-af,1p-af:3"
