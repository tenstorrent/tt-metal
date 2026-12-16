#!/bin/bash
# Task 1967's retry_when: exit 0 once the chain <name> has ended (its .done file), 1 while it waits or runs.
Q=/home/smarton/fasth3/data/t1967
if [ -e "$Q/${1:?name}.done" ]; then echo "t1967: chain $1 ended with $(cat $Q/$1.done)"; exit 0; fi
echo "t1967: waits on the blx04 broker (chain $1)"
exit 1
