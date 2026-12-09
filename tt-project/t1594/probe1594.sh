#!/bin/bash
# FastH3 task 1594: the wait of its hand-off. Exit 0 once the chain has ended (any outcome) or the box set-up has failed; 1 while not.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6024
if [ -e $R/chain1594d.rc ]; then echo "t1594: chain1594d ended, rc $(cat $R/chain1594d.rc)"; exit 0; fi
r=$(ssh -o BatchMode=yes -o ConnectTimeout=10 yyz2-d26u08 cat /home/smarton/fasth3-d26u08/detach/box1594.rc 2>/dev/null | tr -dc 0-9)
if [ -n "$r" ] && [ "$r" != 0 ]; then echo "t1594: the set-up on yyz2-d26u08 failed, rc $r"; exit 0; fi
echo "t1594: waiting for chain1594d (set-up, cache leaves and the proof clip on yyz2-d26u08)"; exit 1
