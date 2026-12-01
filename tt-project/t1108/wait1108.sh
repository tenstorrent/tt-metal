#!/bin/bash
# t1108 retry_when (read only): exit 0 once there is something to judge, else 1.
#   wait1108.sh pair <epoch>   Mystic and Turbo clips posted, or the chain ended or died, or the time bound passed
#   wait1108.sh end <epoch>    the chain ended or died, or the time bound passed
d=/home/smarton/fasth3/tt-metal/tt-project/t1108; r=/home/smarton/fasth3/tt-metal/tt-project/state/runs/4032
[ -e $d/chain1108.done ] && { echo "t1108: chain ended (code $(cat $d/chain1108.done))"; exit 0; }
[ -e $r/chain1108.rc ] && { echo "t1108: chain process ended (rc $(cat $r/chain1108.rc))"; exit 0; }
[ "$1" = pair ] && [ -e $d/post1108.m025.posted ] && [ -e $d/post1108.v1t.posted ] && { echo "t1108: Mystic and Turbo clips posted"; exit 0; }
[ "$(date +%s)" -ge "${2:-0}" ] && { echo "t1108: time bound reached"; exit 0; }
echo "t1108: waits on the blx04 chain ($1): $(tail -1 $d/chain1108.results 2>/dev/null | cut -c1-140)"; exit 1
