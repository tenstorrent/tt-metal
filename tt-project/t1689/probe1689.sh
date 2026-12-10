#!/bin/bash
# probe1689.sh <n>: exit 0 once the chain has ended or more than <n> cases have their result (read-only; the wake's retry_when).
D=/home/smarton/fasth3/data/t1689; H=/home/smarton/fasth3/tt-metal/tt-project/t1689
[ -e $D/chain/done ] && { echo "t1689 chain ended, rc $(head -c 8 $D/chain/done)"; exit 0; }
c=$(python3 $H/plan1689.py $D/out $D/chain/state --cases 2> /dev/null) || c=0
[ "${c:-0}" -gt "${1:-0}" ] && { echo "t1689 chain: $c cases have a result"; exit 0; }
echo "t1689 chain: waits for a case after ${1:-0}"; exit 1
