#!/bin/bash
# probe1682.sh <n>: exit 0 once the chain has ended or more than <n> cases have their result (read-only; the wake's retry_when).
D=/home/smarton/fasth3/data/t1682; H=/home/smarton/fasth3/tt-metal/tt-project/t1682
[ -e $D/chain/done ] && { echo "t1682 chain ended, rc $(head -c 8 $D/chain/done)"; exit 0; }
c=$(python3 $H/plan1682.py $D/out $D/chain/state --cases 2> /dev/null) || c=0
[ "${c:-0}" -gt "${1:-0}" ] && { echo "t1682 chain: $c cases have a result"; exit 0; }
echo "t1682 chain: waits for a case after ${1:-0}"; exit 1
