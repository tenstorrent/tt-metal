#!/bin/bash
# t979 wake probe (read-only): exit 0 once the landing job's chain ended and task 990's background sheet is final,
# or from 16:20 PST 11-28 whatever the state (VBench of the other rows is due then); else exit 1.
D=/home/smarton/fasth3/tt-metal/tt-project/t979; S=/home/smarton/fasth3/data/t990/STATUS
a=no; b=no
[ -e $D/chain979b.done ] && a=yes
grep -q 'all rows scored' $S 2>/dev/null && b=yes
if [ $a = yes ] && [ $b = yes ]; then echo "t979: landing job ended and the background sheet is final"; exit 0; fi
if [ "$(date +%s)" -ge 1795911600 ]; then echo "t979: 16:20 PST passed (landing job ended: $a; background sheet final: $b)"; exit 0; fi
echo "t979 waits: landing job 205 ended: $a; background sheet final: $b"; exit 1
