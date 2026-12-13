#!/bin/bash
# probe1717p.sh: the wake check of task 1717's cut-3 pair (chain c4 on blx04, chain1717f on f201, one box only).
# Exit 0: the box that took the pair ended its chain, the f201 chain ended DONE or FAILED, both chains ended, or it is
# 21:45 PST 12-12 (order o671 is due 23:59 PST). Exit 1, same line each time, while the pair waits or runs.
D=/home/smarton/fasth3/data/t1717; F=$D/c3f; R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6755
c4=0; { [ -e $D/chain-c4.done ] || [ -e $R/chain1717c4.rc ]; } && c4=1
f=0; [ -e $R/chain1717f.rc ] && f=1
if [ $c4 = 1 ] && grep -q '^blx04 ' $D/pair-c4.sent 2> /dev/null; then echo "t1717: chain c4 ended with the pair on blx04"; exit 0; fi
case "$(cat $F/CHAIN-END 2> /dev/null)" in *" DONE "*|*" FAILED"*) echo "t1717: the f201 chain ended: $(cut -c1-120 $F/CHAIN-END)"; exit 0 ;; esac
if [ $c4 = 1 ] && [ $f = 1 ]; then echo "t1717: both chains ended"; exit 0; fi
if [ "$(date +%s)" -ge 1797140700 ]; then echo "t1717: 21:45 PST, the pair has not ended"; exit 0; fi
echo "t1717: the cut-3 pair on the land head waits on blx04 or f201"; exit 1
