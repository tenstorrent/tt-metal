#!/bin/bash
# wait-wider.sh: read-only probe for task #1385's hand-off. Exit 0 once the chains of the wider default's head tests
# have ended (w2, w3 on the full head and x2, x3 on the reduced one), or once w2 and w3 have ended and it is past
# the epoch in $1 (a stuck x chain must not hold the spot-pair read); exit 1 while not. Prints one fixed line.
D=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5006
all=1; w=1
for n in w2 w3; do [ -e $D/chain1385${n}r.rc ] || { all=0; w=0; }; done
for n in x2 x3; do [ -e $D/chain1385${n}r.rc ] || all=0; done
if [ $all = 1 ]; then echo "t1385: all four head-test chains have ended"; exit 0; fi
if [ $w = 1 ] && [ "$(date +%s)" -ge "${1:-0}" ] && [ -n "$1" ]; then echo "t1385: w2 and w3 have ended and the bound has passed"; exit 0; fi
echo "t1385: waiting on the blx04 broker for the head-test chains w2, w3, x2, x3"; exit 1
