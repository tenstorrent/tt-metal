#!/bin/bash
# wait-pair2.sh: read-only probe for task #1385's hand-off. Exit 0 once both chains of the readable portrait pair
# (v2 ErosMax, v3 Mystic; started in run 5006) have ended, whatever their outcome; exit 1 while not. One fixed line.
D=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5006
for n in v2 v3; do [ -e $D/chain1385$n.rc ] || { echo "t1385: waiting on the blx04 broker for the portrait pair chains v2 and v3"; exit 1; }; done
echo "t1385: both portrait pair chains have ended"; exit 0
