#!/bin/bash
# task #1763 (message 5301, check iii): stage, make the +7 dB reference on the box, then send job e (send1760.sh takes the device lock).
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
tt-project/harness/bin/ttp lock --cpu yyz2-d30u08 -- tt-project/t1760/tmp/stagegain1763.sh || { echo "e1763: stage rc $?"; exit 75; }
T1760_TASK=1763 exec tt-project/t1760/send1760.sh e 570 e.txt "card level check: voice A reference at +7 dB, both files"
