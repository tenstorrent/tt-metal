#!/bin/bash
# Task 2028: the model-free step of the wake. It delivers the last arms only when the blx04 chain has ended; when the
# wake came from the clock (the chain is still held by blx04's users) it does nothing and the run decides.
cd /home/smarton/fasth3/tt-metal || exit 0
M=/home/smarton/fasth3/data/t2028/chain.done
[ -e $M ] || { echo "t2028: the blx04 chain has not ended; nothing to deliver"; exit 0; }
bash tt-project/t2028/after2028.sh $M 3/n "c-old10eros-4 f-h3-full-50" 60
echo "t2028: after2028.sh exit $?"
exit 0
