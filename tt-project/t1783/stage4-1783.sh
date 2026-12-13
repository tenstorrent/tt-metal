#!/bin/bash
# t1783, blx04 side: stage job 4's procs file on yyz2-d30u08 (one small file; the rest is there from stage3-1783.sh).
# go4-1783.sh calls it under `ttp lock --cpu yyz2-d30u08`. Usage: stage4-1783.sh
set -eo pipefail
G=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1783; P=$G/tt-project
S=/home/smarton/fasth3/data/split-voice/stage; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
cp $P/t1783/job4.procs $S/in/t1783/   # chain1783.sh compares the procs file with this copy
nice -n 19 rsync -a -c --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $P/t1783/job4.procs $BOX:$T/in/t1783/
$SSH $BOX "cd $T && nice -n 19 sha256sum in/t1783/job4.procs | cut -c1-16"; sha256sum $P/t1783/job4.procs | cut -c1-16
echo "stage4: done"
