#!/bin/bash
# Task 1973: copy the sound tracks and the kit to yyz2-c31u02 (its host CPUs only, nice 19), run words1973.py there on
# a list, fetch the rows back. Usage: bash stage1973.sh <list.tsv> <out name> [threads]
# Run it detached: ttp detach words1973 --idle-ok "CPU read on yyz2-c31u02" -- ttp lock --cpu yyz2-c31u02 -- bash stage1973.sh ...
set -eu
D=/home/smarton/fasth3/data/t1973; K=/home/smarton/fasth3/tt-metal/tt-project
H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1973
L=$1; O=$2; T=${3:-4}
ssh -o BatchMode=yes $H "mkdir -p $R/wav $R/prompts $R/out"
rsync -a -e "ssh -o BatchMode=yes" "$D/wav/" $H:$R/wav/
rsync -a -e "ssh -o BatchMode=yes" $K/t1964/prompts/ $H:$R/prompts/
rsync -a -e "ssh -o BatchMode=yes" $K/t1973/words1973.py "$L" "$D/voiceB-ref.wav" $H:$R/
ssh -o BatchMode=yes $H "cd $B && nice -n 19 venv/bin/python -I $R/words1973.py $B $R/$(basename $L) $R/prompts $R/voiceB-ref.wav $R/out/$O.jsonl $T > $R/out/$O.log 2>&1; echo words rc=\$?; uptime | sed 's/.*load/load/'"
rsync -a -e "ssh -o BatchMode=yes" $H:$R/out/ "$D/rows/"
echo staged-1973-done
