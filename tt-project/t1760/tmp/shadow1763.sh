#!/bin/bash
# task #1763: table1760.py and lumatable1760.py read the labels <pic>-v1t and <pic>-card. An arm of the card's file
# (label <pic>-card<suffix>, key <pic><suffix>) is read through a shadow data dir whose "card" links point at the arm.
# In the tables "card" then means the arm. usage: shadow1763.sh <suffix> <pic>...   (tables to $D/c<suffix>/)
set -u
D=/home/smarton/fasth3/data/voice-cardfile; P=/home/smarton/fasth3/tt-metal/tt-project/t1760
sfx=${1:?suffix}; shift; S=$D/c$sfx; mkdir -p $S/out $S/read
for pic in "$@"; do
  ln -sfn $D/out/$pic-v1t $S/out/$pic-v1t; ln -sfn $D/out/$pic-card$sfx $S/out/$pic-card
  ln -sf $D/read/pic-$pic-v1t.jsonl $S/read/pic-$pic-v1t.jsonl; ln -sf $D/read/pic-$pic-card$sfx.jsonl $S/read/pic-$pic-card.jsonl
  ln -sf $D/read/bg-$pic$sfx.jsonl $S/read/bg-$pic.jsonl; ln -sf $D/read/luma-$pic-v1t.jsonl $S/read/luma-$pic-v1t.jsonl
  [ -s $D/read/luma-$pic-card$sfx.jsonl ] && ln -sf $D/read/luma-$pic-card$sfx.jsonl $S/read/luma-$pic-card.jsonl
done
python3 -I $P/table1760.py $S "$@" --json $S/table.json > $S/table.md 2> $S/table.err; echo "table rc $? $(wc -l < $S/table.md) lines"
python3 -I $P/lumatable1760.py $S/read $S/luma.md "$@" > $S/luma.out 2>&1; echo "luma rc $?"
