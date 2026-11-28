#!/bin/bash
# t974 wake probe (read-only): exit 0 once plan <m|l>'s clips are on disk and the post step's CPU steps (audio export,
# first pass, look images, sheet) ran, or once the plan's chain ended whatever its outcome; else 1.
#   wake974.sh <plan> <chain rc file> [fast]   fast: wait for the fast VBench rows (postfast.done) instead
PL=${1:?plan}; RC=${2:?rc file}; DATA=/home/smarton/fasth3/data/t974
R=$DATA; [ $PL = m ] || R=$DATA/plan-$PL
if [ -e "$RC" ]; then echo "t974: chain974$PL ended rc=$(cat "$RC")"; exit 0; fi
if [ "${3:-}" = fast ]; then
  if [ -e $R/postfast.done ]; then echo "t974: plan $PL fast VBench rows scored"; exit 0; fi
elif grep -Eq 'frames rc=[0-9]+' $R/post/final.txt 2> /dev/null; then
  echo "t974: plan $PL clips and CPU post steps are there"; exit 0
fi
echo "t974: waiting for plan $PL on blx04's broker and its post step: $(tail -1 /home/smarton/fasth3/tt-metal/tt-project/t974/chain974$PL.results 2> /dev/null || echo no job ended yet)"
exit 1
