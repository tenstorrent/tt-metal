#!/bin/bash
# retry_when of t926 (read-only): 0 once ab926.sh's results file holds every block, 1 while blocks are missing.
# Usage: wait926.sh [n_blocks]   (default 15: 5 arms x 3 rounds)
N=${1:-15}; F=/home/smarton/fasth3/data/t926/ab/results.jsonl
n=$(grep -c '^{"arm"' $F 2>/dev/null); n=${n:-0}
[ "$n" -lt "$N" ] || { echo "t926 A/B: $n of $N blocks done"; exit 0; }
echo "t926 A/B: $n of $N blocks done"; exit 1
