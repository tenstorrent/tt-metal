#!/bin/bash
# Task 1762: rebuild arm T3's rows, its section of TABLE.md and the table. Run from the project root.
set -eu
R=/home/smarton/fasth3/private/flash-still
python_env/bin/python -I tt-project/t1762/rows1762g.py > "$R/rows/dg/rows.txt.tmp"
mv "$R/rows/dg/rows.txt.tmp" "$R/rows/dg/rows.txt"
{
  echo "### Arm T3 (forwards 2-3 sparse, 1 and 4-6 dense) beside T2 and stock, and the lines of rule block 6"
  echo
  echo "One device job on yyz2-c21u08 (t1762dg1-185436, 29 clips, same noise). By rule block 6 neither arm goes: T2's VBench line is outside stock's seed range, T3 is over 1.2 x stock on 3 of 9 clips."
  echo "luma lines are read on raw clips; the serving host applies its own start-picture correction for users (Flash: not stated)."
  echo
  echo '```'
  cat "$R/rows/dg/rows.txt"
  echo '```'
} > "$R/rows/dg/section.md.tmp"
mv "$R/rows/dg/section.md.tmp" "$R/rows/dg/section.md"
cd "$R" && python3 -I scripts/final.py
