#!/bin/bash
# t820: how much the grouping of kept blocks is worth at one density (0.208, Sol tau 1.0's): scattered, Sol's own, one run per row.
cd "$(dirname "$0")"
for m in rand:0.208 "$1" band:0.208; do
  /home/smarton/fasth3/tt-metal/python_env/bin/python3 sim820.py "$m" 1 two=0
done
