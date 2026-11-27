#!/bin/bash
# t820: one pass with pair steps on a short K/V buffer (what a packed-state layout could afford). usage: tight820.sh <mask npz> [shard]
cd "$(dirname "$0")"
for a in 'two=0 passes=1 wide=2 B=2' 'two=0 passes=1 wide=2 B=3' 'two=0 passes=2 wide=2 B=2'; do
  /home/smarton/fasth3/tt-metal/python_env/bin/python3 sim820.py "$1" "${2:-1}" $a
done
