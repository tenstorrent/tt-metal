#!/bin/bash
# t820: one-pass rows with steps capped at g members, the kernel change a shared step scratch of g members needs
# (CPU only). usage: cap820.sh <mask npz|rand:d> [shard]
cd "$(dirname "$0")"
for a in 'two=0 passes=1 wide=1 B=2 capg=2' 'two=0 passes=1 wide=1 B=1 capg=1' 'two=0 passes=1 wide=2 B=2 capg=2' 'two=0 passes=1 wide=2 B=3 capg=4' 'two=0 passes=1 wide=2 B=4 capg=4' 'two=0 capg=4'; do
    /home/smarton/fasth3/tt-metal/python_env/bin/python3 sim820.py "$1" "${2:-1}" $a
done
