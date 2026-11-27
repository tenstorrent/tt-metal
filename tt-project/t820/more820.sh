#!/bin/bash
# t820: model rows for levers outside the two options (CPU only). usage: more820.sh <mask npz|rand:d> [shard]
cd "$(dirname "$0")"
for a in 'two=0 passes=3 wide=3 B=6' 'two=0 passes=2 wide=4 B=8' 'two=0 p=0.1 B=64' 'two=0 passes=1 wide=2 B=4 p=0.1'; do
    /home/smarton/fasth3/tt-metal/python_env/bin/python3 sim820.py "$1" "${2:-1}" $a
done
