#!/bin/bash
# t820: the stream model's rows for the design budget (CPU only). usage: model820.sh <mask npz|rand:d> [shard]
cd "$(dirname "$0")"
for a in 'two=0' 'two=0 passes=1 wide=1 B=2 live=1' 'two=0 passes=1 wide=2 B=4' 'two=0 gate=3.9' 'two=0 gate=3.9 t0=0.48' 'two=0 B=2 wide=1'; do
    /home/smarton/fasth3/tt-metal/python_env/bin/python3 sim820.py "$1" "${2:-1}" $a
done
