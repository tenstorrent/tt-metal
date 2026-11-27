#!/bin/bash
# t820: one pass on a 1-page K/V buffer, single steps (the only layout that holds 19 or 20 units). usage: one820.sh <mask npz>
cd "$(dirname "$0")"
/home/smarton/fasth3/tt-metal/python_env/bin/python3 sim820.py "$1" 1 two=0 passes=1 wide=1 B=1
