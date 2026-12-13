#!/bin/bash
# where and when of the first-forward-dense arm's flicker on first+last, seed 43 (the largest gap), beside stock
C=/home/smarton/fasth3/private/flash-sol/clips
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
cd /home/smarton/fasth3/tt-metal
$PY tt-project/t1736/scratch/misswhere.py flicker $C/A-stock-first-last-s43.mp4
$PY tt-project/t1736/scratch/misswhere.py flicker $C/D-sol-first-dense-first-last-s43.mp4
