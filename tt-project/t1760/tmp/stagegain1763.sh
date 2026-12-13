#!/bin/bash
# task #1763: under one cpu hold of the box: stage the task scripts, then make voice A's reference at +7 dB on the box
# (a derived copy of a file already there; the script goes through stdin).
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
tt-project/t1760/stage1760.sh || exit $?
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756
timeout 60 $S yyz2-d30u08 "cd $Q/in-man && nice -n 19 $T/venv/bin/python -I - voiceA-ref.wav voiceA-ref-p7.wav 7" < tt-project/t1760/tmp/gain1763.py
