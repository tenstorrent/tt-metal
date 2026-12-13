#!/bin/bash
# task #1773 (message 5339): inside a hold of the box: stage task 1760's scripts and procs lists, then make the levelled
# references on the box (derived copies of files already there; the script goes through stdin): voice A and voice B,
# each with the gain at which the file limited to -6 dBFS peaks reads -17.2 LUFS.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
tt-project/t1760/stage1760.sh || exit $?
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756
timeout 150 $S yyz2-d30u08 "cd $Q/in-man && nice -n 19 $T/venv/bin/python -I - voiceA-ref.wav voiceA-ref-l17.wav -17.2 -6 voiceB-ref.wav voiceB-ref-l17.wav -17.2 -6 && sha256sum voiceA-ref.wav voiceB-ref.wav voiceA-ref-l17.wav voiceB-ref-l17.wav | cut -c1-16,65-" < tt-project/t1773/level1773.py
