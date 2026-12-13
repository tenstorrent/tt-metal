#!/bin/bash
# task #1763 (message 5314): under one cpu hold of the box: stage the task scripts, then make the levelled references on
# the box (derived copies of files already there; the script goes through stdin): both voices at -21.5 LUFS by a flat
# gain, and voice A at +7 dB with its peaks limited to -6 dBFS (the extra arm).
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
tt-project/t1760/stage1760.sh || exit $?
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756
timeout 90 $S yyz2-d30u08 "cd $Q/in-man && nice -n 19 $T/venv/bin/python -I - voiceA-ref.wav voiceA-ref-t.wav 2.94 - voiceB-ref.wav voiceB-ref-t.wav -2.20 - voiceA-ref.wav voiceA-ref-p7lim.wav 7 -6 && sha256sum voiceA-ref.wav voiceB-ref.wav ../in-pier/voiceA-ref.wav ../in-woman/voiceB-ref.wav voiceA-ref-t.wav voiceB-ref-t.wav voiceA-ref-p7lim.wav | cut -c1-16,65-" < tt-project/t1760/tmp/level1763.py
