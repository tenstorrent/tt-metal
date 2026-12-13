#!/bin/bash
# stage1775.sh: task #1775, files only (no device), inside the hold of yyz2-d30u08: task 1760's stage (the job and read
# scripts, the pier's inputs), this task's job spec g18.txt into procs/, then both voice references limited to -6 dBFS
# peaks and brought to -18.0 LUFS on the box with task 1773's level1773.py (stdin), and the levelled files read back
# (loudness and peak). The originals are not touched. Prints two "level " lines, two "lufs " read-back lines, sha256.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756; W=tt-project/t1775
tt-project/t1760/stage1760.sh || exit $?
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $W/g18.txt yyz2-d30u08:$Q/procs/g18.txt || { echo "stage: g18.txt failed"; exit 4; }
want=$(sha256sum < $W/g18.txt | cut -c1-64); got=$(timeout 60 $S yyz2-d30u08 "sha256sum < $Q/procs/g18.txt" | cut -c1-64)
[ "$want" = "$got" ] || { echo "stage: g18.txt differs on the box"; exit 5; }
timeout 150 $S yyz2-d30u08 "cd $Q/in-man && nice -n 19 $T/venv/bin/python -I - voiceA-ref.wav voiceA-ref-l18.wav -18.0 -6 voiceB-ref.wav voiceB-ref-l18.wav -18.0 -6 && sha256sum voiceA-ref.wav voiceB-ref.wav voiceA-ref-l18.wav voiceB-ref-l18.wav | cut -c1-16,65-" < tt-project/t1773/level1773.py || exit 4
echo "read back:"
timeout 150 $S yyz2-d30u08 "cd $Q/in-man && nice -n 19 $T/venv/bin/python -I - --lufs voiceA-ref-l18.wav voiceB-ref-l18.wav" < tt-project/t1773/level1773.py || exit 4
