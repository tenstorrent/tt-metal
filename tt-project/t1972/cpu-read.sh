#!/bin/bash
# Task 1972 CPU read: task 1965's six clips (switch off / on, seeds 42-44) through h3_clip_measures.py on
# yyz2-c31u02's CPUs. Files there under /mnt/raid/smarton/fasth3-t1972; the clips are deleted after the read.
set -euo pipefail
H=yyz2-c31u02 R=/mnt/raid/smarton/fasth3-t1972
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../.." && pwd)
C=/home/smarton/fasth3/private/lcm-device-step-1965
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
$S $H "mkdir -p $R/clips $R/out"
rsync -a -e "$S" $C/off-s42.mp4 $C/off-s43.mp4 $C/off-s44.mp4 $C/on-s42.mp4 $C/on-s43.mp4 $C/on-s44.mp4 $H:$R/clips/
rsync -a -e "$S" /home/smarton/fasth3/data/t1912/in/home.png "$HERE/cpu-read-remote.sh" \
    "$W/models/tt_dit/tests/models/ltx/tools/h3_clip_measures.py" $H:$R/
$S $H "bash $R/cpu-read-remote.sh"
mkdir -p "$HERE/cpu-read"
rsync -a -e "$S" $H:$R/out/ "$HERE/cpu-read/"
