#!/bin/bash
# task #1763: stage the procs file of job <tag> on the box, then send the job (send1760.sh takes the device lock itself).
# usage: c1763.sh <tag> <procs file> <what>
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
tag=$1; procs=$2; what=$3
tt-project/harness/bin/ttp lock --cpu yyz2-d30u08 -- tt-project/t1760/stage1760.sh || { echo "c1763: stage rc $?"; exit 75; }
T1760_TASK=1763 exec tt-project/t1760/send1760.sh "$tag" 570 "$procs" "$what"
