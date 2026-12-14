#!/bin/bash
# task 1882: the second pair file with the arm's sound, for pairs look1882.sh made before it had that step.
# Same command as look1882.sh's pair-arm-sound step; picture is a stream copy of the pair. One fasth3-cpu call at a time.
set -u
ROOT=/home/smarton/fasth3/tt-metal
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
D=/home/smarton/fasth3/data/flash-sol/nvidia-schedule
P=/home/smarton/fasth3/private/flash-sol/nvidia-schedule
rc=0
for spec in "t1882at-served st1s 6 t d0" "t1882bt-served st1s 4 t d0" "t1882ct-served st1s 4 t d0-r" "t1882bf-served ex4s 4 e d0" "t1882af-served ex4s 6 e d0"; do
    set -- $spec; L=$1 K=$2 F=$3 E=$4 ARM=$5
    for s in 42 43 44; do
        pair=$P/pairs/$L-s$s-dense-left-arm-right.mp4
        out=$P/pairs/$L-s$s-dense-left-arm-right-arm-sound.mp4
        arm=$D/$L/$L-$K-n243-f$F-$E-s$s-$ARM.mp4
        [ -s "$out" ] && { echo "have $(basename "$out")"; continue; }
        [ -s "$pair" ] && [ -s "$arm" ] || { echo "MISSING pair or arm for $L s$s"; rc=1; continue; }
        tmp=${out%.mp4}.tmp$$.mp4
        if "$CPU" ffmpeg -hide_banner -loglevel error -y -i "$pair" -i "$arm" -map 0:v -map 1:a -c copy -movflags +faststart "$tmp" < /dev/null && [ -s "$tmp" ]; then
            mv "$tmp" "$out" && echo "made $(basename "$out")"
        else
            rm -f "$tmp"; echo "FAILED $L s$s"; rc=1
        fi
    done
done
exit $rc
