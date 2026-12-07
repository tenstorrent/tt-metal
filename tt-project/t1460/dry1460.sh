#!/bin/bash
# t1460: dry run of post1460.sh on task 1448's face clips (seed 44; S, R, F), each standing in for all four chained
# clips of its arm, to prove the read scripts before the chained job's clips exist. CPU only, through fasth3-cpu.
# Everything it writes is under /home/smarton/fasth3/data/t1460/test (removed afterwards).   bash dry1460.sh <post script>
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
T=/home/smarton/fasth3/data/t1460/test
F=/home/smarton/fasth3/private/fast-vs-full/headturn/face/clips
J=/home/smarton/fasth3/data/t1448/out/srv
cp /home/smarton/fasth3/data/t1460/out/srv/fa-first.png "$T/out/srv/fa-first.png"
for tok in f4-eu f3-eu f3r1-2e; do
    y=$T/out/srv/srv-fafl-10-$tok-s44-c1.yuv
    [ -s "$y" ] || tt-project/harness/bin/fasth3-cpu ffmpeg -v error -threads 4 -i "$F/srv-fafl-10-$tok-s44-raw.mp4" \
        -f rawvideo -pix_fmt yuv420p -y "$y" </dev/null || exit 2
    for k in 1 2 3 4; do
        [ "$k" = 1 ] || ln -sf "$y" "$T/out/srv/srv-fafl-10-$tok-s44-c$k.yuv"
        cp "$J/srv-fafl-10-$tok-s44.json" "$T/out/srv/srv-fafl-10-$tok-s44-c$k.json" || exit 2
    done
done
T1460_SRC=$T/out/srv T1460_R=$T/read T1460_GB=$T/grain bash "$1"
