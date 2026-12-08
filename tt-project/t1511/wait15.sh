#!/bin/bash
# Task 1511, CPU only: waits for the 15 s switch-on arm (blx04 job of chain1511tt15, label lzon15a), then writes the
# timing table, the picture rows (qual1511.sh, n362) and the looking files (ON minus OFF x8 video, two sheets).
# Launch: ttp detach qual1511-15a --cores 4 --idle-ok "waits on the blx04 broker" -- bash <worktree>/tt-project/t1511/wait15.sh
set -u
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1511
T=/home/smarton/fasth3/tt-metal/tt-project
D=/home/smarton/fasth3/data/t1511
CPU=$T/harness/bin/fasth3-cpu
DONE=$W/tt-project/t1511/chain1511t-lzon15a.done
RC=$T/state/runs/5784/chain1511tt15.rc
end=$(( $(date +%s) + 10800 ))
until [ -e "$DONE" ] || [ -e "$RC" ]; do
  [ "$(date +%s)" -ge "$end" ] && { echo "wait15: no end of the 15 s on arm after 3 h"; exit 3; }
  sleep 30
done
[ -e "$DONE" ] || { echo "wait15: the chain ended (rc $(cat "$RC")) without $DONE"; exit 4; }
cd "$W" || exit 5
python3 tt-project/t1511/table1511.py $D/out lzoff15a lzon15a > $D/out/table15.txt 2>&1
python3 $T/harness/bin/fasth3_ab.py table $D/out/ab-lzoff15a-lzon15a.jsonl >> $D/out/table15.txt 2>&1
bash tt-project/t1511/qual1511.sh lzon15a lzoff15a n362; q=$?
P=$D/post/lzon15a-vs-lzoff15a; L=$P/look; mkdir -p $L/onoff
C=ex4s-n362-f6-e-s44
if [ -e $P/clips/lzon15a-$C-raw.mp4 ] && [ -e $P/clips/lzoff15a-$C-raw.mp4 ]; then
  [ -e $L/onoff-s44-x8.mp4 ] || $CPU ffmpeg -v error -y -i $P/clips/lzon15a-$C-raw.mp4 -i $P/clips/lzoff15a-$C-raw.mp4 \
    -filter_complex "[0:v][1:v]blend=all_mode=difference,lutyuv=y='min(val*8,255)':u=128:v=128[d]" -map "[d]" \
    -c:v libx264 -crf 14 -pix_fmt yuv420p $L/onoff-s44-x8.mp4
  $CPU ffmpeg -v error -y -i $L/onoff-s44-x8.mp4 \
    -vf "select='eq(n,0)+eq(n,8)+eq(n,24)+eq(n,60)+eq(n,180)+eq(n,360)',scale=672:-1,tile=3x2" -frames:v 1 $L/onoff/onoff-s44-x8-sheet.png
else echo "wait15: raw clips of $C missing under $P/clips"; fi
if [ -e $L/lzoff15a-$C-diff.mp4 ] && [ -e $L/lzon15a-$C-diff.mp4 ]; then
  S="select='eq(n,40)+eq(n,41)+eq(n,49)+eq(n,57)',scale=480:-1,tile=4x1"
  $CPU ffmpeg -v error -y -i $L/lzoff15a-$C-diff.mp4 -i $L/lzon15a-$C-diff.mp4 \
    -filter_complex "[0:v]${S}[a];[1:v]${S}[b];[a][b]vstack" -frames:v 1 $L/onoff/tdiff-off-over-on.png
else echo "wait15: per-arm diff videos of $C missing under $L"; fi
echo "wait15: done, qual rc $q"
exit $q
