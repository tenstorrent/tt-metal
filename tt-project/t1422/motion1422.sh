#!/bin/bash
# motion1422.sh: task #1422, order o569 of 06:50 PST 12-07: the bisect's pick (bs: the SDPA matmul alone at HiFi2 on
# one pass 4 as served) on the motion scene (ex6: woman and yak, orbiting camera, first+last, 10 s 1344x768) with its
# background-stability row against as served on the same seeds (44, 42, 43) and from the same noise.
# Two short jobs through chain1422.sh (600 s, preemptable), since S on seeds 42 and 43 needs serving's own load:
#   m6bs   label bs:  ex6 seeds 44, 42, 43 (the first clip is the cold one)
#   m6srv  label srv: a warm-up of seed 44 (record and crc32 only), then seeds 42 and 43 (S seed 44 is kept from job 454)
# Then the CPU post step (post1422.sh), the bgstab pairs (bs against S a seed; on seed 44 bs and S against the
# 5-step clip too) into bgstab-mot.jsonl, 2x face and hands crops, and log/mat-mot.done, which wakes the task
# (probe1422.sh). A comparison only: it lands nothing.
#   ttp detach motion1422 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1422/motion1422.sh
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1422; R=/home/smarton/fasth3/private/fast-vs-full
DD=/home/smarton/fasth3/data/t1422; O=$DD/out; FR=$DD/frames
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu; M5=$T/t1345/measure1345.py
FACE=270,100,240,220; HANDS=340,480,220,140
mkdir -p $R/log $D/tmp
kept() { ls $O/$1/$1-ex6fl-10-f4-eu-s4[234].json 2>/dev/null | grep -c . || true; }
rm -f $D/m6bs.done $D/m6srv.done
( [ "$(kept bs)" -ge 3 ] && echo 0 > $D/m6bs.done || bash $D/chain1422.sh m6bs bs ex6fl-10-f4-eu-s44,ex6fl-10-f4-eu-s42,ex6fl-10-f4-eu-s43 - 2 || true ) & A=$!
( [ "$(kept srv)" -ge 3 ] && echo 0 > $D/m6srv.done || bash $D/chain1422.sh m6srv srv ex6fl-10-f4-eu-s44-w,ex6fl-10-f4-eu-s42,ex6fl-10-f4-eu-s43 - 2 || true ) & B=$!
wait $A $B
bash $D/post1422.sh > $R/log/post-mot.out 2>&1
TZ=America/Los_Angeles date '+%F %T %Z' > $R/log/post-mot.done
have() { [ -s "$R/clips/$1-raw.mp4" ]; }
P=$D/tmp/bgstab-mot.pairs; : > $P
for s in 44 42 43; do
  have srv-ex6fl-10-f4-eu-s$s && have bs-ex6fl-10-f4-eu-s$s && echo "bs-vs-S-s$s $R/clips/srv-ex6fl-10-f4-eu-s$s-raw.mp4 $R/clips/bs-ex6fl-10-f4-eu-s$s-raw.mp4" >> $P
done
have srv-ex6fl-10-f5-eu-s44 && have bs-ex6fl-10-f4-eu-s44 && echo "bs-vs-5-s44 $R/clips/srv-ex6fl-10-f5-eu-s44-raw.mp4 $R/clips/bs-ex6fl-10-f4-eu-s44-raw.mp4" >> $P
have srv-ex6fl-10-f5-eu-s44 && have srv-ex6fl-10-f4-eu-s44 && echo "S-vs-5-s44 $R/clips/srv-ex6fl-10-f5-eu-s44-raw.mp4 $R/clips/srv-ex6fl-10-f4-eu-s44-raw.mp4" >> $P
if [ -s $P ]; then
  rm -f $R/bgstab-mot.jsonl
  ( cd /home/smarton/fasth3/tt-metal && "$CPU" "$PY" "$T/t990/bgstab.py" --pairs $P --out $R/bgstab-mot.jsonl --viz $R/crops/bgstab-mot ) >> $R/log/bgstab-mot.log 2>&1 </dev/null || echo "FAILED bgstab-mot" >> $R/log/bgstab-mot.log
fi
for s in 44 42 43; do
  have srv-ex6fl-10-f4-eu-s$s && have bs-ex6fl-10-f4-eu-s$s || continue
  for w in face:$FACE hands:$HANDS; do
    env CROP_FRAMES=8,24,120 BOX=${w#*:} ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$FR/ex6-first.png" "$R/crops/${w%%:*}-mot-s$s.jpg" \
      "one pass 4=$R/clips/srv-ex6fl-10-f4-eu-s$s-raw.mp4" "bs=$R/clips/bs-ex6fl-10-f4-eu-s$s-raw.mp4" >> $R/log/crops-mot.log 2>&1 </dev/null || echo "FAILED crops $w s$s" >> $R/log/crops-mot.log
  done
done
echo "m6bs=$(cat $D/m6bs.done 2>/dev/null) m6srv=$(cat $D/m6srv.done 2>/dev/null) bs=$(kept bs) srv=$(kept srv) $(TZ=America/Los_Angeles date '+%F %T %Z')" > $R/log/mat-mot.done
