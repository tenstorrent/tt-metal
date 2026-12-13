#!/bin/bash
# pairs1756.sh [--test <v1t.mp4> <card.mp4> <out.mp4>]: the pairs to play of task 1756, no model in the loop.
# Waits for each picture's clips (after1756.sh writes `clips <pic> rc` to $D/after.log once fetch1756.sh has ended),
# then makes one pair a clip under $E/pairs: v1t left, the card's file right, 2 x 640 px wide, labelled. A pair plays
# twice: first with the sound of the left clip (v1t), then with the sound of the right clip (card file), so each voice
# is heard alone. One ffmpeg at a time through fasth3-cpu (4 threads, nice 19, CPUs 16-23). Ends with `PAIRS END`.
# Run as: ttp detach --step none --idle-ok "waits on the clips over the slow link" t1756pairs -- bash pairs1756.sh
D=/home/smarton/fasth3/data/voice-cardfile; E=/home/smarton/fasth3/private/voice-ref/cardfile
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
BOX="x=10:y=10:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.55"
LOW="x=(w-tw)/2:y=h-th-12:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.6"
pair() { # <v1t clip> <card clip> <out> <label>
  local a=$1 b=$2 o=$3 lab=$4
  $CPU ffmpeg -nostdin -loglevel error -y -i "$a" -i "$b" -filter_complex_threads 2 -filter_complex \
    "[0:v]scale=640:-2,drawtext=text='LEFT v1t (served)':$BOX[l];[1:v]scale=640:-2,drawtext=text='RIGHT card ref2va orthfix':$BOX[r];[l][r]hstack,split[p1][p2];[p1]drawtext=text='$lab - sound of LEFT (v1t)':$LOW[q1];[p2]drawtext=text='$lab - sound of RIGHT (card file)':$LOW[q2];[0:a]aresample=32000,aformat=channel_layouts=stereo[a1];[1:a]aresample=32000,aformat=channel_layouts=stereo[a2];[q1][a1][q2][a2]concat=n=2:v=1:a=1[v][s]" \
    -map "[v]" -map "[s]" -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -c:a aac -b:a 160k -threads 4 "$o.tmp.mp4" \
    && mv "$o.tmp.mp4" "$o"
}
if [ "$1" = --test ]; then pair "$2" "$3" "$4" "test picture - voice A (male) - seed 42"; exit $?; fi
mkdir -p $E/pairs; made=0; bad=0
voice() { case $1 in anc) echo "no sound reference";; va) echo "voice A (male)";; vb) echo "voice B (female)";; esac; }
for P in man woman; do
  t=0
  while ! grep -q "clips $P rc" $D/after.log 2> /dev/null && [ $t -lt 7200 ]; do sleep 30; t=$((t + 30)); done
  echo "pairs $P: $(grep -m 1 "clips $P rc" $D/after.log | cut -c1-80) $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  for arm in anc va vb; do
    for s in 42 43 44; do
      a=$D/out/$P-v1t/clips/$arm-s$s.mp4; b=$D/out/$P-card/clips/$arm-s$s.mp4; o=$E/pairs/$P-$arm-s$s.mp4
      [ -s $o ] && { made=$((made + 1)); continue; }
      [ -s $a ] && [ -s $b ] || { echo "pairs: no clip for $P $arm s$s"; bad=$((bad + 1)); continue; }
      if pair $a $b $o "$P picture - $(voice $arm) - seed $s" 2>> $E/pairs/err.log; then made=$((made + 1)); else bad=$((bad + 1)); echo "pairs: ffmpeg failed for $P $arm s$s"; fi
    done
  done
done
(cd $E/pairs && sha256sum *.mp4 > ../pairs.sha256 2> /dev/null)
echo "PAIRS END made=$made bad=$bad $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
[ $bad = 0 ]
