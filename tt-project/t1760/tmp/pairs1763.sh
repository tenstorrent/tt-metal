#!/bin/bash
# pairs1763.sh: task 1763 pairs of the settings arms (part C), seed 44: v1t at 6 forwards as served on the left, the
# card's file under the named setting on the right. Fetches the six clips from yyz2-d30u08 under one cpu-only hold of
# the box lock (files only, no device), then one ffmpeg at a time through fasth3-cpu (4 threads, nice 19, CPUs 16-23).
# A pair plays twice: first with the sound of the left clip, then with the sound of the right. Ends with `PAIRS END`.
# Run as: ttp detach --step none --idle-ok "waits on the box lock and the slow link" t1763pairs -- bash pairs1763.sh
set -uo pipefail
D=/home/smarton/fasth3/data/voice-cardfile; E=/home/smarton/fasth3/private/voice-ref/cardfile
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1756; SELF=$(readlink -f "$0")
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
CASES="man-card8:va man-card8:vb man-card8l:va man-card8l:vb man-card12l:vb woman-card8l:va"
if [ "${1:-}" = --held ]; then
  R=0
  for c in $CASES; do
    L=${c%%:*}; a=${c##*:}; mkdir -p $D/out/$L/clips
    rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $BOX:$Q/out/$L/clips/$a-s44.mp4 $D/out/$L/clips/ || R=$?
    echo "fetch $L $a-s44 rc $R $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
  done
  exit $R
fi
ttp lock --cpu --timeout 1500 $BOX -- bash "$SELF" --held || { echo "PAIRS END fetch failed"; exit 1; }
BOXT="x=10:y=10:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.55"
LOW="x=(w-tw)/2:y=h-th-12:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.6"
setting() { case $1 in *card8) echo "8 forwards Euler";; *card8l) echo "8 forwards LCM";; *card12l) echo "12 forwards LCM";; esac; }
voice() { case $1 in va) echo "voice A (male)";; vb) echo "voice B (female)";; esac; }
mkdir -p $E/pairs; made=0; bad=0
for c in $CASES; do
  L=${c%%:*}; arm=${c##*:}; P=${L%%-*}; S=$(setting $L); lab="$P picture - $(voice $arm) - seed 44"
  a=$D/out/$P-v1t/clips/$arm-s44.mp4; b=$D/out/$L/clips/$arm-s44.mp4; o=$E/pairs/$L-$arm-s44.mp4
  [ -s $o ] && { made=$((made + 1)); continue; }
  [ -s $a ] && [ -s $b ] || { echo "pairs: no clip for $L $arm"; bad=$((bad + 1)); continue; }
  if $CPU ffmpeg -nostdin -loglevel error -y -i "$a" -i "$b" -filter_complex_threads 2 -filter_complex \
    "[0:v]scale=640:-2,drawtext=text='LEFT v1t - 6 forwards (served)':$BOXT[l];[1:v]scale=640:-2,drawtext=text='RIGHT card file - $S':$BOXT[r];[l][r]hstack,split[p1][p2];[p1]drawtext=text='$lab - sound of LEFT (v1t)':$LOW[q1];[p2]drawtext=text='$lab - sound of RIGHT (card file)':$LOW[q2];[0:a]aresample=32000,aformat=channel_layouts=stereo[a1];[1:a]aresample=32000,aformat=channel_layouts=stereo[a2];[q1][a1][q2][a2]concat=n=2:v=1:a=1[v][s]" \
    -map "[v]" -map "[s]" -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -c:a aac -b:a 160k -threads 4 "$o.tmp.mp4" 2>> $E/pairs/err.log \
    && mv "$o.tmp.mp4" "$o"; then made=$((made + 1)); else bad=$((bad + 1)); echo "pairs: ffmpeg failed for $L $arm"; fi
done
(cd $E/pairs && sha256sum *.mp4 > ../pairs.sha256 2> /dev/null)
echo "PAIRS END made=$made bad=$bad $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
[ $bad = 0 ]
