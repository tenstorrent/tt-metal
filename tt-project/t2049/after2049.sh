#!/bin/bash
# Task 2049: the reads of the pair job, in PASSLINE.md's order. CPU only. usage: after2049.sh <part> [stage]
#   bg     background stability on the raw Y planes (t990/bgstab.py, here through fasth3-cpu)   -> read/bgstab.jsonl
#   pic    playable clips, then t2040's clip rows + sheet with difference panes on yyz2-c31u02  -> read/rows-small1.jsonl
#   voice  words, unread sound, likeness (t2047/read2047.py on yyz2-c31u02)                    -> read/voice.jsonl
# Pairs are a seed's dense clip (D) and its small-first-forward clip (S, our own arm, not the model card's).
set -u
ROOT=/home/smarton/fasth3/tt-metal; Q=/home/smarton/fasth3/data/t2049; PART=$1; O=$Q/out-${2:-pair}; R=$Q/read
PRIV=/home/smarton/fasth3/private/flash-small-first; IN=/home/smarton/fasth3/data/flash-voice-authors/in/voice
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu; PY=$ROOT/python_env/bin/python
mkdir -p $R $PRIV && chmod a+rx $PRIV
SEEDS=""; for s in 52 42 43 44; do [ -s $O/D/s$s/frames.yuv ] && [ -s $O/S/s$s/frames.yuv ] && SEEDS="$SEEDS $s"; done
[ -n "$SEEDS" ] || { echo "after2049: no seed has both clips under $O"; exit 3; }
case $PART in
bg)
  for s in $SEEDS; do echo "s$s $O/D/s$s/frames.yuv $O/S/s$s/frames.yuv"; done > $R/bgpairs.txt
  $CPU $PY $ROOT/tt-project/t990/bgstab.py --pairs $R/bgpairs.txt --yplane --size 1344x768 --out $R/bgstab.jsonl --viz $PRIV/bg > $R/bgstab.log 2>&1
  echo "after2049 bg rc=$? rows=$(wc -l < $R/bgstab.jsonl 2>/dev/null)";;
pic)
  : > $R/pairs.tsv
  for s in $SEEDS; do
    for a in D S; do
      d=$O/$a/s$s
      [ -s $d/clip.mp4 ] || $CPU ffmpeg -hide_banner -loglevel error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i $d/frames.yuv \
        -i $d/audio.wav -c:v libx264 -crf 10 -preset medium -pix_fmt yuv420p -c:a aac -b:a 192k $d/clip.mp4 || { echo "after2049: encode failed for $d"; exit 2; }
    done
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' $O/D/s$s/clip.mp4 $O/S/s$s/clip.mp4 s$s $O/D/s$s/audio.npy $O/S/s$s/audio.npy $IN/first.png - >> $R/pairs.tsv
  done
  ttp lock --cpu yyz2-c31u02 -- bash $ROOT/tt-project/t2040/stage-pic2040.sh small1 $R/pairs.tsv $R $PRIV D S \
    "dense, 6 forwards at 1344x768" "forward 1 at 736x416 (our own arm)" diff > $R/stage-pic.log 2>&1
  echo "after2049 pic rc=$? rows=$(wc -l < $R/rows-small1.jsonl 2>/dev/null)";;
voice)
  H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; S=$B/t2049v
  L=""; for s in $SEEDS; do for a in D S; do L="$L $a-s$s=$S/$a-s$s.wav"; done; done
  ttp lock --cpu $H -- bash -c "ssh -o BatchMode=yes $H mkdir -p $S && for s in $SEEDS; do for a in D S; do scp -q -o BatchMode=yes $O/\$a/s\$s/audio.wav $H:$S/\$a-s\$s.wav || exit 2; done; done && scp -q -o BatchMode=yes $IN/voice.wav $H:$S/voice.wav && ssh -o BatchMode=yes $H 'cd $B/t2047 && T2003_LINE=\"The quick delivery arrives on Tuesday morning before the market opens.\" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 nice -n 19 $B/venv/bin/python -I read2047.py $B $S/voice.wav $S/voice.jsonl $L' && scp -q -o BatchMode=yes $H:$S/voice.jsonl $R/voice.jsonl && ssh -o BatchMode=yes $H rm -rf $S" > $R/voice.log 2>&1
  echo "after2049 voice rc=$? rows=$(wc -l < $R/voice.jsonl 2>/dev/null)";;
*) echo "after2049: part is bg, pic or voice"; exit 2;;
esac
