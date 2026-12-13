#!/bin/bash
# post1785.sh <lx|hf> [steps: read media voice pairs]: after the cell's device job, from the project host (which only
# sends and copies; the reads run on the box's CPUs, the voice measure on yyz2-c31u02, the pair encode through fasth3-cpu).
#   read   read1785.py on yyz2-d30u08 inside a shared CPU hold; rows, stills and the sheet come back to $D/read
#   media  the timed clips and their sound to $D/media (ttp copy)
#   voice  ECAPA likeness and WER with spk1785.py (task 1735's measure) on yyz2-c31u02 at nice 19
#   pairs  twin left, cell right, labelled, with the cell's sound; the clips and the reference beside them
set -uo pipefail
M=${1:?lx or hf}; shift; STEPS=${*:-read media voice pairs}
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1785; D=/home/smarton/fasth3/data/ref-cells-base
ROOT=/home/smarton/fasth3/tt-metal; HERE=$ROOT/tt-project/t1785; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1785
P=/home/smarton/fasth3/private/fl2v-ref/cells-base; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
case $M in lx) A=lx-vid; ARM=vid; WHAT="cell: + video clip reference" ;; hf) A=hf-va; ARM=va; WHAT="cell: + voice A reference" ;; *) exit 2 ;; esac
mkdir -p $D/read $D/media $P; rc=0
for st in $STEPS; do case $st in
read)
  rsync -a --timeout=120 -e "$S" $HERE/read1785.py $ROOT/tt-project/t1760/read1760.py $HERE/boxread1785.sh $BOX:$T/in/t1785/ || exit 1
  ttp lock --cpu --timeout ${READ_TIMEOUT:-900} $BOX -- $S $BOX "bash $T/in/t1785/boxread1785.sh $M" || rc=1
  rsync -a --timeout=300 -e "$S" $BOX:$Q/read/ $D/read/ || rc=1 ;;
media)
  for L in $A-ref $A-fl; do
    ttp copy -- rsync -a --timeout=300 -e "$S" --include='*/' --include='clips/*.mp4' --include='wav/*.npy' --exclude='*' $BOX:$Q/out/$L $D/media/ || rc=1
  done ;;
voice)
  $S $H "mkdir -p $R6/work $R6/clips" || exit 1
  rsync -a --timeout=120 -e "$S" $HERE/spk1785.py $HERE/line.txt $H:$R6/ || exit 1
  EXTRA=; [ -s $D/read/ref/ref.npy ] && { rsync -a --timeout=120 -e "$S" $D/read/ref/ref.npy $H:$R6/refclip.npy || exit 1; EXTRA="refclip=$R6/refclip.npy"; }
  for L in $A-ref $A-fl; do
    $S $H "mkdir -p $R6/clips/$L/wav" && rsync -a --timeout=300 -e "$S" $D/media/$L/wav/ $H:$R6/clips/$L/wav/ || { rc=1; continue; }
    $S $H "cd $R6/work && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $R6/work/measure-$L.lock nice -n 19 $R/venv/bin/python -I $R6/spk1785.py $R/scripts/measure1735.py $R/set $R/dl-ecapa $R/dl-whisper $R6/work $R6/clips/$L $R6/work/measures-$L.jsonl $R6/line.txt $EXTRA >> $R6/work/measure-$L.log 2>&1" || { echo "$L: measure failed: $($S $H "tail -n 5 $R6/work/measure-$L.log" | cut -c1-300)"; rc=1; }
    rsync -a --timeout=120 -e "$S" $H:$R6/work/measures-$L.jsonl $D/read/measures-$L.jsonl || rc=1
  done ;;
pairs)
  for s in 42 43 44; do
    tw=$D/media/$A-fl/clips/fl-s$s.mp4; ce=$D/media/$A-ref/clips/$ARM-s$s.mp4
    [ -s $tw ] && [ -s $ce ] || { echo "pairs: seed $s clips missing"; rc=1; continue; }
    cp -f $tw $P/$M-s$s-twin.mp4; cp -f $ce $P/$M-s$s-cell.mp4
    $CPU ffmpeg -nostdin -loglevel error -y -i $tw -i $ce -filter_complex \
      "[0:v]scale=672:384,drawtext=fontfile=$FONT:text='twin\: first + last only, seed $s':x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6[a];[1:v]scale=672:384,drawtext=fontfile=$FONT:text='$WHAT, seed $s (sound of this side)':x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6[b];[a][b]hstack[v]" \
      -map "[v]" -map 1:a -c:v libx264 -crf 16 -preset fast -pix_fmt yuv420p -c:a aac -b:a 192k $P/$M-s$s-pair.mp4 || rc=1
  done
  [ -s $D/read/sheet-$M.jpg ] && cp -f $D/read/sheet-$M.jpg $P/$M-sheet.jpg
  if [ $M = lx ]; then
    $CPU ffmpeg -nostdin -loglevel error -y -ss 0.75 -t 3.0417 -i $D/in/t1761-va-s42.mp4 -c:v libx264 -crf 16 -preset fast -pix_fmt yuv420p -c:a aac -b:a 192k $P/lx-reference-clip-73f.mp4 || rc=1
  else
    rsync -a --timeout=120 -e "$S" $BOX:$T/t1749/in/voiceA-ref.wav $P/hf-reference-voiceA.wav || rc=1
  fi ;;
*) echo "step $st?"; exit 2 ;;
esac; done
echo "POST1785 END $M ($STEPS) rc=$rc $(date '+%H:%M:%S %Z')"
exit $rc
