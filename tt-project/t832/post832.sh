#!/bin/bash
# post832.sh: after t832's exabox runs are fetched: rows of every run, per cell the same 5 frames of the default
# and each arm side by side, the audio figures #789 used, and VBench of the kept clips.
#   post832.sh           everything; scoring (the last step) blocks until the scores are in
#   post832.sh noscore   all but the scoring
# Out, under $D = /home/smarton/fasth3/data/t832:
#   rows-all.txt, rows-all.json      rows832.py over every run's results.jsonl
#   table-all.md                     table832.py: one reconciled line per arm, for the report
#   q/<phase>/ov_f<forwards>_s<seed>.png    rows: the default, then each arm (order in rows_f<forwards>.txt);
#                                           columns: 5 frames at 448x256
#   q/<phase>/crop_f<forwards>_s<seed>.png  same rows; 2 of those frames, the centre 672x384 at full resolution
#   q/<phase>/audio_f<forwards>_<arm>/audio.txt   tt-project/t707/audio707.py, arm against the default
#   audioq.txt                           audioq832.py: each clip's loudness, true peak, clipping and noise floor
#   vb.list, vb/<phase>__<clip>.log, vbsum.txt    VBench (3 fast dimensions) and its table (vbsum832.py)
# CPU work goes through fasth3-cpu (one process at a time), scoring only through fasth3-score.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t832; D=/home/smarton/fasth3/data/t832; S=$D/exa.runs; E=/home/smarton/fasth3/data/exabox
PY=python_env/bin/python; CPU=tt-project/harness/bin/fasth3-cpu; Q=$D/q; mkdir -p $Q $D/vb
DIMS=subject_consistency,background_consistency,imaging_quality
phase_of() {
  local t=${1%b}
  case $t in
    eros*) echo eros_f${t#eros}_sol;; base*) echo base_f${t#base}_dense;;
    hyperflow*) echo hyperflow_f${t#hyperflow}_sol;; lightx2v*) echo lightx2v_f${t#lightx2v}_sol;;
  esac
}
# phase -> the last run that holds its results (a b run resumes the same store, so it holds the first run's too)
declare -A DIR
while read -r tag run; do
  ph=$(phase_of $tag); [ -s $E/$run/out/$ph/results.jsonl ] && DIR[$ph]=$E/$run/out/$ph
done < $S
phases=$(printf '%s\n' "${!DIR[@]}" | sort)
[ -n "$phases" ] || { echo "[post832] no fetched results"; exit 1; }
$PY $T/rows832.py --json $D/rows-all.json $(for ph in $phases; do echo ${DIR[$ph]}/results.jsonl; done) > $D/rows-all.txt 2>&1
echo "[post832] rows: $(grep -c '^-- group' $D/rows-all.txt) arms in $D/rows-all.txt"
$PY $T/table832.py $D/rows-all.json > $D/table-all.md 2>&1
: > $D/vb.list
for ph in $phases; do
  d=${DIR[$ph]}; o=$Q/$ph; mkdir -p $o
  # the 3-low-of-4 shape (09:40 PST update) is also scored on the two motion dimensions
  dims=$DIMS; [ $ph = eros_f158_sol ] && dims=$DIMS,motion_smoothness,dynamic_degree
  case $ph in *_f243_*) fr="40 80 120 160 200"; c1=80; c2=160;; *) fr="25 55 85 115 145"; c1=55; c2=115;; esac
  sel=$(for n in $fr; do printf 'eq(n\\,%s)+' $n; done); sel=${sel%+}
  for f in $(ls $d | sed -n 's/^t2v_fox_f\([0-9]*\)_k0_s[0-9]*\.mp4$/\1/p' | sort -un); do
    arms=$(ls $d | sed -n "s/^t2v_fox_f${f}_\(k[0-9a-z]*\)_s[0-9]*\.mp4$/\1/p" | sort -u | grep -v '^k0$')
    echo "k0 $arms" | tr '\n' ' ' > $o/rows_f$f.txt
    seeds=$(ls $d | sed -n "s/^t2v_fox_f${f}_k0_s\([0-9]*\)\.mp4$/\1/p" | sort -n)
    for s in $seeds; do
      ov=(); cr=()
      for a in k0 $arms; do
        c=$d/t2v_fox_f${f}_${a}_s$s.mp4; [ -s $c ] || continue
        $CPU ffmpeg -v error -y -threads 4 -i $c -vf "select='$sel',scale=448:256,tile=5x1" -frames:v 1 $o/.ov_$a.png &&
          ov+=(-i $o/.ov_$a.png)
        $CPU ffmpeg -v error -y -threads 4 -i $c -vf "select='eq(n\,$c1)+eq(n\,$c2)',crop=672:384,tile=2x1" -frames:v 1 $o/.cr_$a.png &&
          cr+=(-i $o/.cr_$a.png)
        echo "$c ${ph}__f${f}_${a}_s$s $dims $D/vb/${ph}__f${f}_${a}_s$s.log" >> $D/vb.list
      done
      n=$((${#ov[@]} / 2))
      if [ $n -ge 2 ] && [ ${#cr[@]} = ${#ov[@]} ]; then
        $CPU ffmpeg -v error -y "${ov[@]}" -filter_complex vstack=inputs=$n $o/ov_f${f}_s$s.png
        $CPU ffmpeg -v error -y "${cr[@]}" -filter_complex vstack=inputs=$n $o/crop_f${f}_s$s.png
      fi
      rm -f $o/.ov_*.png $o/.cr_*.png
    done
    for a in $arms; do
      ad=$o/audio_f${f}_$a; mkdir -p $ad/out_hifi2 $ad/out_lofi; have=""
      for s in $seeds; do
        [ -s $d/t2v_fox_f${f}_k0_s$s.audio.npy ] && [ -s $d/t2v_fox_f${f}_${a}_s$s.audio.npy ] || continue
        ln -sf $d/t2v_fox_f${f}_k0_s$s.audio.npy $ad/out_hifi2/t2v_fox_s$s.audio.npy
        ln -sf $d/t2v_fox_f${f}_${a}_s$s.audio.npy $ad/out_lofi/t2v_fox_s$s.audio.npy
        have="$have,$s"
      done
      [ -n "$have" ] && $CPU $PY -u $T/audio832.py $ad ${have#,} > $ad/audio.log 2>&1
    done
  done
  echo "[post832] $ph: $(ls $o/*.png 2>/dev/null | wc -l) sheets, $(ls $o/*/audio.txt 2>/dev/null | wc -l) audio tables"
done
# audio by its own quality, the default and the arms alike (message id 1179)
$CPU $PY -u $T/audioq832.py $(for ph in $phases; do echo ${DIR[$ph]}; done) > $D/audioq.txt 2> $D/audioq.err
echo "[post832] audio quality: $(grep -c '^   f' $D/audioq.txt) clips in $D/audioq.txt"
echo "[post832] $(wc -l < $D/vb.list) clips in $D/vb.list"
[ "$1" = noscore ] && exit 0
tt-project/harness/bin/fasth3-score --list $D/vb.list > $D/vb-score.log 2>&1; src=$?
$PY $T/vbsum832.py $D/vb > $D/vbsum.txt 2>&1
echo "[post832] fasth3-score rc $src; $(grep -l '^VB ' $D/vb/*.log 2>/dev/null | wc -l) of $(wc -l < $D/vb.list) clips scored; table in $D/vbsum.txt"
