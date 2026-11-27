#!/bin/bash
# t789: detail sheets of run A's 4-forward clips (rows k0, k1, k2, k3, k2@2/3; frames 62 and 124,
# full-resolution centre crops) and the audio check of the 8-forward arms against k0.
# CPU only. Run as: fasth3-cpu bash tt-project/t789/sheet4-789.sh
A=/home/smarton/fasth3/data/exabox/t789-a158-1127T112415/out/f158_dense
R=/home/smarton/fasth3/data/t789; O=$R/cmp; P=/home/smarton/fasth3/tt-metal
mkdir -p $O/sheets $O/tmp
for s in 0 1 2 3 4; do
  in=()
  for k in 0 1 2 3 2s23; do
    f=$A/t2v_fox_f4_k${k}_s$s.mp4; [ -s $f ] || { echo "no clip f4 k$k s$s"; continue; }
    ffmpeg -v error -y -threads 4 -i $f -vf "select='eq(n\,62)+eq(n\,124)',crop=672:384,tile=2x1" -frames:v 1 $O/tmp/det4_k${k}_s$s.png < /dev/null && in+=(-i $O/tmp/det4_k${k}_s$s.png)
  done
  ffmpeg -v error -y "${in[@]}" -filter_complex vstack=inputs=$(( ${#in[@]} / 2 )) -frames:v 1 $O/sheets/detail4_s$s.png < /dev/null || echo "sheet s$s failed"
done
echo "sheets4: $(ls $O/sheets/detail4_s*.png 2>/dev/null | wc -l) files"
for k in ${ARMS:-2 2s23 6s23 6 7}; do
  mkdir -p $O/k$k; ln -sfn $R/out/eros8_f158_dense_k0 $O/k$k/out_hifi2; ln -sfn $R/out/eros8_f158_dense_k$k $O/k$k/out_lofi
  $P/python_env/bin/python -u $P/tt-project/t789/post789.py audio $k > $O/k$k/audio.log 2>&1 || echo "audio k$k rc=$?"
done
echo done
