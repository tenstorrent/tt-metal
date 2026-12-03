#!/bin/bash
# t1189: the fed-state clips of job 342 against the authors' exported clips: PSNR and mean luma, and one still each.
S=/home/smarton/fasth3/private/lightx2v-text-fwd1/settle
O=/home/smarton/fasth3/data/t1189/tmp/look
for pair in "c4-s42 /home/smarton/fasth3/data/t1124/ref-r3/authors-export.mp4" "ex4-s44 /home/smarton/fasth3/data/t1124/ref-ex4-lx/authors-export.mp4"; do
  set -- $pair; clip=$1; ref=$2
  echo "ref $clip $(/usr/bin/ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,nb_read_frames -of csv=p=0 "$ref")"
  for arm in off on; do
    f=$S/clips/lx.d.$clip.$arm.mp4
    echo "$clip $arm $(/usr/bin/ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,nb_read_frames -of csv=p=0 "$f")"
    /usr/bin/ffmpeg -nostdin -v info -i "$f" -i "$ref" -lavfi "[0:v][1:v]psnr=stats_file=$O/psnr.d.$clip.$arm.txt" -f null - 2>&1 | grep -o "PSNR.*" | sed "s/^/$clip $arm vs authors: /"
    /usr/bin/ffmpeg -nostdin -v error -i "$f" -vf "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=$O/yavg.d.$clip.$arm.txt" -f null - 2>&1 | tail -2
  done
  /usr/bin/ffmpeg -nostdin -v error -i "$ref" -vf "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=$O/yavg.d.$clip.ref.txt" -f null - 2>&1 | tail -2
  for arm in off on ref; do
    awk -F= '/YAVG/ {s+=$2; n++; if (n==1) first=$2; last=$2} END {printf "%s %s mean luma %.2f (first frame %.2f, last %.2f, %d frames)\n", c, a, s/n, first, last, n}' c=$clip a=$arm $O/yavg.d.$clip.$arm.txt
  done
  /usr/bin/ffmpeg -nostdin -v error -y -i "$S/clips/lx.d.$clip.off.mp4" -i "$S/clips/lx.d.$clip.on.mp4" -i "$ref" -filter_complex "[0:v][1:v][2:v]hstack=inputs=3,select='eq(n\,4)+eq(n\,62)+eq(n\,120)',tile=1x3" -frames:v 1 "$O/still.d.$clip.png" 2>&1 | tail -2
done
