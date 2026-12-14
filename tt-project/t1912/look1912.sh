#!/bin/bash
# look1912.sh: one look at frame 0, a middle frame (121) and the last frame (242) of each seed-42 Momo clip:
# size, frame count and a 4x3 sheet. Clips are only read. Run as `fasth3-cpu tt-project/t1912/look1912.sh`.
D=/home/smarton/fasth3/private/flash-sol/momo; O=/home/smarton/fasth3/data/t1912/look; L=t1912momo-served
mkdir -p $O || exit 1
i=0
for t in f6-e-s42-d5 f6-e-s42-d0 f4-e-s42-d3 f4-e-s42-d0; do
  f=$D/$L-momos-n243-$t.mp4
  echo "$t: $(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,nb_read_frames,r_frame_rate,codec_name,pix_fmt -of csv=p=0 $f) audio: $(ffprobe -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,duration -of csv=p=0 $f)"
  ffmpeg -v error -y -i $f -vf "select='eq(n,0)+eq(n,121)+eq(n,242)',scale=448:256,tile=3x1" -frames:v 1 $O/row$i.png || echo "frames of $t: rc $?"
  ffmpeg -v error -i $f -vf "select='eq(n,0)+eq(n,121)+eq(n,242)',signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-" -f null - 2> /dev/null | grep -o "YAVG=[0-9.]*" | tr '\n' ' '; echo
  i=$((i + 1))
done
ffmpeg -v error -y -i $O/row0.png -i $O/row1.png -i $O/row2.png -i $O/row3.png -filter_complex vstack=inputs=4 $O/sheet.png && echo "sheet $O/sheet.png"
