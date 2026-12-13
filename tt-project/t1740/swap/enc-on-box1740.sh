set -u
F=/mnt/raid/smarton/fasth3-c21u08/t1740/out/t1740lx-served/frames; E=/mnt/raid/smarton/fasth3-c21u08/t1740/enc; mkdir -p $E
FF=$(command -v ffmpeg || true); [ -n "$FF" ] || { echo "no ffmpeg on the box"; exit 3; }
X264="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
for s in "" .authors-rows; do
  y=$F/t1740lx-served-lex4s-n107-f4-a-s44$s.yuv; [ -s $y ] || { echo "missing $y"; exit 4; }
  echo "$(stat -c %s $y) bytes $(nice -n 19 sha256sum < $y | cut -c1-16) t1740lx-served-lex4s-n107-f4-a-s44$s.yuv"
  nice -n 19 $FF -nostdin -v error -y -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -framerate 24 -i $y $X264 $E/t1740lx-served-lex4s-n107-f4-a-s44$s.x264.mp4 || exit 5
done
ls -l $E | cut -c20-120
