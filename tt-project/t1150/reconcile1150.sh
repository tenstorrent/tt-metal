#!/bin/bash
# Task #1150, update item 3: one method.py call over the front-door clips (f301 four on, f302 four off) and
# task #1125's blx04 clips (job 155 four on, job 165 four off), plus the blx04 clips passed through f301's
# temporal filter (sulphur ltx_server/h3.py TEMPORAL_VF), and PSNR between the clips at frames 0, 8, 24, 120.
# Read only on every input. Run: fasth3-cpu bash reconcile1150.sh
set -u
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
HF=/home/smarton/chat-run/hf
TC=/home/smarton/fasth3/private/turbo-sampler/clips
T=/home/smarton/fasth3/data/t1150/tmp/rec
O=/home/smarton/fasth3/private/four-defaults/pairs/reconcile
PIC=/home/smarton/fasth3/data/t1150/frames/ex4-first.png
VF="hqdn3d=0.0001:0.0001:6:4.5"
X264="colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
cd "$T" || exit 1
filt() {  # <src clip> <dst clip> <video filter or ->
  local vf=(); [ "$3" = - ] || vf=(-vf "$3")
  [ -s "$2" ] || /usr/bin/ffmpeg -v error -y -threads 4 -i "$1" "${vf[@]}" -an -c:v libx264 -preset veryfast -crf 17 \
    -pix_fmt yuv420p -x264-params "$X264" "$2.tmp.mp4" && mv "$2.tmp.mp4" "$2"
}
filt $TC/v1t-ex4i-10-f8-e-s44.mp4   $T/job155-filter.mp4 "$VF"
filt $TC/v1t.b-ex4i-10-f8-e-s44.mp4 $T/job165-filter.mp4 "$VF"
filt $TC/m025-ex4i-10-f8-e-s44.mp4  $T/job171-filter.mp4 "$VF"
filt $TC/v1t-ex4i-10-f8-e-s44.mp4   $T/job155-again.mp4 -
CLIPS=($HF/row44/erosmax8-ex4-i2v-s44.mp4 $HF/canary/erosmax8-ex4-i2v-s44.mp4
       $TC/v1t-ex4i-10-f8-e-s44.mp4 $TC/v1t.b-ex4i-10-f8-e-s44.mp4
       $T/job155-filter.mp4 $T/job165-filter.mp4 $T/job155-again.mp4
       $HF/row44/erosmax4-ex4-i2v-s44.mp4 $HF/canary/erosmax4-ex4-i2v-s44.mp4
       $HF/row44/mystic8-ex4-i2v-s44.mp4 $HF/canary/mystic8-ex4-i2v-s44.mp4
       $TC/m025-ex4i-10-f8-e-s44.mp4 $T/job171-filter.mp4)
for c in "${CLIPS[@]}"; do
  /usr/bin/ffprobe -v error -select_streams v:0 -count_frames -show_entries \
    stream=codec_name,profile,width,height,pix_fmt,color_range,avg_frame_rate,bit_rate,nb_read_frames \
    -of csv=p=0 "$c" | sed "s|^|PROBE $c |"
  /usr/bin/ffprobe -v error -show_entries format_tags=encoder,comment:stream_tags=encoder -of csv=p=0 "$c" | sed "s|^|TAGS $c |"
done > $O/probe.txt 2>&1
$PY -I /home/smarton/chat-run/method.py $PIC $O/method-one-call.json "${CLIPS[@]}" > $O/method-one-call.txt 2>&1
echo "method rc $?" >> $O/method-one-call.txt
psnr() {  # <a> <b> <name>
  /usr/bin/ffmpeg -v error -threads 4 -i "$1" -i "$2" -lavfi "[0:v][1:v]psnr=stats_file=$O/psnr-$3.log" -f null - 2>&1 | tail -1
  $PY -I - "$O/psnr-$3.log" "$3" <<'PYEOF'
import sys, re
rows = [dict(kv.split(":") for kv in l.split()) for l in open(sys.argv[1]) if l.strip()]
pick = {int(r["n"]) - 1: r for r in rows}
out = " ".join(f"f{n}={pick[n]['psnr_y']}" for n in (0, 1, 8, 24, 120, 240) if n in pick)
ys = [float(r["psnr_y"]) for r in rows if r["psnr_y"] != "inf"]
print(f"PSNR {sys.argv[2]} luma dB: {out} mean={sum(ys)/max(1,len(ys)):.2f} frames={len(rows)}")
PYEOF
}
{
psnr $HF/row44/erosmax8-ex4-i2v-s44.mp4 $TC/v1t-ex4i-10-f8-e-s44.mp4 f301-vs-job155
psnr $HF/row44/erosmax8-ex4-i2v-s44.mp4 $T/job155-filter.mp4 f301-vs-job155filter
psnr $HF/canary/erosmax8-ex4-i2v-s44.mp4 $TC/v1t.b-ex4i-10-f8-e-s44.mp4 f302-vs-job165
psnr $HF/row44/erosmax8-ex4-i2v-s44.mp4 $HF/canary/erosmax8-ex4-i2v-s44.mp4 f301-vs-f302
psnr $TC/v1t-ex4i-10-f8-e-s44.mp4 $TC/v1t.b-ex4i-10-f8-e-s44.mp4 job155-vs-job165
psnr $HF/row44/mystic8-ex4-i2v-s44.mp4 $TC/m025-ex4i-10-f8-e-s44.mp4 f301mystic-vs-job171
psnr $HF/row44/mystic8-ex4-i2v-s44.mp4 $HF/canary/mystic8-ex4-i2v-s44.mp4 f301mystic-vs-f302mystic
} > $O/psnr.txt 2>&1
echo RECONCILE-DONE >> $O/psnr.txt
