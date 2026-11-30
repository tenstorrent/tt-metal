#!/bin/bash
# t1046: playable side-by-side pairs of the 6 s start-frame cell (from t1041/build_pairs.sh). Left = cache off,
# right = cache on (0.06276), each half 640 px wide and labelled in the picture, the left clip's sound. All pairs of
# the out folder are built (a pair already built is skipped); README-pairs.txt names the worst three and the two
# typical pairs of pick.json (table1046.py) first. Host CPU only, through fasth3-cpu under nice -n 15.
#   bash pairs1046.sh <out folder> <sheet folder>
SRC=${1:?out folder}; OUT=${2:?sheet folder}
CPU="nice -n 15 $(cd "$(dirname "$0")/../harness/bin" && pwd)/fasth3-cpu"
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
mkdir -p "$OUT"; rc=0
for off in $SRC/*_off.mp4; do
  b=$(basename $off _off.mp4); on=$SRC/${b}_on.mp4; s=${b##*_s}; cam=${b%_s*}; cam=${cam##*_}
  kind=pan; [ $cam = cam2 ] && kind=tracking
  out=$OUT/pair_s$s.mp4
  [ -s "$on" ] || { echo "MISSING $on"; rc=1; continue; }
  [ -s "$out" ] && { echo "have $out"; continue; }
  dt="fontfile=$FONT:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6:x=10:y=10"
  $CPU ffmpeg -nostdin -hide_banner -loglevel error -y -threads 4 -i "$off" -threads 4 -i "$on" \
    -filter_complex_threads 4 -filter_complex \
    "[0:v]scale=640:-2,drawtext=text='cache off   seed $s ($kind)':$dt[l];[1:v]scale=640:-2,drawtext=text='cache on   seed $s ($kind)':$dt[r];[l][r]hstack=inputs=2[v]" \
    -map "[v]" -map 0:a -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p -threads 4 \
    -c:a copy -movflags +faststart -f mp4 "$out.part" \
    && mv "$out.part" "$out" && echo "built $out" || { echo "FAILED $b"; rm -f "$out.part"; rc=1; }
done
# check: each pair 1280 px wide, as long as its off clip (0.2 s), same frame count, with an audio track
ok=0; n=0
for off in $SRC/*_off.mp4; do
  b=$(basename $off _off.mp4); s=${b##*_s}; out=$OUT/pair_s$s.mp4; n=$((n + 1))
  w=$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "$out" 2> /dev/null)
  fo=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$off" 2> /dev/null)
  fp=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$out" 2> /dev/null)
  au=$(ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of csv=p=0 "$out" 2> /dev/null)
  do=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$off" 2> /dev/null)
  dp=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out" 2> /dev/null)
  if [ "$w" = 1280 ] && [ -n "$fo" ] && [ "$fo" = "$fp" ] && [ -n "$au" ] && awk -v a="$do" -v b="$dp" 'BEGIN{d=a-b; if(d<0)d=-d; exit !(d<=0.2)}'; then
    ok=$((ok + 1)); echo "ok pair_s$s.mp4 width=$w frames=$fp audio=$au ${dp}s"
  else echo "BAD pair_s$s.mp4 width=$w frames=$fp/$fo audio=$au ${dp}s/${do}s"; rc=1; fi
done
echo "CHECK $ok of $n pairs"
python3 -I - "$SRC" "$OUT" <<'PY' || rc=1
import json, sys
from pathlib import Path
src, out = map(Path, sys.argv[1:3])
pick = json.loads((src / "pick.json").read_text())
rows = pick["rows"]
def line(label):
    r = rows[label]; s = label.rsplit("_s", 1)[1]
    kind = "tracking" if "_cam2_" in label else "pan"
    return f"  pair_s{s}.mp4  {kind}, seed {s}: VBench imaging {r['img_off']:.4f} -> {r['img_on']:.4f} ({r['d_img']:+.4f}), sharpness {r['sharp_pct']:+.1f}%, background ratio {r['ratio_own']}"
t = ["Base MiniMax H3 (50 steps), 6 s start-frame (image) jobs, 1344x768: the step cache off (left) beside on at 0.06276 (right).",
     "Each half is 640 px wide and labelled in the picture; the sound is the left (cache off) clip's. Task 1046.",
     "Each seed's start frame is frame 0 of its cache-off 6 s text clip. Even seeds: a pan. Odd seeds: a tracking shot.", "",
     "Worst three by VBench imaging (on minus off):"] + [line(l) for l in pick["worst3"]] + ["", "Two typical pairs (nearest each prompt's median):"] + [line(l) for l in pick["typical2"]]
rest = [l for l in rows if l not in pick["worst3"] + pick["typical2"]]
t += ["", "The other pairs:"] + [line(l) for l in sorted(rest, key=lambda l: int(l.rsplit("_s", 1)[1]))]
(out / "README-pairs.txt").write_text("\n".join(t) + "\n")
PY
exit $rc
