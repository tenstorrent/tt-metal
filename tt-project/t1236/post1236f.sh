#!/bin/bash
# READY1236POSTF
# post1236f.sh: CPU only, after the follow-up blx04 job of task #1236 (label v1tf; RULE-2P.txt paragraph (vi)). The
# same export as post1236.sh (x264 veryfast crf 17, no sharpen, the clip's own sound), then per cell the chat-run
# tools against that cell's start picture, the pair's look files (pair1236.py with the cell's picture and windows)
# and one summary line a cell (rows/table-v1tf.txt). Cells: seed2 (ex4, seed 42), scene2 (ex1, seed 44), fl (ex4 first
# and last picture, seed 44); each the two-pass clip against its 6-forward one-pass twin. Numbers only: the verdict
# words wait for the look. Run it as tt-project/harness/bin/fasth3-cpu bash post1236f.sh.
set -o pipefail
L=v1tf
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1236; R=/home/smarton/fasth3/data/t1236; O=$R/out/$L
X=/home/smarton/fasth3/private/two-pass-erosmax; PY="$G/python_env/bin/python -I"
mkdir -p $X/clips $X/rows/work $X/pairs $X/crops $X/sheets
RAW="-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24"
ENC="-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
kept=0
for j in $O/$L-ex*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  [ -s $O/$n.yuv ] || { echo "$n: no frames"; continue; }
  if [ ! -s $X/clips/$n.mp4 ] || [ $O/$n.yuv -nt $X/clips/$n.mp4 ]; then
    t0=$(date +%s.%N)
    ffmpeg -v error -y -threads 4 $RAW -i $O/$n.yuv $ENC $X/clips/$n.v.tmp.mp4 || { echo "$n: export failed"; continue; }
    t1=$(date +%s.%N)
    echo "$n $(echo "$t1 - $t0" | bc -l | cut -c1-6) $(stat -c %s $X/clips/$n.v.tmp.mp4) load $(cut -d' ' -f1 /proc/loadavg)" >> $X/rows/encode-$L.txt
    if [ -s $O/$n.aud.npy ] && $PY - $O/$n.aud.npy $j $X/clips/$n.tmp.wav <<'PYWAV'
import json, sys, wave
import numpy as np
a = np.load(sys.argv[1]).astype(np.float32)
rate = int(json.load(open(sys.argv[2])).get("sampling_rate") or 0)
assert rate > 0 and a.size > 0
if a.ndim == 2 and a.shape[0] <= 8 and a.shape[0] < a.shape[1]:
    a = a.T  # channels first -> frames x channels
a = a.reshape(a.shape[0], -1)
pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2")
with wave.open(sys.argv[3], "wb") as w:
    w.setnchannels(pcm.shape[1]); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
PYWAV
    then
      ffmpeg -v error -y -i $X/clips/$n.v.tmp.mp4 -i $X/clips/$n.tmp.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k $X/clips/$n.tmp.mp4 \
        && mv $X/clips/$n.tmp.mp4 $X/clips/$n.mp4 || { echo "$n: sound mux failed, video only"; mv $X/clips/$n.v.tmp.mp4 $X/clips/$n.mp4; }
    else
      echo "$n: no sound kept, video only"; mv $X/clips/$n.v.tmp.mp4 $X/clips/$n.mp4
    fi
    rm -f $X/clips/$n.v.tmp.mp4 $X/clips/$n.tmp.wav $X/clips/$n.tmp.mp4
  fi
  kept=$((kept + 1))
done
[ $kept -gt 0 ] || { echo "task #1236 $L: no clip kept by the blx04 job ($(ls $O/*.error 2>/dev/null | wc -l) error files)"; exit 1; }
cd $X/rows/work || exit 2
: > $X/rows/pair-$L.txt
cell() {  # cell <tag> <one-pass clip> <two-pass clip> <start picture> <windows JSON or -> <last picture or ->
  local tag=$1 a=$X/clips/$2.mp4 b=$X/clips/$3.mp4 pic=$4 win=$5
  if [ ! -s $a ] || [ ! -s $b ]; then
    echo "CELL1236 $tag: not run ($([ -s $a ] && echo one pass kept || echo no one-pass clip), $([ -s $b ] && echo two-pass kept || echo no two-pass clip); $(cat $O/$2.error $O/$3.error 2>/dev/null | tail -n 1 | cut -c1-200))"
    return
  fi
  $PY /home/smarton/chat-run/method.py $pic $X/rows/method-$tag.json $a $b > $X/rows/method-$tag.txt 2> $X/rows/method-$tag.err
  $PY /home/smarton/chat-run/dark.py $pic $a $b > $X/rows/dark-$tag.txt 2> $X/rows/dark-$tag.err
  if [ "$win" = - ]; then
    $PY /home/smarton/chat-run/first.py $a $b > $X/rows/first-$tag.txt 2> $X/rows/first-$tag.err
    T1236_PIC=$pic $PY $P/pair1236.py $tag $2 $3 >> $X/rows/pair-$L.txt 2> $X/rows/pair-$tag.err || echo "pair1236.py $tag failed: $(tail -n 2 $X/rows/pair-$tag.err)"
  else
    T1236_PIC=$pic T1236_WIN="$win" $PY $P/pair1236.py $tag $2 $3 >> $X/rows/pair-$L.txt 2> $X/rows/pair-$tag.err || echo "pair1236.py $tag failed: $(tail -n 2 $X/rows/pair-$tag.err)"
  fi
  $PY - $tag $X $O $2 $3 $pic ${6:--} <<'PYROW'
import json, subprocess, sys
import numpy as np
from PIL import Image
tag, X, O, na, nb, pic, last = sys.argv[1:8]
W, H = 1344, 768
pw = json.load(open(f"{X}/rows/pair-{tag}.json"))["windows"]
meth = {m["clip"].removesuffix(".mp4"): m for m in json.load(open(f"{X}/rows/method-{tag}.json"))}
a, b = meth[na], meth[nb]
ra, rb = (json.load(open(f"{O}/{n}.json")) for n in (na, nb))
t = pw["text"]
R = t["two_pass"]["static"] / t["one_pass"]["static"]
word = "removed" if R <= 0.60 else "reduced" if R <= 0.85 else "no change" if R < 1.15 else "worse"
if t["lap_ratio"] < 0.80 and R <= 0.85:
    word = "lower flicker, but softer lettering"
print(f"CELL1236 {tag}: sign text static one pass {t['one_pass']['static']} two-pass {t['two_pass']['static']} R {R:.2f} -> {word} by the numbers "
      f"(Laplacian ratio {t['lap_ratio']}; the look decides conditions a and c)")
for wn, o in pw.items():
    if wn != "text":
        r2 = o["two_pass"]["static"] / o["one_pass"]["static"]
        print(f"  {wn}: static one pass {o['one_pass']['static']} two-pass {o['two_pass']['static']} ratio {r2:.2f} | Laplacian ratio {o['lap_ratio']}")
print(f"  still pixels: one pass {a['static_still']} two-pass {b['static_still']} (still share {a['still_share']} / {b['still_share']})")
print("  sharpness one pass / two-pass: " + " ".join(f"f{k} {a['sharp'][k]} / {b['sharp'][k]}" for k in a["sharp"]))
print("  luma mean against the start picture one pass / two-pass: " + " ".join(f"f{k} {a['luma'][k]['mean']:+.1f} / {b['luma'][k]['mean']:+.1f}" for k in a["luma"]))
for n, r in ((na, ra), (nb, rb)):
    print(f"  {n}: forwards {r.get('forwards')} arm {r.get('arm')} seed {r.get('seed')} pictures {r.get('pictures')} lowres {r.get('lowres_forwards')} at {r.get('lowres_latent')} "
          f"refine {r.get('refine_forwards')} | render {r.get('render_s')} s (not a cost row: no warm-up twin) | warnings {r.get('warnings')}")
if last != "-":
    ref = np.asarray(Image.open(last).convert("L"), np.float32)
    for n in (na, nb):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{X}/clips/{n}.mp4", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        y = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
        row = []
        for k in (len(y) - 1, len(y) - 2, len(y) - 9, len(y) - 25):
            f = y[k].astype(np.float32)
            mse = float(((f - ref) ** 2).mean())
            row.append(f"f{k} mean {f.mean() - ref.mean():+.1f} PSNR {10 * np.log10(255 ** 2 / max(mse, 1e-9)):.1f}")
        print(f"  {n} against the last picture (grey, full-range decode): " + " | ".join(row))
PYROW
}
cell $L-seed2 $L-ex4s-10-f6-eu-s42 $L-ex4s-10-f8-2p-s42 $R/frames/ex4-first.png - - > $X/rows/table-$L.txt 2> $X/rows/table-$L.err
cell $L-scene2 $L-ex1s-10-f6-eu-s44 $L-ex1s-10-f8-2p-s44 $R/frames/ex1-first.png '{"text": [600, 60, 192], "poster": [272, 380, 192]}' - >> $X/rows/table-$L.txt 2>> $X/rows/table-$L.err
cell $L-fl $L-ex4fl-10-f6-eu-s44 $L-ex4fl-10-f8-2p-s44 $R/frames/ex4-first.png - $R/frames/ex4-last.png >> $X/rows/table-$L.txt 2>> $X/rows/table-$L.err
cat $X/rows/pair-$L.txt $X/rows/table-$L.txt
