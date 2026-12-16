#!/bin/bash
# Task 2016: the read of job M1's two clips (Mystic v1tm025 two-pass 8 + 3 LCM on the ltx-rt tip, momo s42): arm default
# (MINIMAX_H3_REFINE_SOUND unset) and arm off. Prints the proof lines, the cross-arm checks, the video stream md5 of each
# clip and the sound rows. CPU only, on blx04 through fasth3-cpu (no Whisper here); the words are read on yyz2-c31u02
# (stage-read1981.sh) when its route is up, else each arm's audio is compared byte for byte with job H's of task 1990
# (broker job 190, same weights, recipe, scene, seed and noise), whose words were read there (read t1990-rh).
# usage: read2016.sh [words]   (words: also try the read with Whisper on yyz2-c31u02)
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; O=/home/smarton/fasth3/data/t2016/out/my; R=/home/smarton/fasth3/data/t2016/read
H=/home/smarton/fasth3/data/t1990/out/h-my; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
A=$O/audio-momo-default-s42.npy; B=$O/audio-momo-off-s42.npy
for f in $A $B $O/clip-momo-default-s42.mp4 $O/clip-momo-off-s42.mp4 $O/done-momo-default-s42.json $O/done-momo-off-s42.json; do
  [ -e $f ] || { echo "t2016 read: missing $f"; exit 3; }
done
echo "== proof lines"; cut -c1-1100 $O/proof.txt
echo "== cross-arm checks"
python3 - $O <<'PY'
import json, sys
o = sys.argv[1]
d = json.load(open(f"{o}/done-momo-default-s42.json")); f = json.load(open(f"{o}/done-momo-off-s42.json"))
p, q = d["proof"], f["proof"]
print("rate", d["rate"], f["rate"], "audio_shape", d["audio_shape"], f["audio_shape"], "forwards", d["denoise_steps"], f["denoise_steps"])
print("first_pass_rows same in both arms:", p["first_pass_rows"] == q["first_pass_rows"], p["first_pass_rows"], q["first_pass_rows"])
print("refine_own_rows same in both arms:", p["refine_own_rows"] == q["refine_own_rows"], p["refine_own_rows"], q["refine_own_rows"])
print("default decoded == its refine_own_rows:", p["decoded"] == p["refine_own_rows"], "| != its first_pass_rows:", p["decoded"] != p["first_pass_rows"])
print("off decoded == its first_pass_rows:", q["decoded"] == q["first_pass_rows"], "| != its refine_own_rows:", q["decoded"] != q["refine_own_rows"])
print("off decoded == default first_pass_rows:", q["decoded"] == p["first_pass_rows"])
print("noise same as task 1940's:", d["noise_same_as_t1940"], f["noise_same_as_t1940"])
print("video frames sha16:", d.get("video_frames_sha16"), f.get("video_frames_sha16"), "same:", d.get("video_frames_sha16") == f.get("video_frames_sha16"))
for name, r in (("default", d), ("off", f)):
    print(name, "refine_sound() returned", r["proof"]["refine_sound"], "| refine_sound_listed calls:", json.dumps(r["proof"]["listed"]))
print("seconds a clip (not a speed row):", d["plan_clip_s"], f["plan_clip_s"])
PY
echo "== rate"; RATE=$(python3 -c "import json;print(json.load(open('$O/done-momo-default-s42.json'))['rate'])"); echo $RATE
echo "== video stream md5 (ffmpeg -map 0:v -c copy -f md5)"
for a in default off; do echo "$a $(ffmpeg -v error -i $O/clip-momo-$a-s42.mp4 -map 0:v -c copy -f md5 - 2>&1 | tail -1)"; done
echo "== audio npy sha256, beside job H's of task 1990 (mb = refine pass's sound, md = first pass's)"
sha256sum $A $B $H/audio-momo-mb-s42.npy $H/audio-momo-md-s42.npy 2>&1 | sed 's#/home/smarton/fasth3/data/##'
echo "== sound rows (no Whisper)"
rm -rf $R/rows; mkdir -p $R
$T/harness/bin/fasth3-cpu $PY -I $T/t1981/read1981.py $R/rows $RATE --asr none --pair momo-mystic83-default-then-off=default,off default=$A off=$B > $R/rows.log 2>&1
echo "rc=$? $(tail -n 1 $R/rows.log | cut -c1-200)"
python3 $T/t1981/tab1981.py $R/rows/read.jsonl
if [ "${1:-}" = words ]; then
  echo "== words (Whisper on yyz2-c31u02)"
  if timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c31u02 true 2>/dev/null; then
    bash $T/t1981/stage-read1981.sh t2016-r $RATE --pair momo-mystic83-default-then-off=default,off default=$A off=$B
    python3 $T/t1981/tab1981.py /home/smarton/fasth3/data/t1981/reads/t2016-r/read.jsonl
  else
    echo "route to yyz2-c31u02 down: words not read there"
  fi
fi
