#!/bin/bash
# o2483.sh <rc file of the chain whose job renders arm B>
# Order 2483 (user msg 2483), this task's part: ErosMax low-step file (v1t), full attention, the four speed defaults off
# (label v1t.b) against as served (the front-door clips under /home/smarton/chat-run/hf, read only). After the job:
# post1125.py exports the kept clips; method.py on the hedgehog pairs; her face (x3, frames 150-154) on the alley pairs.
# Launch: ttp detach o2483 --idle-ok "waits on the blx04 broker" -- bash o2483.sh <rc file>
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1125; R=/home/smarton/fasth3/data/t1125
T=/home/smarton/fasth3/private/turbo-sampler; O=$T/pairs/o2483; F=/home/smarton/chat-run/hf
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
mkdir -p $O; cd $R/tmp || exit 2
method() { out=$1; shift; for c in "$@"; do [ -e "$c" ] || { echo "[o2483] no $c: $out not made"; return; }; done
  $CPU $PY -I /home/smarton/chat-run/method.py $R/frames/ex4-first.png $O/$out.json "$@" > $O/$out.txt 2>&1; echo "[o2483] $out rc=$?"; cat $O/$out.txt; }
face() { [ -e "$1" ] || { echo "[o2483] no $1: no crop"; return; }
  $CPU ffmpeg -v error -y -i "$1" -vf "select=between(n\,150\,154),crop=224:256:760:380,scale=iw*3:ih*3:flags=neighbor,tile=5x1" -frames:v 1 $O/$2 && echo "[o2483] crop $O/$2"; }
method method-hh8-front $F/row44/erosmax8-ex4-i2v-s44.mp4 $T/clips/v1t-ex4i-10-f8-e-s44.mp4 $T/clips/v1t.b-ex4i-10-f8-e-s44.mp4
face $F/alley/erosmax8-alley-s6.mp4 face-alley8-A-served.png
face $F/alley/erosmax4-alley-s6.mp4 face-alley4-A-served.png
while [ ! -e "$1" ]; do sleep 30; done
echo "[o2483] $(date '+%F %T') $1 is there ($(cat "$1"))"
$CPU $PY -I $D/post1125.py v1t.b >> $D/o2483.post.log 2>&1; echo "[o2483] post rc=$?"
ls -la $T/clips/ | grep "v1t.b-" 
method method-hh4 $F/row44/erosmax4-ex4-i2v-s44.mp4 $T/clips/v1t.b-ex4i-10-f4-e-s44.mp4
face $T/clips/v1t.b-alley-10-f8-e-s6.mp4 face-alley8-B-four-off.png
face $T/clips/v1t.b-alley-10-f4-e-s6.mp4 face-alley4-B-four-off.png
$PY -I - <<'PY'
import json, glob
for p in sorted(glob.glob("/home/smarton/fasth3/data/t1125/out/v1t.b/v1t.b-*-s*.json")):
    d = json.load(open(p))
    print("[o2483] record", d["name"], "job", d["job"], "forward s", [round(x, 2) for x in d["step_s"]], "denoising s", d["sections_s"].get("denoising"), "switches", d["arm_env"], "sparse forwards", d["sparse_forwards"])
PY
echo "[o2483] done $(date '+%F %T')"
