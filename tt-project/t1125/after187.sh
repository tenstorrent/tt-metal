#!/bin/bash
# after187.sh: after chain land2 (blx04 job 187, label v1t.L: the default path, no switch set, on landing head
# 946933ca6e94) ends: its records, method.py beside job 165's dense four-off clip of the same seed and the front-door
# canary clip, the final latent against job 165's, her face on the alley clip. While it waits it re-arms replan.txt, so
# a retry job of the chain (after a preempt) also runs on 946933ca6e94 and not on the chain's older head.
# Launch: ttp detach after187 --idle-ok "waits on the blx04 broker" -- bash after187.sh
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1125; R=/home/smarton/fasth3/data/t1125
T=/home/smarton/fasth3/private/turbo-sampler; O=$T/pairs/o2483; F=/home/smarton/chat-run/hf
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
RC=$P/state/runs/4177/land2.rc
mkdir -p $O; cd $R/tmp || exit 2
while [ ! -e $RC ]; do
  if [ ! -e $D/replan.txt ] && [ -e $D/replan.txt.used ]; then
    printf '%s\n' "4141754e7513c97800abee36752edc22191fa561 v1t.L ex4i-10-f8-t-s44" \
      "946933ca6e944922635405365b1a41bc3f8ad6e0 v1t.L ex4i-10-f8-t-s44 alley-10-f8-t-s6" > $D/replan.tmp && mv $D/replan.tmp $D/replan.txt
  fi
  sleep 20
done
rm -f $D/replan.txt
echo "[a187] $(date '+%F %T') land2.rc is there ($(cat $RC))"; tail -4 $D/land2.results
method() { out=$1; shift; for c in "$@"; do [ -e "$c" ] || { echo "[a187] no $c: $out not made"; return; }; done
  $CPU $PY -I /home/smarton/chat-run/method.py $R/frames/ex4-first.png $O/$out.json "$@" > $O/$out.txt 2>&1; echo "[a187] $out rc=$?"; cat $O/$out.txt; }
face() { [ -e "$1" ] || { echo "[a187] no $1: no crop"; return; }
  $CPU ffmpeg -v error -y -i "$1" -vf "select=between(n\,150\,154),crop=224:256:760:380,scale=iw*3:ih*3:flags=neighbor,tile=5x1" -frames:v 1 $O/$2 && echo "[a187] crop $O/$2"; }
ls -la $T/clips/ | grep "v1t.L-"; ls $R/out/v1t.L/
grep -a "T1125\|commit\|COMMIT" $R/out/v1t.L/run.log | head -8 | cut -c1-300
if [ ! -e $R/out/v1t.L/v1t.L-ex4i-10-f8-t-s44.json ]; then
  echo "[a187] no record of the required clip. First error line and the last 20 lines of the job log:"
  grep -m1 -n -aE "error|Error|FAILED|Traceback|refus" $R/out/v1t.L/run.log | cut -c1-400; tail -20 $R/out/v1t.L/run.log | cut -c1-300
fi
grep -a block0 $R/out/v1t.L/setup.jsonl | tail -1 | cut -c1-1200
$PY -I - <<'PY'
import json, glob, os
import numpy as np
o = "/home/smarton/fasth3/data/t1125/out/"
for p in sorted(glob.glob(o + "v1t.L/v1t.L-*-s*.json")):
    d = json.load(open(p))
    print("[a187] record", d["name"], "job", d["job"], "forward s", [round(x, 2) for x in d["step_s"]], "denoising s", d["sections_s"].get("denoising"), "switches", d["arm_env"], "sparse forwards", d["sparse_forwards"])
a, b = o + "v1t.L/v1t.L-ex4i-10-f8-t-s44.lat.npy", o + "v1t.b/v1t.b-ex4i-10-f8-e-s44.lat.npy"
if os.path.exists(a) and os.path.exists(b):
    x, y = np.load(a).astype(np.float64).ravel(), np.load(b).astype(np.float64).ravel()
    print("[a187] final latent, landing head default path against job 165 (full attention, four off by switch): PCC %.5f, equal %s" % (np.corrcoef(x, y)[0, 1], bool((x == y).all())))
PY
method method-hh8-L $T/clips/v1t.b-ex4i-10-f8-e-s44.mp4 $T/clips/v1t.L-ex4i-10-f8-t-s44.mp4 $F/canary/erosmax8-ex4-i2v-s44.mp4
face $T/clips/v1t.L-alley-10-f8-t-s6.mp4 face-alley8-L-landing-head.png
face $F/canary/erosmax8-alley-s6.mp4 face-alley8-canary-f302.png
echo "[a187] done $(date '+%F %T')"
