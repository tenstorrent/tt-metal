#!/bin/bash
# eros1203b.sh: model-free. Takes over from eros1203.sh (stopped about 00:45 PST 12-03 with its leaf job 372 left in
# blx04's line; chain_job adopts it). Same h3-10eros arm, but the chain job (label erd) is queued at once, behind the leaf
# job (label erb), not after the leaf job ends: the broker is first in, first out, so the leaf exists when the chain job
# starts unless the leaf needed a second job. Then the chain job ends in seconds on its input check (exit 3) and the
# chain is run once more after the leaf.
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1203; R=/home/smarton/fasth3/data/t1203
V=/home/smarton/fasth3/private/lightx2v-served; X=$V/chain4; export PATH=$P/harness/bin:$PATH
T=ex4s-n243-f4-e-s44; PLAN=$T-k1,$T-k2,$T-k3,$T-k4
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
kept() { ls $R/out/$1/$1-$T-k*.json 2>/dev/null | grep -c . || true; }
built() { [ -e $R/out/erb/leaf-built ]; }
export T1203_RUN=run1203e.sh T1203_CAP=10 T1203_TREE="ltx-rt commit (h3-10eros arm)"
if ! built; then bash $D/chain1203.sh erb erb $T-k1 - 3 & fi
sleep 20
T1203_PRELEAF=1 bash $D/chain1203.sh er erd $PLAN - 4 &
wait
if ! built; then echo "leaf not built: $(tail -2 $D/erb.results 2>/dev/null)"; touch $D/eros1203.done; exit 1; fi
if [ "$(kept erd)" -lt 4 ]; then bash $D/chain1203.sh er erd $PLAN - 4; fi
if [ "$(kept erd)" -ge 4 ]; then
  O=$R/out/erd/erd-$T
  if fasth3-cpu bash $D/export1203.sh $X/er-chain4.mp4 $O-k1.yuv $O-k2.yuv $O-k3.yuv $O-k4.yuv > $D/export-er.log 2>&1; then
    touch $D/notified.er
    ttp notify --severity normal "task #1203 at $(now): the h3-10eros chain exists, 4 first+last-frame clips of 10 s, each from the previous clip's last frame (same pictures, seeds and chain as the LightX2V one). Playable: $X/er-chain4.mp4 (lossless frames under $R/out/erd). Joins not read yet."
  fi
fi
touch $D/eros1203.done
