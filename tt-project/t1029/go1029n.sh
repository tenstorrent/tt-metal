#!/bin/bash
# t1029, run 3794 (05:30 PST 11-30): go1029.sh from the block-40 checkpoint of the free-running forward 3 on, with the
# reference at this shell's own nice value. go1029.sh wrapped it in `nice -n 10` on top of the daemon's nice 10, so it
# ran at 19 behind every other task's nice-10 work (coordinator's update of 04:55 PST: restart at the next block
# checkpoint, 16 threads, cores 16-31 and 48-63 = the daemon's affinity, pid on record).
#   0. wait for the block-40 rewrite of ref4/blk_f3.pt, stop the old driver (go1029r of run 3758, this task's own)
#   C-F as go1029.sh (A and B are done), F before E; E waits for the exabox chain (xb1029.sh) where one runs.
# The running reference's pid is in state/runs/3794/ref1029.pid: `ttp detach --stop-pids` ends it; a forward that arrives from exabox
# meanwhile is taken as it is. Every step skips what exists, so a rerun continues.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; T=$P/t1029
O=$D/out/4dd5215c522c-dump; PR=$D/src/diffusers-pr14355; TREE=$D/tree-4dd5215c522c; CKPT=/home/sulphur/models/v1/v1t.safetensors
X=$D/tf4; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; S=/home/smarton/chat-run/shimmer.py
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
C="--pr $PR --tree $TREE"; BOX=610,320,320,240; HEAD=700,385,140,105; FR=10,30,50,70,100
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "[go1029] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
tell() {  # key, text
  ttp note "$2" > /dev/null 2>&1; local rc=$?
  echo "$(now) rc=$rc $2" >> $X/notes.sent
  ttp progress report result --key "t1029-$1" "$2" > /dev/null 2>&1 || true
}
early() { python cmp1029.py early --dump $O --ref4 $D/ref4 --embeds $D/embeds_torch.pt --out "$1" > /dev/null; }
pair() {  # left frames, left label, crop mp4, strip png
  [ -s "$1" ] || { say "no clip $1"; return 0; }
  [ -s "$3" ] || { $CPU $PY deliver1029.py crop --a "$1" --dump $O --tag dev4a --crop $BOX --left "$2" --out "$3.part.mp4" && mv "$3.part.mp4" "$3"; }
  [ -s "$4" ] || $CPU $PY deliver1029.py strip --a "$1" --b $O/dev4a.yuv.npy --firsts 0,0 --frames $FR --crop $HEAD --zoom 3 \
    --labels "$2,device" --out "$4"
}
shim() {  # out file, clips: one JSON line a clip
  local out=$1 c; shift
  for c in "$@"; do
    [ -s "$c" ] || { say "no clip $c"; continue; }
    grep -qs "\"$(basename $c)\"" $out && continue
    $CPU $PY $S "$c" 2> $out.err | tail -1 | sed "s|^{|{\"clip\": \"$(basename $c)\", |" >> $out
  done
  say "$out: $(wc -l < $out 2>/dev/null) lines"
}
sameenc() {  # the device's frames before export through the reference clip's encode (libx264 crf 18) -> $1
  [ -s "$1" ] || { $CPU $PY -c "
import sys; sys.path.insert(0, '$T')
from pathlib import Path
import deliver1029 as d
_, dr = d.load_clip(Path('$O/dev4a.yuv.npy'))
d.encode(dr, Path('$1.part.mp4'), 24)" && mv "$1.part.mp4" "$1"; }
}
mkdir -p $X $D/ref4 $D/dec4 $D/tmp; cd $T || exit 10

PIDF=$P/state/runs/3794/ref1029.pid; OLDRC=$P/state/runs/3758/go1029r.rc; OLDPG=842522; OLDREF=3093600; B=$D/ref4/blk_f3.pt; M0=1796042878
ref() {  # ref1029.py at this shell's nice value, its pid in $PIDF while it runs
  python -u ref1029.py "$@" & local p=$!
  echo $p > $PIDF; wait $p; local rc=$?; rm -f $PIDF; return $rc
}
oldref() { grep -qs ref1029.py /proc/$OLDREF/cmdline; }
# 0. the takeover at the block-40 checkpoint (M0: the block-30 file's mtime)
if oldref; then
  say "waiting for the block-40 checkpoint of forward 3 (nice here: $(nice))"
  while oldref && [ ! -s $D/ref4/fwd3.pt ] && [ "$(stat -c %Y $B 2>/dev/null)" = "$M0" ]; do sleep 3; done
  say "checkpoint $(stat -c %y $B 2>/dev/null | cut -c1-19) UTC; old log: $(tail -1 $P/state/runs/3758/go1029r.log)"
  ttp detach --stop $OLDRC --why "t1029: restarted from the block-40 checkpoint without the nice 19 wrapper (go1029n.sh)" \
    > $D/takeover.log 2>&1 || ttp detach --stop go1029r --why "t1029: restarted from the block-40 checkpoint without the nice 19 wrapper (go1029n.sh)" \
    >> $D/takeover.log 2>&1; say "ttp detach --stop rc $?: $(tail -1 $D/takeover.log)"
  for n in $(seq 30); do oldref || break; sleep 1; done
  if oldref && [ "$(ps -o pgid= -p $OLDREF | tr -d ' ')" = "$OLDPG" ]; then
    say "old reference still alive: ending its process group $OLDPG"; kill -TERM -- -$OLDPG
    for n in $(seq 30); do oldref || break; sleep 1; done
    oldref && kill -KILL -- -$OLDPG
  fi
  oldref && { say "the old reference could not be stopped"; exit 11; }
  say "old driver stopped; restarting from the checkpoint at nice $(nice)"
fi

# A. forward 4 from the device's own input
[ -s $X/crops.ready ] || { TF_ONLY=1 bash tf1029.sh 4 dev4a; say "tf1029.sh ended rc $?"; }

# B. its crops and shimmer
if [ -s $X/ref.rgb.npy ] && [ ! -s $X/crops.ready ]; then
  pair $X/ref.rgb.npy "torch forward 4 from device input" $X/deliver/face-crop-2x-4s-fwd4.mp4 $X/deliver/face-strip-fwd4.png
  sameenc $D/device-sameenc.mp4
  shim $X/shimmer.jsonl $X/deliver/reference-fwd4-4s-fwd4.mp4 $D/device-sameenc.mp4 $O/dev4a.mp4
fi
[ -s $X/crops.ready ] || date > $X/crops.ready

# C. the free-running reference, one forward a process (it resumes after the last fwd<i>.pt)
for i in 2 3 4; do
  if [ ! -s $D/ref4/fwd$i.pt ]; then
    say "free-running reference forward $i starts"
    ref run $C --ckpt $CKPT --embeds $D/embeds_torch.pt --seed 6 --frames 107 --only-step --out $D/ref4
    rc=$?; [ -s $D/ref4/fwd$i.pt ] || { say "reference forward $i failed rc $rc"; exit 12; }
    say "free-running reference forward $i is there (local rc $rc)"
  fi
  if [ ! -s $X/fwd$i.line ]; then
    early $X/early_f$i.json && python cmp1029.py line --a $X/early_f$i.json --step $i > $X/fwd$i.tmp && mv $X/fwd$i.tmp $X/fwd$i.line
    [ -s $X/fwd$i.line ] && tell fwd$i "result: $(cat $X/fwd$i.line) (4 s clip, same noise, free-running reference, $(now); $X/early_f$i.json)" \
      || say "forward $i comparison failed"
  fi
done
[ -s $D/ref4/ref.rgb.npy ] || python -u ref1029.py decode $C --rows-file $D/ref4/fwd4.pt --frames 107 --out $D/ref4 \
  || { say "reference decode failed"; exit 13; }

# D. the clips of the free-running reference beside the device's
early $O/early.json || say "early.json failed"
if [ ! -s $D/deliver4.json ]; then
  python deliver1029.py clips --ref $D/ref4 --dump $O --tag dev4a --out $D/deliver4 --main > $D/deliver4.tmp 2> $D/deliver4.err \
    && mv $D/deliver4.tmp $D/deliver4.json || { say "clips failed: $(tail -2 $D/deliver4.err)"; FAIL=1; }
fi
echo "$(date) fail=${FAIL:-0}" > $D/parity4.ready
pair $D/ref4/ref.rgb.npy "torch reference (fp32)" $D/deliver4/face-crop-2x-4s.mp4 $D/deliver4/face-strip.png
sameenc $D/device-sameenc.mp4
shim $D/deliver4/shimmer.jsonl $D/deliver4/reference-4s.mp4 $D/device-sameenc.mp4 $O/dev4a.mp4
date > $D/deliver4/crops.ready
tell clips "t1029: the free-running torch reference clip (4 s) is decoded and set beside the device clip at $(now): $D/deliver4/ ($(cut -c1-200 $D/deliver4.json 2>/dev/null)); the yes or no follows from the next run"

# F. the torch VAE on the device's own 4 s latents
[ -s $D/dec4/dev4a_final.pt ] || python cmp1029.py rows --dump $O --tag dev4a --out $D/dec4/dev4a_final.pt
[ -s $D/dec4/dev4a_torch.rgb.npy ] || python -u ref1029.py decode $C --rows-file $D/dec4/dev4a_final.pt --frames 107 \
  --no-audio --out $D/dec4 --name dev4a_torch || say "dec4 decode failed"
if [ -s $D/dec4/dev4a_torch.rgb.npy ]; then
  [ -s $D/dec4/frames_torch_vs_device.json ] || python cmp1029.py frames --a $D/dec4/dev4a_torch.rgb.npy --a-first 0 --b $O/dev4a.yuv.npy \
    --csv $D/dec4/psnr_torchdecode_vs_device.csv --from 0 --to 107 > $D/dec4/frames_torch_vs_device.json
  [ -s $D/dec4/face-strip-vae.png ] || $CPU $PY deliver1029.py strip --a $D/dec4/dev4a_torch.rgb.npy --b $O/dev4a.yuv.npy --firsts 0,0 \
    --frames $FR --crop $HEAD --zoom 3 --labels "torch VAE on device latents,device" --out $D/dec4/face-strip-vae.png
fi
# E (after F). a free-running forward 2 or 3 that did not match gets the reference's forward from the device's own input
for i in 2 3; do
  grep -qs "sigma [0-9.]*) matches" $X/fwd$i.line && continue
  Y=$D/tf$i; mkdir -p $Y
  # exabox (xb1029.sh) makes tf$i.pt and tf$i.json while its marker names a live chain: wait for it, then fill in
  while [ ! -s $Y/tf$i.json ] && [ -s $Y/exabox.active ] && kill -0 "$(cat $Y/exabox.active)" 2>/dev/null; do sleep 60; done
  if [ ! -s $Y/tf$i.pt ]; then
    [ -s $Y/in$i.pt ] || python cmp1029.py tfin --dump $O --tag dev4a --step $i --out $Y/in$i.pt --embeds $Y/emb_dev.pt || { say "tfin $i failed"; continue; }
    ref run $C --ckpt $CKPT --embeds $Y/emb_dev.pt --seed 6 --frames 107 --from-step $i --state $Y/in$i.pt \
      --only-step --out $Y
    [ -s $Y/tf$i.pt ] || { say "reference forward $i from the device input failed"; continue; }
  fi
  if [ ! -s $Y/tf$i.json ]; then
    python cmp1029.py tf --dump $O --tag dev4a --step $i --tf $Y/tf$i.pt --out $Y/tf$i.tmp > /dev/null && mv $Y/tf$i.tmp $Y/tf$i.json
    [ -s $Y/tf$i.json ] && tell tf$i "result: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['line'])" $Y/tf$i.json) ($(now); 4 s clip; $Y/tf$i.json)"
  fi
done
date > $D/tf23.ready

say "done"; exit ${FAIL:-0}
