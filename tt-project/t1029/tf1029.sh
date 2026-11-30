#!/bin/bash
# t1029: the cheaper exact reference of the 21:50 PST update (item 4). The reference's forward K (default 4: it takes
# sigma 0.8 to 0, so it decides the picture) is run from the device's own input of that forward (the state after
# forward K-1 and the device's prompt embeddings, from blx04 job 548's dump), so the device's forward K is judged
# alone, hours before the free-running reference reaches it. The CPU holds one forward at a time (16 cores: a second
# 16-thread run beside the first halves both), so the free-running reference (refchain.sh, a job of run 3732) is
# paused (SIGSTOP of its python, by pid) once its forward 1 is written, and continued (SIGCONT) when the forward and
# its decode end, whatever the outcome (trap).
#   1. waits for ref4/fwd1.pt; comparison -> $X/early_f1.json; note "result: parity forward 1 ..." ($X/fwd1.line)
#   2. pauses the reference; the device's input of forward K -> $X/inK.pt, $X/emb_dev.pt
#   3. reference forward K from it -> $X/tfK.pt; judged by the thresholds of NOTES.md -> $X/tfK.json; note
#   4. torch VAE decode of the result -> $X/ref.rgb.npy, ref.audio.npy; the reference continues
#   5. that clip beside the device's -> $X/deliver; then $X/ready
#   6. follows the free-running reference: a note with each of its forwards 2-4 ($X/fwdN.line)
# Every step skips what exists, so a rerun continues.
set -o pipefail
K=${1:-4}; TAG=${2:-dev4a}
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; T=$P/t1029
O=$D/out/4dd5215c522c-dump; PR=$D/src/diffusers-pr14355; TREE=$D/tree-4dd5215c522c; CKPT=/home/sulphur/models/v1/v1t.safetensors
X=$D/tf$K; REFRC=$P/state/runs/3732/ref1029.rc; REFLOG=$P/state/runs/3732/ref1029.log
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
C="--pr $PR --tree $TREE"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "[tf1029] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
tell() {  # key, text: a note humans read live; the progress record when the note is refused
  ttp note "$2" > /dev/null 2>&1; local rc=$?
  echo "$(now) rc=$rc $2" >> $X/notes.sent
  ttp progress report result --key "t1029-$1" "$2" > /dev/null 2>&1 || true
}
early() { nice -n 10 python cmp1029.py early --dump $O --ref4 $D/ref4 --embeds $D/embeds_torch.pt --out "$1" > /dev/null; }
waitfile() {  # file, tries of 30 s -> 1 when it is not there (time out, or the reference chain ended without it)
  local n=0
  until [ -s "$1" ]; do
    n=$((n + 1)); [ $n -le $2 ] || return 1
    if [ -e $REFRC ]; then sleep 5; [ -s "$1" ] && break; return 1; fi
    sleep 30
  done
  sleep 20
}
refpid() {  # the pid of the free-running reference's python (a child of refchain.sh), nothing when it is not running
  local sh p
  sh=$(cat $X/refchain.pid 2>/dev/null) || return 0  # the pid of refchain.sh, written when this job is started
  tr '\0' ' ' < /proc/$sh/cmdline 2>/dev/null | grep -q refchain.sh || return 0
  for p in $(ps -o pid= --ppid $sh); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q 'ref1029.py run ' && { echo $p; return 0; }
  done
}
PAUSED=
resume() {
  [ -n "$PAUSED" ] || return 0
  kill -CONT $PAUSED 2>/dev/null && say "reference $PAUSED continued"
  PAUSED=; rm -f $X/paused.pid
}
trap 'resume' EXIT
trap 'resume; exit 143' TERM INT
mkdir -p $X; cd $T || exit 10
[ -s $O/$TAG.pt ] || { say "no dump $O/$TAG.pt"; exit 20; }

# 1. forward 1 of the free-running reference
if [ ! -s $X/fwd1.line ]; then
  if waitfile $D/ref4/fwd1.pt 240; then
    early $X/early_f1.json && python cmp1029.py line --a $X/early_f1.json --step 1 > $X/fwd1.tmp && mv $X/fwd1.tmp $X/fwd1.line
    [ -s $X/fwd1.line ] && tell fwd1 "result: $(cat $X/fwd1.line) (4 s clip, same noise, free-running reference, $(now); thresholds in t1029/NOTES.md; $X/early_f1.json)" \
      || say "forward 1 comparison failed"
  else
    say "no reference forward 1"
  fi
fi

# 2-4. the reference's forward K from the device's own input, alone on the cores
if [ ! -s $X/tf$K.pt ] || [ ! -s $X/ref.rgb.npy ]; then
  p=$(refpid)
  if [ -n "$p" ]; then
    kill -STOP $p && { PAUSED=$p; echo $p > $X/paused.pid; say "reference $p paused (forward $(grep -c 'block 50/50' $REFLOG) of it done)"; }
  else
    say "no running reference to pause"
  fi
fi
if [ ! -s $X/tf$K.pt ]; then
  python cmp1029.py tfin --dump $O --tag $TAG --step $K --out $X/in$K.pt --embeds $X/emb_dev.pt || { say "tfin failed"; exit 21; }
  if [ -s $X/blk_tf$K.pt ]; then
    [ -e $X/resume.told ] || tell tf$K-resume "t1029: reference forward $K from the device's own input continues $(now) from its last block checkpoint (the host rebooted at 23:48 PST 11-29)"
    date > $X/resume.told
  else
    tell tf$K-start "t1029: reference forward $K alone from the device's own input started $(now) (about 76 min on 16 cores); the free-running reference is paused meanwhile and continues after it"
  fi
  nice -n 10 python -u ref1029.py run $C --ckpt $CKPT --embeds $X/emb_dev.pt --seed 6 --frames 107 --from-step $K --state $X/in$K.pt \
    --only-step --out $X || { say "reference forward $K failed"; exit 22; }
fi
if [ ! -s $X/tf$K.json ]; then
  python cmp1029.py tf --dump $O --tag $TAG --step $K --tf $X/tf$K.pt --out $X/tf$K.tmp > /dev/null && mv $X/tf$K.tmp $X/tf$K.json
  [ -s $X/tf$K.json ] && tell tf$K "result: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['line'])" $X/tf$K.json) ($(now); 4 s clip; $X/tf$K.json)" \
    || say "forward $K comparison failed"
fi
if [ ! -s $X/ref.rgb.npy ]; then
  nice -n 10 python -u ref1029.py decode $C --rows-file $X/tf$K.pt --frames 107 --threads 16 --out $X --name ref || say "decode failed"
fi
resume

# 5. the clip of it beside the device's
if [ -s $X/ref.rgb.npy ] && [ ! -s $X/deliver.json ]; then
  nice -n 10 python deliver1029.py clips --ref $X --dump $O --tag $TAG --out $X/deliver --suffix 4s-fwd$K \
    --left "torch fp32 forward $K from device input" --left-file reference-fwd$K > $X/deliver.tmp 2> $X/deliver.err \
    && mv $X/deliver.tmp $X/deliver.json || say "clips failed: $(tail -2 $X/deliver.err)"
fi
date > $X/ready
say "forward $K part done"

[ -n "$TF_ONLY" ] && exit 0  # go1029.sh runs the free-running reference itself (after the reboot of 23:48 PST 11-29)

# 6. the free-running reference's later forwards
for i in 2 3 4; do
  [ -s $X/fwd$i.line ] && continue
  waitfile $D/ref4/fwd$i.pt 400 || { say "reference forward $i missing"; break; }
  early $X/early_f$i.json && python cmp1029.py line --a $X/early_f$i.json --step $i > $X/fwd$i.tmp && mv $X/fwd$i.tmp $X/fwd$i.line
  [ -s $X/fwd$i.line ] && tell fwd$i "result: $(cat $X/fwd$i.line) (4 s clip, same noise, free-running reference, $(now); $X/early_f$i.json)" \
    || say "forward $i comparison failed"
done
say "done"
