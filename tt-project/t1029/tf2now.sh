#!/bin/bash
# t1029, run 3824 (09:40 PST 11-30, coordinator's update of 09:33 PST): the reference forward 2 from the device's own
# input, started now beside go1029n.sh's step D instead of after it. These are go1029n.sh's own step-E commands for
# i=2. While this script's pid is in tf2/exabox.active and tf2.json is missing, the driver waits at forward 2 and
# does not run it a second time; if this script dies, the driver continues from tf2/blk_tf2.pt.
# The reference's pid is in <run>/tf2now.pid while it runs.
set -o pipefail
i=2
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1029; T=$P/t1029
O=$D/out/4dd5215c522c-dump; PR=$D/src/diffusers-pr14355; TREE=$D/tree-4dd5215c522c; CKPT=/home/sulphur/models/v1/v1t.safetensors
X=$D/tf4; Y=$D/tf$i; DRVPID=$P/state/runs/3794/ref1029.pid; PIDF=${TTP_RUN_DIR:-$D/tmp}/tf2now.pid
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
C="--pr $PR --tree $TREE"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "[tf2now] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
tell() {  # key, text
  ttp note "$2" > /dev/null 2>&1; local rc=$?
  echo "$(now) rc=$rc $2" >> $X/notes.sent
  ttp progress report result --key "t1029-$1" "$2" > /dev/null 2>&1 || true
}
drv2() { [ -s $DRVPID ] && tr '\0' ' ' < /proc/$(cat $DRVPID)/cmdline 2>/dev/null | grep -q -- "--from-step $i "; }
mkdir -p $Y $D/tmp; cd $T || exit 10
[ -s $Y/tf$i.json ] && { say "tf$i.json is there"; exit 0; }
drv2 && { say "the driver runs forward $i itself"; exit 0; }
[ -s $Y/exabox.active ] && kill -0 "$(cat $Y/exabox.active)" 2>/dev/null && { say "pid $(cat $Y/exabox.active) holds forward $i"; exit 0; }
echo $$ > $Y/exabox.active
trap 'rm -f $Y/exabox.active $PIDF' EXIT
sleep 5
drv2 && { say "the driver started forward $i in the same seconds: left to it"; exit 0; }
say "forward $i from the device input: nice $(nice), cores $(taskset -cp $$ | sed 's/.*: //')"
if [ ! -s $Y/tf$i.pt ]; then
  [ -s $Y/in$i.pt ] || python cmp1029.py tfin --dump $O --tag dev4a --step $i --out $Y/in$i.pt --embeds $Y/emb_dev.pt || { say "tfin $i failed"; exit 12; }
  python -u ref1029.py run $C --ckpt $CKPT --embeds $Y/emb_dev.pt --seed 6 --frames 107 --from-step $i --state $Y/in$i.pt \
    --only-step --out $Y & p=$!
  echo $p > $PIDF; wait $p; rc=$?; rm -f $PIDF
  [ -s $Y/tf$i.pt ] || { say "reference forward $i from the device input failed (rc $rc)"; exit 13; }
fi
python cmp1029.py tf --dump $O --tag dev4a --step $i --tf $Y/tf$i.pt --out $Y/tf$i.tmp > /dev/null && mv $Y/tf$i.tmp $Y/tf$i.json
[ -s $Y/tf$i.json ] || { say "the compare of forward $i failed"; exit 14; }
tell tf$i "result: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['line'])" $Y/tf$i.json) ($(now); 4 s clip; $Y/tf$i.json)"
say "done: $(python -c "import json,sys; print(json.load(open(sys.argv[1]))['line'])" $Y/tf$i.json)"
