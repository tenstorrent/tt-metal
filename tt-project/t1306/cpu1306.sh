#!/bin/bash
# cpu1306.sh: task #1306's CPU step. One more forward 1 of the authors' code (fp32) on the 158-frame LightX2V reference
# clip (ex4, both pictures as references, 1344x768, seed 44), the way task #1296 ran it (ref1296.sh: fasth3-cpu, nice 19,
# CPUs 16-23, 8 threads, python -I), keeping the embeddings entering block 0 and the output of each of the 50 blocks.
# It waits for task #1296's own run (auto1296) to end first and never touches it. Writes only under
# /home/smarton/fasth3/data/t1306/cpu and the table under /home/smarton/fasth3/private/lx-ref-dark/blocks. Holds no device.
# Launch: ttp detach cpu1306 --idle-ok "waits on auto1296" -- bash tt-project/t1306/cpu1306.sh
# Exit: 0 forward 1 kept and read; 75 not enough free host memory (nothing lost: start it again); other: see the log.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=$ROOT/tt-project/t1306
V=/home/smarton/fasth3/data/t1124/venv-ref
REF=/home/smarton/fasth3/data/t1296/ref/ex4-158-s44        # task #1296's run: read only
O=/home/smarton/fasth3/data/t1306/cpu
DEV=/home/smarton/fasth3/data/t1306/blocks/dev
PRIV=/home/smarton/fasth3/private/lx-ref-dark/blocks
PIN=/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44.st-
AUTO=$ROOT/tt-project/state/runs/4710/auto1296.rc
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$O" && cd "$O" || exit 2
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
note() { ( cd "$ROOT" && ttp note "$1" ) >> "$O/notes.log" 2>&1 || true; }

# 1. wait for auto1296 (rc 1 while it runs); read only
n=0
while ! ( cd "$ROOT" && ttp detach --check "$AUTO" ) > /dev/null 2>&1; do
  [ $((n % 30)) = 0 ] && echo "$(now) auto1296 still runs: $(head -c 160 "$REF/status.txt" 2>/dev/null | tr '\n' ' ')"
  n=$((n + 1)); sleep 60
done
echo "$(now) auto1296 ended: $(head -c 200 "$AUTO" 2>/dev/null | tr '\n' ' ')"

# 2. forward 1 with the saves
if [ -e DONE ] && [ -e FORWARD1 ]; then
  echo "$(now) DONE is on disk: $(head -c 200 DONE)"
else
  [ -e text-state.pt ] || ln -s "$REF/text-state.pt" text-state.pt || exit 2
  NEED_GB=220; HEADROOM_GB=${HEADROOM_GB:-80}; FLOOR_GB=${FLOOR_GB:-40}
  F=$(free_gb)
  if [ "$F" -lt $((NEED_GB + HEADROOM_GB)) ]; then
    echo "$(now) free host memory $F GB is under $NEED_GB + $HEADROOM_GB GB: not started"
    note "task #1306 CPU step not started $(now): free host memory $F GB is under $NEED_GB + $HEADROOM_GB GB; nothing lost, the same script starts it again"
    exit 75
  fi
  note "task #1306 CPU step started $(now): forward 1 of the authors' code at 158 frames with the embeddings and the 50 block outputs kept (CPUs 16-23, nice 19, 8 threads, after auto1296's end; free host memory $F GB)"
  "$ROOT/tt-project/harness/bin/fasth3-cpu" env GLIBC_TUNABLES=glibc.malloc.hugetlb=1 "$V/bin/python" -I "$D/ref1306.py" \
    --stage run --out "$O" --num-frames 158 --threads 8 --seed 44 --width 1344 --height 768 \
    --prompt-file /home/smarton/fasth3/data/t1124/ex4-prompt.txt \
    --first /home/smarton/fasth3/data/t1275/frames/ex4-first.png --last /home/smarton/fasth3/data/t1275/frames/ex4-last.png \
    --weights /home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors \
    --device-prefix "$PIN" --stop-after-forward 1 \
    --blocks-dir "$O/blocks" --dev-blocks "$DEV" --reader "$D/read1306.py" >> "$O/stdout-run.log" 2>&1 &
  PID=$!
  echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
  trap 'kill -TERM $PID 2>/dev/null' TERM INT
  while kill -0 $PID 2>/dev/null; do
    sleep 5
    if [ "$(free_gb)" -lt "$FLOOR_GB" ]; then
      echo "$(now) free host memory under $FLOOR_GB GB: stopping my own process $PID"
      kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
      note "task #1306 CPU step stopped $(now): free host memory fell under $FLOOR_GB GB; the block outputs kept so far stay on disk"
      exit 75
    fi
  done
  wait $PID; rc=$?
  trap - TERM INT
  echo "$(now) ref1306.py ended rc=$rc; $(tail -n 2 "$O/stdout-run.log" | cut -c1-300 | tr '\n' ' ')"
  if [ ! -e FORWARD1 ]; then
    note "task #1306 CPU step FAILED $(now): ref1306.py ended rc=$rc before forward 1 was kept: $(tail -n 1 "$O/stdout-run.log" | cut -c1-240)"
    [ $rc != 0 ] || rc=3
    exit $rc
  fi
fi

# 3. the read by RULE-BLOCKS.txt (the real table only with the device's save on disk)
BE=unknown
if [ -s /home/smarton/fasth3/data/t1306/post/post1306.json ]; then
  BE=$("$V/bin/python" -I -c '
import json, sys
b = json.load(open(sys.argv[1])).get("bit_equal") or {}
f = [v.get("forward_1_state_bit_equal") for v in b.values() if isinstance(v, dict)]
print("yes" if f and all(x is True for x in f) else "no" if any(x is False for x in f) else "unknown")' \
    /home/smarton/fasth3/data/t1306/post/post1306.json 2>/dev/null) || BE=unknown
  case $BE in yes|no|unknown) ;; *) BE=unknown ;; esac
fi
if [ -e "$DEV/E.npy" ]; then TABLE=$PRIV/TABLE-BLOCKS.txt; else TABLE=$PRIV/TABLE-CPU-ONLY.txt; fi
"$ROOT/tt-project/harness/bin/fasth3-cpu" "$V/bin/python" -I "$D/read1306.py" --cpu "$O/blocks" --dev "$DEV" --out "$O/read" \
  --state-mine "$O/forward00.pt" --state-ref "$REF/forward00.pt" --bit-equal "$BE" --table "$TABLE" > "$O/read.log" 2>&1
rr=$?
LINE=$(grep -a '^READ1306' "$O/read.log" | tail -n 1 | cut -c1-600)
echo "$(now) read1306.py rc=$rr: $LINE"
STATE=$(grep -a -m1 -i 'state after forward 1' "$TABLE" 2>/dev/null | cut -c1-300)
note "task #1306 CPU step ended $(now): forward 1 of the authors' code at 158 frames kept with $(ls "$O/blocks" 2>/dev/null | grep -c '^B[0-9][0-9]\.npy$') of 50 block outputs; ${LINE:-the reader printed no verdict line (rc $rr)}; ${STATE:-no state line}"
exit $rr
