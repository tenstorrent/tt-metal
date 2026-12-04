#!/usr/bin/env bash
# post1284.sh: task #1284. Waits for the clip chain to end, then reads the device clip by RULE-JOIN.txt
# (join1284.py device: lines B1 and B2), posts the 'join:' note with the numbers, and makes the look's sheets and the
# page (look1284.py), so the wake only reads the stills. post.done: 0 read and page made, 3 no clip, 4 latent rows
# differ from job 366's (the float join must be made again first), 5 the read failed, else look1284.py's code.
# Run: ttp detach post1284 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1284/post1284.sh
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1284
D=/home/smarton/fasth3/data/t1284
O=$D/out/lxh
CLIP=$O/lxh-ex4s-n243-f4-a-s44
REF=/home/smarton/fasth3/data/t1205/out/lxh/lxh-ex4s-n243-f4-a-s44
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PAGE=/home/smarton/fasth3/private/flicker-17/join-fix/index.html
rm -f "$T/post.done"
while [ ! -e "$T/clip.done" ]; do sleep 20; done
job=$(sort -u "$T/clip.ran" 2>/dev/null | tail -n 1)
echo "POST: chain rc $(cat "$T/clip.done"), jobs $(sort -u "$T/clip.ran" 2>/dev/null | tr '\n' ' ')"
[ -s "$CLIP.yuv" ] || { echo "POST: no clip kept, no read"; tail -n 20 "$O/run.log" 2>/dev/null | cut -c1-300; echo 3 > "$T/post.done"; exit 0; }
# RULE-JOIN.txt B1: the float join is task 1254's only when this clip's kept latent rows equal job 366's byte for byte
if cmp -s "$CLIP.rows.npy" "$REF.rows.npy"; then
  echo "latent rows of job $job equal job 366's byte for byte: the float join is task 1254's L.cpu" | tee "$T/rows-latents.txt"
else
  echo "latent rows of job $job DIFFER from job 366's: the float join must be made again from this clip's rows" | tee "$T/rows-latents.txt"
  echo 4 > "$T/post.done"; exit 0
fi
cd "$ROOT/tt-project" || exit 1
"$CPU" /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B t1284/join1284.py device "$CLIP.yuv" > "$D/device.log" 2>&1; rc=$?
echo "POST: device read rc $rc"; tail -n 30 "$D/device.log" | cut -c1-300
[ $rc = 0 ] || { echo 5 > "$T/post.done"; exit 0; }
line=$(python3 -I - "$T" "$job" "$PAGE" <<'PY'
import json, sys
t, job, page = sys.argv[1:]
s, d = json.load(open(t + "/rows-saved.json")), json.load(open(t + "/rows-device.json"))
def gap(rows, new, key):
    return " / ".join(f"{rows[new][w][key] - rows['L.cpu'][w][key]:+.3f}" for w in ("leaves", "grid"))
ls, ld = s["lossless"], d["lossless"]
print(f"join: JOIN-S saved decodes against the float join, leaves / grid: phase 3 {gap(ls, 'L.new', 'phase3')}, 17-frame step "
      f"{gap(ls, 'L.new', 'R17')}: {'holds' if s['pass_A'] else 'MISSES'} the 0.07 and 0.05 lines. JOIN-D device clip (blx04 job {job}, "
      f"commit 323246dd7e5e, not pushed), leaves / grid: phase 3 {gap(ld, 'D.new', 'phase3')}, 17-frame step {gap(ld, 'D.new', 'R17')}: "
      f"{'holds' if d['pass_B'] else 'MISSES'} the lines; job 366 before the fix read {gap(ld, 'L.dev', 'phase3')}. "
      f"Page (stills not read yet): {page}")
PY
)
echo "$line"
"$ROOT/tt-project/harness/bin/ttp" note "$line" 2>&1 | tail -n 2 || true
"$CPU" "$ROOT/python_env/bin/python" -I -B t1284/look1284.py "$CLIP.yuv" 243 "$job" > "$D/look.log" 2>&1; rc=$?
echo "POST: look rc $rc"; tail -n 20 "$D/look.log" | cut -c1-300
echo $rc > "$T/post.done"
