#!/bin/bash
# first1638.sh (task 1638): model-free tail of the replay. Once the replay pipeline's rc file exists and reads 0, build the
# side-by-side table (fp32 arm beside the base arm of task 1623) in the data folder and send the FIRST note.
# first1638.sh <rc file of the replay pipeline> [dry]     dry = print the note, do not send it
# Launch: ttp detach first1638 --idle-ok "waits on the replay pipeline" -- bash tt-project/t1638/first1638.sh <rc file>
set -u
ROOT=/home/smarton/fasth3/tt-metal; cd "$ROOT" || exit 1
RC=${1:?rc file of the replay pipeline}; L=${L:-/home/smarton/fasth3/data/t1638/ops-out}; Q=/home/smarton/fasth3/data/t1638
END=$(( $(date +%s) + 7500 ))
until [ -e "$RC" ]; do [ "$(date +%s)" -ge "$END" ] && { echo "gave up: no $RC"; exit 3; }; sleep 20; done
rc=$(cat "$RC"); [ "$rc" = 0 ] || { echo "replay pipeline rc $rc: no table, no note"; exit 4; }
python3 tt-project/t1638/mktable1638.py "$L" tt-project/t1623 > "$Q/ops-table-fp32.md" || { echo "table failed"; exit 5; }
line=$(python3 - "$L" tt-project/t1623 <<'EOF'
import json, sys
new, base = sys.argv[1], sys.argv[2]
v = {}
for b in ("00", "24"):
    n = json.load(open(f"{new}/ops-b{b}.json")); o = json.load(open(f"{base}/ops-b{b}.json"))
    fit = n.get("layout_fit"); fit = min(fit.values()) if isinstance(fit, dict) else fit
    v[b] = (n["local_pct"]["d att device"], o["local_pct"]["d att device"], n["local_pct"]["d att bf16"], o["local_pct"]["d att bf16"], fit)
under = all(v[b][0] < 0.5 for b in v)
bad = [b for b in v if v[b][4] is None or v[b][4] > 1.0]
s = ("FIRST: the ring SDPA op's own output error with fp32 accumulation on (forward 0, seed 42, Flash, 107 frames, 1344x768, "
     "every 8th row; blx04 job 462, replay with the authors' code on f201's host CPUs on the device's own inputs): "
     f"block 0 {v['00'][0]:.3f} %, block 24 {v['24'][0]:.3f} %. Base arm of task #1623: {v['00'][1]:.3f} / {v['24'][1]:.3f} %. "
     f"Authors' bf16 on the same inputs: {v['00'][2]:.3f} / {v['24'][2]:.3f} % (on the base arm's inputs {v['00'][3]:.3f} / {v['24'][3]:.3f} %). "
     + ("Under the 0.5 % stop line at both blocks." if under else "Not under the 0.5 % stop line at block " + " and ".join(str(int(b)) for b in v if v[b][0] >= 0.5) + ": by the task's stop condition the kernel route is answered.")
     + " The fp32 arm ran the op with (q, k) chunks 128x512, the model's own 256x512 is refused with fp32. Table and answer follow.")
if bad: s = "FIRST (not yet valid): the q, k layout fit of block " + ", ".join(bad) + " is off (" + ", ".join(f"{v[b][4]}" for b in bad) + " %), the replay needs a look before its numbers count."
print(s)
EOF
) || { echo "note line failed"; exit 5; }
echo "$line" > "$Q/first.txt"; echo "$line"
[ "${2:-}" = dry ] && exit 0
tt-project/harness/bin/ttp note "$line" > "$Q/first.note.out" 2>&1; echo "note rc $?"
