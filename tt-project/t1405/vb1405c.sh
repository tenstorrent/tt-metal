#!/bin/bash
# vb1405c.sh (task 1405, part C): VBench dynamic_degree on the six orbit clips (label c3, case ex6) of the two arms, on the raw
# export (the export RULE-MYSTIC4.txt reads). Two lists of 3 clips (one an arm), each through harness/bin/fasth3-score
# --exabox --list (the driver falls back to blx04's 4 places while exabox is not usable). Then the rows file and vb.done.
# Safe to run again: clips already scored are skipped by the driver.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
R=/home/smarton/fasth3/private/blur-textonly/mystic4
S=/home/smarton/fasth3/data/t1405/out/c3/spot
mkdir -p "$R/vb"
log() { echo "[vb1405c $(TZ=America/Los_Angeles date +%T)] $*"; }

pids=()
for a in picture:m4one text:m4zero; do
    k=${a%%:*}; L=$R/vb/list-$k.txt; : > "$L.tmp"
    for s in 42 43 44; do
        n=c3-ex6-10-${a##*:}-s$s; c=$S/$n.mp4
        [ -s "$c" ] && echo "$c $n dynamic_degree $R/vb/$n.dd.log" >> "$L.tmp"
    done
    mv "$L.tmp" "$L"
    [ -s "$L" ] || { log "no clips for list $k"; continue; }
    "$T/harness/bin/fasth3-score" --exabox --list "$L" > "$R/vb/score-$k.log" 2>&1 &
    pids+=("$!:$k")
    log "$k: scoring call started (pid $!)"
    for _ in $(seq 48); do grep -q -E 'exabox job=|left for blx04|adopting' "$R/vb/score-$k.log" && break; sleep 5; done
    log "$k: $(grep -m1 -E 'exabox job=|left for blx04|adopting' "$R/vb/score-$k.log" | cut -c1-200)"
done
rcs=
for p in "${pids[@]}"; do
    wait "${p%%:*}"; r=$?
    log "${p##*:}: scoring call ended rc=$r"
    rcs="$rcs ${p##*:}=$r"
done

"$PY" -I -B - "$R" > "$R/ROWS-motion.txt.tmp" <<'PYEOF'
import json, os, sys
R = sys.argv[1]
arms = [("picture in prompt (key 1)", "m4one"), ("text alone (key 0)", "m4zero")]
def score(n):
    p = "%s/vb/%s.dd.log" % (R, n)
    if not os.path.exists(p):
        return None
    for line in open(p, errors="replace"):
        if line.startswith("VB "):
            try:
                return float(json.loads(line[3:]).get("dynamic_degree"))
            except Exception:
                return None
    return None
print("ROWS mystic4-motion (task 1405, part C): VBench dynamic_degree on the orbit scene (ex6, woman and yak), 10 s, 1344x768")
print("Mystic v1tm025, one pass of 4 Euler forwards, blx04 job 276 on head f0920c13c067; raw export (x264 veryfast crf 17, mbtree=0)")
print("%-28s %8s %8s %8s %8s" % ("arm", "s42", "s43", "s44", "mean"))
out = {}
for label, arm in arms:
    v = [score("c3-ex6-10-%s-s%d" % (arm, s)) for s in (42, 43, 44)]
    got = [x for x in v if x is not None]
    m = sum(got) / len(got) if got else None
    out[arm] = {"seeds": v, "mean": m, "n": len(got)}
    f = lambda x: "%8.4f" % x if x is not None else "%8s" % "none"
    print("%-28s %s %s %s %s" % (label, f(v[0]), f(v[1]), f(v[2]), f(m)))
a, b = out["m4one"], out["m4zero"]
if a["n"] == 3 and b["n"] == 3:
    d = b["mean"] - a["mean"]
    print("line (f): text alone's 3-seed mean not lower than the picture arm's by more than 0.10: %.4f against %.4f (%+.4f): %s"
          % (b["mean"], a["mean"], d, "holds" if d >= -0.10 else "FAILS"))
    out["f"] = {"diff": d, "holds": d >= -0.10}
else:
    print("line (f): cannot be read: %d + %d of 6 scores" % (a["n"], b["n"]))
json.dump(out, open(R + "/vbench-motion.json", "w"))
PYEOF
mv "$R/ROWS-motion.txt.tmp" "$R/ROWS-motion.txt"
n=$(grep -a -l '^VB ' "$R"/vb/c3-ex6-10-*.dd.log 2>/dev/null | wc -l)
echo "$(TZ=America/Los_Angeles date '+%H:%M PST')$rcs scores $n of 6" > "$R/vb.done"
log "done: $(cat "$R/vb.done")"
