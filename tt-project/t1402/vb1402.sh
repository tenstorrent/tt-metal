#!/bin/bash
# vb1402.sh (task 1402): VBench dynamic_degree and motion_smoothness on scene A's 6 clips of the two rule arms, on
# the as-served export (the export the rule reads). Four lists of 3 clips (one an arm and dimension), each through
# harness/bin/fasth3-score --exabox --list (one Slurm job of at most 30 minutes a list; the driver falls back to
# blx04's 4 places while exabox is not usable). Then the rows file, the note and vb-A.done. Safe to run again:
# clips already scored are skipped by the driver, and the note is posted once.
set -u
cd /home/smarton/fasth3/tt-metal || exit 1
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
R=${T1402_R:-/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/scene2}
mkdir -p "$R/vb" "$R/log"
log() { echo "[vb1402 $(TZ=America/Los_Angeles date +%T)] $*"; }

pids=()
for d in dd:dynamic_degree ms:motion_smoothness; do
    for a in served:mys-ex6-10-text recipe:lxf-ex6-10-r4tree; do
        k=${a%%:*}-${d%%:*}; L=$R/vb/list-A-$k.txt; : > "$L.tmp"
        for s in 42 43 44; do
            n=${a##*:}-s$s-asserved; c=$R/clips/$n.mp4
            [ -s "$c" ] && echo "$c $n ${d##*:} $R/vb/$n.${d%%:*}.log" >> "$L.tmp"
        done
        mv "$L.tmp" "$L"
        [ -s "$L" ] || { log "no clips for list $k"; continue; }
        "$T/harness/bin/fasth3-score" --exabox --list "$L" > "$R/vb/score-A-$k.log" 2>&1 &
        pids+=("$!:$k")
        log "$k: scoring call started (pid $!)"
        for _ in $(seq 48); do grep -q -E 'exabox job=|left for blx04|adopting' "$R/vb/score-A-$k.log" && break; sleep 5; done
        log "$k: $(grep -m1 -E 'exabox job=|left for blx04|adopting' "$R/vb/score-A-$k.log" | cut -c1-200)"
    done
done
rcs=
for p in "${pids[@]}"; do
    wait "${p%%:*}"; r=$?
    log "${p##*:}: scoring call ended rc=$r"
    rcs="$rcs ${p##*:}=$r"
done

"$PY" -I -B - "$R" > "$R/ROWS-A-vbench.txt.tmp" <<'EOF'
import json, os, sys
R = sys.argv[1]
arms = [("served", "mys-ex6-10-text"), ("recipe", "lxf-ex6-10-r4tree")]
dims = [("dd", "dynamic_degree"), ("ms", "motion_smoothness")]
def score(n, k, dim):
    p = "%s/vb/%s.%s.log" % (R, n, k)
    if not os.path.exists(p):
        return None
    for line in open(p, errors="replace"):
        if line.startswith("VB "):
            try:
                return float(json.loads(line[3:]).get(dim))
            except Exception:
                return None
    return None
print("ROWS mystic-scene2-vbench (task 1402): VBench on scene A (ex6, woman and yak, prompted camera orbit), 10 s, 1344x768")
print("export: as served (serving's steps on the lossless frames, x264 veryfast crf 17). Both arms on tree 4357e651603e.")
print("served = Mystic v1tm025, 8 small + 3 full LCM, text-only; recipe = v1nm025 + LightX2V v1.3 at 1.0, 4 small + 3 full LCM, tree request")
print("These rows decide nothing in RULE-SCENE2.txt.")
print("%-8s %-18s %8s %8s %8s %8s" % ("arm", "dimension", "s42", "s43", "s44", "mean"))
out = {}
for arm, base in arms:
    for k, dim in dims:
        v = [score("%s-s%d-asserved" % (base, s), k, dim) for s in (42, 43, 44)]
        got = [x for x in v if x is not None]
        m = sum(got) / len(got) if got else None
        out["%s_%s" % (arm, k)] = {"seeds": v, "mean": m, "n": len(got)}
        f = lambda x: "%8.4f" % x if x is not None else "%8s" % "none"
        print("%-8s %-18s %s %s %s %s" % (arm, dim, f(v[0]), f(v[1]), f(v[2]), f(m)))
json.dump(out, open(R + "/vbench-A.json", "w"))
EOF
mv "$R/ROWS-A-vbench.txt.tmp" "$R/ROWS-A-vbench.txt"
n=$(grep -a -l '^VB ' "$R"/vb/*-ex6-10-*-asserved.*.log 2>/dev/null | wc -l)
if [ "$n" -eq 12 ] && [ ! -e "$R/vbench-A.posted" ]; then
    ttp note "ROWS mystic-scene2-vbench (task #1402), scene A, as served, 3 seeds: $(tail -n 4 "$R/ROWS-A-vbench.txt" | awk '{printf "%s %s: %s / %s / %s, mean %s; ", $1, $2, $3, $4, $5, $6}') These rows decide nothing in the rule. File: $R/ROWS-A-vbench.txt" && touch "$R/vbench-A.posted"
fi
echo "$(TZ=America/Los_Angeles date '+%H:%M PST')$rcs scores $n of 12" > "$R/vb-A.done"
log "done: $(cat "$R/vb-A.done")"
