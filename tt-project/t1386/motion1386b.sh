#!/bin/bash
# Task #1392 (in task #1386's folder): the motion rows of step 1b (Mystic 0.25 on the full ErosMax file + LightX2V,
# blx04 job 175). Reads the six dynamic_degree logs fasth3-score wrote (dd1386b of run 4998), refreshes step 1b's
# TABLE.txt and posts ROWS mystic-fullfile-motion once (at most 900 characters). CPU only; starts no scoring.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1386
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
R=/home/smarton/fasth3/private/blur-textonly/mystic-fullfile
mkdir -p "$R/log"
"$PY" -I "$D/table1386b.py" > "$R/TABLE.txt.tmp" 2>> "$R/log/table.err" && mv "$R/TABLE.txt.tmp" "$R/TABLE.txt" || echo "table not refreshed"
"$PY" -I - "$R/vb" "$D/rows-note-motion-1b.txt" <<'EOF' || exit 1
import pathlib, re, sys
vb, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
v = {}
for arm in ("tree", "text"):
    for s in (42, 43, 44):
        m = re.findall(r'"dynamic_degree":\s*\[?\s*(true|false|[\d.]+)', (vb / ("lxf-ex4s-10-f4-2p-%s-s%d.dd.log" % (arm, s))).read_text())
        if not m:
            sys.exit("no score yet: %s s%d" % (arm, s))
        v[arm, s] = {"true": 1.0, "false": 0.0}.get(m[-1]) if m[-1] in ("true", "false") else float(m[-1])
row = lambda a: " / ".join("%.2f" % v[a, s] for s in (42, 43, 44))
mean = lambda a: sum(v[a, s] for s in (42, 43, 44)) / 3
floor = all(x == 0.0 for x in v.values())
ok = mean("text") >= mean("tree") - 0.10 - 1e-9
t = ("ROWS mystic-fullfile-motion (task #1392; step 1b of task #1386: Mystic 0.25 on the full ErosMax file + LightX2V, 4 small + 3 full LCM, "
     "hedgehog ex4, 10 s 1344x768, blx04 job 175, seeds 42 / 43 / 44). VBench dynamic_degree: tree request %s, mean %.2f; text-only %s, mean %.2f; "
     "served Mystic's six clips 0.00. Line of -0.10 on the three-seed mean: %s by the numbers" % (row("tree"), mean("tree"), row("text"), mean("text"), "holds" if ok else "MISSES"))
if floor:
    t += (", but every score sits at its floor on this scene, so the score cannot tell the arms apart and the look on stills carries the row. "
          "AI look (the worker model, not a person): the prompted action shows in all six clips: the hedgehog lowers its paws and turns to the rabbit, "
          "the rabbit leans in and reaches for the hose reel; speech cannot be judged from stills. Condition for the note to sulphur: met.")
else:
    t += ". Not at the floor: the numbers carry the row."
t += " Table: /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/TABLE.txt"
assert len(t) <= 900, len(t)
out.write_text(t + "\n"); print(len(t), "chars;", "floor" if floor else "not floor")
EOF
[ -e "$D/rows-note-motion-1b.sent" ] || { "$T/harness/bin/ttp" note "$(cat "$D/rows-note-motion-1b.txt")" > /dev/null 2>&1 && date '+%F %T %Z' > "$D/rows-note-motion-1b.sent" && echo posted; }
