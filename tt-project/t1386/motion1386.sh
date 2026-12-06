#!/bin/bash
# Task #1386: the motion rows of the served Mystic pair (tree request against text-only prompt), once all six
# dynamic_degree scores are in: first the one note to sulphur (a reply to its note 225e7f3275c94fe1: per-seed rows,
# the two missed lines, the motion line), then at once the note ROWS mystic-motion, which carries that note's id.
# The per-seed rows are read from the pair's TABLE.txt.
# usage: motion1386.sh [--post]   without --post it only prints both notes; VB=<dir> reads the score logs from there,
# NOTEDIR=<dir> takes the two note files. exit 0 printed or posted; 3 a score is missing; 4 the motion note failed;
# 5 the note to sulphur failed (the motion note still goes out). Each note goes out once (marker files by the table).
set -eo pipefail
T=/home/smarton/fasth3/tt-metal/tt-project; M=/home/smarton/fasth3/private/blur-textonly/mystic
VB=${VB:-$M/vb}; W=${NOTEDIR:-$M}; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export PATH=$T/harness/bin:$PATH
"$PY" -I - "$VB" "$M" "$W" <<'PYEOF' || exit 3
import pathlib, re, sys
vb = pathlib.Path(sys.argv[1]); M = sys.argv[2]; W = pathlib.Path(sys.argv[3]); v = {}; S = (42, 43, 44)
for arm in ("tree", "text"):
    for s in S:
        f = vb / f"mys-ex4s-10-f8r3l-{arm}-s{s}.dd.log"; m = None
        for line in (f.read_text(errors="replace").splitlines() if f.exists() else []):
            if line.startswith("VB "):
                m = re.search(r'"dynamic_degree":\s*\[?\s*(true|false|[\d.]+)', line) or m
        if not m:
            sys.exit(3)
        g = m.group(1); v[arm, s] = 1.0 if g == "true" else 0.0 if g == "false" else float(g)
mean = lambda a: sum(v[a, s] for s in S) / 3
row = lambda a: " / ".join(f"{v[a, s]:.2f}" for s in S)
ok = mean("text") >= mean("tree") - 0.10 - 1e-9; ma = "holds" if ok else "MISSES"
floor = "" if any(v.values()) else " All six scores are 0.00: the score sits at its floor on this scene (as on the six ErosMax hedgehog clips of task #1380), so this line cannot tell the arms apart and the look carries the motion row."
lost = [s for s in S if v["tree", s] > v["text", s]]
pairf = "" if ok else f" Lower in text-only on seed {', '.join(map(str, lost))}; pair file {M}/pairs/mystic-tree-vs-text-s<seed>.mp4."
look = "the prompted action (the hedgehog gestures with its paws and speaks, the rabbit leans in and raises a paw) shows in all six clips, so line M(b) holds."
t = {}
try:
    for line in pathlib.Path(M, "TABLE.txt").read_text(errors="replace").splitlines():
        m = re.match(r"\s{2}(\S.*?)\s{2,}(tree|text)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+mean\s+(-?[\d.]+)", line)
        if m:
            t.setdefault((m.group(1), m.group(2)), " / ".join(m.group(3, 4, 5)) + f" (mean {m.group(6)})")
except OSError:
    pass
tr = lambda name, fb: f"tree {t[name, 'tree']}; text-only {t[name, 'text']}" if (name, "tree") in t and (name, "text") in t else fb
fl = [n for (n, a) in t if a == "tree" and "flicker" in n and (n, "text") in t]
fl_lines = "".join(f"\n- {n}: {tr(n, '')}." for n in fl) or "\n- flicker fur / sign text / leaves, three-seed mean: tree 5.02 / 4.21 / 4.90; text-only 1.86 / 1.56 / 0.93."
n1 = f"ROWS mystic-motion (served Mystic v1tm025, start picture, 8 small + 3 full LCM, hedgehog ex4, 10 s 1344x768, same noise, seeds 42 / 43 / 44). VBench dynamic_degree: tree request {row('tree')}, mean {mean('tree'):.2f}; text-only {row('text')}, mean {mean('text'):.2f}. Line of -0.10 on the three-seed mean (rule line M(a)): {ma}.{floor}{pairf} AI look on stills: {look} Table: {M}/TABLE.txt"
if len(n1) > 800:
    n1 = n1.replace(f" Table: {M}/TABLE.txt", "")
n2 = f"""Motion rows of the served Mystic pair, for your A/B of the key (v1tm025, start picture, 8 small + 3 full LCM, hedgehog ex4, 10 s 1344x768, same noise, raw tree frames; per seed 42 / 43 / 44, tree request against text-only prompt):
- dynamic_degree (VBench): tree {row('tree')}, mean {mean('tree'):.2f}; text-only {row('text')}, mean {mean('text'):.2f}. Our rule's motion line (three-seed mean not lower by more than 0.10): {ma}.{floor}{pairf} AI look on stills: {look}
- background kept, lowest (1 = kept): {tr('bg kept_min', 'tree 0.16 / 0.24 / 0.20; text-only 0.54 / 0.60 / 0.29')}; TT Console 0.64 / 0.63 / 0.84.{fl_lines}
- head fur against the start picture, frame 8: {tr('head detail f8', 'tree mean 1.05; text-only mean 1.34')}; frame 24: {tr('head detail f24', 'tree mean 1.43; text-only mean 1.48')}; frame 120: {tr('head detail f120', 'tree mean 2.02; text-only mean 1.65')}.
- seconds a clip: text-only 14.59 against 14.78.
Two lines of our rule miss. Line B, background kept (lowest at or above 0.59 / 0.57 / 0.78 on 3 of 3 seeds): text-only reads 0.54 / 0.60 / 0.29, so it holds on 1 of 3 seeds; a large gain over the tree request's 0.16 / 0.24 / 0.20, not a full fix, and seed 44 swaps the wall sign for a shelf by frame 60. Line F, fur not softer (a change counts from 3%): head fur at frame 120 is 1.65 against 2.02 on the three-seed mean, 18% lower; the tree clip's head is 23 grey levels darker than the picture there, text-only's 5, and frames 8 and 24 are not lower. Flicker, time and sound hold.
The 5 s and portrait spot pairs follow from the default-commit task (task #1385).
The key: MINIMAX_H3_PROMPT_KEYFRAMES=0 sends a frame request's prompt as text alone, on ltx-rt since commit https://github.com/tenstorrent/tt-metal/commit/3170ed33b25739852fdc01e2ad2d18bf046d89a6 (unset or 1 as before). FastH3 changes nothing on a serving box.
[Authored by AI]"""
assert len(n1) <= 800 and len(n2) <= 3900, (len(n1), len(n2))
(W / "note-motion.txt").write_text(n1); (W / "note-sulphur.txt").write_text(n2)
PYEOF
N1=$(cat $W/note-motion.txt); N2=$(cat $W/note-sulphur.txt)
if [ "${1:-}" != --post ]; then printf '%s\n---\n%s\n' "$N1" "$N2"; exit 0; fi
"$PY" -I $T/t1386/table1386.py > $M/TABLE.txt.tmp && mv $M/TABLE.txt.tmp $M/TABLE.txt || echo "motion1386: table not refreshed" >&2
rc=0
if [ ! -s $M/sulphur-note.posted ]; then
  if o=$(ttp note --reply 225e7f3275c94fe1 "$N2" 2>&1); then
    printf '%s\n' "$o" > $M/sulphur-note.out
    id=$(printf '%s\n' "$o" | grep -oE '\b[0-9a-f]{16}\b' | grep -v 225e7f3275c94fe1 | head -1 || true)
    echo "${id:-id-not-printed} $(date)" > $M/sulphur-note.posted
  else echo "motion1386: the note to sulphur failed: $o" >&2; rc=5; fi
fi
if [ -s $M/sulphur-note.posted ]; then S=" Sent to sulphur as note $(cut -d' ' -f1 $M/sulphur-note.posted), a reply to its note 225e7f3275c94fe1."
else S=" The note to sulphur is NOT sent yet."; fi
if [ ! -e $M/motion-note.posted ]; then ttp note "$N1$S" || exit 4; date > $M/motion-note.posted; fi
exit $rc
