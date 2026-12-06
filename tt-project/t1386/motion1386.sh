#!/bin/bash
# Task #1386: the motion rows of the served Mystic pair (tree request against text-only prompt), once all six
# dynamic_degree scores are in: the note ROWS mystic-motion, then the one note to sulphur (reply to 225e7f3275c94fe1).
# usage: motion1386.sh [--post]   without --post it only prints both notes; VB=<dir> reads the score logs from there.
# exit 0 printed or posted; 3 a score is missing. Each note goes out once (marker files beside the table).
set -eo pipefail
T=/home/smarton/fasth3/tt-metal/tt-project; M=/home/smarton/fasth3/private/blur-textonly/mystic
VB=${VB:-$M/vb}; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
out=$("$PY" -I - "$VB" <<'PYEOF'
import pathlib, re, sys
vb = pathlib.Path(sys.argv[1]); v = {}
for arm in ("tree", "text"):
    for s in (42, 43, 44):
        f = vb / f"mys-ex4s-10-f8r3l-{arm}-s{s}.dd.log"; m = None
        for line in (f.read_text(errors="replace").splitlines() if f.exists() else []):
            if line.startswith("VB "):
                m = re.search(r'"dynamic_degree":\s*\[?\s*(true|false|[\d.]+)', line) or m
        if not m:
            sys.exit(3)
        g = m.group(1); v[arm, s] = 1.0 if g == "true" else 0.0 if g == "false" else float(g)
mean = lambda a: sum(v[a, s] for s in (42, 43, 44)) / 3
row = lambda a: " / ".join(f"{v[a, s]:.2f}" for s in (42, 43, 44))
ok = mean("text") >= mean("tree") - 0.10 - 1e-9
print(f"DD_T='{row('tree')}'; DD_X='{row('text')}'; MT={mean('tree'):.2f}; MX={mean('text'):.2f}; MA={'holds' if ok else 'MISSES'}; PF={'pass' if ok else 'FAIL'}")
PYEOF
) || exit 3
eval "$out"
LOOK=$(grep -m1 'M(b)' $M/LOOK-MYSTIC.txt | cut -c1-260)
N1="ROWS mystic-motion (served Mystic v1tm025, start picture, 8 small + 3 full LCM, hedgehog ex4, 10 s 1344x768, same noise, seeds 42 / 43 / 44). VBench dynamic_degree: tree request $DD_T, mean $MT; text-only $DD_X, mean $MX. Rule line M(a), not lower by more than 0.10 on the three-seed mean: $MA. My AI look on stills, all six clips: $LOOK Table: $M/TABLE.txt"
N2="Motion rows of the served Mystic pair (v1tm025, start picture, 8 small + 3 full LCM, hedgehog ex4, 10 s 1344x768, seeds 42 / 43 / 44, same noise, tree request against text-only prompt, raw tree frames):
- dynamic_degree (VBench): tree $DD_T, mean $MT; text-only $DD_X, mean $MX. Our rule's motion line (not lower by more than 0.10 on the three-seed mean): $PF.
- background kept, lowest: tree 0.16 / 0.24 / 0.20; text-only 0.54 / 0.60 / 0.29 (TT Console 0.64 / 0.63 / 0.84). It misses our kept line (0.59 / 0.57 / 0.78) on 2 of 3 seeds: a large gain, not a full fix; seed 44 swaps the wall sign for a shelf by frame 60.
- flicker fur / sign text / leaves, three-seed mean: tree 5.02 / 4.21 / 4.90; text-only 1.86 / 1.56 / 0.93.
- head fur against the start picture at frames 8 / 24 / 120: tree 1.05 / 1.43 / 2.02; text-only 1.34 / 1.48 / 1.65 (frame 120 is 18% lower; the tree clip's head is 23 grey levels darker than the picture there, text-only's 5).
- seconds a clip: 14.59 against 14.78.
The key: MINIMAX_H3_PROMPT_KEYFRAMES=0 sends a frame request's prompt as text alone, on ltx-rt since commit https://github.com/tenstorrent/tt-metal/commit/3170ed33b25739852fdc01e2ad2d18bf046d89a6 (unset or 1 as before). FastH3 changes nothing on a serving box.
[Authored by AI]"
if [ "$1" != --post ]; then printf '%s\n---\n%s\n' "$N1" "$N2"; exit 0; fi
"$PY" -I $T/t1386/table1386.py > $M/TABLE.txt.tmp && mv $M/TABLE.txt.tmp $M/TABLE.txt
[ -e $M/motion-note.posted ] || { ttp note "$N1"; date > $M/motion-note.posted; }
[ -e $M/sulphur-note.posted ] || { ttp note --reply 225e7f3275c94fe1 "$N2"; date > $M/sulphur-note.posted; }
