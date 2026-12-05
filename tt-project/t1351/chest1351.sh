#!/bin/bash
# t1351: the perframe rows on a chest-only window (x 270, y 520, 120x90 in 1344x768 units), shown beside the rule's
# fur window (BOX=100,330,320,240), which holds the head, the raised arm and background as well (AI look, 12-05).
# Not a verdict row: RULE-ADD2.txt is unchanged. Run: harness/bin/fasth3-cpu bash t1351/chest1351.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; C=/home/smarton/chat-run   # C is read only
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X=${X:-/home/smarton/fasth3/private/stream-flicker}; BOXC=${BOXC:-270,520,120,90}
out=$X/tools/chest.txt; : > "$out.tmp"
echo "chest-only window BOX=$BOXC MARGIN=16, export st (raw), perframe.py; shown, not judged" >> "$out.tmp"
for a in SRV CTL ALO AHI C41 D41 E80 F88 BIG; do
  for s in 44 42 43; do
    f=$X/tools/pf/$a-s$s.st.chest.txt
    [ -s "$f" ] || { BOX=$BOXC MARGIN=16 "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$X/clips/$a-s$s.st.mp4" > "$f.tmp" 2>> "$X/log/pf.err" && mv "$f.tmp" "$f"; }
    cat "$f" >> "$out.tmp"
  done
done
mv "$out.tmp" "$out"
"$PY" -I - "$X" <<'PYEOF' > "$X/tools/chest-rows.txt"
import sys, re
X = sys.argv[1]
print("chest-only window (x 270, y 520, 120x90), raw export: still-pixel flicker (seeds 44/42/43, mean, x 3+1 Euler, x served), detail at frames 8/24/120 (mean of 3 seeds), still share")
rows = {}
for a in "SRV CTL ALO AHI C41 D41 E80 F88 BIG".split():
    fl, det, st = [], [], []
    for s in (44, 42, 43):
        t = open(f"{X}/tools/pf/{a}-s{s}.st.chest.txt").read().split("\n")
        m = re.search(r"still (\d+)% flicker ([\d.]+)", t[0]); st.append(int(m.group(1))); fl.append(float(m.group(2)))
        fr = t[1].split(":")[1].split(); d = t[2].split(":")[1].split()
        det.append([float(d[fr.index(k)]) for k in ("8", "24", "120")])
    rows[a] = (fl, [sum(x[i] for x in det) / 3 for i in range(3)], st)
for a, (fl, det, st) in rows.items():
    m = sum(fl) / 3; c = sum(rows["CTL"][0]) / 3; v = sum(rows["SRV"][0]) / 3
    print(f"{a}  flicker {fl[0]:.2f}/{fl[1]:.2f}/{fl[2]:.2f} mean {m:.3f}  x{m / c:.3f} of 3+1  x{m / v:.3f} of served | detail {det[0]:.2f}/{det[1]:.2f}/{det[2]:.2f} | still {st[0]}/{st[1]}/{st[2]}%")
PYEOF
echo "chest done $(TZ=America/Los_Angeles date '+%H:%M:%S PST')" >> "$X/log/extra.log"
