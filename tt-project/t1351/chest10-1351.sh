#!/bin/bash
# t1351: the recipe's 10-seed clips of task 1328's gate (served one pass 4 Euler against 3 small + 1 full Euler, seeds 42-51,
# blx04 job 738, tree f08d45a1ebf1, raw export) read again on the chest-only window (x 270, y 520, 120x90), beside the rule's
# fur window (BOX=100,330,320,240; recomputed here as a check of the input against TABLE-H10's 1.078 / 1.196).
# Not a verdict row: no rule is changed. Run: harness/bin/fasth3-cpu bash t1351/chest10-1351.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; C=/home/smarton/chat-run   # C is read only
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X=${X:-/home/smarton/fasth3/private/stream-flicker}; H=/home/smarton/fasth3/private/head-dip-rate/clips   # H is read only here
mkdir -p "$X/tools/pf10"
for s in 42 43 44 45 46 47 48 49 50 51; do
  for a in f4-eu f3r1-2e; do
    for w in chest fur; do
      [ $w = chest ] && b=270,520,120,90 || b=100,330,320,240
      f=$X/tools/pf10/$a-s$s.$w.txt
      [ -s "$f" ] || { BOX=$b MARGIN=16 "$PY" -I "$C/perframe.py" "$C/chili/ex4-first.jpg" "$H/srv-ex4fl-10-$a-s$s.mp4" > "$f.tmp" 2>> "$X/log/pf.err" && mv "$f.tmp" "$f"; }
    done
  done
done
"$PY" -I - "$X" <<'PYEOF' > "$X/tools/chest10-rows.txt.tmp" && mv "$X/tools/chest10-rows.txt.tmp" "$X/tools/chest10-rows.txt"
import sys, re
X = sys.argv[1]; seeds = list(range(42, 52))
print("the recipe's 10-seed clips (task 1328's gate, blx04 job 738, raw export), seeds 42-51: served one pass 4 Euler (S) against 3 small + 1 full Euler (E)")
for w, name in (("fur", "rule's fur window (x 100, y 330, 320x240)"), ("chest", "chest-only window (x 270, y 520, 120x90)")):
    r = {}
    for a in ("f4-eu", "f3r1-2e"):
        fl, det, st = [], [], []
        for s in seeds:
            t = open(f"{X}/tools/pf10/{a}-s{s}.{w}.txt").read().split("\n")
            m = re.search(r"still (\d+)% flicker ([\d.]+)", t[0]); st.append(int(m.group(1))); fl.append(float(m.group(2)))
            fr = t[1].split(":")[1].split(); d = t[2].split(":")[1].split()
            det.append([float(d[fr.index(k)]) for k in ("8", "24", "120")])
        r[a] = (fl, [sum(x[i] for x in det) / len(det) for i in range(3)], st)
    S, E = r["f4-eu"], r["f3r1-2e"]
    ms, me = sum(S[0]) / 10, sum(E[0]) / 10
    hi = sum(1 for x, y in zip(S[0], E[0]) if y > x + 1e-9); lo = sum(1 for x, y in zip(S[0], E[0]) if y < x - 1e-9)
    ds, de = sum(S[1]) / 3, sum(E[1]) / 3
    print(f"{name}: still-pixel flicker, mean of 10: S {ms:.3f}, E {me:.3f} ({(me / ms - 1) * 100:+.1f}%, higher on {hi} seeds, lower on {lo})")
    print("   per seed S " + " ".join(f"{x:.2f}" for x in S[0])); print("   per seed E " + " ".join(f"{x:.2f}" for x in E[0]))
    print(f"   detail at 8/24/120, mean of 10: S {S[1][0]:.2f}/{S[1][1]:.2f}/{S[1][2]:.2f}, E {E[1][0]:.2f}/{E[1][1]:.2f}/{E[1][2]:.2f}; flicker per unit of detail S {ms / ds:.3f}, E {me / de:.3f}")
    print("   still share % S " + " ".join(str(x) for x in S[2]) + " | E " + " ".join(str(x) for x in E[2]))
PYEOF
echo "chest10 done $(TZ=America/Los_Angeles date '+%H:%M:%S PST')" >> "$X/log/extra.log"
