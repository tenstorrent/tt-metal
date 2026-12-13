#!/bin/bash
# read1770.sh <label>: task 1770's port arms (message 5326). Line B1 of the label's two 243-frame clips (seeds 44, 42)
# against the start picture, full range, with the last frame at 96, 120 and 194 (darkL.py's still-pixel fit depends on
# it). Reads only, on the project host through fasth3-cpu; writes /home/smarton/fasth3/data/t1740/swap/read/port-<label>.txt:
# the B1 lines, per seed `ROW <label> s<seed> bright f8 f24 f96 f120 f194` (f8, f24, f96 from the 96 run, f120 and f194
# from their own runs) and `MAX <label> s<seed> <largest bright end over the three runs>`.
set -u
L=${1:?label}; R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; D=/home/smarton/fasth3/data/t1740/swap
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; W=$D/read; mkdir -p $W/port
O=$W/port-$L.txt; : > $O.tmp
for s in 44 42; do
  c=$D/out/$L/$L-lex4s-n243-f4-a-s$s.mp4
  [ -s $c ] || { echo "NOCLIP $L s$s" >> $O.tmp; continue; }
  for f in 96 120 194; do
    raw=$W/port/$L-s$s-f$f.txt
    [ -s $raw ] || DARK_LAST=$f $P/harness/bin/fasth3-cpu $R/python_env/bin/python -I $P/t1740/darkL.py $PIC $c > $raw 2> /dev/null
    echo "s$s L$f: $($R/python_env/bin/python -I $P/t1740/b1any.py $raw | grep 'B1 offset' | sed -e 's/^ *[^ ]* *//' -e 's/ | f0 fit.*| / | /')" >> $O.tmp
  done
done
$R/python_env/bin/python -I - $L $O.tmp >> $O.tmp <<'PY'
import re, sys
lab, path = sys.argv[1:3]
runs = {}
for line in open(path):
    m = re.match(r"s(\d+) L(\d+): (.*)", line)
    if not m or "ends dark/bright" not in m.group(3):
        continue
    ends = dict((int(f), (float(d), float(b))) for f, d, b in re.findall(r"f(\d+) ([-+][\d.]+)/([-+][\d.]+)", m.group(3).split("ends dark/bright")[1]))
    runs.setdefault(m.group(1), {})[int(m.group(2))] = ends
for s, r in runs.items():
    if set(r) != {96, 120, 194} or any(k not in r[96] for k in (8, 24, 96)) or 120 not in r[120] or 194 not in r[194]:
        print(f"PARTIAL {lab} s{s} runs {sorted(r)}"); continue
    b = {8: r[96][8][1], 24: r[96][24][1], 96: r[96][96][1], 120: r[120][120][1], 194: r[194][194][1]}
    d = {8: r[96][8][0], 24: r[96][24][0], 96: r[96][96][0], 120: r[120][120][0], 194: r[194][194][0]}
    mx = max(v[1] for e in r.values() for v in e.values())
    print(f"ROW {lab} s{s} bright " + " ".join(f"f{k} {v:+.2f}" for k, v in b.items()) + " | dark " + " ".join(f"f{k} {v:+.2f}" for k, v in d.items()))
    print(f"MAX {lab} s{s} {mx:+.2f}")
PY
mv $O.tmp $O; grep -a '^ROW\|^MAX\|^NOCLIP\|^PARTIAL' $O
