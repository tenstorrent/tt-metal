#!/usr/bin/env bash
# score1369.sh <euler|lcm> <dims or -> [seed...]: VBench rows of arm A and of as served for one sampler block of task
# #1369, from the raw exports rows1369.py made (the same export for both arms), only through
# harness/bin/fasth3-score --list (4 places on blx04, more than 4 clips go to exabox by themselves).
# It first waits for the block's 5-seed rows (hold-A/first-<block>.txt, written by the post step), at most 3 hours,
# then scores and writes hold-A/vb-<block>-<dims>.txt: one line a dimension, A against off per seed.
# Launch: ttp detach score1369<e|l> --idle-ok "waits on the rows, then on exabox Slurm jobs" -- bash score1369.sh <block> dynamic_degree
set -u
B=${1:?euler or lcm}; DIMS=${2:?dims or -}; shift 2
case $B in euler) A=2a; O=2e ;; lcm) A=2l; O=2p ;; *) echo "score1369.sh euler|lcm <dims or -> [seed...]" >&2; exit 2 ;; esac
[ $# -gt 0 ] || set -- 42 43 49 44 50
P=/home/smarton/fasth3/tt-metal/tt-project
T=/home/smarton/fasth3/private/head-dip-rate/hold-A
K=$(echo "$DIMS" | tr ',' '+'); [ "$DIMS" != - ] || K=five
n=0
while [ ! -s $T/first-$B.txt ] && [ $n -lt 180 ]; do n=$((n + 1)); sleep 60; done
[ -s $T/first-$B.txt ] || { echo "SCORE1369 $B: no 5-seed rows after $n minutes: nothing scored"; exit 3; }
mkdir -p $T/vb
L=$T/vb/$B-$K.list; : > $L.tmp
for s in "$@"; do
  for arm in $O $A; do
    c=$T/exports/v1t-ex4s-10-f8-$arm-s$s-raw.mp4
    [ -e $c ] || { echo "SCORE1369 $B: $c is missing, left out"; continue; }
    echo "$c v1t-ex4s-10-f8-$arm-s$s $DIMS $T/vb/v1t-ex4s-10-f8-$arm-s$s.$K.log" >> $L.tmp
  done
done
mv $L.tmp $L
echo "SCORE1369 $B: $(wc -l < $L) clips, dims $DIMS, $(TZ=America/Los_Angeles date '+%H:%M PST')"
$P/harness/bin/fasth3-score --list $L; rc=$?
/home/smarton/fasth3/tt-metal/python_env/bin/python -I - "$T" "$B" "$K" "$A" "$O" "$@" > $T/vb-$B-$K.txt.tmp <<'PY'
import json, sys
from pathlib import Path
T, B, K, A, O = sys.argv[1:6]; seeds = sys.argv[6:]
V = {}
for arm in (A, O):
    for s in seeds:
        p = Path(T) / "vb" / f"v1t-ex4s-10-f8-{arm}-s{s}.{K}.log"
        for line in (p.read_text(errors="replace").splitlines() if p.exists() else []):
            if "VB {" in line:
                V[arm, s] = json.loads(line[line.index("VB {") + 3:])
both = [s for s in seeds if (A, s) in V and (O, s) in V]
print(f"VBench, {B} block, raw export, arm {A} (start picture held in the 3 full forwards) against {O} (as served), seeds {both}"
      + ("" if len(both) == len(seeds) else f"; not scored: {[s for s in seeds if s not in both]}"))
for d in sorted({k for v in V.values() for k in v if k != "tag"}):
    a = [float(V[A, s][d]) for s in both]; o = [float(V[O, s][d]) for s in both]
    if not both:
        continue
    ma, mo = sum(a) / len(a), sum(o) / len(o)
    print(f"  {d}: {A} {ma:.4f} ({' '.join(f'{x:.3f}' for x in a)}) | {O} {mo:.4f} ({' '.join(f'{x:.3f}' for x in o)}); "
          f"{A} against {O} {100 * (ma - mo) / mo if mo else float('nan'):+.2f} %")
PY
mv $T/vb-$B-$K.txt.tmp $T/vb-$B-$K.txt; cat $T/vb-$B-$K.txt
ttp progress report result --key "score-$B-$K" "task 1369 VBench $DIMS of the $B block: $T/vb-$B-$K.txt" > /dev/null 2>&1 || true
exit $rc
