#!/bin/bash
# t1783: rule line 4 on CPU. The device scorer put A's subject and background lines within 0.002 of B's own
# range (the bar), so by RULE-1783.txt line 4 these six clips (B and A, seeds 42 to 44) are scored on CPU, through
# fasth3-score (its own route: a Beanfield scoring host, else exabox; never the project host). It starts after
# fin1783 has ended (one scoring list of this task at a time); the rows go to measures/cpu/CPU.md.
# Usage: vbcpu1783.sh <rc file of fin1783 to wait for, or - >
D=/home/smarton/fasth3/data/split-voice; P=/home/smarton/fasth3/tt-metal/tt-project; O=$D/measures/cpu
say() { echo "vbcpu1783 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
W=${1:--}
if [ "$W" != - ]; then
  for _ in $(seq 160); do [ -e "$W" ] && break; sleep 15; done
  [ -e "$W" ] || { say "fin1783 has not ended after 40 min: not started"; exit 75; }
fi
mkdir -p $O; : > $O/vbcpu.list
for s in 42 43 44; do
  echo "$D/out/sv1/em-ex4fl-10-f2r2-2p-s$s.mp4 t1783-cpu-B-s$s subject_consistency,background_consistency,imaging_quality $O/vb-B-s$s.log" >> $O/vbcpu.list
  echo "$D/out/sv1/em-ex4fl-10-f2r2-2p-va-s$s.mp4 t1783-cpu-A-s$s subject_consistency,background_consistency,imaging_quality $O/vb-A-s$s.log" >> $O/vbcpu.list
done
say "CPU scoring of 6 clips starts"
$P/harness/bin/fasth3-score --list $O/vbcpu.list > $O/score.log 2>&1; rc=$?
say "score rc=$rc: $(tail -n 1 $O/score.log | cut -c1-200)"
python3 - $O > $O/CPU.md <<'PY'
import json, re, sys
O = sys.argv[1]; dims = ("subject_consistency", "background_consistency", "imaging_quality"); v = {}
for arm in "BA":
    for s in (42, 43, 44):
        try:
            rows = [json.loads(l[3:]) for l in open(f"{O}/vb-{arm}-s{s}.log", errors="replace") if l.startswith("VB {")]
            v[arm, s] = rows[-1]
        except (OSError, IndexError):
            pass
print("VBench on CPU, rule line 4 of RULE-1783.txt: each line of A (2 small + 2 full with a voice) inside B's own range (2 small + 2 full plain) over seeds 42, 43, 44\n")
print("| line | B 42 / 43 / 44 | B's range | A 42 / 43 / 44 | A under B's lowest by (per seed) | holds |\n| --- | --- | --- | --- | --- | --- |")
for d in dims:
    b = [v.get(("B", s), {}).get(d) for s in (42, 43, 44)]; a = [v.get(("A", s), {}).get(d) for s in (42, 43, 44)]
    if None in b or None in a:
        print(f"| {d} | not scored: {b} | | {a} | | unknown |"); continue
    lo, hi = min(b), max(b); under = [max(0.0, lo - x) for x in a]
    f = lambda xs: " / ".join(f"{x:.4f}" for x in xs)
    print(f"| {d} | {f(b)} | {lo:.4f} to {hi:.4f} | {f(a)} | {f(under)} | {'holds' if max(under) == 0 else 'MISS (under the range)'} |")
print("\nbackend of each row:", sorted({str(r.get("backend")) for r in v.values()}), "| rows", len(v), "of 6")
PY
say "END rc=$rc; table $O/CPU.md"; cat $O/CPU.md
exit $rc
