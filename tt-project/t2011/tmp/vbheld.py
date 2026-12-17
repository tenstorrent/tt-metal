"""vbheld.py: prints the held-seed VBench sentence for the reply from vbench.txt; exit 3 while a row is missing."""
import re
import sys

DIMS = ("background_consistency", "imaging_quality", "motion_smoothness", "subject_consistency")
d = {}
for line in open("/home/smarton/fasth3/private/flash-sparse-schedule/vbench.txt"):
    m = re.match(r"(N|NE) seed (51|52): (.*)", line)
    if m:
        for name, delta in re.findall(r"(\w+) [\d.]+ \(([+-][\d.]+)\)", m.group(3)):
            d[(m.group(1), int(m.group(2)), name)] = float(delta)
miss = [k for k in ((a, s, n) for a in ("N", "NE") for s in (51, 52) for n in DIMS) if k not in d]
if miss:
    sys.exit(f"missing {len(miss)} of 16 held rows, first {miss[0]}") if True else None
iq = {(a, s): d[(a, s, "imaging_quality")] for a in ("N", "NE") for s in (51, 52)}
rest = {k: v for k, v in d.items() if k[2] != "imaging_quality"}
worst = min(rest, key=rest.get)
print(f"Seeds 51, 52: imaging_quality N {iq[('N', 51)]:+.3f} / {iq[('N', 52)]:+.3f}, NE {iq[('NE', 51)]:+.3f} / "
      f"{iq[('NE', 52)]:+.3f}; the other three within {max(abs(v) for v in rest.values()):.3f}.")
print(f"lowest of the other three: {worst} {rest[worst]:+.4f}; all: " + ", ".join(f"{a}{s} {n[:4]} {v:+.4f}" for (a, s, n), v in sorted(d.items())), file=sys.stderr)
