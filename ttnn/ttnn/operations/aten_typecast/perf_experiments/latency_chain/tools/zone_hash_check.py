"""zone_hash_check.py: the 16-bit profiler hashes of every zone location in this dir's kernels and the op's kernels
(and the shared new_zone_src_locations.log) must be distinct, or the profiler throws "Source location hashes are
colliding". Prints any collision."""
import collections, re, sys
from pathlib import Path

here = Path(__file__).resolve().parent.parent
op_k = here.parent.parent / "kernels"
root = here.parents[5]


def h16(s):
    h = 2166136261
    for c in s.encode():
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return ((h & 0xFFFF) ^ (h >> 16)) & 0xFFFF


locs = set()
for f in list((here / "kernels").glob("*.cpp")) + list(op_k.glob("*.cpp")):
    for i, line in enumerate(f.read_text().splitlines(), 1):
        for m in re.finditer(r'MaybeDeviceZoneScope\("([^"]+)"', line):
            locs.add(f"{m[1]},{f},{i},KERNEL_PROFILER")
        if "LC_MK_ALL()" in line and "define" not in line:
            for j in range(4):
                locs.add(f"lc_mk_{j},{f},{i},KERNEL_PROFILER")
for name in ("new_zone_src_locations.log", "zone_src_locations.log"):
    log = root / "generated/profiler/.logs" / name
    if not log.exists():
        continue
    for line in log.read_text(errors="replace").splitlines():
        p = line.find("'#pragma message: ")
        # this dir's own entries come from the current sources above (a log may hold stale line numbers)
        if p >= 0 and str(here / "kernels") not in line:
            locs.add(line[p + 18 : -1])
by = collections.defaultdict(set)
for l in locs:
    by[h16(l)].add(l)
bad = {k: v for k, v in by.items() if len(v) > 1}
for k, v in bad.items():
    print(hex(k), sorted(v))
print(f"{len(locs)} locations, {len(bad)} collisions")
sys.exit(1 if bad else 0)
