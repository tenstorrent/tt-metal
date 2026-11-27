# Checks the copy's profiler zone source locations for 16-bit hash collisions (profiler.cpp hash16CT).
import collections, glob, os, re, sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))


def h(s):
    r = 2166136261
    for c in s.encode():
        r = ((r ^ c) * 16777619) & 0xFFFFFFFF
    return ((r & 0xFFFF) ^ (r >> 16)) & 0xFFFF


locs = set()
d = "'#pragma message: "
for line in open(os.path.join(R, "generated/profiler/.logs/zone_src_locations.log"), errors="ignore"):
    p = line.find(d)
    if p >= 0:
        s = line[p + len(d) :].rstrip("\n")[:-1]
        if "ragged_subblock_88core" not in s:
            locs.add(s)
mine = []
for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "g1mm_copy/kernels/*")):
    for i, l in enumerate(open(f), 1):
        m = re.search(r'(MaybeDeviceZoneScope|DeviceZoneScopedN)\("([^"]+)"\)', l)
        if m and not l.strip().startswith("//") and "#define" not in l:
            mine.append(f"{m.group(2)},{f},{i},KERNEL_PROFILER")
by = collections.defaultdict(list)
for l in list(locs) + mine:
    by[h(l)].append(l)
bad = [v for v in by.values() if len(v) > 1 and any(x in mine for x in v)]
for v in bad:
    print("COLLISION", [x.split("/")[-1] for x in v])
print(f"{len(mine)} zones, {len(bad)} collisions")
sys.exit(1 if bad else 0)
