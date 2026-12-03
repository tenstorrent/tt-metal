import csv, os, torch, ttnn
import ttnn.operations.g6_untilize.g6_untilize_program_descriptor as pd
from ttnn.operations.g6_untilize import g6_untilize

LOG = os.path.join(os.environ["TT_METAL_HOME"], "generated/profiler/.logs/profile_log_device.csv")


def durations():
    per = {}
    with open(LOG) as f:
        next(f)
        for row in csv.DictReader(f, skipinitialspace=True):
            if not row["zone name"].endswith("-KERNEL"):
                continue
            rid = int(row["run host ID"])
            t = int(row["time[cycles since reset]"])
            lo, hi = per.get(rid, (None, None))
            if row["type"] == "ZONE_START":
                lo = t if lo is None else min(lo, t)
            else:
                hi = t if hi is None else max(hi, t)
            per[rid] = (lo, hi)
    return per


dev = ttnn.open_device(device_id=0)
# exactness of the 4-byte tile path
pd.GATHER_MAX_TILES = 0
for dtype, gen in (
    (ttnn.uint32, lambda s: torch.randint(-(2**31), 2**31 - 1, s, dtype=torch.int32)),
    (ttnn.int32, lambda s: torch.randint(-(2**31), 2**31 - 1, s, dtype=torch.int32)),
    (ttnn.float32, lambda s: torch.randint(-(2**31), 2**31 - 1, s, dtype=torch.int32).view(torch.float32)),
):
    x = gen((2, 3, 50, 70))
    if dtype == ttnn.float32:
        x.view(-1)[:4] = torch.tensor([float("nan"), float("inf"), -0.0, 1e-40])
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    ref = ttnn.to_torch(t).view(torch.int32) if dtype == ttnn.float32 else ttnn.to_torch(t)
    got = ttnn.to_torch(g6_untilize(t))
    got = got.view(torch.int32) if dtype == ttnn.float32 else got
    print("EXACT", dtype, torch.equal(got, ref), (got != ref).sum().item())
labels = []
shapes = [
    (1, 1, 32, 128),
    (1, 1, 32, 256),
    (1, 1, 64, 256),
    (1, 1, 128, 256),
    (1, 1, 256, 256),
    (1, 1, 512, 512),
    (1, 1, 1024, 1024),
]
for shape in shapes:
    x = torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    t = ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev)
    for mode, knob in (("gather", 1 << 30), ("tile", 0)):
        pd.GATHER_MAX_TILES = knob
        for i in range(4):
            o = g6_untilize(t)
            ttnn.synchronize_device(dev)
            o.deallocate()
            labels.append((shape, mode, i))
ttnn.ReadDeviceProfiler(dev)
ttnn.close_device(dev)
per = durations()
rids = sorted(per)
res = {}
for rid, (shape, mode, i) in zip(rids[-len(labels) :], labels):
    if i == 0:
        continue
    lo, hi = per[rid]
    res.setdefault((shape, mode), []).append((hi - lo) / 1.35)
for shape in shapes:
    tiles = shape[2] // 32 * shape[3] // 32
    print(
        "XO %-18s tiles %5d gather %8.0f ns tile %8.0f ns"
        % (shape, tiles, sorted(res[(shape, "gather")])[1], sorted(res[(shape, "tile")])[1])
    )
