import torch, ttnn, random, json, math, sys

random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 3
dev = ttnn.open_device(device_id=0)
ML = {
    "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
}


def mc(kind, grid, sh):
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))])
    return ttnn.MemoryConfig(ML[kind], ttnn.BufferType.L1, ttnn.ShardSpec(cr, sh, ttnn.ShardOrientation.ROW_MAJOR))


def divs(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def rand_shape(vol, rank):
    dims = []
    rest = vol
    for _ in range(rank - 1):
        d = random.choice(divs(rest))
        dims.append(d)
        rest //= d
    dims.append(rest)
    random.shuffle(dims)
    return tuple(dims)


GRIDS = [
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 1),
    (5, 1),
    (7, 1),
    (8, 1),
    (2, 2),
    (3, 2),
    (4, 3),
    (1, 3),
    (1, 5),
    (2, 5),
    (3, 3),
    (5, 2),
    (6, 1),
    (1, 7),
]
res = []
n = 0
tries = 0
while n < 150 and tries < 2000:
    tries += 1
    kind = "hwb"[n % 3]
    layout = ttnn.ROW_MAJOR_LAYOUT if (n % 5 == 4) else ttnn.TILE_LAYOUT
    gx, gy = random.choice(GRIDS)
    N = gx * gy
    a, b = random.choice([1, 2, 3]), random.choice([1, 2, 3, 4, 5])
    sh = [32 * a, 32 * b]
    if kind == "h":
        R, W = N * sh[0], sh[1]
    elif kind == "w":
        R, W = sh[0], N * sh[1]
    else:
        R, W = gy * sh[0], gx * sh[1]
    ins = (1, 1, R, W)
    vol = R * W
    rank = random.choice([2, 3, 4, 4])
    o = rand_shape(vol, rank)
    if o[-1] == W:
        continue
    if o[-1] > 8192 or (len(o) >= 2 and o[-2] == 1 and math.prod(o[:-1]) > 64):
        continue
    # crude L1 guard: padded volume
    pv = (
        math.prod(o[:-2]) * (-(-(o[-2] if len(o) > 1 else 1) // 32) * 32) * (-(-o[-1] // 32) * 32)
        if layout == ttnn.TILE_LAYOUT
        else vol
    )
    if pv > 8 * vol or pv > 1 << 20:
        continue
    n += 1
    rec = dict(kind=kind, grid=(gx, gy), shard=sh, ins=ins, out=o, layout=str(layout))
    try:
        x = ttnn.from_torch(
            torch.randn(ins), dtype=ttnn.bfloat16, layout=layout, device=dev, memory_config=mc(kind, (gx, gy), sh)
        )
        y = ttnn.reshape(x, list(o))
        m = y.memory_config()
        rec.update(
            ok=True,
            padded=[int(d) for d in y.padded_shape],
            mc=str(m),
            shape=list(m.shard_spec.shape) if m.shard_spec else None,
        )
        rec["correct"] = bool(torch.equal(ttnn.to_torch(y), ttnn.to_torch(x).reshape(o)))
    except Exception as e:
        rec.update(ok=False, err=str(e).splitlines()[0][:300])
    res.append(rec)
json.dump(res, open(f"/tmp/g6s/sweep3_{SEED}.json", "w"), indent=1)
ttnn.close_device(dev)
