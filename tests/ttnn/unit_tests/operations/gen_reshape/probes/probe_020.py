import torch, ttnn, random, json, math

random.seed(7)
dev = ttnn.open_device(device_id=0)
ML = {
    "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
}


def mc(kind, grid, sh):
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))])
    return ttnn.MemoryConfig(ML[kind], ttnn.BufferType.L1, ttnn.ShardSpec(cr, sh, ttnn.ShardOrientation.ROW_MAJOR))


def factor_shapes(total_rows_vol, W, n):
    """random 4D shapes of volume total with last dim != W"""
    vol = total_rows_vol
    divs = [d for d in range(1, vol + 1) if vol % d == 0]
    outs = []
    for _ in range(200):
        last = random.choice(divs)
        if last == W:
            continue
        rest = vol // last
        rd = [d for d in range(1, rest + 1) if rest % d == 0]
        h = random.choice(rd)
        rest2 = rest // h
        rd2 = [d for d in range(1, rest2 + 1) if rest2 % d == 0]
        c = random.choice(rd2)
        outs.append((rest2 // c, c, h, last))
        if len(outs) >= n:
            break
    return outs


cases = []
for kind in "hwb":
    for _ in range(40):
        gx, gy = random.choice(
            [(2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (3, 1), (5, 1), (1, 4), (8, 2), (3, 3), (1, 2), (6, 1)]
        )
        if kind == "h":
            N = gx * gy
            sh = [32 * random.choice([1, 2, 3]), 32 * random.choice([1, 2, 4])]
            R, W = N * sh[0], sh[1]
        elif kind == "w":
            N = gx * gy
            sh = [32 * random.choice([1, 2]), 32 * random.choice([1, 2, 3, 4])]
            R, W = sh[0], N * sh[1]
        else:
            sh = [32 * random.choice([1, 2]), 32 * random.choice([1, 2, 4])]
            R, W = gy * sh[0], gx * sh[1]
        # input shape: maybe batched
        Hb = random.choice([d for d in (1, 2, 4) if R % (d * 32) == 0] or [1])
        ins = (1, Hb, R // Hb, W)
        for o in factor_shapes(R * W, W, 2):
            cases.append((kind, (gx, gy), sh, ins, o))
res = []
for kind, g, sh, ins, o in cases:
    rec = dict(kind=kind, grid=g, shard=sh, ins=ins, out=o)
    try:
        x = ttnn.from_torch(
            torch.randn(ins), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc(kind, g, sh)
        )
        y = ttnn.reshape(x, list(o))
        m = y.memory_config()
        rec.update(
            ok=True,
            padded=[int(d) for d in y.padded_shape],
            mc=str(m),
            ml=str(m.memory_layout),
            shape=list(m.shard_spec.shape) if m.shard_spec else None,
            grid_out=str(m.shard_spec.grid) if m.shard_spec else None,
        )
        t = ttnn.to_torch(y)
        rec["correct"] = bool(torch.equal(t, ttnn.to_torch(x).reshape(o)))
    except Exception as e:
        rec.update(ok=False, err=str(e).splitlines()[0][:200])
    res.append(rec)
json.dump(res, open("/tmp/g6s/sweep.json", "w"), indent=1)
print(len(res), sum(r["ok"] for r in res))
ttnn.close_device(dev)
