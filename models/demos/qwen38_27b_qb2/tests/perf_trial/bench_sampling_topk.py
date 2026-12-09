# Trial benchmark: the sampling top-k of Qwen3.8-27B decode on one Blackhole chip of QB2.
# Shape per device: [1, 1, 32, 62080] bf16 TILE in DRAM, k = 32 (vocab 248320 split over 4 chips).
# Each variant runs inside its own Tracy signpost; correctness is checked against torch.topk.
import json
import sys

import torch
import ttnn
from tracy import signpost

W, K, REPS = 62080, 32, 3
out_path = sys.argv[1]
torch.manual_seed(0)
dev = ttnn.open_device(device_id=0)
res = {"grid": [dev.compute_with_storage_grid_size().x, dev.compute_with_storage_grid_size().y]}


def up(t):
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def check(name, x, vals):
    ref = torch.topk(x.float(), K, dim=-1).values
    got = torch.sort(vals.float(), dim=-1, descending=True).values[..., :K]
    res[name] = {"exact_values": bool(torch.equal(ref, got)), "max_abs": float((ref - got).abs().max())}


def run(name, fn, x):
    try:
        _run(name, fn, x)
    except Exception as e:  # keep the other variants
        res[name] = {"error": repr(e)[:500]}


def _run(name, fn, x):
    for i in range(REPS):
        signpost(f"{name}" if i == REPS - 1 else f"{name}_warm{i}")
        v = fn()
        ttnn.synchronize_device(dev)
        signpost(f"{name}_END" if i == REPS - 1 else f"{name}_warm{i}_END")
    check(name, x, v)


def host(t):
    return ttnn.to_torch(t).float()


# V0: the production call (routes to topk_route_prep -> topk_large_indices -> topk_route_finish).
x32 = torch.randn(1, 1, 32, W, dtype=torch.bfloat16)
t32 = up(x32)
run("V0_rows32", lambda: host(ttnn.topk(t32, k=K, dim=-1, stable=False)[0]), x32)

# V1: one logical row (batch 1): what the op costs when only the live user is ranked.
x1 = x32[:, :, :1, :].contiguous()
t1 = up(x1)
run("V1_rows1", lambda: host(ttnn.topk(t1, k=K, dim=-1, stable=False)[0]), x1)

# V2: 4 column slices of 15520 (<= 32 chunks of 512: fused body, row split over core pairs), then top-k of 128.
q = W // 4
parts = [up(x32[..., i * q : (i + 1) * q].contiguous()) for i in range(4)]


def v2():
    c = ttnn.concat([ttnn.topk(p, k=K, dim=-1, stable=False)[0] for p in parts], dim=3)
    return host(ttnn.topk(c, k=K, dim=-1, stable=False)[0])


run("V2_split4", v2, x32)

# V3: pad to 65536 and split into 2 x 32768 (pow2: the stock multi-core bitonic factory), then top-k of 64.
xp = torch.nn.functional.pad(x32.float(), (0, 65536 - W), value=-3.0e38).to(torch.bfloat16)
halves = [up(xp[..., i * 32768 : (i + 1) * 32768].contiguous()) for i in range(2)]


def v3():
    c = ttnn.concat([ttnn.topk(h, k=K, dim=-1, stable=False)[0] for h in halves], dim=3)
    return host(ttnn.topk(c, k=K, dim=-1, stable=False)[0])


run("V3_pow2x2", v3, x32)

# V4: block maxima (two-level selection, exact for k <= 32 blocks of 32): max over each 32-column block on device.
x4 = up(x32)


def v4():
    m = ttnn.max(ttnn.reshape(x4, [1, 32, W // 32, 32]), dim=-1, keepdim=False)
    return host(m)


try:
    signpost("V4_blockmax")
    bm = v4()
    ttnn.synchronize_device(dev)
    signpost("V4_blockmax_END")
    ref = x32.float().reshape(32, W // 32, 32).amax(-1)
    res["V4_blockmax"] = {"exact_values": bool(torch.equal(bm.reshape(32, -1), ref))}
except Exception as e:
    res["V4_blockmax"] = {"error": repr(e)[:500]}

json.dump(res, open(out_path, "w"), indent=1)
print(json.dumps(res, indent=1))
ttnn.close_device(dev)
