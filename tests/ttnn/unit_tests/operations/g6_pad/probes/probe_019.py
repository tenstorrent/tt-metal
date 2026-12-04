import torch, ttnn

dev = ttnn.open_device(device_id=0)
nat = ttnn._ttnn.operations.data_movement.pad_force_native


def tp(x, pairs, v):
    flat = []
    for lo, hi in reversed(pairs):
        flat += [lo, hi]
    return torch.nn.functional.pad(x, flat, value=v)


def front_to_back(x, pairs, v):
    # data first, then all padding at the end, per dim
    pr = [(0, lo + hi) for lo, hi in pairs]
    return tp(x, pr, v)


# A variants
for shape, pairs, dt, tdt in [
    ((1, 1, 1, 1985), [(0, 0), (0, 0), (0, 0), (100, 20)], ttnn.bfloat16, torch.bfloat16),
    ((1, 1, 4, 64), [(0, 0), (0, 0), (3, 0), (0, 0)], ttnn.bfloat16, torch.bfloat16),
    ((1, 1, 4, 64), [(0, 0), (0, 0), (0, 0), (32, 0)], ttnn.bfloat16, torch.bfloat16),
    ((1, 1, 4, 64), [(0, 0), (0, 0), (0, 0), (32, 0)], ttnn.float32, torch.float32),
    ((1, 2, 4, 64), [(0, 0), (1, 0), (2, 1), (16, 16)], ttnn.bfloat16, torch.bfloat16),
    ((1, 1, 1, 64), [(0, 0), (0, 0), (0, 0), (32, 0)], ttnn.bfloat16, torch.bfloat16),
]:
    x = torch.rand(shape).to(tdt)
    xt = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=dt)
    try:
        n = ttnn.to_torch(ttnn.pad(xt, padding=pairs, value=0.5, use_multicore=False))
    except Exception as e:
        print("A", shape, pairs, "ERR", str(e)[:100])
        continue
    t = tp(x, pairs, 0.5)
    fb = front_to_back(x, pairs, 0.5)
    print("A", shape, pairs, dt, "==torch", torch.equal(n, t), "==data_then_pad", torch.equal(n, fb))
# B variants single-core TILE
for dt, tdt, v in [
    (ttnn.float32, torch.float32, -7.3),
    (ttnn.float32, torch.float32, 0.0),
    (ttnn.int32, torch.int32, -7),
    (ttnn.uint32, torch.int32, 3),
    (ttnn.bfloat16, torch.bfloat16, 1.3),
]:
    x = (torch.rand([1, 1, 45, 70]) * 50).to(tdt)
    xt = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    pairs = [(0, 0), (0, 0), (0, 30), (0, 30)]
    n = ttnn.to_torch(nat(xt, pairs, v, use_multicore=False))
    t = tp(x.to(n.dtype), pairs, v)
    d = n != t
    print(
        "B TILE",
        dt,
        v,
        "ndiff",
        int(d.sum()),
        "in-data",
        int(d[..., :45, :70].sum()),
        [hex(int(a) & 0xFFFFFFFF) for a in n[d].view(torch.int32).unique()[:3]]
        if d.any() and n.dtype in (torch.float32, torch.int32)
        else (n[d].unique()[:3].tolist() if d.any() else ""),
    )
# B: RM fp32 single core
x = torch.rand([1, 1, 45, 70])
xt = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
n = ttnn.to_torch(nat(xt, [(0, 0), (0, 0), (0, 30), (0, 30)], 1.5, use_multicore=False))
print("B RM fp32 single ndiff", int((n != tp(x, [(0, 0), (0, 0), (0, 30), (0, 30)], 1.5)).sum()))
# B: TILE fp32 leading-only pad single core
x = torch.rand([2, 1, 64, 64])
xt = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
n = ttnn.to_torch(nat(xt, [(0, 1), (0, 0), (0, 0), (0, 0)], 1.5, use_multicore=False))
print("B TILE fp32 leading single ndiff", int((n != tp(x, [(0, 1), (0, 0), (0, 0), (0, 0)], 1.5)).sum()))
# C non-aligned over-padded
x = torch.rand([1, 1, 30, 40], dtype=torch.bfloat16)
rm = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
xt = ttnn.tilize_with_val_padding(rm, [1, 1, 64, 96], 7.0)
for pairs in (
    [(0, 0), (0, 0), (0, 0), (0, 40)],
    [(0, 0), (0, 0), (0, 20), (0, 0)],
    [(0, 0), (0, 0), (0, 40), (0, 60)],
    [(0, 1), (0, 0), (0, 0), (0, 0)],
):
    try:
        no = nat(xt, pairs, 0.0)
    except Exception as e:
        print("C", pairs, "ERR", str(e)[:120])
        continue
    n = ttnn.to_torch(no)
    t = tp(x, pairs, 0.0)
    d = (n != t).nonzero()
    print(
        "C",
        pairs,
        list(no.shape),
        list(no.padded_shape),
        "ndiff",
        d.shape[0],
        "rows",
        d[:, 2].unique().tolist() if d.shape[0] else "",
        "cols",
        (d[:, 3].min().item(), d[:, 3].max().item()) if d.shape[0] else "",
    )
# auto (ttnn.pad) on over-padded
no = ttnn.pad(xt, [(0, 0), (0, 0), (0, 0), (0, 40)], 0.0)
n = ttnn.to_torch(no)
d = (n != tp(x, [(0, 0), (0, 0), (0, 0), (0, 40)], 0.0)).nonzero()
print("C auto ndiff", d.shape[0])
ttnn.close_device(dev)
