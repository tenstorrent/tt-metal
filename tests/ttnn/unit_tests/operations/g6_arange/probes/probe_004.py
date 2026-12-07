import torch, ttnn, struct

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))


def rne_int(x, mant):
    if x == 0:
        return 0.0
    s = -1 if x < 0 else 1
    m = abs(x)
    e = m.bit_length() - 1
    if e <= mant:
        return float(x)
    sh = e - mant
    q, r = divmod(m, 1 << sh)
    half = 1 << (sh - 1)
    if r > half or (r == half and q & 1):
        q += 1
    return s * float(q << sh)


def f32_then_bf16(x):
    return rne_int(int(rne_int(x, 23)), 7)


cases = [
    (2**24 + 2**16 + 1 - 8, 2**24 + 2**16 + 9, 1),
    (2**25 + 2**17 + 1 - 8, 2**25 + 2**17 + 9, 1),
    (-(2**24 + 2**16 + 9), -(2**24 + 2**16 - 9), 1),
    (0, 1 << 20, 1),
]
for s, e, st in cases:
    t = ttnn.arange(s, e, st, dtype=ttnn.bfloat16, device=dev)
    v = ttnn.to_torch(ttnn.from_device(t)).reshape(-1).float().tolist()
    xs = list(range(s, e, st))
    d = [rne_int(x, 7) for x in xs]
    w = [f32_then_bf16(x) for x in xs]
    print(
        (s, e, st),
        "direct",
        v == d,
        "via_f32",
        v == w,
        sum(a != b for a, b in zip(v, d)),
        sum(a != b for a, b in zip(v, w)),
    )
    t = ttnn.arange(s, e, st, dtype=ttnn.bfloat16, device=dev, layout=ttnn.TILE_LAYOUT)
    v2 = ttnn.to_torch(ttnn.from_device(t)).reshape(-1).float().tolist()
    print("  tile same", v2 == v)
    t = ttnn.arange(s, e, st, dtype=ttnn.bfloat16)
    v3 = ttnn.to_torch(t).reshape(-1).float().tolist()
    print("  host same", v3 == v)
ttnn.close_mesh_device(dev)
