import torch, ttnn
from ttnn.operations.g6_pad import g6_pad

dev = ttnn.open_device(device_id=0)
nat = ttnn._ttnn.operations.data_movement.pad_force_native


def bits(t):
    return t.contiguous().view(torch.int16) if t.dtype == torch.bfloat16 else t.contiguous().view(torch.int32)


for shape, pairs, dt, tdt, v in [
    ((1, 1, 1, 1985), [(0, 0), (0, 0), (0, 0), (49290, 0)], ttnn.bfloat16, torch.bfloat16, 0),
    ((1, 1, 1, 1985), [(0, 0), (0, 0), (0, 0), (100, 20)], ttnn.bfloat16, torch.bfloat16, 0.5),
    ((1, 2, 4, 64), [(0, 0), (1, 0), (2, 1), (16, 16)], ttnn.bfloat16, torch.bfloat16, 0.5),
    ((1, 1, 4, 64), [(0, 0), (0, 0), (0, 0), (32, 0)], ttnn.float32, torch.float32, 0.5),
    ((1, 1, 45, 70), [(0, 0), (0, 0), (0, 30), (0, 30)], ttnn.float32, torch.float32, 1.5),
]:
    x = torch.rand(shape).to(tdt)
    xt = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=dt)
    n = ttnn.to_torch(ttnn.pad(xt, padding=pairs, value=v, use_multicore=False))
    g = ttnn.to_torch(g6_pad(xt, padding=pairs, value=v, use_multicore=False))
    print("A RM single", shape, pairs, dt, "g==nat bits", torch.equal(bits(n), bits(g)))
for dt, tdt, v, pairs, shape in [
    (ttnn.float32, torch.float32, 1.5, [(0, 0), (0, 0), (0, 30), (0, 30)], [1, 1, 45, 70]),
    (ttnn.float32, torch.float32, -7.3, [(0, 0), (0, 0), (0, 30), (0, 30)], [1, 1, 45, 70]),
    (ttnn.float32, torch.float32, 1.5, [(0, 1), (0, 0), (0, 0), (0, 0)], [2, 1, 64, 64]),
    (ttnn.int32, torch.int32, -7, [(0, 0), (0, 0), (0, 30), (0, 30)], [1, 1, 45, 70]),
]:
    x = (torch.rand(shape) * 50).to(tdt)
    xt = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    for ctl in ({"use_multicore": False},):
        n = ttnn.to_torch(nat(xt, pairs, v, **ctl))
        g = ttnn.to_torch(g6_pad(xt, pairs, v, **ctl))
        print("B TILE", dt, v, shape, ctl, "g==nat bits", torch.equal(bits(n), bits(g)))
x = torch.rand([1, 1, 32, 32], dtype=torch.bfloat16)
rm = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
for tgt, pairs in (
    ([1, 1, 64, 64], [[0, 0], [0, 0], [0, 0], [0, 32]]),
    ([1, 1, 64, 64], [[0, 0], [0, 0], [0, 32], [0, 32]]),
    ([1, 1, 96, 64], [[0, 1], [0, 0], [0, 0], [0, 0]]),
):
    xt = ttnn.tilize_with_val_padding(rm, tgt, 7.0)
    try:
        n = ttnn.to_torch(nat(xt, pairs, 0.0))
    except Exception as e:
        print("C", tgt, pairs, "native ERR")
        n = None
    g = ttnn.to_torch(g6_pad(xt, pairs, 0.0))
    print(
        "C", tgt, pairs, "g==nat", None if n is None else torch.equal(bits(n), bits(g)), "g7count", int((g == 7).sum())
    )
ttnn.close_device(dev)
