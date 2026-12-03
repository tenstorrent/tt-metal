import torch, ttnn
from ttnn.operations.aten_typecast import aten_typecast

device = ttnn.open_device(device_id=0)


def run(x, src, dst, hold_src, hold_dst):
    tx = ttnn.from_torch(x.to(hold_src[0]), dtype=hold_src[1], layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(aten_typecast(tx, src=src, dst=dst)).reshape(x.shape)
    exp = x.to(torch.float8_e4m3fn).to(hold_dst)
    same = (out == exp) | (torch.isnan(out) & torch.isnan(exp))
    bad = (~same).flatten().nonzero().flatten()
    print(src, dst, "bad", bad.numel(), "of", x.numel())
    for i in bad[:8].tolist():
        print("   ", x.flatten()[i].item(), "got", out.flatten()[i].item(), "torch", exp.flatten()[i].item())


try:
    s = 2.0**-10
    vals = [
        448.0,
        449.0,
        456.0,
        463.0,
        464.0,
        384.0,
        400.0,
        432.0,
        0.0,
        2 * s,
        s,
        1.5 * s,
        3 * s,
        5 * s,
        14 * s,
        2.0**-6,
        2.0**-6 * (1 + 2.0**-4),
        2.0**-6 * (1 + 3 * 2.0**-4),
        1.0625,
        1.1875,
        1 + 2.0**-4 + 2.0**-10,
        240.0,
        248.0,
        272.0,
        288.0,
        2.0**-30,
        0.1,
        3.14159,
    ]
    t = torch.tensor(vals, dtype=torch.float64).to(torch.float32)
    t = torch.cat([t, -t])
    x = t.repeat(-(-2048 // t.numel()))[:2048].reshape(32, 64)
    run(x, "float32", "float8_e4m3fn", (torch.float32, ttnn.float32), torch.bfloat16)
    allbf = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(256, 256)
    run(allbf, "bfloat16", "float8_e4m3fn", (torch.bfloat16, ttnn.bfloat16), torch.bfloat16)
    i = torch.arange(-600, 600, dtype=torch.int32)
    i = i.repeat(2)[:2048].reshape(32, 64)
    run(i, "int32", "float8_e4m3fn", (torch.int32, ttnn.int32), torch.bfloat16)
finally:
    ttnn.close_device(device)
