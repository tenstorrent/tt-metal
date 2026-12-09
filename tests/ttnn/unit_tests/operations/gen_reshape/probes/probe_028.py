import sys, torch, ttnn

sys.path.insert(0, "/tmp/g6c")
from emu import bf8_quant_rows

device = ttnn.open_device(device_id=0)


def emulate(xin, out_shape):
    y = xin.reshape(out_shape).float()
    H, W = y.shape[-2], y.shape[-1]
    Hp, Wp = -(-H // 32) * 32, -(-W // 32) * 32
    yp = torch.zeros(*y.shape[:-2], Hp, Wp)
    yp[..., :H, :W] = y
    res = {}
    for mode in ("trunc", "half_up", "rne"):
        q, ovf = bf8_quant_rows(yp.reshape(*yp.shape[:-1], Wp // 16, 16), mode)
        res[mode] = (q.reshape(yp.shape)[..., :H, :W], ovf)
    return res


torch.manual_seed(1)
cases = [
    ((1, 2, 24), (1, 1, 48)),
    ((1, 1, 185), (1, 1, 185, 1)),
    ((2, 40, 20), (1, 80, 20)),
    ((1, 64, 24), (1, 32, 48)),
    ((3, 7, 40), (1, 21, 40)),
    ((1, 4, 100), (1, 1, 400)),
    ((1, 8, 30), (1, 2, 120)),
]
score = {"trunc": 0, "half_up": 0, "rne": 0}
for i, (ins, outs) in enumerate(cases):
    for trial in range(3):
        t = torch.randn(ins) * torch.pow(2.0, torch.randint(-6, 7, ins).float())
        x = ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        xin = ttnn.to_torch(x).float()
        ref = ttnn.to_torch(ttnn.reshape(x, list(outs))).float()
        res = emulate(xin, outs)
        line = []
        for m, (q, ovf) in res.items():
            nm = (q.view(torch.int32) != ref.view(torch.int32)).sum().item()
            if nm == 0:
                score[m] += 1
            line.append(f"{m}:{nm} ovf={ovf}")
        print(ins, outs, trial, " ".join(line))
print(score)
ttnn.close_device(device)
