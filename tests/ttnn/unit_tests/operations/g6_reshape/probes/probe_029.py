import sys, torch, ttnn

sys.path.insert(0, "/tmp/g6c")
from emu import bf8_quant_rows

device = ttnn.open_device(device_id=0)
torch.manual_seed(1)
ins, outs = (1, 64, 24), (1, 32, 48)
t = torch.randn(ins) * torch.pow(2.0, torch.randint(-6, 7, ins).float())
x = ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
xin = ttnn.to_torch(x).float()
ref = ttnn.to_torch(ttnn.reshape(x, list(outs))).float()
y = xin.reshape(outs)
yp = torch.zeros(1, 32, 64)
yp[..., :48] = y
q, _ = bf8_quant_rows(yp.reshape(1, 32, 4, 16), "half_up")
q = q.reshape(1, 32, 64)[..., :48]
bad = q.view(torch.int32) != ref.view(torch.int32)
rows = bad.nonzero()
shown = set()
for r in rows[:40]:
    h, w = r[1].item(), r[2].item()
    fr = (h, w // 16)
    if fr in shown:
        continue
    shown.add(fr)
    if len(shown) > 6:
        break
    seg = yp[0, h, (w // 16) * 16 : (w // 16) * 16 + 16]
    print("row", fr)
    print(" in  ", [f"{v:.6g}" for v in seg.tolist()])
    print(" ref ", [f"{v:.6g}" for v in ref[0, h, (w // 16) * 16 : (w // 16) * 16 + 16].tolist()])
    print(" emu ", [f"{v:.6g}" for v in q[0, h, (w // 16) * 16 : (w // 16) * 16 + 16].tolist()])
ttnn.close_device(device)
