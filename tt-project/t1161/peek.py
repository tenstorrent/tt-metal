import sys, torch, json
from pathlib import Path
D = Path("/home/smarton/fasth3/data/t1124")
st = torch.load(D / "ref-r3/text-state.pt", weights_only=True)
print(type(st), list(st))
for k, v in st["values"].items():
    if isinstance(v, torch.Tensor):
        print(k, tuple(v.shape), v.dtype, float(v.float().std()), float(v.float().abs().max()))
    elif isinstance(v, (list, tuple)):
        print(k, type(v), len(v), [ (tuple(x.shape), x.dtype) if isinstance(x, torch.Tensor) else type(x) for x in v][:6])
    else:
        print(k, type(v), str(v)[:200])
print(st["kwargs_mapping"])
f0 = torch.load(D / "ref-r3/forward00.pt", weights_only=True)
for k, v in f0.items():
    print(k, tuple(v.shape) if isinstance(v, torch.Tensor) else v, v.dtype if isinstance(v, torch.Tensor) else "")
ours = torch.load(D / "out/lx.d/lx.d-c4-s42.fwd.pt", weights_only=True)
print(len(ours), [tuple(x.shape) for x in ours], ours[0].dtype)
f1 = torch.load(D / "ref-r3/forward01.pt", weights_only=True)
rec = json.loads((D / "out/lx.d/lx.d-c4-s42.json").read_text())
print({k: rec[k] for k in ("video_sigmas", "audio_sigmas", "noise", "pattern_ran", "decode_geometry", "lines")})
x0, x1 = f0["x"].reshape(-1, 96), f1["x"].reshape(-1, 96)
video = x0.shape[0]
o1 = ours[0].float().reshape(-1, 96)[:video]
def both(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 5), round(float((a - b).norm() / b.norm()), 4)
print("state after fwd1 (pcc, rel)", both(o1, x1))
print("update fwd1", both(o1 - x0, x1 - x0))
# velocity: v from reference vs implied
dt = 0.9473684430122375 - 1.0
v_ref = f0["v"].reshape(-1, 96)
print("ref v vs (x1-x0)/dt", both((x1 - x0) / dt, v_ref))
v_ours = (o1 - x0) / dt
print("our v vs ref v", both(v_ours, v_ref))
print("v_ref std", float(v_ref.std()), "v_ours std", float(v_ours.std()), "noise std", float(x0.std()))
# per-channel and per-frame
d = (v_ours - v_ref)
print("rel by channel-group(first 8 ch):", [round(float(d[:, i].norm() / v_ref[:, i].norm()), 3) for i in range(8)])
# rows: 37 frames * 8 * 14 = 4144 
T, H, W = 37, 8, 14
dr = d.reshape(T, H, W, 96); vr = v_ref.reshape(T, H, W, 96)
print("rel by frame:", [round(float(dr[t].norm() / vr[t].norm()), 3) for t in range(T)])
