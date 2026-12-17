import numpy as np, json, sys

O = "/home/smarton/fasth3/data/t2069/out/full1/frames/"
W, H, N = 1344, 768, 243
y = {
    a: np.memmap(O + a + "-s42.yuv", dtype=np.uint8, mode="r", shape=(N, H * 3 // 2, W))[:, :H, :]
    for a in ("control", "full")
}
from PIL import Image

a0 = np.asarray(
    Image.open("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture/anchor-first.png").convert("L").resize((W, H))
).astype(float)
out = {"anchor_first_luma_mean_fullrange": round(float(a0.mean()), 2)}
for a in y:
    out[a] = {"luma_mean_f%d" % n: round(float(y[a][n].mean()), 2) for n in (0, 8, 24, 121, 242)}
    out[a]["luma_mean_all"] = round(float(np.mean([y[a][n].mean() for n in range(0, N, 3)])), 2)
idx = range(0, N, 3)
c = np.concatenate([y["control"][n].ravel()[::7] for n in idx]).astype(float)
f = np.concatenate([y["full"][n].ravel()[::7] for n in idx]).astype(float)
out["pcc_luma_sampled"] = round(float(np.corrcoef(c, f)[0, 1]), 4)
out["mean_abs_diff_luma_sampled"] = round(float(np.abs(c - f).mean()), 2)
print(json.dumps(out))
