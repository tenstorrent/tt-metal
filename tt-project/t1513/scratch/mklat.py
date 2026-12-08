import sys, numpy as np
rows = np.load(sys.argv[1]).astype(np.float32)
print("rows", rows.shape)
r = rows[1008:]
F, H, W, C = 32, 48, 84, 24
x = r.reshape(F, H // 2, W // 2, C, 2, 2)  # f h w c ph pw  (patch (1,2,2))
x = x.transpose(3, 0, 1, 4, 2, 5).reshape(1, C, F, H, W)
print(x.shape, x.mean(), x.std())
np.save(sys.argv[2], x)
ref = np.load(sys.argv[3]).astype(np.float32)
print("ref", ref.shape, ref.mean(), ref.std())
d = x - ref
print("rel diff", np.linalg.norm(d) / np.linalg.norm(ref), "corr", np.corrcoef(x.ravel(), ref.ravel())[0, 1])
print("per-frame corr", [round(float(np.corrcoef(x[0, :, f].ravel(), ref[0, :, f].ravel())[0, 1]), 3) for f in range(0, 32, 4)])
