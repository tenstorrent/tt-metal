import numpy as np, sys
m = np.load(sys.argv[1])["mask"]
print(m.shape, m.dtype, "density", m.mean().round(4))
S, H, nb, K = m.shape
row = m.reshape(S, H, nb, K).mean(3)  # density per Q block
col = m.reshape(S, H, nb, K).mean(2)  # density per K block
print("row density pct [50, 90, 95, 99, max]", np.percentile(row, [50, 90, 95, 99, 100]).round(3))
for t in (0.5, 0.9, 0.99):
    print(f"rows > {t}: share {(row > t).mean():.4f}; kept blocks in them {m[row > t].sum() / m.sum():.3f}")
print("col density pct [50, 90, 95, 99, max]", np.percentile(col, [50, 90, 95, 99, 100]).round(3))
for t in (0.5, 0.9, 0.99):
    print(f"cols > {t}: share {(col > t).mean():.4f}; kept blocks in them {(m * (col > t)[:, :, None, :]).sum() / m.sum():.3f}")
d = row[0, 0]
print("head 0 shard 0 dense-row indices:", np.nonzero(d > 0.9)[0][:40], "of", nb)
