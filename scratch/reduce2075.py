import os
import numpy as np

P = "/home/smarton/fasth3-t2075/out/v6/"
z = np.load(P + "regions.npz")


def to_y(rgb):
    r, g, b = np.clip(rgb, 0, 1)
    return np.round(16 + 219 * (0.299 * r + 0.587 * g + 0.114 * b)).astype(np.uint8)


out = {}
for k in z.files:
    a = z[k]
    if k.startswith("out_"):
        print(k, a.shape, a.dtype, "min %.3f max %.3f" % (a.min(), a.max()))
        out["y_" + k] = to_y(a)
    elif k.startswith(("head_", "tail_")):
        print(k, a.shape, a.dtype)
        out["y_" + k] = to_y(a.transpose(1, 0, 2, 3, 4))
    else:
        print(k, a.shape, a.dtype, a if a.size < 8 else "")
        out[k] = a
np.savez_compressed(P + "regions-y.npz", **out)
print("bytes", os.path.getsize(P + "regions-y.npz"))
