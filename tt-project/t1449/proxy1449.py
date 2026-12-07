#!/usr/bin/env python3
"""proxy1449.py: the chroma a final latent decodes to, read from the latent by a linear fit (no decode).

proxy1449.py PICTURE OUTDIR FIT_STEM... -- STEM   (stems without the suffix; a FIT_STEM ending in .u is a hand-off)

Fit: block means of U - 128, V - 128 and Y of each decoded clip (one latent pixel = 16 x 16 frame pixels; latent
frame t against frame round(3.4 t)) on the 24 latent channels plus one, least squares over every fit clip. Then
the fit predicts the chroma of STEM's final latent as it is and after each match of the driver (_post: pm, ps, pk,
pw). Rows: chroma magnitude over the frame minus a one-block border, as ratio to the picture's TV-range copy read
the same way (block means). A fit is a proxy: it ranks the matches before a device job, it is not a rule row."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, H, LH, LW, C = 1344, 768, 48, 84, 24
LF = (0, 1, 2, 3, 4, 6, 9, 15, 30, 50, 71)


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def unpatch(rows, h=LH, w=LW):
    t = rows.shape[0] // (h * w // 4)
    return rows.reshape(t, h // 2, w // 2, C, 2, 2).transpose(3, 0, 1, 4, 2, 5).reshape(C, t, h, w)


def blocks(p, k):
    h, w = p.shape
    return p.reshape(h // k, k, w // k, k).mean((1, 3))


def frame(yuv, f):
    n = W * H * 3 // 2
    with open(yuv, "rb") as fh:
        fh.seek(n * f)
        a = np.frombuffer(fh.read(n), np.uint8).astype(np.float32)
    y, u, v = a[: W * H].reshape(H, W), a[W * H : W * H * 5 // 4], a[W * H * 5 // 4 :]
    return np.stack(
        [blocks(u.reshape(H // 2, W // 2), 8) - 128, blocks(v.reshape(H // 2, W // 2), 8) - 128, blocks(y, 16)]
    )


def mag(uvy):  # chroma magnitude over the frame minus a one-block border
    return float(np.hypot(uvy[0], uvy[1])[1:-1, 1:-1].mean())


def lum(uvy):
    return float(uvy[2][1:-1, 1:-1].mean())


def main():
    pic, outdir, rest = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    fit, stem = rest[: rest.index("--")], rest[rest.index("--") + 1]
    s = mod("sat1449", HERE / "sat1449.py")
    py, pu, pv = s.picture_yuv(pic, W, H)  # Y at half size, U, V
    ref = mag(np.stack([blocks(pu, 8) - 128, blocks(pv, 8) - 128, blocks(py, 8)]))
    yref = lum(np.stack([blocks(pu, 8), blocks(pv, 8), blocks(py, 8)]))
    xs, ys, meas = [], [], {}
    for st in fit:
        hand = st.endswith(".u")
        base = st[:-2] if hand else st
        lat = unpatch(np.load(base + (".up.npy" if hand else ".lat.npy")))[:, -72:]
        got = {t: frame(st + ".yuv", round(3.4 * t)) for t in range(0, 72, 2)}
        for t, g in got.items():
            xs.append(lat[:, t].reshape(C, -1).T)
            ys.append(g.reshape(3, -1).T)
        fr = {t: frame(st + ".yuv", round(3.4 * t)) for t in LF}
        meas[st.rsplit("/", 1)[-1]] = (lat, {t: mag(fr[t]) / ref for t in LF}, {t: lum(fr[t]) - yref for t in LF})
    x = np.concatenate(xs)
    x1 = np.concatenate([x, np.ones((len(x), 1), np.float32)], 1)
    y = np.concatenate(ys)
    coef, *_ = np.linalg.lstsq(x1, y, rcond=None)
    r2 = 1 - ((x1 @ coef - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)

    def pred(lat, t, y=False):
        z = np.concatenate([lat[:, t].reshape(C, -1).T, np.ones((LH * LW, 1), np.float32)], 1) @ coef
        z = z.T.reshape(3, LH, LW)
        return lum(z) - yref if y else mag(z) / ref

    out = [f"fit over {len(fit)} clips, {len(x)} latent pixels: R2 of U, V, Y = " + " ".join(f"{v:.3f}" for v in r2)]
    out.append("chroma / picture by latent frame (frame = 3.4 x): " + " ".join(f"{t:6d}" for t in LF))
    for name, (lat, m, ym) in meas.items():
        out.append(f"  {name[-22:]:22s} measured " + " ".join(f"{m[t]:6.3f}" for t in LF))
        out.append(f"  {'':22s} fit      " + " ".join(f"{pred(lat, t):6.3f}" for t in LF))
        out.append(f"  {'':22s} y - pic  " + " ".join(f"{ym[t]:6.1f}" for t in LF))
        out.append(f"  {'':22s} y fit    " + " ".join(f"{pred(lat, t, True):6.1f}" for t in LF))
    import torch  # the driver's own matches

    src = (HERE / "drive_t1449.py").read_text()
    ns = {"torch": torch}
    exec(src[src.index("def _post(") : src.index("INJECT = (")], ns)  # the _post function alone
    full = np.load(stem + ".lat.npy")
    z = torch.from_numpy(unpatch(full)[None, :, -72:].copy())
    a = torch.from_numpy(unpatch(np.load(stem + ".small.npy"), 32, 56)[None].copy())
    k = torch.from_numpy(
        unpatch(full[: LH * LW // 4])[:, 0].copy()
    )  # the request's keyframe rows (clean picture latent)
    up = torch.from_numpy(unpatch(np.load(stem + ".up.npy"))[None].copy())
    rows = {"as it is": z, "hand-off (up)": up}
    for tag in ("pm", "ps", "pk", "pw"):
        rows[tag] = ns["_post"](tag, z, a, k)
    rows["um: mean of the hand-off"] = z - z.mean((3, 4), keepdim=True) + up.mean((3, 4), keepdim=True)
    lin = torch.from_numpy(coef[:C].T.copy()).float()  # [3, 24]: U, V, Y of one latent step per channel
    for tag, refm in (("pmc", a), ("umc", up)):  # the same mean, moved only where it changes U and V and not Y
        d = (refm.mean((3, 4)) - z.mean((3, 4)))[0].T  # [F, 24]
        want = d @ lin.T
        want[:, 2] = 0
        rows[f"{tag}: chroma part of the mean"] = z + (want @ torch.linalg.pinv(lin).T).T[None, :, :, None, None]
    out.append(f"{stem.rsplit('/', 1)[-1]}: the fit's chroma / picture of the final latent after each match")
    for name, v in rows.items():
        out.append(f"  {name:26s} " + " ".join(f"{pred(v[0].numpy(), t):6.3f}" for t in LF))
        out.append(f"  {'  y - picture':26s} " + " ".join(f"{pred(v[0].numpy(), t, True):6.1f}" for t in LF))
    kz = np.concatenate([k.reshape(C, -1).T.numpy(), np.ones((LH * LW, 1), np.float32)], 1) @ coef
    out.append(f"  clean picture latent (keyframe rows): {mag(kz.T.reshape(3, LH, LW)) / ref:.3f}")
    text = "\n".join(out)
    print(text)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "proxy.txt").write_text(text + "\n")
    (outdir / "proxy-coef.json").write_text(json.dumps({"coef": coef.tolist(), "r2": r2.tolist(), "ref": ref}))


if __name__ == "__main__":
    main()
