"""edge1194.py: support for the wake's read of the crops (not part of the rule). For each of the rule's windows at one
frame of the stills (decoded served export), split the Laplacian energy of HyperFlow's and LightX2V's frame into edge
pixels and flat pixels, so a gap that sits on edges (letters, object outlines) can be told from one that sits in flat
areas (grain). The masks are neutral: from the gradient of the mean of the two clips' gray frames (3x3 mean first);
edge = the top 20 % of that gradient in the window, grown by 1 px; flat = pixels whose 5x5 neighbourhood stays under the
window's median gradient. Also writes, per window, one picture: |Laplacian| of HyperFlow, |Laplacian| of LightX2V (same
gain), LightX2V minus HyperFlow (gray, x8 around 128) and the edge mask, each at 3x nearest neighbour.
Reads stills/*.png only, writes to --out. Run with -I."""
import argparse, json, pathlib
import numpy as np
from PIL import Image

WINDOWS = {"sign text": (1150, 300, 192), "leaves": (0, 270, 192), "centre": (576, 288, 192)}  # the rule's, on 1344x768


def gray(p):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def box(x, k):  # k x k mean, edges repeated
    r = k // 2; p = np.pad(x, r, mode="edge"); out = np.zeros_like(x)
    for dy in range(k):
        for dx in range(k):
            out += p[dy:dy + x.shape[0], dx:dx + x.shape[1]]
    return out / (k * k)


def lap(x):  # 4-neighbour Laplacian, edges repeated
    p = np.pad(x, 1, mode="edge")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * x


def grad(x):
    p = np.pad(x, 1, mode="edge")
    return np.hypot((p[1:-1, 2:] - p[1:-1, :-2]) / 2, (p[2:, 1:-1] - p[:-2, 1:-1]) / 2)


def grow(m, k, fn):  # max (grow) or min (shrink) over k x k
    r = k // 2; p = np.pad(m, r, mode="edge"); out = p[r:r + m.shape[0], r:r + m.shape[1]].copy()
    for dy in range(k):
        for dx in range(k):
            out = fn(out, p[dy:dy + m.shape[0], dx:dx + m.shape[1]])
    return out


def up(x, s):
    return np.repeat(np.repeat(x, s, 0), s, 1)


a = argparse.ArgumentParser(); a.add_argument("--stills", required=True); a.add_argument("--out", required=True)
a.add_argument("--frame", type=int, default=24); a = a.parse_args()
st = pathlib.Path(a.stills); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
pic = gray(st / "start-picture.png"); res = {}
for side in ("cpu", "twin"):
    hf = gray(st / f"{side}-hyperflow-8fwd.f{a.frame:03d}.png"); lx = gray(st / f"{side}-lightx2v-4fwd.f{a.frame:03d}.png")
    for wn, (x0, y0, s) in WINDOWS.items():
        w = lambda x: x[y0:y0 + s, x0:x0 + s]
        g = w(grad(box((hf + lx) / 2, 3))); edge = grow(g >= np.quantile(g, 0.8), 3, np.maximum)
        flat = grow(g, 5, np.maximum) < np.median(g)
        L = {"start picture": w(lap(pic)), "HyperFlow": w(lap(hf)), "LightX2V": w(lap(lx))}
        G = {"HyperFlow": w(grad(hf)), "LightX2V": w(grad(lx))}
        row = {"edge share of pixels": round(float(edge.mean()), 3), "flat share of pixels": round(float(flat.mean()), 3)}
        for name, m in (("edge", edge), ("flat", flat), ("all", np.ones_like(edge))):
            e = {k: float((v[m] ** 2).mean()) for k, v in L.items()}
            row[name] = {"laplacian energy": {k: round(v, 2) for k, v in e.items()},
                         "LightX2V / HyperFlow": round(e["LightX2V"] / e["HyperFlow"], 3),
                         "share of the window's energy, HyperFlow": round(float((L["HyperFlow"][m] ** 2).sum() / (L["HyperFlow"] ** 2).sum()), 3),
                         "share of the window's energy, LightX2V": round(float((L["LightX2V"][m] ** 2).sum() / (L["LightX2V"] ** 2).sum()), 3)}
        row["mean gradient on edge pixels"] = {k: round(float(v[edge].mean()), 3) for k, v in G.items()}
        row["mean gradient on edge pixels"]["LightX2V / HyperFlow"] = round(float(G["LightX2V"][edge].mean() / G["HyperFlow"][edge].mean()), 3)
        # the part of the whole-window gap (energy LightX2V minus HyperFlow) that sits on edge pixels and on flat ones
        gap = (L["LightX2V"] ** 2 - L["HyperFlow"] ** 2)
        row["gap LightX2V - HyperFlow, share on edge pixels"] = round(float(gap[edge].sum() / gap.sum()), 3) if abs(gap.sum()) > 1e-9 else None
        row["gap LightX2V - HyperFlow, share on flat pixels"] = round(float(gap[flat].sum() / gap.sum()), 3) if abs(gap.sum()) > 1e-9 else None
        res[f"{side} {wn}"] = row
        gain = 255 / max(np.quantile(np.abs(L["LightX2V"]), 0.995), 1e-6)
        tiles = [np.clip(np.abs(L["HyperFlow"]) * gain, 0, 255), np.clip(np.abs(L["LightX2V"]) * gain, 0, 255),
                 np.clip(128 + 8 * (w(lx) - w(hf)), 0, 255), edge * 255.0 * 0.6 + flat * 255.0 * 0.25]
        t = [up(x.astype(np.uint8), 3) for x in tiles]
        sep = np.full((t[0].shape[0], 4), 255, np.uint8); seph = np.full((4, t[0].shape[1] * 2 + 4), 255, np.uint8)
        img = np.vstack([np.hstack([t[0], sep, t[1]]), seph, np.hstack([t[2], sep, t[3]])])
        name = out / f"{side}.{wn.replace(' ', '-')}.f{a.frame:03d}.edges.png"; Image.fromarray(img).save(name); print(name, img.shape)
(out / f"edge-split.f{a.frame:03d}.json").write_text(json.dumps(res, indent=1) + "\n")
for k, r in res.items():
    print(f"{k}: LightX2V / HyperFlow Laplacian energy all {r['all']['LightX2V / HyperFlow']}, edge pixels {r['edge']['LightX2V / HyperFlow']}, "
          f"flat pixels {r['flat']['LightX2V / HyperFlow']}; gradient on edge pixels {r['mean gradient on edge pixels']['LightX2V / HyperFlow']}; "
          f"the gap's share on edge pixels {r['gap LightX2V - HyperFlow, share on edge pixels']}, on flat {r['gap LightX2V - HyperFlow, share on flat pixels']} "
          f"(edge pixels {r['edge share of pixels']}, flat {r['flat share of pixels']} of the window)")
