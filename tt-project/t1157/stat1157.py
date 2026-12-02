"""stat1157.py <out.txt>: the text-scene twins (case c4, 448x256, seed 42) of task 1125 beside the ComfyUI reference.

Labels v1t.r (blx04 job 141, the four speed defaults on) and v1t.rb (job 168, the four off). Arms: c = LCM fed the
reference's start and step noise, l = LCM with its own step noise, e = Euler (final rows only). Per LCM arm the clean
estimate of each forward against the reference's same forward; the two labels' arm c against each other; how far the
reference itself moves from forward to forward; every pair of final latents; arm c's final latent per latent frame.
Adapted from tt-project/t1125/stat1125.py (the hedgehog's). CPU only, reads files, writes one text file.
Run with -I through fasth3-cpu from a folder that holds no downloaded tree.
"""
import sys
from pathlib import Path

import numpy as np
import torch

REF = Path("/home/smarton/fasth3/data/t1125/ref/text-c4")
OUT = Path("/home/smarton/fasth3/data/t1125/out")
LABELS = (("v1t.rb", "job 168, four off"), ("v1t.r", "job 141, four on"))


def pcc(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def rows(x):  # (1, 24, T, 16, 28) latent -> frame-major rows of 96, as the model patchifies
    x = torch.from_numpy(x).float()
    b, c, t, h, w = x.shape
    return x.reshape(b, c, t, 1, h // 2, 2, w // 2, 2).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(-1, c * 4).numpy()


def main():
    target = Path(sys.argv[1])
    ref = [rows(np.load(REF / f"x0-{n}-video.npy")) for n in range(8)]
    nrows = ref[0].shape[0]
    out = [f"text scene c4 seed 42: twins against ComfyUI's run ({len(ref)} reference forwards); PCC over the {nrows} video rows of 96",
           " reference clean estimate, forward n against forward n-1: " + " ".join(f"{pcc(ref[n], ref[n - 1]):.3f}" for n in range(1, 8)),
           " reference clean estimate, forward n against its forward 8: " + " ".join(f"{pcc(ref[n], ref[7]):.3f}" for n in range(8))]
    clean, fin = {}, {}
    for label, _ in LABELS:
        for arm in "cle":
            stem = OUT / label / f"{label}-c4r-r-f8-{arm}-s42"
            lat = stem.parent / (stem.name + ".lat.npy")
            fwd = stem.parent / (stem.name + ".fwd.pt")
            if lat.exists():
                v = np.load(lat)
                assert v.shape == ref[0].shape, (lat, v.shape)
                fin[(label, arm)] = v
            if fwd.exists():
                f = torch.load(fwd, map_location="cpu", weights_only=True)
                clean[(label, arm)] = [(e["sample"] + e["sigma"] * e["model_output"]).float().numpy().reshape(nrows, -1) for e in f["video"]]
    for label, what in LABELS:
        out.append(f"{label} ({what})")
        for arm in "cl":
            cl = clean.get((label, arm))
            if cl is None:
                continue
            out.append(f" arm {arm} clean estimate, forward n against the reference's forward n: " + " ".join(f"{pcc(cl[n], ref[n]):.4f}" for n in range(8)))
            out.append(f" arm {arm} clean estimate, forward n against forward n-1: " + " ".join(f"{pcc(cl[n], cl[n - 1]):.3f}" for n in range(1, 8)))
        if (label, "c") in clean and (label, "l") in clean:
            out.append(" arm c against arm l, forward n: " + " ".join(f"{pcc(clean[(label, 'c')][n], clean[(label, 'l')][n]):.3f}" for n in range(8)))
    a, b = clean.get(("v1t.rb", "c")), clean.get(("v1t.r", "c"))
    if a and b:
        out.append("arm c, four off against four on (same start and step noise, device against device), forward n: "
                   + " ".join(f"{pcc(a[n], b[n]):.4f}" for n in range(8)))
    a, b = clean.get(("v1t.rb", "l")), clean.get(("v1t.r", "l"))
    if a and b:
        out.append("arm l, four off against four on (same start noise, each its own step noise stream), forward n: "
                   + " ".join(f"{pcc(a[n], b[n]):.4f}" for n in range(8)))
    out.append("final latents, every pair (R = the reference's forward 8):")
    keys = sorted(fin)
    for i, k in enumerate(keys):
        out.append(f" {k[0]} {k[1]} against R: {pcc(fin[k], ref[7]):.4f}" + "".join(
            f" | {m[0]} {m[1]}: {pcc(fin[k], fin[m]):.4f}" for m in keys[i + 1:]))
    for label, what in LABELS:
        if (label, "c") in fin:
            f, r = fin[(label, "c")].reshape(32, -1), ref[7].reshape(32, -1)
            out.append(f"{label} arm c final against R, per latent frame 0-31: " + " ".join(f"{pcc(f[t], r[t]):.2f}" for t in range(32)))
            out.append(f"{label} arm c final: mean {fin[(label, 'c')].mean():+.4f} std {fin[(label, 'c')].std():.4f} (R: mean {ref[7].mean():+.4f} std {ref[7].std():.4f})")
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n")
    tmp.rename(target)
    print("\n".join(out))


if __name__ == "__main__":
    main()
