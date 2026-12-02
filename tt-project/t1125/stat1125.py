"""stat1125.py <twin folder> <out.txt>: the hedgehog twins (448x256, seed 44) of one label beside the ComfyUI reference R2.

Per LCM arm (l own step noise, c the reference's step noise, n own step noise from seed + 2, p arm c with
ComfyUI's RoPE frequencies): the clean estimate of each
forward against the reference's same forward and against arm l's; the final rows of every arm against each other and the
reference's last kept forward; and how far each latent moves from the start frame (PCC of latent frames 6-36 with frame 0).
CPU only, reads files, writes one text file. Run with -I through fasth3-cpu.
"""
import sys
from pathlib import Path

import numpy as np
import torch

REF = Path("/home/smarton/fasth3/data/t1125/ref/ex4-s44")


def pcc(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def rows(x):  # (1, 24, T, 16, 28) latent -> frame-major rows of 96, as the model patchifies
    x = torch.from_numpy(x).float()
    b, c, t, h, w = x.shape
    return x.reshape(b, c, t, 1, h // 2, 2, w // 2, 2).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(-1, c * 4).numpy()


def still(v):
    f = v.reshape(37, 112, 96)
    return float(np.mean([pcc(f[t], f[0]) for t in range(6, 37)]))


def main():
    folder, target = Path(sys.argv[1]), Path(sys.argv[2])
    label = folder.name
    ref = [rows(np.load(p)) for p in (REF / f"x0-{n}-video.npy" for n in range(8)) if p.exists()]
    out = [f"{label}: hedgehog twins against R2 ({len(ref)} reference forwards kept); PCC over the 4144 video rows"]
    clean, fin = {}, {}
    for arm in "lcpne":
        stem = folder / f"{label}-ex4r-r-f8-{arm}-s44"
        if (stem.parent / (stem.name + ".lat.npy")).exists():
            fin[arm] = np.load(stem.parent / (stem.name + ".lat.npy"))[112:]
        if (stem.parent / (stem.name + ".fwd.pt")).exists():
            f = torch.load(stem.parent / (stem.name + ".fwd.pt"), map_location="cpu")
            clean[arm] = [(e["sample"] + e["sigma"] * e["model_output"]).numpy() for e in f["video"]]
    for arm, cl in clean.items():
        out.append(f" arm {arm} clean estimate, forward n against the reference's forward n: " + " ".join(f"{pcc(cl[n], ref[n]):.4f}" for n in range(min(len(cl), len(ref)))))
        out.append(f" arm {arm} clean estimate, forward n against forward n-1: " + " ".join(f"{pcc(cl[n], cl[n - 1]):.3f}" for n in range(1, len(cl))))
        if arm != "l" and "l" in clean:
            out.append(f" arm {arm} against arm l, forward n: " + " ".join(f"{pcc(cl[n], clean['l'][n]):.3f}" for n in range(min(len(cl), len(clean["l"])))))
    arms = sorted(fin)
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            out.append(f" final rows {a} against {b}: {pcc(fin[a], fin[b]):.4f}")
        if ref:
            out.append(f" final rows {a} against the reference's forward {len(ref)}: {pcc(fin[a], ref[-1]):.4f}")
    out.append(" frames 6-36 against frame 0 (1 = a still clip): " + ", ".join(
        [f"reference forward {n + 1} {still(r):.3f}" for n, r in enumerate(ref) if n in (0, 1, len(ref) - 1)]
        + [f"arm {a} forward {n + 1} {still(cl[n]):.3f}" for a, cl in clean.items() for n in (0, 1)]
        + [f"arm {a} final {still(v):.3f}" for a, v in fin.items()]))
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(out) + "\n")
    tmp.rename(target)
    print("\n".join(out))


if __name__ == "__main__":
    main()
