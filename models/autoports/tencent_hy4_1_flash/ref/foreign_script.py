"""How likely are tokens in a foreign script (Chinese, Cyrillic, ...) inside English text: fp32 against the boards or the boards' number formats?

Expected count = sum over positions of the probability, at the card's temperature 0.9 and top_p 1.0, of all tokens that hold such a character. Positions: written by the model,
the token before is not such a token itself. Reads stored logits only (host).
Rule, fixed 2026-12-28 00:27Z before the first number: a defect of the build if its expected count is more than 1.5 times fp32's over all texts together and the difference in pairs is above two standard errors
(blocks of 64 positions). usage: python ref/foreign_script.py <work>"""
import re, sys
import numpy as np
from transformers import AutoTokenizer

T = 0.9
SNAP = "/home/ttuser/bringup-hy41-opus56/hf/hub/models--tencent--Hy4.1-flash/snapshots/e08355106a4203e212bc512c809912a28d2509ff"
F = re.compile(r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
tok = AutoTokenizer.from_pretrained(SNAP)


def mass(L, rows, ids):
    out = []
    for i in range(0, len(rows), 128):
        x = np.asarray(L[rows[i:i + 128]], np.float32) / T
        x -= x.max(1, keepdims=True)
        np.exp(x, out=x)
        out.append(x[:, ids].sum(1) / x.sum(1))
    return np.concatenate(out)


def line(name, a, b):
    d = b - a
    k = [d[i:i + 64].sum() for i in range(0, len(d), 64)]
    se = np.std(k, ddof=1) * len(k) ** 0.5
    print(f"{name:34s} {len(a):6d} positions  fp32 {a.sum():.3f}  other {b.sum():.3f}  ratio {b.sum() / a.sum():.2f}  difference {d.sum():+.3f} +-{se:.3f}  largest single {a.max():.3f} {b.max():.3f}", flush=True)


def main(W):
    ids = None
    A, B = [], []
    for t in ("own_chem", "own_quantum", "own_phys", "own_bio", "own_131k_b"):
        g = f"{W}/goldens/{t}/"
        ref = np.load(g + "logits.npy", mmap_mode="r")
        pos, toks, own = (np.load(g + f).reshape(-1) for f in ("logit_positions.npy", "tokens.npy", "model_mask.npy"))
        if ids is None:
            ids = np.array([i for i in range(ref.shape[1]) if F.search(tok.decode([i]))])
            print(len(ids), "of", ref.shape[1], "tokens hold such a character")
        alien = np.isin(toks, ids)
        ok = np.array([p + 1 < len(toks) and bool(own[p + 1]) and not alien[p] for p in pos])
        others = []
        if t == "own_131k_b":
            n = len(np.load(g + "formats_all.npy", mmap_mode="r"))
            for f in ("formats_none", "formats_all", "formats_plain"):
                others.append((f, np.load(g + f + ".npy", mmap_mode="r"), n))
        else:
            z = np.load(f"{W}/own/device_{t}.npz")
            k = [x for x in z.files if z[x].ndim == 2 and z[x].shape[1] >= len(ids)]
            print(t, {x: z[x].shape for x in z.files})
            assert len(k) == 1 and np.array_equal(z["pos"][:len(pos)], pos[:len(z["pos"])]), (z["pos"][:3], pos[:3])
            others.append(("boards, plain experts", z[k[0]], len(z[k[0]])))
        for name, o, n in others:
            rows = np.flatnonzero(ok[:n])
            a, b = mass(ref, rows, ids), mass(o, rows, ids)
            line(f"{t}, {name}", a, b)
            if name in ("formats_all", "boards, plain experts"):
                A.append(a); B.append(b)
    line("all texts", np.concatenate(A), np.concatenate(B))


if __name__ == "__main__":
    main(sys.argv[1])
