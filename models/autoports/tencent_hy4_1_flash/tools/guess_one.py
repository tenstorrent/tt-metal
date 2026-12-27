"""One user: how many of a step's 16 experts per layer a guess made before the router has them right (no boards).

  python tools/guess_one.py

Routes: tools/guess_hits.py. A guess that is right saves one of the 16 reads behind the router, a wrong one costs a read: 124,416 B for one reader, 1.94 us of all banks.
last: the experts of the token before; ranked: s = s - s / 16 + 128 for the chosen ones (the 16-user hub's rule), best n."""
import json

import numpy as np
from guess_hits import WORK, goldens, load
from safetensors import safe_open


def full(d):
    """as load(), but only the layers that hold all texts of sources.json (calib_gen has grown since: from layer 12 on not all of them)"""
    src = json.load(open(f"{WORK}/{d}/sources.json"))["sequences"]
    at, layers = np.cumsum([0] + [s["T"] for s in src]), {}
    for l in range(1, 42):
        with safe_open(f"{WORK}/{d}/layer_{l:02d}.safetensors", "np") as f:
            if f.get_slice("top_ids").get_shape()[0] == at[-1]:
                layers[l] = f.get_tensor("top_ids").astype(np.int64)
    return src, at, layers


if __name__ == "__main__":
    own, gen = load("calib_own"), full("calib_gen")
    for name, (src, at, layers), want in (("own texts", own, lambda s: True), ("generated replies", gen, lambda s: s["kind"] == "generated"), ("golden texts", goldens(), lambda s: True)):
        n = [i for i, s in enumerate(src) if want(s) and s["T"] > 300]
        rows = []
        for l, ids in sorted(layers.items()):
            last, rank, tok = [], [], 0
            for i in n:
                x = ids[at[i] : at[i + 1]][-1500:]
                on = np.zeros((len(x), 512), bool)
                np.put_along_axis(on, x, True, 1)
                last.append((on[1:] & on[:-1]).sum(1))
                s = np.zeros(512, np.int64)
                h = np.zeros((len(x), 3), int)
                for t in range(len(x)):
                    b = np.argsort(-s, kind="stable")[:16]
                    hit = on[t, b] & (s[b] > 0)
                    h[t] = hit[:4].sum(), hit[:8].sum(), hit.sum()
                    s = s - (s >> 4) + 128 * on[t]
                rank.append(h[64:])
            last, rank = np.concatenate(last), np.concatenate(rank)
            rows.append([last.mean(), *rank.mean(0)])
        r = np.array(rows)
        m = r.mean(0)
        print(f"{name}: {len(n)} texts, layers {min(layers)}-{max(layers)} ({len(layers)}): of the 16 of the token before {m[0]:.2f} right (by layer {r[:, 0].min():.1f} to {r[:, 0].max():.1f}); "
              f"ranked: of 4 {m[1]:.2f}, of 8 {m[2]:.2f}, of 16 {m[3]:.2f}", flush=True)
