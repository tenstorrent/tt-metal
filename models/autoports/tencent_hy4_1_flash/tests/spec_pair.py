"""The verify pass against the one-user program on the served model's own texts, both by their KL to fp32, paired by position. Host only.

  python tests/spec_pair.py     after `tests/test_spec.py 0-41 own ram`; the one-user program's logits: <work>/own/device_<text>.npz (tests/test_model.py)
"""
from pathlib import Path
import numpy as np, torch
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden

WORK = Path("/home/ttuser/bringup-hy41-opus56/work")


def line(name, pos, a, b):
    d, t = a[0] - b[0], 100 * (a[1].astype(float) - b[1].astype(float))
    # neighbours of a text are not independent: the interval from means over runs of 32 positions, where they are longer than that of single ones
    m = [x.mean() for x in np.array_split(d, max(2, len(d) // 32))]
    e = 1.96 * max(d.std() / np.sqrt(len(d)), np.std(m, ddof=1) / np.sqrt(len(m)))
    print(f"RES {name}: {len(d)} positions, KL / top-1: pass {a[0].mean():.4f} / {100 * a[1].mean():.2f}, one user {b[0].mean():.4f} / {100 * b[1].mean():.2f}; KL pass - one user {d.mean():+.5f}, "
          f"95% interval {d.mean() - e:+.5f} to {d.mean() + e:+.5f}{'' if d.mean() - e <= 0 <= d.mean() + e else ' (without 0)'}; top-1 {t.mean():+.2f} points", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    z, al = np.load(WORK / "spec" / "own_pass.npz"), []
    for name in ("own_chem", "own_quantum", "own_phys", "own_bio"):
        g, one = Golden(name), np.load(WORK / "own" / f"device_{name}.npz")
        pos, at = z[f"{name}_pos"], {int(p): i for i, p in enumerate(np.asarray(g.logit_positions()))}
        assert (one["pos"] == pos).all()
        b = [np.asarray(x) for x in metrics.compare(np.asarray(g.logits()[[at[int(p)] for p in pos]]), one["logits"])]
        a = [z[f"{name}_kl"], z[f"{name}_top1"]]
        al.append((pos, a, b))
        line(name, pos, a, b)
        for what, q in (("below 2048", pos < 2048), ("from 2048 on", pos >= 2048)):
            if q.any():
                line(f"{name} {what}", pos[q], [x[q] for x in a], [x[q] for x in b])
    pos, a, b = np.concatenate([x[0] for x in al]), *([np.concatenate([x[i][j] for x in al]) for j in (0, 1)] for i in (1, 2))
    line("together", pos, a, b)
    for what, q in (("below 2048", pos < 2048), ("from 2048 on", pos >= 2048)):
        line(f"together {what}", pos[q], [x[q] for x in a], [x[q] for x in b])
