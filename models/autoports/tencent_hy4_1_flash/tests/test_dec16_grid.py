"""Do the experts' sums of the 16-user program depend on who sits beside a user? A layer with large experts' outputs, its tokens with the largest ones,
each in many sets of 16, so that its experts fall to other readers every time (u.hpp, OEX).

  python tests/test_dec16_grid.py 8 6 96      layer; a constant that is expected to fail; the one that must hold (T_BIG = 1.5 x 2^m)

Inputs: work/grid/item_<layer>.npz (work/grid/prep.py: fp32 reference on four texts). Compared for a token between sets: (1) the exact sum (fp64, on the
host) over what the 32 matmul cores of a chip hold: a rounding inside a core shows there; (2) the same sum in fp32, on the host, from those very values: what
the owners do before they hand it on as bf16; (3) the streams and (4) the next input, which are what a user gets, from the boards, bit for bit. If the
first constant shows no difference the boards do not show the fault, and the run says so."""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import ROOT
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests import test_dec16 as T
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode16 import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode16.program import M
from pathlib import Path

SETS = 24


def sets(risk):
    """the 16 tokens with the most values at risk together, then 8 of them with 8 others, at random; the same rows as in prep.py"""
    order, rng = np.argsort(-risk, kind="stable"), np.random.default_rng(3)
    large, rest = order[:16], order[16:]
    return [large] + [np.r_[rng.permutation(large)[:8], rng.permutation(rest)[:8]] for _ in range(SETS - 1)]


def main(l, bad, good):
    z = np.load(Path(ROOT).parent / f"grid/item_{l}.npz")
    rows, t0 = sets(z["risk"]), time.time()
    with mesh("FABRIC_1D_RING") as m:
        d = D.Decode16(m, Checkpoint(), [(D.MOE, l)], bail=30_000_000, big=bad)
        for c in (bad, good):
            d.big = lambda _: c
            d._table()
            grid, first, n, diff = c / 1.5 * 2.0**-23, {}, 0, np.zeros(4, int)
            low, high, off, total, users = 0.0, 0.0, 0, 0.0, set()
            for i, r in enumerate(rows):
                T.put_state(d, z["resid_mid"][r], z["ffn_in"][r], z["ffn_hc_post_w"][r], np.arange(16) + 100)
                d.put(D.GRID, M.S_X, np.array([1], np.uint32))
                d.upload()
                d.run(1)
                x = T.Read(d)
                if not T.ok:
                    return
                part = x.parts(d.r.W, M.OEX, 1536)  # [chip, core, row, value]
                low, high, off = min(low, part.min()), max(high, part.max()), off + int((part / grid != np.rint(part / grid)).sum())
                s, q, v, y = part.sum(1), np.zeros((4, 16, 1536), np.float32), x.v().view(np.uint32), x.x().view(np.uint32)
                for k in range(part.shape[1]):
                    q = q + part[:, k].astype(np.float32)
                total = max(total, np.abs(s).max())
                for u, t in enumerate(r):
                    if t not in first:
                        first[t] = s[:, u].copy(), q[:, u].copy(), v[:, u].copy(), y[:, u].copy()
                        continue
                    n += 1
                    e = [int((a != b).sum()) for a, b in zip(first[t], (s[:, u], q[:, u], v[:, u], y[:, u]))]
                    users |= {int(t)} if any(e) else set()
                    diff += e
                print(f"RES step: constant {c:g}, set {i + 1} of {SETS}, {time.time() - t0:.0f} s", flush=True)
            text = f"{n} comparisons of {len(first)} tokens; differing values: exact sums {diff[0]}, fp32 sums {diff[1]}, streams {diff[2]}, next input {diff[3]}, in {len(users)} tokens; cores' sums {low:.2f} to {high:.2f}, {off} not on the grid, a chip's sums up to {total:.2f}"
            if c == bad:
                print(f"RES constant {c:g}: {'what a user gets DEPENDS on the neighbours' if diff[2:].any() else 'the sums depend on the neighbours, what a user gets does NOT here' if diff.any() else 'the boards do NOT show the fault'}: {text}", flush=True)
            else:
                T.check(f"constant {c:g}: sums, streams and next input the same beside other users, bit for bit", not diff.any(), text, of=n)
                T.check(f"constant {c:g}: every core's sum on the grid, a chip's sums below its limit", off == 0 and total < c / 1.5 * 2, f"{total:.2f} of {c / 1.5 * 2:g}")
    print("RES", "PASS" if T.ok else "FAIL")


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
    sys.exit(not T.ok)
