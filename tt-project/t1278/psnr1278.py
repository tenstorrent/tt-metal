"""PSNR-Y and PCC of the joined luma against the authors' float join (L.cpu), frames 0-68 of the saved
decodes of task 1254: all frames and the fade frames alone. First-pass rows for the hand-off; no device."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import join1278 as j  # noqa: E402

FADE = [s + i for s in j.SEAMS for i in range(5)]


def row(a, ref, frames):
    se = n = 0.0
    sa = sb = saa = sbb = sab = 0.0
    for t in frames:
        x, y = a[t].astype(np.float64), ref[t].astype(np.float64)
        se += ((x - y) ** 2).sum()
        n += x.size
        sa, sb, saa, sbb, sab = sa + x.sum(), sb + y.sum(), saa + (x * x).sum(), sbb + (y * y).sum(), sab + (x * y).sum()
    cov = sab / n - sa / n * sb / n
    pcc = cov / np.sqrt((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2))
    return {"psnr_y": round(float(10 * np.log10(255.0**2 / (se / n))), 2), "pcc": round(float(pcc), 6)}


def main():
    cpu = j.luma8(os.path.join(j.L1254, "cpu.yuv"))
    arms = {"L.join": os.path.join(j.L1254, "join.yuv"), "L.new": os.path.join(j.DATA, "L", "join-new.yuv"),
            "L.dev": j.v17.DEV_YUV}
    out = {}
    for name, path in arms.items():
        a = j.luma8(path)
        out[name] = {"all": row(a, cpu, range(69)), "fade": row(a, cpu, FADE)}
        print(name, out[name])
    json.dump(out, open(os.path.join(HERE, "rows-psnr.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
