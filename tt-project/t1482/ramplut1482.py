"""ramplut1482.py MP4 REC CURVE...: cell pixel-ramp, line C7 (the trim's own CPU seconds a clip).

The ramp's arithmetic (ramp1482.apply) through one table per gain and dither level, timed beside the float form on the
same frames. The two outputs must be equal byte for byte. Prints one JSON line. CPU only: run it through fasth3-cpu."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ramp1482 import bayer, chroma_planes, decode  # noqa: E402


def main(mp4, rec, curves):
    m = np.mean([json.loads(Path(c).read_text())["m"] for c in curves], 0)
    vid, _, h, w = decode(mp4, rec)
    n, q = len(vid), h // 4
    dither = np.tile(bayer(4), (h // 8 + 1, w // 8 + 1))[: h // 2, : w // 2].astype(np.float32)
    ref, t0 = vid.copy(), time.perf_counter()  # the float form, as ramp1482.apply
    for k in range(1, n):
        g = 1 / m[min(k, 8) - 1]
        for p, a in zip(chroma_planes(vid[k], h, w), (h, h + q)):
            ref[k, a : a + q] = np.clip(np.floor(128 + g * (p - 128) + dither), 0, 255).astype(np.uint8).reshape(q, w)
    t_float = time.perf_counter() - t0
    new, t0 = vid.copy(), time.perf_counter()  # the table form: tables and index set-up are inside the timed part
    lev = np.unique(dither)
    base = (np.searchsorted(lev, dither).astype(np.intp) << 8).reshape(-1)
    p = np.arange(256, dtype=np.float32)
    tabs = []
    for i in range(8):
        g = 1 / m[i]
        tabs.append(
            np.clip(np.floor((128 + g * (p - 128))[None, :] + lev[:, None]), 0, 255).astype(np.uint8).reshape(-1)
        )
    idx = np.empty(base.size, np.intp)
    for k in range(1, n):
        tab = tabs[min(k, 8) - 1]
        for a in (h, h + q):
            pl = new[k, a : a + q].reshape(-1)
            np.add(base, pl, out=idx)
            np.take(tab, idx, out=pl, mode="clip")
    t_tab = time.perf_counter() - t0
    same = bool((new == ref).all())
    print(json.dumps({"clip": Path(mp4).stem, "frames": n, "float_s": round(t_float, 3), "table_s": round(t_tab, 3),
                      "identical": same, "levels": len(lev), "numpy": np.__version__}), flush=True)  # fmt: skip
    assert same


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
