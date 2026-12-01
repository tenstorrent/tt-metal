#!/usr/bin/env python3
"""series1105.py CLIP...: where in a clip the worst tenth of the shimmer measure lies.

The per-frame-pair series behind /home/smarton/chat-run/shimmer.py's shimmer_p90 (its helpers are imported, its loop is
copied here unchanged so the series can be kept; the tool itself is read only). One JSON line a clip: the tool's own
figures recomputed from the series (a self-check), the frame pairs above the 90th percentile as ranges, and the median
of the series in each 20-frame stretch."""
import importlib.util, json, sys
import numpy as np

argv, sys.argv = sys.argv, sys.argv[:1]
spec = importlib.util.spec_from_file_location("shimmer_tool", "/home/smarton/chat-run/shimmer.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
B, WIN, FY, FX, BAND, NORM = T.B, T.WIN, T.FY, T.FX, T.BAND, T.NORM


def series(path):
    g = T.frames(path)
    out = []
    prev = np.fft.fft2(T.blocks(g[0]) * WIN)
    for i in range(1, len(g)):
        cur = np.fft.fft2(T.blocks(g[i]) * WIN)
        x = prev * np.conj(cur)
        c = np.fft.ifft2(x / (np.abs(x) + 1e-6)).real
        k = c.reshape(len(c), -1).argmax(1)
        py, px = k // B, k % B

        def sub(a, p, n):
            i0 = np.arange(len(c))
            l, m, r = a(i0, (p - 1) % n), a(i0, p), a(i0, (p + 1) % n)
            d = l - 2 * m + r
            return np.where(np.abs(d) > 1e-6, 0.5 * (l - r) / d, 0.0)
        dy = py + sub(lambda i0, q: c[i0, q, px], py, B)
        dx = px + sub(lambda i0, q: c[i0, py, q], px, B)
        dy = np.where(dy > B / 2, dy - B, dy)[:, None, None]
        dx = np.where(dx > B / 2, dx - B, dx)[:, None, None]
        e1, e2 = (np.abs(prev) ** 2 * BAND).sum((1, 2)), (np.abs(cur) ** 2 * BAND).sum((1, 2))
        res = None
        for sgn in (1, -1):
            ph = np.exp(sgn * 2j * np.pi * (FY * dy + FX * dx))
            r = (np.abs(cur - prev * ph) ** 2 * BAND).sum((1, 2))
            res = r if res is None else np.minimum(res, r)
        det = np.sqrt((e1 + e2) / 2) / NORM
        tex = det > 2.0
        if tex.sum() >= 8:
            shift = float(np.median(np.hypot(dy[tex], dx[tex])))
            out.append((i, float(np.median(res[tex] / (e1[tex] + e2[tex] + 1e-6))), shift))
        prev = cur
    return out


def ranges(idx):
    r = []
    for i in idx:
        if r and i - r[-1][1] <= 2:
            r[-1][1] = i
        else:
            r.append([i, i])
    return [f"{a}-{b}" if a != b else str(a) for a, b in r]


for p in argv[1:]:
    s = series(p)
    v = np.array([x[1] for x in s])
    p90 = float(np.percentile(v, 90))
    top = [x[0] for x in s if x[1] > p90]
    per20 = {f"{a}-{a + 19}": round(float(np.median([x[1] for x in s if a <= x[0] < a + 20])), 3)
             for a in range(0, 243, 20) if any(a <= x[0] < a + 20 for x in s)}
    move = {f"{a}-{a + 19}": round(float(np.median([x[2] for x in s if a <= x[0] < a + 20])), 1)
            for a in range(0, 243, 20) if any(a <= x[0] < a + 20 for x in s)}
    print(json.dumps({"clip": p.split("/")[-1], "pairs": len(s), "shimmer": round(float(np.median(v)), 3),
                      "shimmer_p90": round(p90, 3), "above_p90_frames": ranges(top), "median_by_20_frames": per20,
                      "block_shift_px_by_20_frames": move}), flush=True)
