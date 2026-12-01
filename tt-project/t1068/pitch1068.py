"""Strand pitch and fur F / A per fur window (task 1068, CPU only).

  pitch1068.py gate              calibration gate on task 1064's lossless arms (zoom115, zoom130, soft)
  pitch1068.py scan WINDOWS.json OUT.jsonl [E]   every 96x96 fur window of every clip

Pitch estimators (RULE.txt): e1 oriented-excess peak, e2 autocorrelation across the strands, e3 ridge spacing.
F / A is bandnoise.py's band 1 (frame minus 3 px box mean): A its RMS, F sqrt(mean second time difference^2 / 6).
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clips1068 import ARMS, clips  # noqa: E402

WIN, STEP = 96, 32
FX = np.fft.fftshift(np.fft.fftfreq(WIN))
FXX, FYY = np.meshgrid(FX, FX)
FR = np.hypot(FXX, FYY)
PHI = np.arctan2(FYY, FXX)
HANN = np.outer(np.hanning(WIN), np.hanning(WIN)).astype(np.float32)
FC = np.exp(np.linspace(np.log(1 / 32.0), np.log(1 / 2.5), 61))  # frequencies tried, pitch 32 .. 2.5 px
SIG = 0.15  # octaves, width of the frequency kernel


def frames(path):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h = int(o[0]), int(o[1])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray",
                          "pipe:1"], capture_output=True, check=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w)


def power(tiles):
    """Mean power spectrum (fftshifted) of n x WIN x WIN tiles: mean removed per tile, Hann window."""
    t = tiles.astype(np.float32)
    t = (t - t.mean(axis=(1, 2), keepdims=True)) * HANN
    return (np.abs(np.fft.fftshift(np.fft.fft2(t), axes=(1, 2))) ** 2).mean(axis=0) / float((HANN ** 2).sum())


def direction(p):
    """Angle (rad) of the spectral direction that holds the most power in the 3-24 px band = across the strands."""
    m = (FR >= 1 / 24.0) & (FR <= 1 / 3.0)
    z = (p[m] * np.exp(2j * PHI[m])).sum()
    return float(np.angle(z) / 2), float(abs(z) / p[m].sum())


def e1(p, th):
    """Oriented excess: f^2 * (power across the strands - power along them); pitch = 1 / peak frequency."""
    c2 = np.cos(2 * (PHI - th))
    ok = FR > 0
    lf = np.log2(np.where(ok, FR, 1.0))
    x = np.zeros(len(FC))
    for i, fc in enumerate(FC):
        w = np.exp(-0.5 * ((lf - np.log2(fc)) / SIG) ** 2) * ok
        a, b = w * (c2 >= 0.5), w * (c2 <= -0.5)
        x[i] = fc * fc * ((a * p).sum() / a.sum() - (b * p).sum() / b.sum())
    k = int(np.argmax(x))
    if k == 0 or k == len(FC) - 1 or x[k] <= 0:
        return None
    y0, y1, y2 = x[k - 1], x[k], x[k + 1]
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    lfc = np.log(FC)
    return float(1.0 / np.exp(lfc[k] + d * (lfc[1] - lfc[0])))


def curve(p, th):
    """E1's curve on FC and the power ratio across / along the strands."""
    c2 = np.cos(2 * (PHI - th))
    ok = FR > 0
    lf = np.log2(np.where(ok, FR, 1.0))
    x, ratio = np.zeros(len(FC)), np.zeros(len(FC))
    for i, fc in enumerate(FC):
        w = np.exp(-0.5 * ((lf - np.log2(fc)) / SIG) ** 2) * ok
        a, b = w * (c2 >= 0.5), w * (c2 <= -0.5)
        pa, pb = (a * p).sum() / a.sum(), (b * p).sum() / b.sum()
        x[i], ratio[i] = fc * fc * (pa - pb), pa / pb
    return x, ratio


def e4(x, ratio):
    """Highest inside peak of the curve within 4-16 px, at least 3 times more power across than along."""
    best = None
    for i in range(1, len(FC) - 1):
        if 1 / 16.0 <= FC[i] <= 1 / 4.0 and x[i] > x[i - 1] and x[i] >= x[i + 1] and x[i] > 0 and ratio[i] >= 3:
            if best is None or x[i] > x[best]:
                best = i
    if best is None:
        return None
    y0, y1, y2 = x[best - 1], x[best], x[best + 1]
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    lfc = np.log(FC)
    return float(1.0 / np.exp(lfc[best] + d * (lfc[1] - lfc[0])))


def e5(x, start):
    """From E4's peak to the centre of mass of the curve's positive part on log2 frequency (Gaussian, 0.5 octave)."""
    if start is None:
        return None
    l2 = np.log2(FC)
    xp = np.clip(x, 0, None)
    c = np.log2(1.0 / start)
    for _ in range(50):
        w = xp * np.exp(-0.5 * ((l2 - c) / 0.5) ** 2)
        n = float((w * l2).sum() / w.sum())
        if abs(n - c) < 1e-4:
            break
        c = n
    return float(1.0 / 2 ** c)


def e2(p, th):
    """Autocorrelation of the 2-32 px band across the strands: lag of the first side maximum."""
    q = np.where((FR >= 1 / 32.0), p, 0.0)
    acf = np.real(np.fft.ifft2(np.fft.ifftshift(q)))
    acf = acf / acf[0, 0]
    lags = np.arange(0, 40.01, 0.25)
    xs, ys = lags * np.cos(th), lags * np.sin(th)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    ax, ay = xs - x0, ys - y0
    g = lambda yy, xx: acf[yy % WIN, xx % WIN]
    v = (g(y0, x0) * (1 - ax) * (1 - ay) + g(y0, x0 + 1) * ax * (1 - ay)
         + g(y0 + 1, x0) * (1 - ax) * ay + g(y0 + 1, x0 + 1) * ax * ay)
    mins = [i for i in range(1, len(v) - 1) if v[i] < v[i - 1] and v[i] <= v[i + 1]]
    if not mins:
        return None
    for i in range(mins[0] + 1, len(v) - 1):
        if v[i] > v[i - 1] and v[i] >= v[i + 1]:
            return float(lags[i])
    return None


def box3(a):
    q = np.pad(a, ((1, 1), (1, 1)), mode="edge")
    h, w = a.shape
    return sum(q[i:i + h, j:j + w] for i in range(3) for j in range(3)) / 9.0


def e3(tiles, th):
    """Mean spacing of ridge lines across the strands after a 3 px box blur (every 6th frame)."""
    s = np.arange(-40, 40.01, 1.0)
    t = np.arange(-40, 40.01, 4.0)
    c = (WIN - 1) / 2.0
    xs = c + s[None, :] * np.cos(th) - t[:, None] * np.sin(th)
    ys = c + s[None, :] * np.sin(th) + t[:, None] * np.cos(th)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < WIN - 1) & (y0 < WIN - 1)
    x0c, y0c = np.clip(x0, 0, WIN - 2), np.clip(y0, 0, WIN - 2)
    ax, ay = xs - x0, ys - y0
    count = length = 0
    for f in tiles[::6]:
        b = box3(f.astype(np.float32))
        v = (b[y0c, x0c] * (1 - ax) * (1 - ay) + b[y0c, x0c + 1] * ax * (1 - ay)
             + b[y0c + 1, x0c] * (1 - ax) * ay + b[y0c + 1, x0c + 1] * ax * ay)
        mx = (v[:, 1:-1] > v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & ok[:, 1:-1] & ok[:, :-2] & ok[:, 2:]
        count += int(mx.sum())
        length += int((ok[:, 1:-1] & ok[:, :-2] & ok[:, 2:]).sum())
    return float(length) / count if count else None


def pitches(tiles):
    p = power(tiles)
    th, an = direction(p)
    x, ratio = curve(p, th)
    p4 = e4(x, ratio)
    return {"e1": e1(p, th), "e2": e2(p, th), "e3": e3(tiles, th), "e4": p4, "e5": e5(x, p4), "theta": round(np.degrees(th), 1), "aniso": round(an, 3)}


def fa_maps(g):
    """Full-frame sums of band-1 squared and of its second time difference squared."""
    n, h, w = g.shape
    sa = np.zeros((h, w), np.float64)
    s2 = np.zeros((h, w), np.float64)
    hist = []
    for t in range(n):
        f = g[t].astype(np.float32)
        b = f - box3(f)
        sa += b * b
        hist.append(b)
        if len(hist) == 3:
            d = hist[0] - 2 * hist[1] + hist[2]
            s2 += d * d
            hist.pop(0)
    return sa, s2, n


def fa(sa, s2, n, x, y):
    return (float(np.sqrt(s2[y:y + WIN, x:x + WIN].mean() / (n - 2) / 6.0)),
            float(np.sqrt(sa[y:y + WIN, x:x + WIN].mean() / n)))


SEG = 81  # frames 0-80 (RULE.txt amendment 1)
EST = ("e1", "e2", "e3", "e4", "e5")
# gate windows of the control arms: (x, y, first frame); belly fur by an AI look on full-size crops
GATE = {42: [(394, 494, 0), (394, 522, 0), (330, 496, 40), (362, 496, 40)],
        43: [(376, 494, 0), (376, 526, 0), (296, 494, 40), (328, 494, 40), (296, 526, 40), (328, 526, 40)]}


def gate():
    mid = {42: (394, 574), 43: (364, 556)}  # the point task 1064's zoom keeps in place
    arms = [("ctl", 1.0, 1.0), ("soft", 1.0, 1.0), ("zoom115", 1.15, 1.15), ("zoom130", 1.30, 1.30)]
    res = {}
    for s in (42, 43):
        base = None
        for arm, z, want in arms:
            g = frames(f"{ARMS}/{arm}-s{s}.mp4")
            vals = []
            for wx, wy, f0 in GATE[s]:
                x = int(round(mid[s][0] + z * (wx + WIN // 2 - mid[s][0]))) - WIN // 2
                y = int(round(mid[s][1] + z * (wy + WIN // 2 - mid[s][1]))) - WIN // 2
                vals.append(pitches(g[f0:SEG, y:y + WIN, x:x + WIN]))
            del g
            if arm == "ctl":
                base = vals
            for e in EST:
                r = [v[e] / b[e] for v, b in zip(vals, base) if v[e] and b[e]]
                med = float(np.median(r)) if len(r) >= 3 else None
                res.setdefault(e, []).append(arm == "ctl" or (med is not None and abs(med / want - 1) <= 0.10))
                row = {"seed": s, "arm": arm, "est": e, "want": want, "windows": len(vals),
                       "pitch": [None if v[e] is None else round(v[e], 2) for v in vals],
                       "ratio_median": None if med is None else round(med, 3), "ratios": [round(q, 3) for q in r],
                       "within10": sum(abs(q / want - 1) <= 0.10 for q in r)}
                print(json.dumps(row), flush=True)
    verdict = {e: all(v) for e, v in res.items()}
    print(json.dumps({"gate": verdict, "use": next((e for e in EST if verdict[e]), None)}))


def scan(wfile, out):
    """Pitch, F and A of the listed windows ({"tag": [[x, y], ...]}) over frames 0-80 (RULE.txt, amendment 1)."""
    wins = json.load(open(wfile))
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["clip"] for l in open(out)}
    with open(out, "a") as fo:
        for tag, side, mode, att, path in clips():
            if tag in done or not wins.get(tag):
                continue
            g = frames(path)[:SEG]
            ws = [tuple(w) for w in wins[tag]]
            # band 1 is local (3 px box): a 16 px margin round the windows gives the full-frame numbers
            x0, y0 = max(min(x for x, _ in ws) - 16, 0), max(min(y for _, y in ws) - 16, 0)
            x1, y1 = max(x for x, _ in ws) + WIN + 16, max(y for _, y in ws) + WIN + 16
            sa, s2, n = fa_maps(g[:, y0:y1, x0:x1])
            for x, y in ws:
                tiles = g[:, y:y + WIN, x:x + WIN]
                r = pitches(tiles)
                f, a = fa(sa, s2, n, x - x0, y - y0)
                r.update({"clip": tag, "side": side, "mode": mode, "attention": att, "x": x, "y": y, "frames": len(g),
                          "F": round(f, 3), "A": round(a, 3), "luma": round(float(tiles.mean()), 1)})
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(tag, len(ws), "windows", flush=True)
            del g


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        gate()
    else:
        scan(sys.argv[2], sys.argv[3])
