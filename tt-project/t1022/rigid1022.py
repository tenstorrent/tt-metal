"""t1022: is the background rigid? Three numbers from points followed frame by frame (corners, Lucas-Kanade, each
step checked forward and back to 1 px), for the dense clip and the arm's clip of one seed. CPU only, fasth3-cpu.
  python -I rigid1022.py <out folder> <seed> [<seed> ...]
Why not bgstab alone: it matches frames 12 apart in one jump (which fails on fast pans over repeating detail) and
fits one camera plane (which fails under parallax: tracking and orbit shots). Here, per clip, windows 12 frames apart:
  h12    px a frame: median distance of the points from the one camera fit (homography, RANSAC 3 px) over 12 frames,
         for the whole frame and for its top 14% and bottom 14% (pans; meaningless under parallax)
  epi8   px: median distance of the points from their epipolar lines 8 frames apart (fundamental matrix, RANSAC
         1 px), and the share over 2 px. A static scene obeys it under any camera move, parallax included; a point
         that swims across its line does not (swim along the line is not seen)
  loc24  px over 24 frames: in each 160 px cell with 8 or more points, the median distance of the points from the
         cell's own best affine motion (median and 90th percentile over the cells). A rigid surface moves as one;
         a surface that warps or breathes inside the cell does not. Cells standing still in a moving shot (the
         subject a tracking shot holds) are left out.
Prints one line a seed and writes <out>/s<seed>.rigid.json."""
import json, sys
import cv2, numpy as np

D = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s%d.mp4"
A = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause/T_s%d.mp4"
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def read(path):
    cap, g = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            return g
        g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))


def follow(g, t0, span):
    """Positions (span + 1, n, 2) of the corners of frame t0 that survive every step's forward-back check."""
    p = cv2.goodFeaturesToTrack(g[t0], 1500, 0.01, 12)
    if p is None:
        return np.zeros((span + 1, 0, 2), np.float32)
    pts, ok = [p.reshape(-1, 2)], np.ones(len(p), bool)
    h, w = g[0].shape
    for t in range(t0, t0 + span):
        a = pts[-1].reshape(-1, 1, 2).astype(np.float32)
        b, s1, _ = cv2.calcOpticalFlowPyrLK(g[t], g[t + 1], a, None, **LK)
        c, s2, _ = cv2.calcOpticalFlowPyrLK(g[t + 1], g[t], b, None, **LK)
        b2 = b.reshape(-1, 2)
        ok &= (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(c.reshape(-1, 2) - pts[-1], axis=1) < 1.0)
        ok &= (b2[:, 0] > 2) & (b2[:, 0] < w - 3) & (b2[:, 1] > 2) & (b2[:, 1] < h - 3)
        pts.append(b2)
    return np.stack(pts)[:, ok]


def h12(P, h):
    a, b = P[0], P[12]
    if len(a) < 30:
        return None
    H, _ = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None:
        return None
    r = np.linalg.norm(cv2.perspectiveTransform(a.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2) - b, axis=1) / 12
    top, bot = a[:, 1] < 0.14 * h, a[:, 1] > 0.86 * h
    return [float(np.median(r)), float(np.median(r[top])) if top.sum() >= 8 else None,
            float(np.median(r[bot])) if bot.sum() >= 8 else None]


def epi8(P):
    a, b = P[0].astype(np.float64), P[8].astype(np.float64)
    if len(a) < 30:
        return None
    F, _ = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.0, 0.999)
    if F is None or F.shape != (3, 3):
        return None
    x1, x2 = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    l2, l1 = x1 @ F.T, x2 @ F
    d = np.abs((x2 * l2).sum(1)) / np.sqrt(l2[:, 0] ** 2 + l2[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2 + 1e-12)
    return [float(np.median(d)), float((d > 2).mean())]


def loc24(P, h, w):
    a, b = P[0], P[24]
    if len(a) < 30:
        return []
    speed = np.linalg.norm(b - a, axis=1) / 24
    med, out = float(np.median(speed)), []
    for cy in range(0, h - 80, 80):
        for cx in range(0, w - 80, 80):
            m = (a[:, 0] >= cx) & (a[:, 0] < cx + 160) & (a[:, 1] >= cy) & (a[:, 1] < cy + 160)
            if m.sum() < 8 or (med > 2 and speed[m].mean() < 0.4 * med):
                continue
            M, _ = cv2.estimateAffine2D(a[m], b[m], method=cv2.LMEDS)
            if M is not None:
                out.append(float(np.median(np.linalg.norm(a[m] @ M[:, :2].T + M[:, 2] - b[m], axis=1))))
    return out


def clip(path):
    g = read(path)
    h, w = g[0].shape
    H, E, L50, L90, n = [], [], [], [], []
    for t0 in range(0, len(g) - 25, 12):
        P = follow(g, t0, 24)
        n.append(P.shape[1])
        P12 = follow(g, t0, 12)
        r = h12(P12, h)
        if r:
            H.append(r)
        r = epi8(P12)
        if r:
            E.append(r)
        c = loc24(P, h, w)
        if len(c) >= 5:
            L50.append(float(np.median(c))); L90.append(float(np.percentile(c, 90)))
    col = lambda rows, i: [r[i] for r in rows if r[i] is not None]
    mean = lambda v: round(float(np.mean(v)), 4) if len(v) else None
    return {"h12": mean(col(H, 0)), "h12_top": mean(col(H, 1)), "h12_bottom": mean(col(H, 2)),
            "epi8": mean(col(E, 0)), "epi8_over2": mean(col(E, 1)), "loc24": mean(L50), "loc24_p90": mean(L90),
            "points": int(np.mean(n)), "windows": len(n), "loc24_series": [round(x, 3) for x in L50]}


def main():
    out = sys.argv[1]
    cv2.setNumThreads(4)
    for s in [int(x) for x in sys.argv[2:]]:
        rec = {"seed": s, "dense": clip(D % s), "T": clip(A % s)}
        json.dump(rec, open(f"{out}/s{s}.rigid.json", "w"))
        f = lambda k: f"{rec['dense'][k]} -> {rec['T'][k]}"
        print(f"s{s} dense -> T | h12 {f('h12')} (top {f('h12_top')}, bottom {f('h12_bottom')}) | epi8 {f('epi8')} px, over 2 px "
              f"{f('epi8_over2')} | loc24 {f('loc24')} p90 {f('loc24_p90')} | points {f('points')}", flush=True)


main()
