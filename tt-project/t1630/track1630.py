#!/usr/bin/env python3
"""track1630.py: landmark track of one clip over a frame range (task 1630, step 3: does the seed-43 tracking shot
stretch on rung 73728?). Runs on the CPU host (cv2 from the checks venv), one clip per call.

  track1630.py tracks <clip.mp4> <out prefix> [f0 f1]      corners (Shi-Tomasi, re-seeded every 5 frames) followed
        with pyramidal LK and a forward-backward check; writes <prefix>.npz (tracks), <prefix>.jpg (frame f0 above
        frame f1 with the ids of the long tracks) and prints the band rows.
  track1630.py speeds <prefix>.npz <id>...                 each track's frames, x at its start and end and its speed in
        each half of its life (a layer that keeps its own speed reads as depth; a speed that changes with x as a stretch)
  track1630.py strip <clip.mp4> <prefix>.npz <out.jpg> <idA> <idB> <frame>...   the upper half of the picture between
        landmarks A and B (80 px beyond each), one row per frame, each landmark marked: what fills the growing gap
  track1630.py profile <prefix>.npz <fa> <fb>              the speed of every track alive over frames fa-fb in the upper
        half of the picture, by its x at fb in 48 px bins: a step between two flat parts is two rigid layers, a ramp a stretch
  track1630.py pick <prefix>.npz <id> <id> <id>            the three-landmark table: x at f0, mid, f1, the speed in
        each half, and the distance between each two at f0 and f1 (a rigid plane seen by a camera that slides
        sideways keeps the distances; a stretch changes them).

Band rows (all tracks above the pavement that move with the shopfronts): per frame step a robust line
dx = a + b * (x - W/2); a is the pan speed in px a frame, b * W the speed difference between the frame's right and
left edge. Tracks of several depths are in it (window frames, mannequins behind glass), so it is a beside row; the
three picked landmarks of one depth are the read.
"""
import sys

import cv2
import numpy as np

LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def load(path, f0, f1):
    cap = cv2.VideoCapture(path)
    out, i = [], 0
    while i <= f1:
        ok, fr = cap.read()
        if not ok:
            break
        if i >= f0:
            out.append(fr)
        i += 1
    return out


def track(gray):
    H, W = gray[0].shape
    tr, live = [], []
    for t in range(len(gray)):
        if t and live:
            p0 = np.float32([tr[i]["p"][-1] for i in live]).reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(gray[t - 1], gray[t], p0, None, **LK)
            pb, sb, _ = cv2.calcOpticalFlowPyrLK(gray[t], gray[t - 1], p1, None, **LK)
            fb = np.abs(p0 - pb).reshape(-1, 2).max(1)
            keep = []
            for k, i in enumerate(live):
                x, y = p1[k, 0]
                if st[k, 0] and sb[k, 0] and fb[k] < 0.5 and 2 <= x < W - 2 and 2 <= y < H - 2:
                    tr[i]["p"].append((float(x), float(y)))
                    keep.append(i)
            live = keep
        if t % 5 == 0 and t < len(gray) - 15:
            mask = np.full((H, W), 255, np.uint8)
            for i in live:
                x, y = tr[i]["p"][-1]
                cv2.circle(mask, (int(x), int(y)), 14, 0, -1)
            c = cv2.goodFeaturesToTrack(gray[t], maxCorners=500, qualityLevel=0.01, minDistance=14, mask=mask, blockSize=7)
            for x, y in ([] if c is None else c.reshape(-1, 2)):
                tr.append({"t0": t, "p": [(float(x), float(y))]})
                live.append(len(tr) - 1)
    return tr


def robust_line(x, y):
    keep = np.ones(len(x), bool)
    for _ in range(3):
        if keep.sum() < 8:
            return None
        b, a = np.polyfit(x[keep], y[keep], 1)
        r = y - (a + b * x)
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
        keep = np.abs(r) < 3 * 1.4826 * mad
    return a, b, int(keep.sum())


def cmd_tracks(clip, prefix, f0, f1):
    frames = load(clip, f0, f1)
    n = len(frames)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    H, W = gray[0].shape
    tr = track(gray)
    P = np.full((len(tr), n, 2), np.nan, np.float32)
    for i, t in enumerate(tr):
        P[i, t["t0"] : t["t0"] + len(t["p"])] = t["p"]
    np.savez_compressed(prefix + ".npz", P=P, f0=f0, f1=f1, W=W, H=H)
    life = np.isfinite(P[:, :, 0]).sum(1)
    print(f"clip {clip}: frames {f0}-{f0 + n - 1} ({W}x{H}), {len(tr)} tracks, {int((life >= 30).sum())} of 30 frames or more, "
          f"{int((life == n).sum())} over the whole range")
    # band rows: tracks above the pavement that move with the shopfronts (not the walker the camera follows)
    dx = P[:, 1:, 0] - P[:, :-1, 0]
    band = P[:, :-1, 1] < 0.78 * H
    med = np.nanmedian(dx[band & np.isfinite(dx)])
    rows = []
    for t in range(n - 1):
        ok = np.isfinite(dx[:, t]) & band[:, t] & (np.abs(dx[:, t] - med) < 0.5 * abs(med))
        fit = robust_line(P[ok, t, 0] - W / 2, dx[ok, t]) if ok.sum() >= 8 else None
        if fit:
            thirds = [float(np.median(dx[ok & (P[:, t, 0] >= k * W / 3) & (P[:, t, 0] < (k + 1) * W / 3), t])) if
                      (ok & (P[:, t, 0] >= k * W / 3) & (P[:, t, 0] < (k + 1) * W / 3)).sum() >= 4 else np.nan for k in range(3)]
            rows.append((f0 + t, fit[0], fit[1] * W, fit[2], *thirds))
    R = np.array(rows)
    print(f"band median speed {med:+.3f} px a frame; frame steps fitted {len(R)} of {n - 1}")
    for lo, hi in ((f0, (f0 + f1) // 2), ((f0 + f1) // 2, f1), (f0, f1)):
        m = (R[:, 0] >= lo) & (R[:, 0] < hi)
        if m.any():
            a, bw = R[m, 1].mean(), R[m, 2].mean()
            th = np.nanmean(R[m, 4:7], 0)
            print(f"  frames {lo}-{hi}: speed at centre {a:+.3f} px a frame, right edge minus left edge {bw:+.3f} px a frame "
                  f"({100 * bw / a:+.1f} % of the speed), thirds left/middle/right {th[0]:+.3f} {th[1]:+.3f} {th[2]:+.3f}, "
                  f"tracks a step {R[m, 3].mean():.0f}")
    # the sheet: frame f0 above frame f1, long tracks numbered (yellow: alive over the whole range; cyan: entered later)
    top, bot = frames[0].copy(), frames[-1].copy()
    whole = [i for i in range(len(tr)) if life[i] == n]
    late = [i for i in range(len(tr)) if tr[i]["t0"] > 5 and np.isfinite(P[i, -1, 0]) and life[i] >= 30]
    def spread(ids, at, gap):
        out = []
        for i in sorted(ids, key=lambda i: -life[i]):
            if all(np.hypot(*(P[i, at] - P[j, at])) > gap for j in out):
                out.append(i)
        return out
    whole, late = spread(whole, 0, 55), spread(late, n - 1, 55)
    for ids, col in ((whole, (0, 255, 255)), (late, (255, 255, 0))):
        for i in ids:
            for img, at in ((top, tr[i]["t0"] if ids is late else 0), (bot, n - 1)):
                if ids is late and img is top:
                    continue
                x, y = P[i, at]
                cv2.circle(img, (int(x), int(y)), 5, col, 1)
                cv2.putText(img, str(i), (int(x) + 6, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                cv2.putText(img, str(i), (int(x) + 6, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    cv2.imwrite(prefix + ".jpg", np.vstack([top, bot]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    for name, ids, at in (("whole", whole, 0), ("late", late, n - 1)):
        print(name, " ".join(f"{i}:{P[i, at, 0]:.0f},{P[i, at, 1]:.0f}" for i in ids))


def cmd_pick(npz, ids):
    d = np.load(npz)
    P, f0, f1 = d["P"], int(d["f0"]), int(d["f1"])
    n = P.shape[1]
    both = np.all(np.isfinite(P[ids, :, 0]), 0)
    t = np.nonzero(both)[0]
    a, b = int(t[0]), int(t[-1])
    m = (a + b) // 2
    print(f"landmarks {ids}: all three tracked over frames {f0 + a}-{f0 + b}")
    for i in ids:
        x = P[i, :, 0]
        v1, v2 = (x[m] - x[a]) / (m - a), (x[b] - x[m]) / (b - m)
        res = x[a : b + 1] - np.polyval(np.polyfit(np.arange(a, b + 1), x[a : b + 1], 1), np.arange(a, b + 1))
        print(f"  id {i}: x,y at {f0 + a} {x[a]:.1f},{P[i, a, 1]:.1f}; x at {f0 + m} {x[m]:.1f}; at {f0 + b} {x[b]:.1f},{P[i, b, 1]:.1f}; "
              f"speed {v1:+.3f} then {v2:+.3f} px a frame (whole {(x[b] - x[a]) / (b - a):+.3f}); off a straight line by {np.sqrt((res ** 2).mean()):.2f} px rms")
    for i, j in ((ids[0], ids[1]), (ids[1], ids[2]), (ids[0], ids[2])):
        d0, dm, d1 = (P[j, k, 0] - P[i, k, 0] for k in (a, m, b))
        print(f"  distance {i}-{j}: {d0:.1f} px at {f0 + a}, {dm:.1f} at {f0 + m}, {d1:.1f} at {f0 + b}: x{d1 / d0:.4f} ({d1 - d0:+.1f} px)")


def cmd_strip(clip, npz, out, a, b, frames):
    d = np.load(npz)
    P, f0 = d["P"], int(d["f0"])
    cap = cv2.VideoCapture(clip)
    rows = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"no frame {f} in {clip}")
        H, W = img.shape[:2]
        xa, ya = P[a, f - f0]
        xb, yb = P[b, f - f0]
        for x, y in ((xa, ya), (xb, yb)):
            cv2.circle(img, (int(x), int(y)), 5, (0, 255, 255), 1)
        x0, x1 = max(0, int(min(xa, xb)) - 80), min(W, int(max(xa, xb)) + 80)
        c = img[: H // 2, x0:x1].copy()
        cv2.putText(c, f"frame {f}: {abs(xb - xa):.0f} px", (4, H // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        rows.append(c)
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 4, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)) for r in rows]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out}: frames {frames}, between id {a} and id {b}")


def cmd_profile(npz, fa, fb):
    d = np.load(npz)
    P, f0, H = d["P"], int(d["f0"]), int(d["H"])
    a, b = fa - f0, fb - f0
    ok = np.isfinite(P[:, a, 0]) & np.isfinite(P[:, b, 0]) & (P[:, b, 1] < H / 2)
    x, v = P[ok, b, 0], (P[ok, b, 0] - P[ok, a, 0]) / (b - a)
    print(f"tracks alive over frames {fa}-{fb} with y < {H // 2}: {ok.sum()}; x at frame {fb}: median speed px a frame (lowest..highest, tracks)")
    for lo in range(0, int(d["W"]), 48):
        m = (x >= lo) & (x < lo + 48)
        print(f"  {lo:4d}: " + (f"{np.median(v[m]):+.2f} ({v[m].min():+.2f}..{v[m].max():+.2f}, {m.sum()})" if m.sum() else "-"))


def cmd_speeds(npz, ids):
    d = np.load(npz)
    P, f0 = d["P"], int(d["f0"])
    for i in ids:
        t = np.nonzero(np.isfinite(P[i, :, 0]))[0]
        a, b = int(t[0]), int(t[-1])
        m = (a + b) // 2
        x = P[i, :, 0]
        print(f"  id {i}: frames {f0 + a}-{f0 + b}, x,y {x[a]:.0f},{P[i, a, 1]:.0f} -> {x[b]:.0f},{P[i, b, 1]:.0f}, speed "
              f"{(x[m] - x[a]) / (m - a):+.2f} then {(x[b] - x[m]) / (b - m):+.2f} px a frame (whole {(x[b] - x[a]) / (b - a):+.2f})")


if __name__ == "__main__":
    if sys.argv[1] == "tracks":
        cmd_tracks(sys.argv[2], sys.argv[3], *(int(v) for v in (sys.argv[4:6] or (100, 170))))
    elif sys.argv[1] == "strip":
        cmd_strip(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), [int(v) for v in sys.argv[7:]])
    elif sys.argv[1] == "profile":
        cmd_profile(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "speeds":
        cmd_speeds(sys.argv[2], [int(v) for v in sys.argv[3:]])
    else:
        cmd_pick(sys.argv[2], [int(v) for v in sys.argv[3:6]])
