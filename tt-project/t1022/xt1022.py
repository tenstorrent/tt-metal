"""t1022: camera-held x-t slices of a clip, to see background swim in a still (CPU only, through fasth3-cpu).
  python -I xt1022.py <clip.mp4> <out.jpg> <label> [<y fraction>,<y fraction>,...]
The camera is fitted as in bgstab (homography on the textured grid points of the clip's own static-background
mask), here between frames 2 apart, and chained inside windows of 48 frames. For each window and each chosen row of
the picture, one 640 px wide line of the window's first frame is followed through the window: every frame gives one
line (drawn 8 px high, time runs down). A rigid background gives straight vertical streaks (slanted but straight
where it is nearer or farther than the fitted plane); a background that swims gives wavy ones; shimmer gives
streaks that break up. Columns: the rows (top to bottom of the picture); rows: the windows (start frame printed)."""
import sys
import cv2, numpy as np
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t990")
import bgstab as B

WIN, STEP, WIDE, TALL = 48, 2, 640, 8


def main():
    path, out, label = sys.argv[1:4]
    ys = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.07, 0.5, 0.93]
    cv2.setNumThreads(4)
    an = B.analyze(path, 4)
    mask, gray = B.bg_mask(an), an["full"]
    cap, col = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        col.append(cv2.resize(f, (gray[0].shape[1], gray[0].shape[0]), interpolation=cv2.INTER_AREA) if f.shape[1] != gray[0].shape[1] else f)
    h, w = gray[0].shape
    hh, ww = mask.shape
    g = B.GRID // 2
    gy_, gx_ = np.mgrid[g // 2:hh:g, g // 2:ww:g]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    Hs, last, nofit = [], np.eye(3), 0
    for t in range(0, len(gray) - STEP, STEP):
        f = dis.calc(gray[t], gray[t + STEP], None)
        ok = an["tex"][min(t // 2, len(an["tex"]) - 1)][gy_, gx_] & mask[gy_, gx_]
        p = np.stack([gx_[ok] * 2, gy_[ok] * 2], 1).astype(np.float32)
        H = None
        if len(p) >= 30:
            H, inl = cv2.findHomography(p, p + f[gy_[ok] * 2, gx_[ok] * 2], cv2.RANSAC, 1.0)
            if H is not None and inl.sum() < B.MIN_INL * len(p):
                H = None
        if H is None:
            H, nofit = last, nofit + 1
        last = H
        Hs.append(H)
    rows = []
    for w0 in range(0, len(gray) - WIN, WIN):
        k0, cells = w0 // STEP, []
        for yf in ys:
            y0 = int(yf * h)
            xs = np.arange(w, dtype=np.float64)
            C, maps, valid = np.eye(3), [], np.ones(w, bool)
            for k in range(WIN // STEP + 1):
                pts = np.stack([xs, np.full(w, y0, np.float64), np.ones(w)], 0)
                q = C @ pts
                qx, qy = q[0] / q[2], q[1] / q[2]
                valid &= (qx >= 1) & (qx <= w - 2) & (qy >= 2) & (qy <= h - 3)
                maps.append((qx.astype(np.float32), qy.astype(np.float32)))
                if k0 + k < len(Hs):
                    C = Hs[k0 + k] @ C
            idx = np.flatnonzero(valid)
            cell = np.zeros(((WIN // STEP + 1) * TALL, WIDE, 3), np.uint8)
            if len(idx) >= 64:
                wide = min(WIDE, len(idx))
                x0 = idx[0] + (len(idx) - wide) // 2
                for k, (qx, qy) in enumerate(maps):
                    line = np.zeros((1, wide, 3), np.float32)
                    for dy in (-1, 0, 1):
                        line += cv2.remap(col[w0 + k * STEP], qx[None, x0:x0 + wide], qy[None, x0:x0 + wide] + dy, cv2.INTER_LINEAR)
                    cell[k * TALL:(k + 1) * TALL, :wide] = np.clip(line / 3, 0, 255).astype(np.uint8)
            cv2.putText(cell, f"{label} f{w0}-{w0 + WIN} row {int(yf * 100)}%", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cells.append(cell)
        rows.append(np.hstack(cells))
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out, "no_fit", nofit, "of", len(Hs), "mask", round(float(mask.mean()), 3))


main()
