"""t1022: background patches followed through a clip, to see swim in stills where no one camera fits the picture
(tracking and orbit shots: the static-background mask of bgstab is empty). CPU only, through fasth3-cpu.
  python -I follow1022.py <seed> <out folder>
For dense and the arm, at three start frames, a 176 px patch of textured background in the top band, the middle
and the bottom band of the frame is followed for 28 frames (8 crops, 4 frames apart) by the median optical flow
inside it. A rigid background gives 8 crops of the same thing (it may turn or grow with the camera); a background
that swims changes shape between crops. Writes <out>/s<seed>.follow<start>.jpg (rows: dense top, middle, bottom,
then the arm's) and prints, per clip, the local measure: the flow 4 frames apart inside each textured 48 px block,
less the best affine motion of that block, RMS in px a frame (median and 90th percentile over the blocks, mean
over the frame pairs). It needs no camera fit; depth edges and the subject sit in the upper tail."""
import json, sys
import cv2, numpy as np

D = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s%d.mp4"
A = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause/T_s%d.mp4"
STARTS, STEP, N, P, BLK = (24, 104, 184), 4, 8, 176, 48


def frames(path):
    cap, col = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        col.append(f)
    return col, [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in col]


def local(flow, gray):
    """RMS of the flow inside each textured BLK block after its best affine motion is taken out (px a frame)."""
    h, w = gray.shape
    ys, xs = np.mgrid[0:BLK, 0:BLK].astype(np.float32)
    Am = np.stack([xs.ravel(), ys.ravel(), np.ones(BLK * BLK, np.float32)], 1)
    pinv = np.linalg.pinv(Am)
    out = []
    for y in range(16, h - BLK - 16, BLK):
        for x in range(16, w - BLK - 16, BLK):
            if gray[y:y + BLK, x:x + BLK].std() < 12:
                continue
            f = flow[y:y + BLK, x:x + BLK].reshape(-1, 2)
            r = f - Am @ (pinv @ f)
            out.append(float(np.sqrt((r ** 2).sum(1).mean())) / STEP)
    return out


def pick(flow, gray, band):
    """The most textured patch of the band whose flow is one motion, moves with the background and stays in frame."""
    h, w = gray.shape
    mag = np.hypot(flow[..., 0], flow[..., 1])
    bgspeed = float(np.median(mag))
    y0 = min(max(int(band * h) - P // 2, 8), h - P - 8)
    best = None
    for x0 in range(8, w - P - 8, 32):
        f = flow[y0:y0 + P, x0:x0 + P].reshape(-1, 2)
        med = np.median(f, 0)
        end = np.array([x0, y0], float) + med * (N - 1)
        if not (8 <= end[0] <= w - P - 8 and 8 <= end[1] <= h - P - 8):
            continue
        if bgspeed > 2 * STEP and np.hypot(*med) < 0.4 * bgspeed:
            continue  # the subject of a tracking shot stands still in the frame
        spread = float(np.hypot(*(f - med).T).mean())
        if spread > 0.25 * max(np.hypot(*med), 4):
            continue
        tex = float(gray[y0:y0 + P, x0:x0 + P].std())
        if best is None or tex > best[0]:
            best = (tex, x0, y0)
    return best


def follow(col, gray, t0, band, dis, name):
    row = np.zeros((P, P * N, 3), np.uint8)
    f = dis.calc(gray[t0], gray[t0 + STEP], None)
    b = pick(f, gray[t0], band)
    if b is None:
        cv2.putText(row, f"{name}: no patch of one motion in this band at f{t0}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        return row
    c = np.array([b[1] + P / 2, b[2] + P / 2], float)
    h, w = gray[0].shape
    for k in range(N):
        t = t0 + k * STEP
        crop = cv2.getRectSubPix(col[t], (P, P), (float(c[0]), float(c[1])))
        cv2.putText(crop, f"{name} f{t}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        row[:, k * P:(k + 1) * P] = crop
        if k < N - 1:
            f = dis.calc(gray[t], gray[t + STEP], None)
            x0, y0 = int(np.clip(c[0] - P / 2, 0, w - P)), int(np.clip(c[1] - P / 2, 0, h - P))
            c = c + np.median(f[y0:y0 + P, x0:x0 + P].reshape(-1, 2), 0)
    return row


def main():
    s, out = int(sys.argv[1]), sys.argv[2]
    cv2.setNumThreads(4)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    clips = [("dense", *frames(D % s)), ("T", *frames(A % s))]
    for t0 in STARTS:
        rows = [follow(col, gray, t0, band, dis, f"{name} {lab}") for name, col, gray in clips
                for band, lab in ((0.14, "top"), (0.5, "mid"), (0.86, "bottom"))]
        cv2.imwrite(f"{out}/s{s}.follow{t0}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    rec = {"seed": s}
    for name, col, gray in clips:
        med, p90 = [], []
        for t in range(0, len(gray) - STEP, STEP):
            v = local(dis.calc(gray[t], gray[t + STEP], None), gray[t])
            if len(v) >= 20:
                med.append(float(np.median(v))); p90.append(float(np.percentile(v, 90)))
        rec[name] = {"median": round(float(np.mean(med)), 4), "p90": round(float(np.mean(p90)), 4), "pairs": len(med),
                     "series": [round(x, 3) for x in med]}
    json.dump(rec, open(f"{out}/s{s}.local.json", "w"))
    print(f"s{s} local non-affine flow, px a frame: dense median {rec['dense']['median']} p90 {rec['dense']['p90']} | "
          f"T median {rec['T']['median']} p90 {rec['T']['p90']} | pairs {rec['dense']['pairs']}, {rec['T']['pairs']}")


main()
