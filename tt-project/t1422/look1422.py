"""Task 1422 look sheets from the diff videos (frame-to-frame difference x8).

  look1422.py mean OUT.jpg A B CLIP-diff.mp4 [CLIP-diff.mp4 ...]
      mean of diff frames A..B of each clip, side by side: bright where pixels keep changing
      (shimmer on a still background shows as a bright patch; a still area stays dark).
  look1422.py frames OUT.jpg F1,F2,... X,Y,W,H ZOOM CLIP.mp4 [CLIP.mp4 ...]
      one row per clip, the window at each frame.
Prints the mean of each sheet cell (0..255), for the notes.
"""
import sys

import cv2
import numpy as np


def frames(path, want):
    cap = cv2.VideoCapture(path)
    out, n = {}, 0
    last = max(want)
    while n <= last:
        ok, f = cap.read()
        if not ok:
            break
        if n in want:
            out[n] = f
        n += 1
    cap.release()
    return out


def main():
    mode, out = sys.argv[1], sys.argv[2]
    if mode == "mean":
        a, b = int(sys.argv[3]), int(sys.argv[4])
        cells = []
        for p in sys.argv[5:]:
            fr = frames(p, set(range(a, b + 1)))
            m = np.mean([f.astype(np.float32) for f in fr.values()], axis=0)
            # windows in the 1344x768 frame: sign 1150,300,192 ; leaves 0,270,192 ; fur 100,330,320,240
            g = m.mean(axis=2)
            print("%s frames %d-%d mean diff x8: all %.2f sign %.2f leaves %.2f fur %.2f" % (
                p.split("/")[-1], a, b, g.mean(), g[300:492, 1150:1342].mean(), g[270:462, 0:192].mean(),
                g[330:570, 100:420].mean()))
            m = np.clip(m * 4, 0, 255).astype(np.uint8)
            cells.append(cv2.resize(m, (1120, 640), interpolation=cv2.INTER_AREA))
        cv2.imwrite(out, np.hstack(cells), [cv2.IMWRITE_JPEG_QUALITY, 90])
    elif mode == "frames":
        want = [int(x) for x in sys.argv[3].split(",")]
        x, y, w, h = [int(v) for v in sys.argv[4].split(",")]
        z = int(sys.argv[5])
        rows = []
        for p in sys.argv[6:]:
            fr = frames(p, set(want))
            rows.append(np.hstack([cv2.resize(fr[n][y:y + h, x:x + w], (w * z, h * z), interpolation=cv2.INTER_LANCZOS4)
                                   for n in want if n in fr]))
        cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    elif mode == "chroma":
        # look1422.py chroma - X,Y,W,H CLIP.mp4 ...: fine colour speckle per frame in the window (mean |U,V minus
        # their blur|, 99.5th percentile): colour fringes show as a spike over the clip's median.
        x, y, w, h = [int(v) for v in sys.argv[3].split(",")]
        for p in sys.argv[4:]:
            cap = cv2.VideoCapture(p)
            vals = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                yuv = cv2.cvtColor(f[y:y + h, x:x + w], cv2.COLOR_BGR2YUV).astype(np.float32)
                hp = np.abs(yuv[:, :, 1:] - cv2.GaussianBlur(yuv[:, :, 1:], (0, 0), 3))
                vals.append(float(np.percentile(hp, 99.5)))
            cap.release()
            v = np.array(vals)
            med = float(np.median(v))
            spikes = [(i, round(float(v[i]), 1)) for i in np.argsort(-v)[:6]]
            runs = int(np.sum(v > 1.5 * med))
            print("%s chroma speckle p99.5: median %.2f max %.2f frames over 1.5x median %d top %s" % (
                p.split("/")[-1], med, v.max(), runs, sorted(spikes)))
    elif mode == "psnr":
        # look1422.py psnr - F1,F2,... A.mp4 B.mp4 [A.mp4 B.mp4 ...]: PSNR of the same frames of two clips, whole
        # frame and fur window, to tell an export gap (flat, high) from different content (falls with time).
        want = [int(x) for x in sys.argv[3].split(",")]
        ps = sys.argv[4:]
        for a, b in zip(ps[0::2], ps[1::2]):
            fa, fb = frames(a, set(want)), frames(b, set(want))
            row = []
            for n in want:
                if n not in fa or n not in fb:
                    continue
                d = (fa[n].astype(np.float32) - fb[n].astype(np.float32)) ** 2
                row.append("f%d %.1f/%.1f" % (n, 10 * np.log10(255 ** 2 / max(d.mean(), 1e-6)),
                                              10 * np.log10(255 ** 2 / max(d[330:570, 100:420].mean(), 1e-6))))
            print("%s vs %s dB whole/fur: %s" % (a.split("/")[-1], b.split("/")[-1], "  ".join(row)))
    else:
        sys.exit("mode: mean | frames | chroma | psnr")


if __name__ == "__main__":
    main()
