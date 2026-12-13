"""Task 1749 (CPU, tiny; the box venv's python -I): frames of our clips against the start picture.
  frames1749.py frame0 <first.jpg> <clips dir> [...]  per dir: clips, mean and max abs grey difference of frame 0 (both at 32x18)
  frames1749.py open <first.jpg> <clips dir> [...]    per clip: sharpness (variance of the Laplacian of luma, as a ratio to the
      picture's at the clip's size) at frame 0, mean and lowest of frames 1-24; luma offset (frame mean minus picture mean,
      grey levels) at frames 0, 8, 24, 120
"""
import glob, os, sys
import av, cv2, numpy as np


def frames(path, upto):
    c = av.open(path)
    out = []
    for i, f in enumerate(c.decode(video=0)):
        out.append(f.to_ndarray(format="gray").astype(np.float32))
        if i >= upto:
            break
    c.close()
    return out


def sharp(g):
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


mode, pic = sys.argv[1], cv2.imread(sys.argv[2], cv2.IMREAD_GRAYSCALE).astype(np.float32)
for d in sys.argv[3:]:
    fs = sorted(glob.glob(d + "/*.mp4"))
    if mode == "frame0":
        tp = cv2.resize(pic, (32, 18), interpolation=cv2.INTER_AREA)
        ds = [(float(np.abs(cv2.resize(frames(f, 0)[0], (32, 18), interpolation=cv2.INTER_AREA) - tp).mean()), os.path.basename(f)) for f in fs]
        if ds:
            print("%-28s clips %2d frame0 grey diff mean %.1f max %.1f (%s)" % (d.split("/out/")[-1], len(ds), sum(x for x, _ in ds) / len(ds), max(ds)[0], max(ds)[1]))
        else:
            print("%-28s no clips" % d.split("/out/")[-1])
        continue
    for f in fs:
        fr = frames(f, 120)
        h, w = fr[0].shape
        p = cv2.resize(pic, (w, h), interpolation=cv2.INTER_AREA)
        sp = sharp(p)
        s = [sharp(x) / sp for x in fr[:25]]
        lum = " ".join("f%d %+.1f" % (k, float(fr[k].mean() - p.mean())) for k in (0, 8, 24, 120) if k < len(fr))
        print("%-22s %-12s %dx%d frames>=%d sharp f0 %.2f f1-24 mean %.2f low %.2f f24 %.2f | luma %s" % (
            d.split("/out/")[-1], os.path.basename(f), w, h, len(fr), s[0], sum(s[1:]) / len(s[1:]), min(s[1:]), s[24], lum))
