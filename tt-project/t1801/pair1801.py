#!/usr/bin/env python3
"""pair1801.py PAIRS_DIR DIFF_DIR OUT_ROOT [SEED[,SEED...]]   (task 1801; runs on the box, CPU only, PyAV and PIL of the lane's venv)

Task 1781's pair1781b.py for the arms of task 1801, with the difference page added. For each kind (text cafe: label
t1801t-served, scene st1; first+last: label t1801e-served, scene ex4), each seed (42, 43, 44) and each arm f6-t2,
f4-dense, f4-s23, f4-s24, from the driver's exports OUT_ROOT/<label>/<label>-<token>.mp4:
  PAIRS_DIR/<request>-f6-dense-left-<arm>-right.mp4        the twin f6-dense | the arm, 1280x366
  DIFF_DIR/<request>-f6-dense-left-<arm>-right-diff.mp4    the same colour pair on top and, under each colour video,
                                                           its own frame-to-frame difference x 8 (|frame n - frame
                                                           n-1| of the 640x366 half, frame 0 black), 1280x732
<request> = text-cafe-s42 ... first-last-s44. The twin of an arm's clip is f6-dense of the same kind and seed.
Each half is 640x366 with its arm and the request written on it; 24 frames a second, no audio, libx264 preset fast
crf 18 yuv420p, the clip's own colour tags (smpte170m, tv range), faststart.
A pair whose two outputs are there is skipped; each output is written as <name>.tmp.mp4 and renamed when its frame
count is the sources'. PAIR1801_BUDGET_S (default 480): no new pair is started after that many seconds; the call
then ends with exit 7 and the same call goes on where it stopped.
Prints one line a pair: PAIR <name> frames <n> bytes <pair> <page> <seconds> s. Last line: PAIR1801 DONE made ..
Exit: 0 every pair has its two outputs, 7 the time was used up (call again), 6 a pair failed, 2 usage."""
import os
import sys
import time
from fractions import Fraction

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HW, HH = 640, 366  # one half; 1344x768 scaled to 640 wide, height made even
THREADS = int(os.environ.get("ENC1801_THREADS", os.environ.get("ENC1781_THREADS", "12")))
BUDGET = float(os.environ.get("PAIR1801_BUDGET_S", "480"))
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
GAIN = 8
KINDS = (("text cafe", "t1801t-served", "st1", "t"), ("first+last", "t1801e-served", "ex4", "e"))
TWIN = ("f6-dense", 6, 5, "6 forwards, dense (twin)")
ARMS = (
    ("f6-t2", 6, 2, "6 forwards, 2-4 sparse"),
    ("f4-dense", 4, 3, "4 forwards, dense"),
    ("f4-s23", 4, 1, "4 forwards, 2-3 sparse"),
    ("f4-s24", 4, 0, "4 forwards, 2-4 sparse"),
)
FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


def font(size):
    for p in FONTS:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)  # Pillow 10.1 and later
    except Exception:
        return ImageFont.load_default()


def tag(text):
    """the label as a small rgb block (white on black) that is pasted at the top left of a half"""
    f = font(18)
    b = ImageDraw.Draw(Image.new("RGB", (8, 8))).textbbox((0, 0), text, font=f)
    w, h = min(HW, b[2] + 12), b[3] + 10
    im = Image.new("RGB", (w, h), (0, 0, 0))
    ImageDraw.Draw(im).text((6, 4), text, font=f, fill=(255, 255, 255))
    return np.asarray(im, dtype=np.uint8)


def half(frame, how):
    if how:
        return frame.to_ndarray(width=HW, height=HH, format="rgb24", interpolation=how)
    return frame.to_ndarray(width=HW, height=HH, format="rgb24")


def frames_in(path):
    with av.open(path) as c:
        return sum(1 for p in c.demux(video=0) if p.size)


def stream(oc, height):
    st = oc.add_stream("libx264", rate=24)
    st.width, st.height = 2 * HW, height
    st.pix_fmt = "yuv420p"
    st.options = {"preset": "fast", "crf": "18", "x264-params": X264, "threads": str(THREADS)}
    st.thread_type = "AUTO"
    return st


def put(oc, st, canvas, n):
    g = av.VideoFrame.from_ndarray(np.ascontiguousarray(canvas), format="rgb24")
    g.pts = n
    g.time_base = Fraction(1, 24)
    for p in st.encode(g):
        oc.mux(p)


def moved(cur, prev):
    """|cur - prev| x GAIN of two rgb halves, clipped to 255; black when there is no frame before"""
    if prev is None:
        return np.zeros_like(cur)
    d = np.abs(cur.astype(np.int16) - prev.astype(np.int16)) * GAIN
    return np.minimum(d, 255).astype(np.uint8)


def pair(left, right, tmp_pair, tmp_page, ltext, rtext):
    lt, rt = tag(ltext), tag(rtext)
    ld, rd = tag("frame-to-frame difference x %d | %s" % (GAIN, ltext.split(" | ")[0])), tag(
        "frame-to-frame difference x %d | %s" % (GAIN, rtext.split(" | ")[0])
    )
    n = 0
    a, b = av.open(left), av.open(right)
    try:
        va, vb = a.streams.video[0], b.streams.video[0]
        for v in (va, vb):
            try:
                v.thread_type = "AUTO"
            except Exception:
                pass
        o1 = av.open(tmp_pair, mode="w", options={"movflags": "faststart"})
        o2 = av.open(tmp_page, mode="w", options={"movflags": "faststart"})
        try:
            s1, s2 = stream(o1, HH), stream(o2, 2 * HH)
            how = "LANCZOS"
            pa = pb = None
            ia, ib = a.decode(va), b.decode(vb)
            while True:
                fa, fb = next(ia, None), next(ib, None)
                if fa is None or fb is None:
                    if (fa is None) != (fb is None):
                        raise RuntimeError("the two clips do not have the same frame count (stopped at %d)" % n)
                    break
                if n == 0:  # the scaler's name: older PyAV takes none by name
                    try:
                        half(fa, how)
                    except Exception:
                        how = None
                ha, hb = half(fa, how), half(fb, how)
                top = np.concatenate([ha, hb], axis=1)
                top[: lt.shape[0], : lt.shape[1]] = lt
                top[: rt.shape[0], HW : HW + rt.shape[1]] = rt
                low = np.concatenate([moved(ha, pa), moved(hb, pb)], axis=1)
                low[: ld.shape[0], : ld.shape[1]] = ld
                low[: rd.shape[0], HW : HW + rd.shape[1]] = rd
                put(o1, s1, top, n)
                put(o2, s2, np.concatenate([top, low], axis=0), n)
                pa, pb = ha, hb
                n += 1
            for oc, st in ((o1, s1), (o2, s2)):
                for p in st.encode():
                    oc.mux(p)
        finally:
            o1.close()
            o2.close()
    finally:
        a.close()
        b.close()
    return n


def there(p):
    return os.path.isfile(p) and os.path.getsize(p) > 0


def main():
    if len(sys.argv) not in (4, 5):
        print(__doc__)
        return 2
    pdir, ddir, root = sys.argv[1:4]
    seeds = [s for s in (sys.argv[4] if len(sys.argv) == 5 else "42,43,44").split(",") if s]
    os.makedirs(pdir, exist_ok=True)
    os.makedirs(ddir, exist_ok=True)
    t_all = time.time()
    print(
        "PAIR1801 av %s | halves %dx%d, libx264 preset fast crf 18 | %d threads | budget %.0f s | %s"
        % (
            av.__version__,
            HW,
            HH,
            THREADS,
            BUDGET,
            time.strftime("%Y-%m-%d %H:%M:%S PST", time.gmtime(time.time() - 8 * 3600)),
        ),
        flush=True,
    )
    made, skipped, bad, left = 0, 0, [], 0
    for what, lab, sc, m in KINDS:
        for seed in seeds:
            req = ("%s s%s" % (what, seed)).replace("+", "-").replace(" ", "-")
            twin = os.path.join(root, lab, "%s-%ss-n243-f%d-%s-s%s-d%d.mp4" % (lab, sc, TWIN[1], m, seed, TWIN[2]))
            for arm, fw, d, words in ARMS:
                name = "%s-%s-left-%s-right" % (req, TWIN[0], arm)
                o_pair = os.path.join(pdir, name + ".mp4")
                o_page = os.path.join(ddir, name + "-diff.mp4")
                if there(o_pair) and there(o_page):
                    print("PAIR %s there before, bytes %d %d" % (name, os.path.getsize(o_pair), os.path.getsize(o_page)), flush=True)  # fmt: skip
                    skipped += 1
                    continue
                if time.time() - t_all > BUDGET:
                    left += 1
                    continue
                ri = os.path.join(root, lab, "%s-%ss-n243-f%d-%s-s%s-d%d.mp4" % (lab, sc, fw, m, seed, d))
                t1, t2 = o_pair[:-4] + ".tmp.mp4", o_page[:-4] + ".tmp.mp4"
                t0 = time.time()
                try:
                    for p in (twin, ri):
                        if not os.path.isfile(p):
                            raise RuntimeError("no source clip %s" % p)
                    n = pair(
                        twin,
                        ri,
                        t1,
                        t2,
                        "%s: %s | %s s%s" % (TWIN[0], TWIN[3], what, seed),
                        "%s: %s | %s s%s" % (arm, words, what, seed),
                    )
                    k1, k2 = frames_in(t1), frames_in(t2)
                    if n == 0 or n != k1 or n != k2:
                        raise RuntimeError("%d frames read, %d and %d frames in the outputs" % (n, k1, k2))
                    os.replace(t2, o_page)
                    os.replace(t1, o_pair)
                except Exception as e:
                    print("FAILED %s: %s: %s" % (name, type(e).__name__, e), flush=True)
                    bad.append(name)
                    for p in (t1, t2):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
                    continue
                made += 1
                print(
                    "PAIR %s frames %d bytes %d %d %.1f s"
                    % (name, n, os.path.getsize(o_pair), os.path.getsize(o_page), time.time() - t0),
                    flush=True,
                )
    print(
        "PAIR1801 DONE made %d, there before %d, failed %d%s, not started (time used up) %d | %.0f s"
        % (made, skipped, len(bad), (": " + " ".join(bad)) if bad else "", left, time.time() - t_all),
        flush=True,
    )
    return 6 if bad else 7 if left else 0


if __name__ == "__main__":
    sys.exit(main())
