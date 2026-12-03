"""pairs1230.py <dir with the kept text clips> <out.jsonl>: per kept Euler/LCM text pair of task #1039
(<file>-<euler|lcm>-<N>f_ex<case>_s<seed>.mp4), the two measures the chat and the reader quote: mean luma (grey levels,
as decoded, no range mapping) and the variance of the 4-neighbour Laplacian of luma (method.py's and first.py's `lap`),
for the whole clip (mean over all frames) and at frames 0, 8, 24, 120 and the last one. One JSON line a pair."""
import glob, json, os, re, subprocess, sys
import numpy as np

W, H = 1344, 768
KEYS = (0, 8, 24, 120)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def clip(path):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE)
    lum, lv = [], []
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H:
            break
        f = np.frombuffer(b, np.uint8).reshape(H, W).astype(np.float32)
        lum.append(float(f.mean()))
        lv.append(lap(f))
    p.wait()
    n = len(lum)
    ks = [k for k in KEYS if k < n] + [n - 1]
    return {"frames": n, "luma": round(float(np.mean(lum)), 2), "lap": round(float(np.mean(lv)), 2),
            "luma_at": {str(k): round(lum[k], 2) for k in ks}, "lap_at": {str(k): round(lv[k], 2) for k in ks},
            "luma_min_frame": round(min(lum), 2), "luma_max_frame": round(max(lum), 2)}


def main(d, out):
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["pair"] for l in open(out) if l.strip()}
    for e in sorted(glob.glob(os.path.join(d, "*-euler-*f_ex*_s*.mp4"))):
        m = re.match(r"(.+)-euler-(\d+)f_ex(\d+)_s(\d+)\.mp4$", os.path.basename(e))
        l = os.path.join(d, "%s-lcm-%sf_ex%s_s%s.mp4" % m.groups())
        pair = "%s %sf ex%s s%s" % m.groups()
        if not os.path.exists(l) or pair in done:
            continue
        a, b = clip(e), clip(l)
        row = {"pair": pair, "file": m.group(1), "forwards": int(m.group(2)), "case": int(m.group(3)),
               "seed": int(m.group(4)), "euler": a, "lcm": b}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(pair, "luma %+.1f" % (b["luma"] - a["luma"]), "lap x%.2f" % (b["lap"] / a["lap"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
