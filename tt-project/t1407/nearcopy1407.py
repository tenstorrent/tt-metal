"""Near-copy frame measure (task 1407). CPU only; run under fasth3-cpu with python_env -I.

Per clip: d[i] = mean |Y[i] - Y[i-1]| (8-bit luma) on the whole frame and in a window, i = 1..N-1.
Near copy: d[i] < 0.25 * median(d). Reported: share of near-copy frames, the period (the modulus m in 2..8 and
residue r that hold the most near copies), and the comb: min over r of mean(d[i%m==r]) / median(d) for each m.
Reads lossless yuv420p frames (.yuv beside a .json record) or an mp4 through ffmpeg (x264 export).
usage: nearcopy1407.py OUT.jsonl [--box x,y,w,h] CLIP...   (CLIP: .yuv or .mp4; a line 'path|label' sets a label)
"""
import json, os, subprocess, sys
import numpy as np


def frames_yuv(path, w, h):
    fs = w * h * 3 // 2
    n = os.path.getsize(path) // fs
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    for i in range(n):
        yield np.asarray(mm[i * fs:i * fs + w * h]).reshape(h, w)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    w, h = out.strip().split(",")[:2]
    return int(w), int(h)


def frames_mp4(path, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(w * h)
        if len(b) < w * h:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w)
    p.wait()


def measure(path, box=None):
    rec = {}
    if path.endswith(".yuv"):
        j = path[:-4] + ".json"
        if os.path.exists(j):
            rec = json.load(open(j))
        w, h = rec.get("size") or (1344, 768)
        it, src = frames_yuv(path, w, h), "lossless yuv"
    else:
        w, h = probe(path)
        it, src = frames_mp4(path, w, h), "x264 mp4"
    gh, gw = 4, 4                                   # 4x4 blocks for the motion window
    bh, bw = h // gh, w // gw
    prev, d, dblk, dbox = None, [], [], []
    for y in it:
        y = y.astype(np.int16)
        if prev is not None:
            a = np.abs(y - prev)
            d.append(float(a.mean()))
            dblk.append(a[:bh * gh, :bw * gw].reshape(gh, bh, gw, bw).mean(axis=(1, 3)).ravel())
            if box:
                x0, y0, bw_, bh_ = box
                dbox.append(float(a[y0:y0 + bh_, x0:x0 + bw_].mean()))
        prev = y
    d = np.array(d); dblk = np.array(dblk)
    k = int(np.argmax(np.median(dblk, axis=0)))     # the block that moves most (median over time)
    dwin = dblk[:, k]
    out = {"path": path, "src": src, "size": [w, h], "frames": len(d) + 1, "motion_block": [k // gw, k % gw],
           "name": rec.get("name"), "model": rec.get("model"), "kind": rec.get("kind"),
           "env": rec.get("request_env"), "seed": rec.get("seed")}
    for tag, v in (("whole", d), ("win", dwin)) + ((("box", np.array(dbox)),) if box else ()):
        med = float(np.median(v))
        idx = np.arange(1, len(v) + 1)              # v[i-1] is frame i against frame i-1
        near = v < 0.25 * med
        best = None; comb = {}
        for m in range(2, 9):
            ratios = [float(v[idx % m == r].mean() / med) if med > 0 else 0.0 for r in range(m)]
            comb[m] = [round(min(ratios), 3), int(np.argmin(ratios))]
            if near.sum():
                cnt = [int(near[idx % m == r].sum()) for r in range(m)]
                conc = max(cnt) / near.sum()
                if best is None or conc - 1.0 / m > best[2] - 1.0 / best[0]:
                    best = [m, int(np.argmax(cnt)), round(conc, 3)]
        out[tag] = {"median": round(med, 4), "mean": round(float(v.mean()), 4), "near_share": round(float(near.mean()), 4),
                    "near_n": int(near.sum()), "near_period": best, "comb": comb,
                    "near_idx": [int(i) for i in idx[near][:40]], "d": [round(float(x), 4) for x in v]}
    return out


def main():
    a = sys.argv[1:]
    outp = a.pop(0)
    box = None
    if a and a[0] == "--box":
        a.pop(0); box = [int(x) for x in a.pop(0).split(",")]
    done = set()
    if os.path.exists(outp):
        done = {json.loads(l)["path"] for l in open(outp) if l.strip()}
    with open(outp, "a") as f:
        for c in a:
            path, _, label = c.partition("|")
            if path in done:
                continue
            try:
                r = measure(path, box)
            except Exception as e:                  # a clip that cannot be read is named, not dropped
                r = {"path": path, "error": repr(e)}
            r["label"] = label or None
            f.write(json.dumps(r) + "\n"); f.flush(); os.fsync(f.fileno())


if __name__ == "__main__":
    main()
