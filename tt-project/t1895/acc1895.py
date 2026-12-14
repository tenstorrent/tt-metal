#!/usr/bin/env python3
"""acc1895.py: flicker and pulse of an arm clip beside its dense twin, for ltx-rt-mac's acceptance protocol of
Flash arm A first + last (FastH3 task 1895). No model, no device, no scoring. Run with python -I (numpy; PyAV or
the ffmpeg binary for an mp4).

Everything is read on the stored Y plane (8-bit code values, no colour conversion): a .yuv file (yuv420p planar,
1344x768, the lossless frames a device job kept) directly; an mp4 through PyAV when it is installed, else through
the ffmpeg binary (-pix_fmt yuv420p rawvideo). `hash` prints the sha256 of the Y planes a clip decodes to.

Masks. 16x16 blocks, the outer ring of blocks left out (46 x 82 = 3772 blocks). A block's motion = block mean of
its pixels' temporal std over frames 24..last. joint = the 20 % of blocks lowest by max(motion D, motion A);
strict = the blocks in D's own lowest 20 % and in A's own lowest 20 %; own = each clip's own lowest 20 % (no pass
line). All come from the LOSSLESS pair and are reused unchanged on the delivered encode.

Flicker (grey levels of the stored Y, of 255): f[t] = mean over the mask's blocks of the block mean
|Y[t+1] - Y[t]|, t = 24..last-1; mean = mean of f; a window = 24 frame steps, sliding by 1.
Pulse (pulse1432's series and chunk read): s[t] = mean over the mask's pixels of |d - mean d|, d = Y[t] - Y[t-1],
t = 25..last; amp = mean of s where t mod 17 is in (5, 9, 13) minus mean of s at the other phases without
(0, 1, 3); a window = 51 frames (three chunk periods), sliding by 17.
Rows, arm A minus dense D: on the means; on the worst window, aligned = max over windows of (A - D) in the same
window; on the worst window, own = A's largest window minus D's largest window. aligned >= own always, so the pass
line uses the mean and the aligned worst window: each <= its frozen epsilon.

  acc1895.py hash CLIP...
  acc1895.py single LOSSLESS DELIVERED OUT.json          one clip alone (calibration): joint = strict = own
  acc1895.py pair CASE D.yuv A.yuv D.mp4 A.mp4 OUT.json [RULE.json]
"""
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np

W, H, N0 = 1344, 768, 24
BLOCK, SHARE = 16, 0.20
FWIN, PWIN, PSTEP = 24, 51, 17
LATENT, JOIN = (5, 9, 13), (0, 1, 3)
FRAME = H * W * 3 // 2


def read_y(path):
    """(n, H, W) uint8 stored Y planes, and the name of what decoded them."""
    if path.endswith(".yuv"):
        raw = np.fromfile(path, np.uint8)
        assert raw.size % FRAME == 0, f"{path}: not whole {W}x{H} yuv420p frames"
        return np.ascontiguousarray(raw.reshape(-1, FRAME)[:, : H * W]).reshape(-1, H, W), "raw yuv420p file"
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        out = []
        with av.open(path) as c:
            st = c.streams.video[0]
            st.thread_type = "AUTO"
            st.codec_context.thread_count = 2
            for f in c.decode(st):
                assert f.format.name == "yuv420p" and (f.width, f.height) == (W, H), f"{path}: {f.format.name}"
                out.append(f.to_ndarray()[:H].copy())
        return np.stack(out), "PyAV " + av.__version__
    ff = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    raw = subprocess.run([ff, "-v", "error", "-threads", "2", "-i", path, "-map", "0:v:0", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    raw = np.frombuffer(raw, np.uint8)
    return np.ascontiguousarray(raw.reshape(-1, FRAME)[:, : H * W]).reshape(-1, H, W), "ffmpeg binary"


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def block_mean(a):
    return a.reshape(H // BLOCK, BLOCK, W // BLOCK, BLOCK).mean((1, 3), dtype=np.float64)[1:-1, 1:-1]


def motion(y):
    """Block mean of the per-pixel temporal std (ddof 0) over frames N0..last, in float64."""
    s1, s2, n = np.zeros((H, W)), np.zeros((H, W)), len(y) - N0
    for t in range(N0, len(y)):
        f = y[t].astype(np.float64)
        s1 += f
        s2 += f * f
    return block_mean(np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0)))


def lowest(m):
    k = max(1, int(round(SHARE * m.size)))
    mask = np.zeros(m.size, bool)
    mask[np.argsort(m, axis=None, kind="stable")[:k]] = True
    return mask.reshape(m.shape)


def steps(y):
    """(last - N0, 46, 82): block means of |Y[t+1] - Y[t]| for t = N0..last-1."""
    return np.stack([block_mean(np.abs(y[t + 1].astype(np.int16) - y[t].astype(np.int16))) for t in range(N0, len(y) - 1)])


def pixels(mask):
    full = np.zeros((H // BLOCK, W // BLOCK), bool)
    full[1:-1, 1:-1] = mask
    return np.repeat(np.repeat(full, BLOCK, 0), BLOCK, 1)


def pulse_series(y, pix):
    out = np.full(len(y), np.nan)
    for t in range(1, len(y)):
        d = y[t][pix].astype(np.float64) - y[t - 1][pix].astype(np.float64)
        out[t] = np.abs(d - d.mean()).mean()
    return out


def amp(s, lo, hi):
    t = np.arange(lo, hi)
    lat = np.isin(t % 17, LATENT)
    plain = ~np.isin(t % 17, LATENT + JOIN)
    return float(s[t[lat]].mean() - s[t[plain]].mean())


def clip_rows(st, y, mask):
    """One clip on one mask: flicker mean and windows, pulse amp and windows."""
    f = st[:, mask].mean(1)
    fw = np.array([f[i : i + FWIN].mean() for i in range(len(f) - FWIN + 1)])
    s = pulse_series(y, pixels(mask))
    starts = list(range(N0 + 1, len(y) - PWIN + 1, PSTEP))
    pw = np.array([amp(s, a, a + PWIN) for a in starts])
    return {"flicker": {"mean": float(f.mean()), "windows": fw, "first_step": N0},
            "pulse": {"mean": amp(s, N0 + 1, len(y)), "windows": pw, "starts": starts}}


def minus(a, d):
    """Arm minus dense for one measure: mean, aligned worst window, own worst window."""
    diff = a["windows"] - d["windows"]
    k = int(np.argmax(diff))
    return {"dense_mean": d["mean"], "arm_mean": a["mean"], "mean_diff": a["mean"] - d["mean"],
            "ratio": a["mean"] / d["mean"] if d["mean"] > 0 else None,
            "worst_aligned_diff": float(diff[k]), "worst_aligned_window": k,
            "dense_worst": float(d["windows"].max()), "arm_worst": float(a["windows"].max()),
            "worst_own_diff": float(a["windows"].max() - d["windows"].max())}


def plain(o):
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return [float(v) for v in o]
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    return o


def load(path):
    y, dec = read_y(path)
    return y, {"path": path, "file_sha256": file_sha(path), "y_sha256": sha(y), "frames": int(len(y)), "decoder": dec}


def single(lossless, delivered, out):
    res = {"tool": "acc1895.py single", "clips": {}, "rows": {}}
    mask = None
    for enc, path in (("lossless", lossless), ("delivered", delivered)):
        y, info = load(path)
        if mask is None:
            mask = lowest(motion(y))
            res["mask"] = {"blocks": int(mask.sum()), "sha256": sha(mask)}
        res["clips"][enc] = info
        res["rows"][enc] = clip_rows(steps(y), y, mask)
    json.dump(plain(res), open(out, "w"), indent=1, sort_keys=True)
    for enc in res["rows"]:
        r = res["rows"][enc]
        print(f"{enc}: flicker mean {r['flicker']['mean']:.6f} worst window {r['flicker']['windows'].max():.6f}; "
              f"pulse amp {r['pulse']['mean']:.6f} worst window {r['pulse']['windows'].max():.6f}; "
              f"Y {res['clips'][enc]['y_sha256'][:16]}")


def pair(case, dl, al, dd, ad, out, rule=None):
    eps = json.load(open(rule))["epsilon"] if rule else None
    res = {"tool": "acc1895.py pair", "case": case, "clips": {}, "masks": {}, "rows": {}, "own": {}}
    if rule:
        res["rule_sha256"] = file_sha(rule)
    yd, res["clips"]["dense lossless"] = load(dl)
    ya, res["clips"]["arm lossless"] = load(al)
    assert len(yd) == len(ya), "frame counts differ"
    md, ma = motion(yd), motion(ya)
    own_d, own_a = lowest(md), lowest(ma)
    masks = {"joint": lowest(np.maximum(md, ma)), "strict": own_d & own_a}
    for k, m in list(masks.items()) + [("own dense", own_d), ("own arm", own_a)]:
        res["masks"][k] = {"blocks": int(m.sum()), "sha256": sha(m)}
    ok = True
    for enc, pd, pa in (("lossless", None, None), ("delivered", dd, ad)):
        if pd:
            yd, res["clips"]["dense delivered"] = load(pd)
            ya, res["clips"]["arm delivered"] = load(pa)
            assert len(yd) == len(ya) == res["clips"]["dense lossless"]["frames"], "frame counts differ"
        sd, sa = steps(yd), steps(ya)
        res["rows"][enc] = {}
        for name, m in masks.items():
            if not m.any():
                res["rows"][enc][name] = None
                ok = False
                print(f"{case} {enc} {name}: no blocks in the mask: no row (counted as a miss)")
                continue
            d, a = clip_rows(sd, yd, m), clip_rows(sa, ya, m)
            cell = {}
            for meas in ("flicker", "pulse"):
                r = minus(a[meas], d[meas])
                if eps is not None:
                    e = eps[meas][enc]
                    r["epsilon"] = e
                    r["pass_mean"], r["pass_worst"] = bool(r["mean_diff"] <= e), bool(r["worst_aligned_diff"] <= e)
                    ok = ok and r["pass_mean"] and r["pass_worst"]
                cell[meas] = r
                tail = "" if eps is None else (f" eps {r['epsilon']:.6f}: mean {'pass' if r['pass_mean'] else 'MISS'}, "
                                               f"worst {'pass' if r['pass_worst'] else 'MISS'}")
                print(f"{case} {enc} {name} [{int(m.sum())} blocks] {meas}: dense {r['dense_mean']:.4f} arm "
                      f"{r['arm_mean']:.4f} A-D {r['mean_diff']:+.4f}; worst window A-D aligned "
                      f"{r['worst_aligned_diff']:+.4f} own {r['worst_own_diff']:+.4f}{tail}")
            res["rows"][enc][name] = cell
        res["own"][enc] = {"dense": float(sd[:, own_d].mean()), "arm": float(sa[:, own_a].mean())}
        print(f"{case} {enc} own stillest blocks (no pass line): dense {res['own'][enc]['dense']:.4f} arm "
              f"{res['own'][enc]['arm']:.4f}")
    if eps is not None:
        res["case_pass"] = bool(ok)
        print(f"{case}: {'pass' if ok else 'MISS'} by the frozen rule (flicker and pulse, both masks, both encodes)")
    json.dump(plain(res), open(out, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "hash":
        for p in sys.argv[2:]:
            y, info = load(p)
            print(f"{info['y_sha256']}  {info['frames']} frames  {info['decoder']}  file {info['file_sha256']}  {p}")
    elif cmd == "single" and len(sys.argv) == 5:
        single(*sys.argv[2:5])
    elif cmd == "pair" and len(sys.argv) in (8, 9):
        pair(*sys.argv[2:])
    else:
        sys.exit(__doc__)
