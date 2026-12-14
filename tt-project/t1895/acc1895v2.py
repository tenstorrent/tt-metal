#!/usr/bin/env python3
"""acc1895v2.py: flicker F and coherent pulse P of an arm clip beside its dense twin, by ltx-rt-mac's predeclared
definitions (a-fl-acceptance-protocol.md, SHA256 0a99173556d1aaadb5c52e922055ef440481952ba053b8b3d8d30d2cda7492a5,
and its correction notes 5e68fab92ee744b1 / d15c8361f2a0ded9). Successor of acc1895.py (FastH3 task 1895), which
stays as it is with the first RULE.json. No model, no device, no scoring. Run with python -I (numpy, PyAV).

Luma. As the retained F1 tool (flickfair1883.py through clipcmp1792.py): every frame as rgb24, luma = 0.2126 R +
0.7152 G + 0.0722 B on the 8-bit RGB, float32, in 0-255 units. Decoder: PyAV (its libavcodec and libswscale),
frame.to_ndarray(format="rgb24") with PyAV's default conversion, for both representations: an mp4 is decoded by
PyAV, a .yuv file (the lossless yuv420p planar frames a device job kept, 1344x768) is wrapped frame by frame with
VideoFrame.from_ndarray(format="yuv420p") and converted by the same call. The device box has no ffmpeg binary;
`decoders PATH` prints the sha256 of the rgb24 bytes by PyAV and, where an ffmpeg binary exists, by the binary as
clipcmp1792.py calls it, so the two can be compared on the control.

Masks. 16x16 blocks, the outer ring of blocks left out (46 x 82 = 3772 blocks). Motion rank of a block = block
mean of its pixels' temporal standard deviation (ddof 0) over frames 24..242. joint = the 20 % of blocks (754)
lowest by max(motion A, motion D), stable row-major tie break; strict = the blocks in D's own lowest 20 % and in
A's own lowest 20 %. Computed once from the LOSSLESS pair; the same block indices serve both clips and every
representation. own = each clip's own lowest 20 % (printed, no pass line).

Statistics, on the transitions t -> t+1 for t = 24..241 (218 transitions), over the mask's pixels:
  F  f[t] = mean |luma[t+1] - luma[t]|;            F_full = mean of f over the 218 transitions
  P  g[t] = mean (luma[t+1] - luma[t]), signed;    P_full = sqrt(mean of g^2) over the 218 transitions (plain RMS)
  worst window: every complete window of 24 consecutive transitions (195 windows, sliding by 1):
     F_worst = max over windows of mean f;  P_worst = max over windows of sqrt(mean g^2)
Gates, arm A against dense D, per mask (joint, strict), per representation (lossless, delivered), each with its
own epsilon from the rule file:
  F_full:  F_A - F_D <= eps          F_worst: max_w F_A(w) - max_w F_D(w) <= eps
  P_full:  P_A - P_D <= eps          P_worst: max_w P_A(w) - max_w P_D(w) <= eps
Printed with no pass line: max_w (X_A(w) - X_D(w)) (the first rule's stricter figure), the ratios A / D (none
when D is 0), each clip's own stillest blocks. An empty mask gives no row: PENDING (the protocol asks for a frozen
input-defined region then), never a pass.

  acc1895v2.py single LOSSLESS DELIVERED OUT.json            one clip alone (calibration): its own mask
  acc1895v2.py decoders PATH                                 rgb24 sha256 by PyAV and by the ffmpeg binary
  acc1895v2.py pair CASE D.yuv A.yuv D.mp4 A.mp4 OUT.json [RULE-v2.json]
"""
import hashlib
import json
import shutil
import subprocess
import sys

import av
import numpy as np

W, H, N0, LAST = 1344, 768, 24, 242
BLOCK, SHARE, WIN = 16, 0.20, 24
FRAME = H * W * 3 // 2
STATS = ("F_full", "F_worst", "P_full", "P_worst")
DECODER = (f"PyAV {av.__version__} (libavcodec {'.'.join(map(str, av.library_versions['libavcodec']))}, libswscale "
           f"{'.'.join(map(str, av.library_versions['libswscale']))}) frame.to_ndarray(format='rgb24'), default "
           f"conversion; numpy {np.__version__}")


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rgb_frames(path, info=None):
    """The clip's frames as (H, W, 3) uint8 rgb24 arrays, by PyAV; fills info with the stream's colour tags."""
    if path.endswith(".yuv"):
        raw = np.fromfile(path, np.uint8)
        assert raw.size % FRAME == 0, f"{path}: not whole {W}x{H} yuv420p frames"
        if info is not None:
            info["tags"] = "raw yuv420p planar frames, no tags"
        for t in range(raw.size // FRAME):
            fr = av.VideoFrame.from_ndarray(raw[t * FRAME : (t + 1) * FRAME].reshape(H * 3 // 2, W), format="yuv420p")
            yield fr.to_ndarray(format="rgb24")
        return
    with av.open(path) as c:
        st = c.streams.video[0]
        if info is not None:
            cc = st.codec_context
            info["tags"] = {k: str(getattr(cc, k, "")) for k in ("pix_fmt", "color_range", "colorspace", "color_trc",
                                                                 "color_primaries")}
            info["codec"] = cc.name
        for fr in c.decode(st):
            assert (fr.width, fr.height) == (W, H), f"{path}: {fr.width}x{fr.height}"
            yield fr.to_ndarray(format="rgb24")


def read_luma(path):
    """(243, H, W) float32 BT.709 luma of the rgb24 frames, and the clip's record."""
    info = {"path": path, "file_sha256": file_sha(path)}
    h, y, n = hashlib.sha256(), np.empty((LAST + 1, H, W), np.float32), 0
    for rgb in rgb_frames(path, info):
        assert n <= LAST, f"{path}: more than {LAST + 1} frames"
        h.update(np.ascontiguousarray(rgb).tobytes())
        f = rgb.astype(np.float32)
        y[n] = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
        n += 1
    assert n == LAST + 1, f"{path}: {n} frames, not {LAST + 1}"
    info.update(rgb24_sha256=h.hexdigest(), luma_sha256=sha(y), frames=n)
    return y, info


def decoders(path):
    h = hashlib.sha256()
    for rgb in rgb_frames(path):
        h.update(np.ascontiguousarray(rgb).tobytes())
    print(f"pyav   rgb24 sha256 {h.hexdigest()}  {DECODER}")
    ff = shutil.which("ffmpeg")
    if not ff:
        print("ffmpeg binary: none on this host")
        return
    raw_in = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24"] if path.endswith(".yuv") else []
    raw = subprocess.run([ff, "-v", "error", "-threads", "2", *raw_in, "-i", path, "-map", "0:v:0", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    ver = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    print(f"ffmpeg rgb24 sha256 {hashlib.sha256(raw).hexdigest()}  {ver}")


def block_mean(a):
    return a.reshape(H // BLOCK, BLOCK, W // BLOCK, BLOCK).mean((1, 3), dtype=np.float64)[1:-1, 1:-1]


def motion(y):
    """Block mean of the per-pixel temporal std (ddof 0) over frames N0..LAST, in float64."""
    s1, s2, n = np.zeros((H, W)), np.zeros((H, W)), LAST + 1 - N0
    for t in range(N0, LAST + 1):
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
    """Two (218, 46, 82) arrays: block means of |luma[t+1] - luma[t]| and of the signed change, t = N0..LAST-1."""
    a, s = [], []
    for t in range(N0, LAST):
        d = y[t + 1].astype(np.float64) - y[t].astype(np.float64)
        a.append(block_mean(np.abs(d)))
        s.append(block_mean(d))
    return np.stack(a), np.stack(s)


def clip_rows(st, mask):
    """One clip on one mask (equal-size blocks, so the mean over blocks is the mean over the set's pixels)."""
    f, g = st[0][:, mask].mean(1), st[1][:, mask].mean(1)
    assert len(f) == LAST - N0
    fw = np.array([f[i : i + WIN].mean() for i in range(len(f) - WIN + 1)])
    pw = np.array([np.sqrt(np.mean(g[i : i + WIN] ** 2)) for i in range(len(g) - WIN + 1)])
    return {"F_full": float(f.mean()), "F_worst": float(fw.max()), "F_worst_window_first_frame": N0 + int(fw.argmax()),
            "P_full": float(np.sqrt(np.mean(g**2))), "P_worst": float(pw.max()),
            "P_worst_window_first_frame": N0 + int(pw.argmax()),
            "series_f": f, "series_g": g, "windows_F": fw, "windows_P": pw}


def plain(o):
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return [float(v) for v in o]
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    return o


def mask_record(m):
    return {"blocks": int(m.sum()), "sha256": sha(m), "row_major_indices": [int(i) for i in np.flatnonzero(m)]}


def finish(res, out):
    """Writes the record; rows_sha256 covers the masks, rows and decoded-frame hashes, not the file paths."""
    res = plain(res)
    core = {"masks": res.get("masks", res.get("mask")), "rows": res["rows"], "own": res.get("own"),
            "rgb24": {k: v["rgb24_sha256"] for k, v in res["clips"].items()}}
    res["rows_sha256"] = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    json.dump(res, open(out, "w"), indent=1, sort_keys=True)
    print(f"rows sha256 {res['rows_sha256']}")


def single(lossless, delivered, out):
    res = {"tool": "acc1895v2.py single", "decoder": DECODER, "clips": {}, "rows": {}}
    mask = None
    for enc, path in (("lossless", lossless), ("delivered", delivered)):
        y, res["clips"][enc] = read_luma(path)
        if mask is None:
            mask = lowest(motion(y))
            res["mask"] = mask_record(mask)
        r = res["rows"][enc] = clip_rows(steps(y), mask)
        print(f"{enc}: " + " ".join(f"{k} {r[k]!r}" for k in STATS) + f"; rgb24 {res['clips'][enc]['rgb24_sha256'][:16]}")
    finish(res, out)


def pair(case, dl, al, dd, ad, out, rule=None):
    eps = json.load(open(rule))["epsilon"]["temporal"] if rule else None
    res = {"tool": "acc1895v2.py pair", "case": case, "decoder": DECODER, "clips": {}, "masks": {}, "rows": {},
           "own": {}}
    if rule:
        res["rule_sha256"] = file_sha(rule)
    yd, res["clips"]["dense lossless"] = read_luma(dl)
    ya, res["clips"]["arm lossless"] = read_luma(al)
    md, ma = motion(yd), motion(ya)
    own_d, own_a = lowest(md), lowest(ma)
    masks = {"joint": lowest(np.maximum(ma, md)), "strict": own_d & own_a}
    for k, m in list(masks.items()) + [("own dense", own_d), ("own arm", own_a)]:
        res["masks"][k] = mask_record(m)
    miss = pending = False
    for enc, pd, pa in (("lossless", None, None), ("delivered", dd, ad)):
        if pd:
            yd, res["clips"]["dense delivered"] = read_luma(pd)
            ya, res["clips"]["arm delivered"] = read_luma(pa)
        sd, sa = steps(yd), steps(ya)
        res["rows"][enc] = {}
        for name, m in masks.items():
            if not m.any():
                res["rows"][enc][name] = None
                pending = True
                print(f"{case} {enc} {name}: no blocks in the mask: no row, PENDING")
                continue
            d, a = clip_rows(sd, m), clip_rows(sa, m)
            cell = {"dense": d, "arm": a, "gates": {}}
            for x in "FP":
                al_diff = a[f"windows_{x}"] - d[f"windows_{x}"]
                cell[f"{x}_worst_aligned_diff_no_pass_line"] = float(al_diff.max())
                cell[f"{x}_worst_aligned_window_first_frame"] = N0 + int(al_diff.argmax())
            for st in STATS:
                g = {"dense": d[st], "arm": a[st], "arm_minus_dense": a[st] - d[st],
                     "ratio": a[st] / d[st] if d[st] > 0 else None}
                line = (f"{case} {enc} {name} [{int(m.sum())} blocks] {st}: dense {d[st]:.6f} arm {a[st]:.6f} A-D "
                        f"{g['arm_minus_dense']:+.6f} ratio " + ("none" if g["ratio"] is None else f"{g['ratio']:.4f}"))
                if st.endswith("worst"):
                    line += (f" (windows from frame D {d[st + '_window_first_frame']} A {a[st + '_window_first_frame']}"
                             f"; same-window max A-D {cell[st[0] + '_worst_aligned_diff_no_pass_line']:+.6f}, no pass line)")
                if eps is not None:
                    g["epsilon"] = eps[st][name][enc]
                    g["pass"] = bool(g["arm_minus_dense"] <= g["epsilon"])
                    miss = miss or not g["pass"]
                    line += f"; eps {g['epsilon']!r}: {'pass' if g['pass'] else 'MISS'}"
                cell["gates"][st] = g
                print(line)
            res["rows"][enc][name] = cell
        res["own"][enc] = {"dense": float(sd[0][:, own_d].mean()), "arm": float(sa[0][:, own_a].mean())}
        print(f"{case} {enc} own stillest blocks, F_full (no pass line): dense {res['own'][enc]['dense']:.6f} arm "
              f"{res['own'][enc]['arm']:.6f}")
    if eps is not None:
        res["case_temporal"] = "MISS" if miss else ("PENDING" if pending else "pass")
        print(f"{case}: {res['case_temporal']} on FastH3's temporal lines (F and P, full and worst window, both masks, "
              "both representations) by RULE-v2; no verdict on the arm")
    finish(res, out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "single" and len(sys.argv) == 5:
        single(*sys.argv[2:5])
    elif cmd == "pair" and len(sys.argv) in (8, 9):
        pair(*sys.argv[2:])
    elif cmd == "decoders" and len(sys.argv) == 3:
        decoders(sys.argv[2])
    else:
        sys.exit(__doc__)
