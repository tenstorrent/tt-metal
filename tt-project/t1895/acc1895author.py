#!/usr/bin/env python3
"""acc1895author.py: the author-relative rows of FastH3 task 1895 (Flash arm A first + last), by ltx-rt-mac's
a-fl-acceptance-protocol.md (SHA256 0a99173556d1aaadb5c52e922055ef440481952ba053b8b3d8d30d2cda7492a5, gate 2 and
its PCC/PSNR paragraph) and the author gate of RULE-v2.json (sha256 924524bf...6cd6). The tool the addendum
RULE-v2-author pins. No model, no device, no scoring. Run with python -I (numpy, PyAV), beside acc1895v2.py.

Clips. D = the dense twin, A = the arm, R = the authors' fp32 CPU render of the same case from the same start
noise. Per frame f = 0..242 (all 243 frames, no window, no time warp, no registration, no histogram or exposure
change), X against Y on the full 1344x768 frame:
  rgb_psnr_db   10 log10(255^2 / MSE) over the 8-bit rgb24 values of the three channels
  luma_psnr_db  the same over luma Y = 0.2126 R + 0.7152 G + 0.0722 B (float32, 0-255 units; acc1895v2.py's luma)
  luma_pcc      centred Pearson correlation over the frame's luma pixels (float64 sums)
Zero MSE is exact equality: the frame's PSNR is stored as "exact" (no 99 dB) and counts as larger than any number.
A frame pair where either luma array is constant has no PCC: "equal-constant" if the arrays are equal, else
"undefined"; neither is a number, and the statistic of that pair is PENDING (inspection), never a made-up 1.
Stored per pair and representation: all 243 values, the mean, the minimum and its frame index.

Representations (the same decoder call for every stream: PyAV frame.to_ndarray(format="rgb24"), acc1895v2.py's
rgb_frames):
  lossless   D and A: the yuv420p planar frames the device job kept (.yuv). R: the 8-bit RGB PNG frames the
             authors' decode wrote (frames/NNNN.png, 243 files in name order). R's frames are RGB 4:4:4 and ours are
             yuv420p: our side carries one chroma subsampling, D and A alike. Nothing lossy on either side.
  delivered  D and A: the delivered mp4 of the device job (our export). R: the mp4 named on the command line; the
             addendum says which file that is and that it is not the same encode as ours if it is not. Each side
             is lossy here: labelled so in every row.
Gates (mode case, with the addendum's epsilons), per representation and per q in rgb_psnr_db, luma_psnr_db,
luma_pcc:   mean_f q(A,R) >= mean_f q(D,R) - eps[q][mean]   AND   min_f q(A,R) >= min_f q(D,R) - eps[q][min]
12 gates a case; one miss = MISS on the author lines; a missing or undefined value = PENDING. A-D is printed in
rows of its own and is no pass line. No verdict on the arm.

  acc1895author.py selftest
  acc1895author.py calib CASE D.yuv D.mp4 R_FRAMES_DIR R.mp4 OUT.json       D against R only (run three times)
  acc1895author.py eps OUT1.json OUT2.json OUT3.json                        largest absolute difference per statistic
  acc1895author.py case CASE D.yuv A.yuv D.mp4 A.mp4 R_FRAMES_DIR R.mp4 OUT.json RULE-v2-author.json
calib refuses an arm clip (a name with -d0): no A-R figure exists before the addendum is frozen. case refuses to
run unless the addendum names this file's sha256.
"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile

import av
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2_SHA = "7388edfc5ce68aae8021fd94de2f54aa15854255bce512ff9ac71580c6e68be8"  # acc1895v2.py as RULE-v2.json pins it
_spec = importlib.util.spec_from_file_location("acc1895v2", os.path.join(HERE, "acc1895v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
W, H, FRAMES = v2.W, v2.H, v2.LAST + 1
QS = ("rgb_psnr_db", "luma_psnr_db", "luma_pcc")
REPS = ("lossless", "delivered")


def png_frames(folder, info=None):
    """R's lossless frames: the folder's .png files in name order, each as (H, W, 3) uint8 rgb24 by PyAV."""
    names = sorted(n for n in os.listdir(folder) if n.endswith(".png"))
    h, fmts = hashlib.sha256(), set()
    for n in names:
        p = os.path.join(folder, n)
        h.update(f"{n} {v2.file_sha(p)}\n".encode())
        with av.open(p) as c:
            fr = next(c.decode(video=0))
        assert (fr.width, fr.height) == (W, H), f"{p}: {fr.width}x{fr.height}"
        fmts.add(fr.format.name)
        yield fr.to_ndarray(format="rgb24")
    if info is not None:
        info.update(path=folder, files=len(names), first=names[0] if names else None,
                    last=names[-1] if names else None, names_and_file_sha256_list_sha256=h.hexdigest(),
                    png_pix_fmt=sorted(fmts),
                    note="rgb24 PNG is read as stored; any other pix_fmt is converted by libswscale's default")


def frames_of(path, info):
    if os.path.isdir(path):
        return png_frames(path, info)
    info.update(path=path, file_sha256=v2.file_sha(path))
    return v2.rgb_frames(path, info)


def luma(rgb):
    f = rgb.astype(np.float32)
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def frame_q(x, y):
    """The three per-frame values of rgb24 frame x against rgb24 frame y; inf = zero MSE, a string = no PCC."""
    mse = float(np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2))
    lx, ly = luma(x).astype(np.float64), luma(y).astype(np.float64)
    lmse = float(np.mean((lx - ly) ** 2))
    a, b = lx - lx.mean(), ly - ly.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if den == 0.0:
        pcc = "equal-constant" if np.array_equal(lx, ly) else "undefined"
    else:
        pcc = float((a * b).sum()) / den
    psnr = lambda m: math.inf if m == 0.0 else 10.0 * math.log10(255.0 ** 2 / m)
    return {"rgb_psnr_db": psnr(mse), "luma_psnr_db": psnr(lmse), "luma_pcc": pcc}


def summary(rows):
    """mean, minimum and its frame index per statistic over the frames; None where a frame has no number."""
    out = {}
    for q in QS:
        vals = [r[q] for r in rows]
        if any(isinstance(v, str) for v in vals):
            out[q] = {"mean": None, "min": None, "min_frame": None,
                      "no_number_frames": [i for i, v in enumerate(vals) if isinstance(v, str)]}
            continue
        exact = [i for i, v in enumerate(vals) if v == math.inf]
        out[q] = {"mean": math.inf if exact else float(np.mean(np.array(vals, np.float64))),
                  "min": min(vals), "min_frame": int(np.argmin(np.array(vals, np.float64))),
                  "exact_frames": len(exact)}
    return out


def plain(o):
    """JSON form: inf (zero MSE) is written as the string "exact"."""
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, float) and o == math.inf:
        return "exact"
    return o


def compare(streams, pairs, frames=FRAMES):
    """streams: {name: path}; pairs: [(x, y)]. One pass over all streams in step; rows per pair, info per stream."""
    info = {n: {} for n in streams}
    gens = {n: frames_of(p, info[n]) for n, p in streams.items()}
    hs = {n: hashlib.sha256() for n in streams}
    rows, t = {f"{x}-{y}": [] for x, y in pairs}, 0
    while True:
        cur = {n: next(g, None) for n, g in gens.items()}
        if all(v is None for v in cur.values()):
            break
        assert all(v is not None for v in cur.values()), f"frame {t}: a stream ended early: " + \
            ", ".join(n for n, v in cur.items() if v is None)
        for n, v in cur.items():
            hs[n].update(np.ascontiguousarray(v).tobytes())
        for x, y in pairs:
            rows[f"{x}-{y}"].append(frame_q(cur[x], cur[y]))
        t += 1
    assert t == frames, f"{t} frames, not {frames}"
    for n in streams:
        info[n].update(frames=t, rgb24_sha256=hs[n].hexdigest())
    return {"streams": info, "pairs": {k: {"summary": summary(r), "per_frame": {q: [x[q] for x in r] for q in QS}}
                                        for k, r in rows.items()}}


def base(case):
    me = os.path.abspath(__file__)
    got = v2.file_sha(os.path.join(HERE, "acc1895v2.py"))
    assert got == V2_SHA, f"acc1895v2.py is {got}, not the file RULE-v2.json pins"
    return {"case": case, "tool": "tt-project/t1895/acc1895author.py", "tool_sha256": v2.file_sha(me),
            "acc1895v2_sha256": got, "decoder": v2.DECODER, "frames": FRAMES, "size": f"{W}x{H}",
            "delivered_label": "lossy on each side: our export against the R mp4 the addendum names"}


def show(case, rep, name, s):
    for q in QS:
        c = s[q]
        if c["mean"] is None:
            print(f"{case} {rep} {name} {q}: no number at frames {c['no_number_frames'][:8]}: PENDING (inspection)")
        else:
            f = lambda v: "exact" if v == math.inf else f"{v:.6f}"
            print(f"{case} {rep} {name} {q}: mean {f(c['mean'])} min {f(c['min'])} at frame {c['min_frame']}")


def finish(res, out):
    with open(out, "w") as f:
        json.dump(plain(res), f, indent=1)
    print(f"written {out}")


def calib(case, d_yuv, d_mp4, r_dir, r_mp4, out):
    for p in (d_yuv, d_mp4):
        assert "-d0" not in os.path.basename(p), f"{p}: an arm clip; calib reads D against R only"
    res = base(case)
    res["mode"] = "calib: D against R only"
    res["rows"] = {}
    for rep, d, r in (("lossless", d_yuv, r_dir), ("delivered", d_mp4, r_mp4)):
        res["rows"][rep] = compare({"D": d, "R": r}, [("D", "R")])
        show(case, rep, "D-R", res["rows"][rep]["pairs"]["D-R"]["summary"])
    finish(res, out)


def eps(*outs):
    runs = [json.load(open(o)) for o in outs]
    assert len({r["tool_sha256"] for r in runs}) == 1 and len({r["case"] for r in runs}) == 1
    table = {}
    for q in QS:
        table[q] = {}
        for st in ("mean", "min"):
            table[q][st] = {}
            for rep in REPS:
                vals = [r["rows"][rep]["pairs"]["D-R"]["summary"][q][st] for r in runs]
                assert all(isinstance(v, (int, float)) for v in vals), f"{q} {st} {rep}: no number in a run: {vals}"
                table[q][st][rep] = max(vals) - min(vals)
    same = all(r["rows"] == runs[0]["rows"] for r in runs)
    print(json.dumps({"case": runs[0]["case"], "runs": len(runs), "all_values_identical": same,
                      "tool_sha256": runs[0]["tool_sha256"], "epsilon": table}, indent=1))


def case_rows(case, d_yuv, a_yuv, d_mp4, a_mp4, r_dir, r_mp4, out, rule):
    rule_d = json.load(open(rule))
    res = base(case)
    assert rule_d.get("tools", {}).get("tt-project/t1895/acc1895author.py") == res["tool_sha256"], \
        "the addendum does not name this file's sha256: no A-R figure before the tool is pinned and calibrated"
    e = rule_d["epsilon"]["author"]
    res.update(mode="case", rule=rule, rule_sha256=v2.file_sha(rule), rows={}, gates={})
    miss = pending = False
    for rep, d, a, r in (("lossless", d_yuv, a_yuv, r_dir), ("delivered", d_mp4, a_mp4, r_mp4)):
        got = compare({"D": d, "A": a, "R": r}, [("D", "R"), ("A", "R"), ("A", "D")])
        res["rows"][rep], res["gates"][rep] = got, {}
        for name in ("D-R", "A-R", "A-D"):
            show(case, rep, name + (" (no pass line)" if name == "A-D" else ""), got["pairs"][name]["summary"])
        sd, sa = got["pairs"]["D-R"]["summary"], got["pairs"]["A-R"]["summary"]
        for q in QS:
            for st in ("mean", "min"):
                dv, av_, ep = sd[q][st], sa[q][st], e[q][st][rep]
                if dv is None or av_ is None:
                    g, pending = {"result": "PENDING", "why": "a frame has no number"}, True
                else:
                    ok = bool(av_ >= dv - ep)
                    miss = miss or not ok
                    g = {"dense_vs_R": dv, "arm_vs_R": av_, "epsilon": ep, "result": "pass" if ok else "MISS",
                         "arm_minus_dense": None if math.inf in (dv, av_) else av_ - dv}
                res["gates"][rep][f"{q}.{st}"] = g
                print(f"{case} {rep} gate {q} {st}: " + json.dumps(plain(g)))
    res["case_author"] = "MISS" if miss else ("PENDING" if pending else "pass")
    print(f"{case}: {res['case_author']} on the author lines (PSNR and PCC against R, mean and minimum, both "
          "representations) by RULE-v2 and its author addendum; no verdict on the arm")
    finish(res, out)


def selftest():
    rng = np.random.default_rng(1895)
    x = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    q = frame_q(x, x)
    assert q["rgb_psnr_db"] == math.inf and q["luma_psnr_db"] == math.inf and abs(q["luma_pcc"] - 1.0) < 1e-12, q
    y = np.clip(x.astype(np.int16), 2, 253).astype(np.uint8)
    z = y + 2  # a +2 offset on every channel: MSE 4 on rgb and on luma (weights sum to 1), PCC 1
    q = frame_q(z, y)
    want = 10 * math.log10(255.0 ** 2 / 4.0)
    assert abs(q["rgb_psnr_db"] - want) < 1e-9 and abs(q["luma_psnr_db"] - want) < 1e-3, (q, want)
    assert abs(q["luma_pcc"] - 1.0) < 1e-6, q
    c1, c2 = np.full((H, W, 3), 7, np.uint8), np.full((H, W, 3), 9, np.uint8)
    assert frame_q(c1, c1)["luma_pcc"] == "equal-constant" and frame_q(c1, c2)["luma_pcc"] == "undefined"
    assert frame_q(c1, x)["luma_pcc"] == "undefined"
    inv = 255 - x
    assert abs(frame_q(inv, x)["luma_pcc"] + 1.0) < 1e-6
    s = summary([frame_q(z, y), frame_q(x, x), frame_q(c1, c2)])
    assert s["luma_pcc"]["mean"] is None and s["luma_pcc"]["no_number_frames"] == [2]
    assert s["rgb_psnr_db"]["mean"] == math.inf and s["rgb_psnr_db"]["exact_frames"] == 1 \
        and s["rgb_psnr_db"]["min_frame"] == 0 and abs(s["rgb_psnr_db"]["min"] - want) < 1e-9, s
    s = summary([frame_q(z, y), frame_q(inv, x)])
    assert s["luma_pcc"]["min_frame"] == 1 and abs(s["luma_pcc"]["mean"]) < 1e-6 and s["rgb_psnr_db"]["min_frame"] == 1, s
    assert plain({"a": [math.inf, 1.5]}) == {"a": ["exact", 1.5]}
    # the file paths: three yuv420p frames, their rgb24 as PNG files, and the compare pass over both
    with tempfile.TemporaryDirectory() as d:
        raw = rng.integers(16, 236, (3, H * 3 // 2, W), dtype=np.uint8)
        raw.tofile(os.path.join(d, "c-d5.yuv"))
        os.mkdir(os.path.join(d, "frames"))
        for t, rgb in enumerate(v2.rgb_frames(os.path.join(d, "c-d5.yuv"))):
            with av.open(os.path.join(d, "frames", f"{t:04d}.png"), "w") as c:
                st = c.add_stream("png")
                st.width, st.height, st.pix_fmt = W, H, "rgb24"
                for p in st.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                    c.mux(p)
                for p in st.encode():
                    c.mux(p)
        got = compare({"D": os.path.join(d, "c-d5.yuv"), "R": os.path.join(d, "frames")}, [("D", "R")], frames=3)
        s = got["pairs"]["D-R"]["summary"]
        assert s["rgb_psnr_db"]["exact_frames"] == 3 and s["luma_psnr_db"]["mean"] == math.inf, s
        assert got["streams"]["D"]["rgb24_sha256"] == got["streams"]["R"]["rgb24_sha256"]
        assert got["streams"]["R"]["png_pix_fmt"] == ["rgb24"] and got["streams"]["R"]["files"] == 3
        try:
            calib("x", os.path.join(d, "c-d0.yuv"), "c-d5.mp4", "r", "r.mp4", os.path.join(d, "o.json"))
        except AssertionError as err:
            assert "an arm clip" in str(err)
        else:
            raise SystemExit("calib took an arm clip")
    print(f"selftest ok: {v2.DECODER}; acc1895v2.py {V2_SHA[:12]}")


if __name__ == "__main__":
    cmd, n = (sys.argv[1] if len(sys.argv) > 1 else ""), len(sys.argv)
    if cmd == "selftest" and n == 2:
        selftest()
    elif cmd == "calib" and n == 8:
        calib(*sys.argv[2:])
    elif cmd == "eps" and n == 5:
        eps(*sys.argv[2:])
    elif cmd == "case" and n == 11:
        case_rows(*sys.argv[2:])
    else:
        sys.exit(__doc__)
