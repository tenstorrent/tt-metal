#!/usr/bin/env python3
"""read1839.py (task 1839; CPU only, the lane's venv with -I; read1815.py of task 1815 lies beside it)

  bright  OUT.json EXP LABEL CONSOLE_DIR SEED[,SEED...]   mean Y as stored over frames 24-240 of every clip, the set
                                                          table and the verdict of tt-project/t1839/RULE-fair.txt (a)
  flick   OUT.json ENC LABEL CONSOLE_ENC SEED             still-area flicker of one seed on the crf-23 copies, both scales
  crops   OUT_DIR NAME TWIN.mp4 ARM.mp4 auto:SWIM.jpg|X,Y the crop pair of the rule's (b) with its numbers and two sheets
  cropall OUT_DIR BG.jsonl PAIRS VIZ_DIR                  crops (worst arm window and bgstab's own window) for every
                                                          row of BG.jsonl that misses 1.10

Clips: EXP/LABEL-<token>.mp4 with token st1s-n243-f4-t-s<N>-d3 (4-step dense twin), ...-d3-r (two-thirds arm) and
st1s-n243-f6-t-s<N>-d5 (6-step dense); Console LightX2V: CONSOLE_DIR/ttc-lx-st1s-t-s<N>.mp4; crf-23 copies end -crf23.mp4.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import av  # noqa: E402
import numpy as np  # noqa: E402
import read1815 as r15  # noqa: E402
from PIL import Image  # noqa: E402

SETS = (("twin", "st1s-n243-f4-t-s%d-d3"), ("arm", "st1s-n243-f4-t-s%d-d3-r"), ("six", "st1s-n243-f6-t-s%d-d5"))
AT = (0, 8, 24, 120, 240)
CW, CH = r15.CW, r15.CH
R = 16  # the whole-crop shift is searched within 16 px


def info(path):
    with av.open(path) as c:
        vs = c.streams.video[0]
        cc = vs.codec_context
        d = {"w": cc.width, "h": cc.height, "pix_fmt": cc.pix_fmt, "fps": float(vs.average_rate or 0)}
        for k in ("color_range", "colorspace", "color_primaries", "color_trc"):
            try:
                d[k] = str(getattr(cc, k))
            except Exception:
                d[k] = "?"
    return d


def ystats(path):
    y = r15.frames(path, "y")
    m = np.array([float(a.mean()) for a in y])
    d = info(path)
    d.update(
        frames=len(m),
        y_24_240=float(m[24:241].mean()),
        at={str(k): float(m[min(k, len(m) - 1)]) for k in AT},
        ymin=int(y.min()),
        ymax=int(y.max()),
    )
    return d


def st(v):
    v = np.asarray(v, float)
    sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return {"n": len(v), "mean": float(v.mean()), "sd": sd, "min": float(v.min()), "max": float(v.max())}


def paired(a, b, seeds):
    d = np.asarray(a, float) - np.asarray(b, float)
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {
        "n": len(d),
        "mean": float(d.mean()),
        "sd": sd,
        "se": sd / math.sqrt(len(d)),
        "per_seed": {str(s): float(x) for s, x in zip(seeds, d)},
    }


def bright(out, exp, label, cdir, seeds):
    rows = {}
    for s in seeds:
        for name, pat in SETS:
            p = os.path.join(exp, "%s-%s.mp4" % (label, pat % s))
            if os.path.exists(p):
                rows["%s s%d" % (name, s)] = ystats(p)
        p = os.path.join(cdir, "ttc-lx-st1s-t-s%d.mp4" % s)
        if os.path.exists(p):
            rows["console s%d" % s] = ystats(p)
        print("BRIGHT seed", s, {k: round(v["y_24_240"], 2) for k, v in rows.items() if k.endswith(" s%d" % s)}, flush=True)
    full = [s for s in seeds if all("%s s%d" % (n, s) in rows for n, _ in SETS)]
    cs = [s for s in seeds if "console s%d" % s in rows]
    v = {n: [rows["%s s%d" % (n, s)]["y_24_240"] for s in full] for n, _ in SETS}
    v["console"] = [rows["console s%d" % s]["y_24_240"] for s in cs]
    sets = {n: st(x) for n, x in v.items() if len(x)}
    pr = paired(v["arm"], v["twin"], full)
    gap6 = sets["six"]["mean"] - sets["arm"]["mean"]
    c = {
        "arm_below_twin_by_more_than_2se": sets["twin"]["mean"] - sets["arm"]["mean"] > 2 * pr["se"],
        "arm_below_six_by_more_than_2se": gap6 > 2 * pr["se"],
        "arm_below_six_by_more_than_half_six_sd": gap6 > 0.5 * sets["six"]["sd"],
    }
    res = {
        "seeds": full,
        "console_seeds": cs,
        "sets": sets,
        "paired_arm_minus_twin": pr,
        "paired_arm_minus_six": paired(v["arm"], v["six"], full),
        "paired_twin_minus_six": paired(v["twin"], v["six"], full),
        "conditions": c,
        "verdict": "darker than the model's own range" if all(c.values()) else "within the range",
        "at": {
            n: {str(k): float(np.mean([rows["%s s%d" % (n, s)]["at"][str(k)] for s in ss])) for k in AT}
            for n, ss in (("twin", full), ("arm", full), ("six", full), ("console", cs))
            if ss
        },
        "clips": rows,
    }
    if "console" in sets:
        res["at_or_above_console"] = {n: sets[n]["mean"] >= sets["console"]["mean"] for n in ("arm", "twin", "six")}
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out + ".tmp", out)
    print("BRIGHT DONE", json.dumps({k: res[k] for k in ("sets", "conditions", "verdict")}), flush=True)


def own(path):
    ch = r15.body_change(path)
    mc = ch.mean(0)
    return float(ch[:, mc <= np.percentile(mc, 10)].mean())


def fine2(path):
    return [float(x) for x in r15.fine(r15.frames(path, "gray").astype(np.float32))]


def flick(out, enc, label, cenc, seed):
    p = {n: os.path.join(enc, "%s-%s-crf23.mp4" % (label, pat % seed)) for n, pat in SETS}
    p["console"] = os.path.join(cenc, "ttc-lx-st1s-t-s%d-crf23.mp4" % seed)
    f = r15.flt(p["twin"], p["arm"])
    r = {
        "seed": seed,
        "own": {"twin": f["base"]["on_own_mask"], "arm": f["arm"]["on_own_mask"], "arm_on_twin_mask": f["arm"]["on_base_mask"]},
        "fine": {},
    }
    for n in ("six", "console"):
        if os.path.exists(p[n]):
            r["own"][n] = own(p[n])
    for n, q in p.items():
        if os.path.exists(q):
            r["fine"][n] = fine2(q)
    with open(out + ".tmp", "w") as fh:
        json.dump(r, fh)
    os.replace(out + ".tmp", out)
    print("FLICK", json.dumps(r), flush=True)


def pick(swim_jpg):
    """the 480x360 window where the arm half of bgstab's residual map is highest (outside the mask it is dimmed)"""
    im = np.asarray(Image.open(swim_jpg).convert("L")).astype(np.float64)
    half = im[:, im.shape[1] // 2 :]
    f = half.shape[1] / 1344.0
    bw, bh = int(CW * f), int(CH * f)
    c = np.cumsum(np.cumsum(np.pad(half, ((1, 0), (1, 0))), 0), 1)
    s = c[bh:, bw:] - c[:-bh, bw:] - c[bh:, :-bw] + c[:-bh, :-bw]
    y, x = np.unravel_index(int(np.argmax(s)), s.shape)
    return int(x / f), int(y / f)


def stab(g, x, y):
    """per frame the crop at the whole-crop shift within R px that is nearest to the crop of the first frame"""
    ref = g[0, y : y + CH, x : x + CW].astype(np.float32)
    refh = ref[::2, ::2]
    out = np.empty((len(g), CH, CW), np.uint8)
    sh = []
    for t in range(len(g)):
        fh = g[t][::2, ::2].astype(np.float32)
        best = (float(np.abs(fh[y // 2 : y // 2 + CH // 2, x // 2 : x // 2 + CW // 2] - refh).mean()), 0, 0)
        for dy in range(-R // 2, R // 2 + 1):
            for dx in range(-R // 2, R // 2 + 1):
                c = fh[y // 2 + dy : y // 2 + dy + CH // 2, x // 2 + dx : x // 2 + dx + CW // 2]
                e = float(np.abs(c - refh).mean())
                if e < best[0] - 1e-6:
                    best = (e, dx, dy)
        bx, by = 2 * best[1], 2 * best[2]
        f = g[t].astype(np.float32)
        bf = (float(np.abs(f[y + by : y + by + CH, x + bx : x + bx + CW] - ref).mean()), bx, by)
        for dy in (by - 1, by, by + 1):
            for dx in (bx - 1, bx, bx + 1):
                if abs(dx) > R or abs(dy) > R:
                    continue
                e = float(np.abs(f[y + dy : y + dy + CH, x + dx : x + dx + CW] - ref).mean())
                if e < bf[0] - 1e-6:
                    bf = (e, dx, dy)
        out[t] = g[t, y + bf[2] : y + bf[2] + CH, x + bf[1] : x + bf[1] + CW]
        sh.append((bf[1], bf[2]))
    return out, np.array(sh)


def x2(a):
    return a.repeat(2, axis=0).repeat(2, axis=1)


def rgb(a):
    return np.repeat(a[..., None], 3, axis=2)


def amp(a, b, k=8):
    return np.clip(np.abs(a.astype(np.float32) - b.astype(np.float32)) * k, 0, 255).astype(np.uint8)


def wr(path, gen, w, h):
    with av.open(path + ".tmp.mp4", "w") as oc:
        s = oc.add_stream("libx264", rate=24)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"preset": "fast", "crf": "18", "x264-params": r15.X264}
        for a in gen:
            for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format="rgb24")):
                oc.mux(pk)
        for pk in s.encode():
            oc.mux(pk)
    os.replace(path + ".tmp.mp4", path)


def numbers(c):
    f = c.astype(np.float32)
    return {
        "against_frame_24": float(np.abs(f[1:] - f[0]).mean()),
        "frame_to_frame": float(np.abs(np.diff(f, axis=0)).mean()),
    }


def crops(out_dir, name, twin, arm, where):
    os.makedirs(out_dir, exist_ok=True)
    g = {"twin": r15.frames(twin, "gray")[24:241], "arm": r15.frames(arm, "gray")[24:241]}
    hh, ww = g["twin"].shape[1:]
    x, y = pick(where[5:]) if where.startswith("auto:") else [int(v) for v in where.split(",")[:2]]
    x = max(R, min(ww - CW - R, x)) // 2 * 2
    y = max(R, min(hh - CH - R, y)) // 2 * 2
    raw = {k: v[:, y : y + CH, x : x + CW] for k, v in g.items()}
    sb, sh = {}, {}
    for k in g:
        sb[k], sh[k] = stab(g[k], x, y)
    n = min(len(raw["twin"]), len(raw["arm"]))
    res = {
        "name": name,
        "crop": [x, y, CW, CH],
        "frames": "24-%d" % (23 + n),
        "where": where,
        "shift_px": {k: {"mean_abs": float(np.abs(sh[k]).mean()), "max_abs": int(np.abs(sh[k]).max())} for k in g},
        "left_after_shift_out": {k: numbers(sb[k]) for k in g},
        "raw": {k: numbers(raw[k]) for k in g},
    }
    for k in ("against_frame_24", "frame_to_frame"):
        res["arm_over_twin_" + k] = res["left_after_shift_out"]["arm"][k] / max(res["left_after_shift_out"]["twin"][k], 1e-9)
    w2 = 2 * CW

    def vid(path, src, under, t1, t2):
        b1 = np.hstack([r15.band("twin (4-step dense) %s" % t1, w2), r15.band("arm (first forward at two-thirds) %s" % t1, w2)])
        b2 = np.hstack([r15.band("twin: %s" % t2, w2), r15.band("arm: %s" % t2, w2)])

        def gen():
            for t in range(n):
                top = np.hstack([x2(src["twin"][t]), x2(src["arm"][t])])
                bot = np.hstack([x2(under("twin", t)), x2(under("arm", t))])
                yield np.vstack([b1, rgb(top), b2, rgb(bot)])

        wr(path, gen(), 2 * w2, 2 * (32 + 2 * CH))

    tag = "%s crop %d,%d %dx%d at 2x, frames 24-%d" % (name, x, y, CW, CH, 23 + n)
    vid(
        os.path.join(out_dir, name + "-crop.mp4"),
        raw,
        lambda k, t: amp(raw[k][t], raw[k][max(t - 1, 0)]),
        tag,
        "|frame n - frame n-1| x 8",
    )
    vid(
        os.path.join(out_dir, name + "-stab.mp4"),
        sb,
        lambda k, t: amp(sb[k][t], sb[k][0]),
        tag + ", whole-crop shift taken out",
        "|frame n - frame 24| x 8, shift taken out",
    )
    idx = [min(i, n - 1) for i in (0, 72, 144, 216)]
    w4 = 4 * CW
    s1 = np.vstack(
        [
            r15.band("%s | twin, frames 24 96 168 240" % tag, w4),
            rgb(np.hstack([sb["twin"][i] for i in idx])),
            r15.band("arm, frames 24 96 168 240", w4),
            rgb(np.hstack([sb["arm"][i] for i in idx])),
            r15.band("|frame - frame 24| x 8 with the shift out: twin 96, 240 | arm 96, 240", w4),
            rgb(np.hstack([amp(sb[k][i], sb[k][0]) for k in ("twin", "arm") for i in (idx[1], idx[3])])),
        ]
    )
    Image.fromarray(s1).save(os.path.join(out_dir, name + "-sheet1.jpg"), quality=88)
    xt = np.hstack([x2(sb[k][:n, CH // 2, :]) for k in ("twin", "arm")])
    xt2 = np.hstack([x2(sb[k][:n, CH // 4, :]) for k in ("twin", "arm")])
    yt = np.hstack([x2(sb[k][:n, :, CW // 2]) for k in ("twin", "arm")])
    yt = np.pad(yt, ((0, 0), (0, 2 * w2 - yt.shape[1])))
    s2 = np.vstack(
        [
            r15.band("%s | x-t slice at the crop's middle row (time down, 2x): twin | arm" % name, 2 * w2),
            rgb(xt),
            r15.band("x-t slice at a quarter of the height: twin | arm", 2 * w2),
            rgb(xt2),
            r15.band("y-t slice at the middle column (time down): twin | arm", 2 * w2),
            rgb(yt),
        ]
    )
    Image.fromarray(s2).save(os.path.join(out_dir, name + "-sheet2.jpg"), quality=88)
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(res, f)
    print("CROPS", json.dumps(res), flush=True)


def cropall(out_dir, bg, pairs, viz):
    pp = {}
    for ln in open(pairs):
        a = ln.split()
        if len(a) == 3:
            pp[a[0]] = a[1:]
    for ln in open(bg):
        r = json.loads(ln)
        lab = r.get("label")
        if lab not in pp or not r.get("valid", True) or not r.get("ratio_own") or r["ratio_own"] <= 1.10:
            continue
        for kind, where in (("worst", "auto:" + os.path.join(viz, lab + ".swim.jpg")), ("tool", None)):
            name = "%s-%s" % (lab, kind)
            if os.path.exists(os.path.join(out_dir, name + ".json")):
                continue
            if where is None:
                c = r.get("crop")
                if isinstance(c, dict):
                    c = [c.get("x"), c.get("y")]
                if not c:
                    continue
                where = "%d,%d" % (int(c[0]), int(c[1]))
            try:
                crops(out_dir, name, pp[lab][0], pp[lab][1], where)
            except Exception as e:  # one bad crop must not stop the others
                print("CROPS-FAILED", name, repr(e), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 6 and a[0] == "bright":
        bright(a[1], a[2], a[3], a[4], [int(s) for s in a[5].split(",")])
    elif len(a) == 6 and a[0] == "flick":
        flick(a[1], a[2], a[3], a[4], int(a[5]))
    elif len(a) == 6 and a[0] == "crops":
        crops(a[1], a[2], a[3], a[4], a[5])
    elif len(a) == 5 and a[0] == "cropall":
        cropall(a[1], a[2], a[3], a[4])
    else:
        sys.exit(__doc__)
