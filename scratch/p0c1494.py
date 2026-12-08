#!/usr/bin/env python3
"""task 1494 step 4: the picture-referenced form p0c (RULE.txt addendum of 2026-12-08) on ErosMax two-pass start-picture
clips. CPU only, inputs read only.

  p0c1494.py rows LABEL...   one json per clip under OUT/rows (a clip with a json is skipped)
  p0c1494.py pair LABEL      played pair (as served | trimmed over 8 x difference | 8 x step) and its frame sheets
  p0c1494.py table           the rows table from the jsons

Task 1487's ramp (form prc) and its pair pages are imported from its worktree, never written there.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
F = "/home/smarton/fasth3"
os.environ.setdefault("T1431_PIC", f"{F}/data/t1487/frames/ex4-first.png")
sys.path[:0] = [f"{F}/tt-metal/tt-project/worktrees/t1487/tt-project/t1487", f"{F}/tt-metal/tt-project/t1431"]
from confirm1487 import crop_sheet, pair_sheets, pair_video, picture_curve, picture_frame, rgb_frames  # noqa: E402
from guardtable1487 import copies  # noqa: E402
from measure1431 import parse_perframe  # noqa: E402
from ramp1487 import HI, LO, bayer, curve, decode_frames, mag  # noqa: E402

OUT = Path(f"{F}/data/t1494")
PAGE = Path(f"{F}/private/erosmax-colour/t1494")
P0LO, P0HI = 0.90, 0.990
FR = (0, 1, 2, 4, 8, 24, 48, 120)
PINK = (0, 1, 2, 3, 4, 8)
STILL = {"fur": (100, 330, 320, 240), "sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)}
FACE = {"wall": (1100, 40, 192, 192), "curtain": (8, 192, 112, 384)}
GEN = {"left": (64, 64, 192, 192), "centre": (576, 288, 192, 192), "right": (1088, 480, 192, 192)}
E, T7, X = f"{F}/private/erosmax-colour", f"{F}/data/t1487", f"{F}/data/t1360/x"
# label: (class, windows, source, picture, hedgehog)
CLIPS = {
    "H44": ("hold", STILL, f"{E}/t1449/clips/v1th-ex4s-10-f8-2p-s44.mp4", f"{T7}/frames/ex4-first.png", 1),
    "H42": ("hold", STILL, f"{E}/t1449/clips/v1th-ex4s-10-f8-2p-s42.mp4", f"{T7}/frames/ex4-first.png", 1),
    "H43": ("hold", STILL, f"{E}/t1449/clips/v1th-ex4s-10-f8-2p-s43.mp4", f"{T7}/frames/ex4-first.png", 1),
    "F3": ("hold", STILL, f"{T7}/out/v1th/v1th-ex4s-10-f8-2p-s45.yuv", f"{T7}/frames/ex4-first.png", 1),
    "F1": ("hold", FACE, f"{T7}/out/v1th/v1th-fas-10-f8-2p-s44.yuv", f"{T7}/frames/fa-first.png", 0),
    "G3": ("hold", GEN, f"{X}/v1tf-ex1s-10-f8-2p-s44.t1236.esrv.mp4", f"{F}/data/t1449/frames/ex1-first.png", 0),
    "G1-44": ("change", GEN, f"{F}/private/head-dip/t1459/clips/v1tp-ex2s-10-f8-2p-s44.mp4", f"{F}/data/t1449/frames/ex2-first.png", 0),
    "G1-42": ("change", GEN, f"{F}/private/head-dip/t1459/clips/v1tp-ex2s-10-f8-2p-s42.mp4", f"{F}/data/t1449/frames/ex2-first.png", 0),
    "G1-43": ("change", GEN, f"{F}/private/head-dip/t1459/clips/v1tp-ex2s-10-f8-2p-s43.mp4", f"{F}/data/t1449/frames/ex2-first.png", 0),
    "G2": ("change", GEN, f"{X}/v1te-ex2s-10-f8-2p-s44.t1280.esrv.mp4", f"{F}/data/t1449/frames/ex2-first.png", 0),
    "F2": ("change", GEN, f"{T7}/out/v1th/v1th-mos-10-f8-2p-s44.yuv", f"{T7}/frames/mo-first.png", 0),
}  # fmt: skip
W, H = 1344, 768


def load(src):
    if src.endswith(".yuv"):
        return np.fromfile(src, np.uint8).reshape(-1, H * 3 // 2, W)
    vid, _, h, w = decode_frames(src)
    assert (h, w) == (H, W), (h, w)
    return vid


def apply(vid, g):
    """U and V of frame k times g[k] about 128, one rounding, 4x4 ordered dither; luma untouched."""
    q = H // 4
    dither = np.tile(bayer(4), (H // 8 + 1, W // 8 + 1))[: H // 2, : W // 2].astype(np.float32).reshape(-1)
    new = vid.copy()
    for k in range(len(vid)):
        if g[k] == 1:
            continue
        for a in (H, H + q):
            pl = new[k, a : a + q].reshape(-1)
            pl[:] = np.clip(np.floor(128 + np.float32(g[k]) * (pl.astype(np.float32) - 128) + dither), 0, 255)
    return new


def encode(vid, dst):
    """the raw export: x264 veryfast crf 17, mbtree off, no sharpen."""
    enc = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt",
                            "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "17", "-x264-params", "mbtree=0", "-pix_fmt", "yuv420p", str(dst)],
                           stdin=subprocess.PIPE)  # fmt: skip
    enc.stdin.write(vid.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0


def uvabs(f):
    q = H // 4
    return [
        float(np.abs(f[a : a + q].reshape(H // 2, W // 2).astype(np.float32)[8:-8, 8:-8] - 128).mean())
        for a in (H, H + q)
    ]


def flicker(g, win):
    x0, y0, w, h = win
    c = g[24:, y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    d = c[1:] - c[:-1]
    return float(np.abs(d - d.mean((1, 2), keepdims=True)).mean())


def read(vid, pic, wins):
    pm, pu = mag(pic, H, W), uvabs(pic)
    y = vid[:, :H]
    s = y.reshape(len(y), 128, 6, 224, 6).mean((2, 4), dtype=np.float32)
    mad = np.abs(s[1:] - s[:-1]).mean((1, 2))
    u0 = uvabs(vid[0])
    return {
        "colour": {str(k): mag(vid[k], H, W) / pm for k in FR},
        "own": {str(k): mag(vid[k], H, W) / mag(vid[0], H, W) for k in (24, 48, 120)},
        "uv0": [u0[0] / pu[0], u0[1] / pu[1]],
        "luma": {str(k): float(y[k, 16:-16, 16:-16].mean()) for k in FR},
        "flicker": {n: flicker(y, w) for n, w in {**wins, "frame": (0, 0, W, H)}.items()},
        "copies": copies([float(v) for v in mad]),
    }


def pinned(vid, pic):
    """serving's pin step alone: frame 0 is the start picture, the difference fades with a cosine over frames 1-3."""
    pm, d = mag(pic, H, W), pic.astype(np.float32) - vid[0].astype(np.float32)
    out = []
    for k in PINK:
        wk = 0.5 * (1 + np.cos(np.pi * k / 4)) if k < 4 else 0.0
        out.append(mag(np.clip(vid[k].astype(np.float32) + wk * d, 0, 255), H, W) / pm)
    return out


def fur(mp4, pic):
    env = dict(os.environ, MARGIN="16", BOX="100,330,320,240")
    p = subprocess.run([sys.executable, "-I", "/home/smarton/chat-run/perframe.py", pic, str(mp4)], capture_output=True,
                       text=True, env=env)  # fmt: skip
    return parse_perframe(p.stdout).get("detail", {})


def crops(a_mp4, p_mp4, wins, dst):
    ks = (1, 4, 8, 9, 24, 120)
    sel = "+".join(f"eq(n\\,{k})" for k in ks)
    fr = []
    for m in (a_mp4, p_mp4):
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(m), "-vf", f"select='{sel}'", "-vsync", "0",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout  # fmt: skip
        fr.append(dict(zip(ks, np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3))))
    crop_sheet(fr[0], fr[1], wins, dst)


def rows(label):
    cls, wins, src, picp, hedgehog = CLIPS[label]
    out = OUT / "rows" / f"{label}.json"
    if out.exists():
        return
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    (PAGE / "crops").mkdir(parents=True, exist_ok=True)
    vid, pic = load(src), picture_frame(picp, H, W)
    g0 = mag(pic, H, W) / mag(vid[0], H, W)
    _, _, m = curve(vid, H, W)
    g8 = float(1 / m[-1])
    prc, p0 = LO <= g8 < HI, P0LO <= g0 < P0HI
    gk = np.ones(len(vid))
    if prc:
        gk[1:] = [1 / m[min(k, 8) - 1] for k in range(1, len(vid))]
    gt = gk * (g0 if p0 else 1.0)
    _, _, pm = picture_curve(vid, H, W, pic)
    a_mp4, p_mp4 = OUT / "clips" / f"{label}-a0.mp4", OUT / "clips" / f"{label}-p0c.mp4"
    d = {"label": label, "class": cls, "source": src, "picture": picp, "frames": len(vid), "g0": g0, "g8": g8,
         "prc_trims": bool(prc), "p0c_trims": bool(p0), "total_gain_8": float(gt[min(8, len(gt) - 1)]),
         "pic1487_g8": float(1 / pm[-1])}  # fmt: skip
    new, old = apply(vid, gt), apply(vid, gk)
    assert (new[:, :H] == vid[:, :H]).all()
    d["pinned"] = {"frames": PINK, "as served": pinned(vid, pic), "prc": pinned(old, pic), "p0c": pinned(new, pic)}
    d["prc_colour"] = {str(k): mag(old[k], H, W) / mag(pic, H, W) for k in FR}
    del old
    encode(vid, a_mp4)
    encode(new, p_mp4)
    del new, vid
    a, p = load(str(a_mp4)), load(str(p_mp4))
    d["a0"], d["p0c"] = read(a, pic, wins), read(p, pic, wins)
    ya, yp = a[:, :H].astype(np.float32), p[:, :H].astype(np.float32)
    mse = float(np.mean((ya - yp) ** 2))
    ca, cp = a[::4, H:].astype(np.float32).ravel(), p[::4, H:].astype(np.float32).ravel()
    d["first_pass"] = {
        "psnr_luma": 10 * np.log10(255.0**2 / max(mse, 1e-9)),
        "pcc_chroma": float(np.corrcoef(ca, cp)[0, 1]),
    }
    del a, p, ya, yp, ca, cp
    if hedgehog:
        d["fur"] = {"a0": fur(a_mp4, picp), "p0c": fur(p_mp4, picp)}
    crops(a_mp4, p_mp4, wins, PAGE / "crops" / f"{label}-crops.png")
    A, P = d["a0"], d["p0c"]
    dl = max(abs(P["luma"][k] - A["luma"][k]) for k in A["luma"])
    fl = all(P["flicker"][k] <= 1.03 * A["flicker"][k] for k in A["flicker"])
    cp_ = not set(P["copies"]) - set(A["copies"])
    c = P["colour"]
    if cls == "hold":
        d["lines"] = {"P-1": all(0.99 <= c[k] <= 1.01 for k in ("0", "2", "4", "8")),
                      "P-2": all(0.98 <= c[k] <= 1.02 for k in ("24", "48", "120")),
                      "P-3": fl, "P-4": dl <= 0.05, "P-5": cp_}  # fmt: skip
    else:
        d["lines"] = {"Q-0": 0.99 <= c["0"] <= 1.01, "C-2": fl, "C-3": dl <= 0.05,
                      "C-4": all(P["own"][k] >= 0.93 * A["own"][k] for k in A["own"]), "copies": cp_}  # fmt: skip
    d["luma_max_diff"], d["uv_apart_0"] = dl, abs(P["uv0"][0] - P["uv0"][1])
    out.write_text(json.dumps(d, indent=1, default=float))
    print(f"{label} {cls}: g_0 {g0:.4f} ({'trim' if p0 else 'no trim'}) g_8 {g8:.4f} ({'trim' if prc else 'no trim'}) "
          f"lines {d['lines']}", flush=True)  # fmt: skip


def pair(label):
    a = rgb_frames(OUT / "clips" / f"{label}-a0.mp4", W, H)
    p = rgb_frames(OUT / "clips" / f"{label}-p0c.mp4", W, H)
    (PAGE / "pairs").mkdir(parents=True, exist_ok=True)
    pre = str(PAGE / "pairs" / f"{label}-p0c-played-pair")
    pair_video(a, p, pre + ".mp4")
    print(pre + ".mp4", *pair_sheets(a, p, pre))


def table():
    f3 = lambda v: " ".join(f"{x:.3f}" for x in v)  # noqa: E731
    out = []
    for label in CLIPS:
        f = OUT / "rows" / f"{label}.json"
        if not f.exists():
            out.append(f"{label}: no rows")
            continue
        d = json.loads(f.read_text())
        A, P = d["a0"], d["p0c"]
        out.append(f"== {label} ({'colour should hold' if d['class'] == 'hold' else 'colour really changes'}) "
                   f"{Path(d['source']).name}")  # fmt: skip
        out.append(f"  g_0 {d['g0']:.4f} ({'trim' if d['p0c_trims'] else 'NO TRIM'}); prc g_8 {d['g8']:.4f} "
                   f"({'trim' if d['prc_trims'] else 'no trim'}); total gain from frame 8 {d['total_gain_8']:.4f}; "
                   f"task 1487's picture form g_8 {d['pic1487_g8']:.4f}")  # fmt: skip
        out.append("  colour over the picture at frames " + " ".join(map(str, FR)))
        out.append("    as served " + f3(A["colour"].values()))
        out.append("    prc alone " + f3(d["prc_colour"].values()) + "  (frames before the encode)")
        out.append("    p0c       " + f3(P["colour"].values()))
        out.append(f"  after serving's pin (emulated), frames {' '.join(map(str, d['pinned']['frames']))}: as served "
                   + f3(d["pinned"]["as served"]) + " | prc " + f3(d["pinned"]["prc"]) + " | p0c " + f3(d["pinned"]["p0c"]))  # fmt: skip
        out.append(f"  frame 0 after p0c, U {P['uv0'][0]:.3f} V {P['uv0'][1]:.3f} (apart {d['uv_apart_0']:.3f}); as served U "
                   f"{A['uv0'][0]:.3f} V {A['uv0'][1]:.3f}")  # fmt: skip
        out.append("  flicker as served | p0c: " + ", ".join(f"{k} {A['flicker'][k]:.3f} | {P['flicker'][k]:.3f}" for k in A["flicker"])
                   + f"; luma max diff {d['luma_max_diff']:.3f}; near-copy frames {A['copies']} | {P['copies']}")  # fmt: skip
        out.append(
            "  colour against own frame 0 at 24 48 120: as served "
            + f3(A["own"].values())
            + " | p0c "
            + f3(P["own"].values())
        )
        out.append(f"  first pass, p0c against as served: PSNR luma {d['first_pass']['psnr_luma']:.2f} dB, PCC chroma "
                   f"{d['first_pass']['pcc_chroma']:.4f}")  # fmt: skip
        if "fur" in d:
            fa, fp = d["fur"]["a0"], d["fur"]["p0c"]
            out.append("  fur window detail at 8 24 120: as served " + " ".join(f"{fa.get(k, float('nan')):.3f}" for k in ("8", "24", "120"))
                       + " | p0c " + " ".join(f"{fp.get(k, float('nan')):.3f}" for k in ("8", "24", "120")))  # fmt: skip
        out.append("  lines: " + ", ".join(f"{k} {'ok' if v else 'MISS'}" for k, v in d["lines"].items()))
    print("\n".join(out))


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "rows":
        for lb in rest:
            rows(lb)
    elif mode == "pair":
        pair(rest[0])
    else:
        table()
