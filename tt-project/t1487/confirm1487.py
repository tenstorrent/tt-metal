#!/usr/bin/env python3
"""confirm1487.py: the fresh-clip read of form prc and the picture-referenced measure (RULE.txt, addenda of 12-08).
CPU only.

  frames NAME YUV REC PIC DST OUT.json    from the job's lossless frames: DST/NAME.a0.yuv (as served), NAME.prb.yuv
                                          (form prc, inside its bound) and NAME.pic.yuv (the picture-referenced gain,
                                          inside its bound) with the record, for rule1449 post; OUT.json: the curves
  read X NAME CLASS PIC OUT.json [L=x,y,w,h ...]
                                          on the raw exports rule1449 post wrote under X: the played pair, its frame
                                          sheets, 1 x crops of the windows L and the lines of the clip's class
                                          (face | still: colour should hold; motion: colour really changes)
The picture-referenced gain: r_k = chroma magnitude(frame k) / chroma magnitude(start picture as yuv420p, same
border), k = 0..8, smoothed 1-2-1, running maximum m_k; frames 0..8 get 128 + (P - 128) / m_k on U and V, later
frames 1 / m_8; only for 0.90 <= 1 / m_8 < 1.00."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guardtable1487 import copies as near_copies  # noqa: E402
from ramp1487 import HI, LO, bayer, curve, decode_frames, mag, ramp_trim  # noqa: E402

PLO, PHI = 0.90, 1.00
CF = ("2", "4", "8", "24", "48", "120")
LF = ("0",) + CF
SHEET = (*range(13), 16, 24, 32, 40, 48, 72, 96, 120, 180, 240)
FLICK = {
    "face": {"wall": (1100, 40, 192, 192), "curtain": (8, 192, 112, 384)},
    "still": {"sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)},
    "motion": {},
}


def picture_frame(pic, h, w):
    vf = f"scale={w}:{h}:flags=lanczos,format=yuv420p"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", pic, "-vf", vf, "-frames:v", "1", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(h * 3 // 2, w)


def picture_curve(vid, h, w, pic):
    pm = mag(pic, h, w)
    r = [mag(vid[k], h, w) / pm for k in range(9)]
    e = [r[0], *r, r[-1]]
    s = [(e[i - 1] + 2 * e[i] + e[i + 1]) / 4 for i in range(1, 10)]
    return r, s, np.maximum.accumulate(s)


def picture_gain(vid, h, w, m):
    """gain 1 / m[k] on U and V of frames 0..8, 1 / m[8] later, written by ramp_trim's rule (4x4 ordered dither)."""
    q = h // 4
    dither = np.tile(bayer(4), (h // 8 + 1, w // 8 + 1))[: h // 2, : w // 2].astype(np.float32).reshape(-1)
    new = vid.copy()
    for k in range(len(vid)):
        g = np.float32(1 / m[min(k, 8)])
        for a in (h, h + q):
            pl = new[k, a : a + q].reshape(-1)
            pl[:] = np.clip(np.floor(128 + g * (pl.astype(np.float32) - 128) + dither), 0, 255)
    return new


def confirm_frames(name, yuv, rec, pic, dst, out):
    dst = Path(dst)
    w, h = json.loads(Path(rec).read_text())["size"]
    vid = np.fromfile(yuv, np.uint8).reshape(-1, h * 3 // 2, w)
    r, s, m = curve(vid, h, w)
    g8 = float(1 / m[-1])
    ok = LO <= g8 < HI
    pr, ps, pm = picture_curve(vid, h, w, picture_frame(pic, h, w))
    p8 = float(1 / pm[-1])
    pok = PLO <= p8 < PHI
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rec, dst / f"{name}.json")
    for tag in ("a0", "prb", "pic"):
        (dst / f"{name}.{tag}.yuv").unlink(missing_ok=True)
    os.link(yuv, dst / f"{name}.a0.yuv")
    d = {"name": name, "frames": len(vid), "size": [w, h], "g8": round(g8, 4), "bound": [LO, HI], "trimmed": ok,
         "r": r, "m": [float(x) for x in m], "pic_g8": round(p8, 4), "pic_bound": [PLO, PHI], "pic_trimmed": pok,
         "pic_r": pr, "pic_m": [float(x) for x in pm]}  # fmt: skip
    if ok:
        new = ramp_trim(vid, h, w, m)
        assert (new[:, :h] == vid[:, :h]).all() and (new[0] == vid[0]).all()
        d["luma_planes_identical"] = True
        new.tofile(dst / f"{name}.prb.yuv")
        del new
    if pok:
        new = picture_gain(vid, h, w, pm)
        assert (new[:, :h] == vid[:, :h]).all()
        new.tofile(dst / f"{name}.pic.yuv")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(d, indent=1))
    print(f"frames {name}: g_8 {g8:.4f} ({'trim' if ok else 'NO TRIM'}) r " + " ".join(f"{x:.4f}" for x in r)
          + f" | picture-referenced g_8 {p8:.4f} ({'trim' if pok else 'NO TRIM'}) r0-8 "
          + " ".join(f"{x:.4f}" for x in pr), flush=True)  # fmt: skip


def rgb_frames(mp4, w, h):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0",
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def halve(f, n=2):
    h, w, c = f.shape
    return f.reshape(h // n, n, w // n, n, c).mean((1, 3)).astype(np.uint8)


def diff8(a, b):
    return np.clip(8 * np.abs(a.astype(np.int16) - b.astype(np.int16)), 0, 255).astype(np.uint8)


def pair_panels(a, p, k):
    """as served | trimmed over 8 x |trimmed - as served| | 8 x |trimmed(k) - trimmed(k-1)|, each at half size."""
    step = diff8(p[k], p[k - 1]) if k else np.zeros_like(p[0])
    return halve(a[k]), halve(p[k]), halve(diff8(p[k], a[k])), halve(step)


def pair_video(a, p, dst):
    h, w = a.shape[1:3]
    enc = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
                            "-pix_fmt", "yuv444p", str(dst)], stdin=subprocess.PIPE)  # fmt: skip
    for k in range(len(a)):
        x = pair_panels(a, p, k)
        enc.stdin.write(np.vstack([np.hstack(x[:2]), np.hstack(x[2:])]).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0


def pair_sheets(a, p, prefix):
    frames, out = [k for k in SHEET if k < len(a)], []
    for i in range(0, len(frames), 8):
        rows = []
        for k in frames[i : i + 8]:
            im = Image.fromarray(np.hstack([halve(x) for x in pair_panels(a, p, k)]))
            ImageDraw.Draw(im).text((4, 4), f"frame {k}", fill=(255, 255, 0))
            rows.append(np.asarray(im))
        out.append(f"{prefix}-sheet{i // 8}.png")
        Image.fromarray(np.vstack(rows)).save(out[-1])
    return out


def crop_sheet(a, p, wins, dst, frames=(1, 4, 8, 9, 24, 120)):
    """1 x crops per window: one row per frame, as served | trimmed | 8 x |difference|."""
    cols = []
    for x0, y0, w, h in wins.values():
        sl = np.s_[y0 : y0 + h, x0 : x0 + w]
        cols.append(np.vstack([np.hstack([a[k][sl], p[k][sl], diff8(p[k], a[k])[sl]]) for k in frames]))
    hh = max(c.shape[0] for c in cols)
    cols = [np.pad(c, ((0, hh - c.shape[0]), (0, 8), (0, 0))) for c in cols]
    Image.fromarray(np.hstack(cols)).save(dst)


def chroma_curve(mp4):
    vid, _, h, w = decode_frames(str(mp4))
    m0 = mag(vid[0], h, w)
    return [round(mag(vid[k], h, w) / m0, 4) for k in range(13)]


def confirm_read(x, name, cls, pic, out, *crops):
    x = Path(x)
    os.environ["T1431_X"], os.environ["T1431_PIC"] = str(x), pic
    sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1431")
    import measure1431 as q

    cur = json.loads((x / "ramp" / f"{name}.json").read_text())
    rows = {
        t: json.loads(f.read_text()) for t in ("a0", "prb", "pic") if (f := x / "rows" / f"{name}-{t}.json").exists()
    }
    wins = {**FLICK[cls], "frame": (0, 0, q.W, q.H)}
    grey = {t: q.grey(x / "clips" / f"{name}-{t}.mp4") for t in rows}
    fl = {t: {k: q.flicker(g, w) for k, w in wins.items()} for t, g in grey.items()}
    a = rows["a0"]
    d = {"name": name, "class": cls, "g8": cur["g8"], "trimmed": cur["trimmed"], "pic_g8": cur["pic_g8"],
         "pic_trimmed": cur["pic_trimmed"], "flicker": fl, "lines": {}, "files": {},
         "chroma_f0_0to12": {t: chroma_curve(x / "clips" / f"{name}-{t}.mp4") for t in rows}}  # fmt: skip
    print(f"== {name} ({cls}): g_8 {cur['g8']:.4f} {'TRIM' if cur['trimmed'] else 'NO TRIM (as served byte for byte)'}"
          f"; picture-referenced g_8 {cur['pic_g8']:.4f} {'trim' if cur['pic_trimmed'] else 'no trim'}")  # fmt: skip
    for t, c in d["chroma_f0_0to12"].items():
        print(f"  colour/own frame 0, frames 0-12, {t}: " + " ".join(f"{v:.3f}" for v in c))
    full = {t: rgb_frames(x / "clips" / f"{name}-{t}.mp4", q.W, q.H) for t in rows}
    cw = {k: tuple(int(v) for v in s.split(",")) for k, s in (c.split("=") for c in crops)} or FLICK[cls]
    for t in ("prb", "pic"):
        if t not in rows:
            continue
        p = rows[t]
        pre = str(x / "clips" / f"{name}-{t}-played-pair")
        pair_video(full["a0"], full[t], pre + ".mp4")
        d["files"][t] = [pre + ".mp4", *pair_sheets(full["a0"], full[t], pre)]
        if cw:
            crop_sheet(full["a0"], full[t], cw, pre + "-crops.png")
            d["files"][t].append(pre + "-crops.png")
        ca, cp = ([r["C1_f0"]["chroma"][k] for k in CF] for r in (a, p))
        pa, pp = ([r["C1"]["chroma"][k] for k in LF] for r in (a, p))
        dl = max(abs(p["C2"][k] - a["C2"][k]) for k in LF)
        na, nb = near_copies(a["motion"]["mad"]), near_copies(p["motion"]["mad"])
        ln = {
            "G-a colour no farther from 1.0 than as served + 0.005": all(
                abs(v - 1) <= abs(u - 1) + 0.005 for u, v in zip(ca, cp)
            ),
            "G-b / C-2 flicker not up 3 %": all(fl[t][k] <= 1.03 * fl["a0"][k] for k in wins),
            "G-c / C-3 luma within 0.05": dl <= 0.05,
            "G-d no new near-copy frame": not set(nb) - set(na),
            "C-4 colour at 24 48 120 at least 0.93 of as served": all(v / u >= 0.93 for u, v in zip(ca[3:], cp[3:])),
        }
        d["lines"][t] = ln
        print(f"  -- {t} against as served")
        print("  colour/own frame 0 at 2 4 8 24 48 120: as served " + " ".join(f"{v:.3f}" for v in ca) + f" | {t} "
              + " ".join(f"{v:.3f}" for v in cp))  # fmt: skip
        print("  colour/start picture at 0 2 4 8 24 48 120: as served " + " ".join(f"{v:.3f}" for v in pa) + f" | {t} "
              + " ".join(f"{v:.3f}" for v in pp))  # fmt: skip
        print("  flicker " + "; ".join(f"{k} {fl['a0'][k]:.4f} -> {fl[t][k]:.4f} ({(fl[t][k] / fl['a0'][k] - 1) * 100:+.1f} %)"
                                       for k in wins))  # fmt: skip
        print(f"  luma moved by at most {dl:.3f} grey level; near-copy frames as served {na}, {t} {nb}")
        print("  " + "; ".join(f"{k}: {'ok' if v else 'MISS'}" for k, v in ln.items()))
    if len(rows) == 1:
        print(
            "  colour/own frame 0 at 2 4 8 24 48 120, as served: "
            + " ".join(f"{a['C1_f0']['chroma'][k]:.3f}" for k in CF)
        )
        print(
            "  colour/start picture at 0 2 4 8 24 48 120, as served: "
            + " ".join(f"{a['C1']['chroma'][k]:.3f}" for k in LF)
        )
    Path(out).write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    {"frames": confirm_frames, "read": confirm_read}[sys.argv[1]](*sys.argv[2:])
