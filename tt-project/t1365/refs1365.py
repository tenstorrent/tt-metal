#!/usr/bin/env python3
"""Task 1365: the sign-text pulse on reference clips (TT Console, Chili) beside our served clips, from mp4 files.

The rule is /home/smarton/fasth3/private/erosmax-wobble-refs/RULE-REFS.txt (written before any pulse number was read).
  rows OUT.jsonl tag=path ...   read each clip (resumes by tag): the named windows and the 28 tiles, reads 17 and 4,
                                plain and with the global motion compensated
The measure functions are task 1360's, imported unedited (seeds1360.py). numpy only; run as python3 -I.
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seeds1360 as S  # noqa: E402

W, H, Q, T0, NF = S.W0, S.H0, 192, S.T0, S.NF
TILES = [(a, b, Q) for b in range(0, H, Q) for a in range(0, W, Q)]      # 7 x 4 = 28


def meta(path):
    keys = "codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,bit_rate,has_b_frames"
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=" + keys,
                          "-of", "default=nw=1", path], check=True, capture_output=True, text=True).stdout
    m = dict(line.split("=", 1) for line in out.split("\n") if "=" in line)
    types = subprocess.run(["ffprobe", "-v", "error", "-threads", "4", "-select_streams", "v:0", "-show_entries",
                            "frame=pict_type", "-of", "csv=p=0", path], check=True, capture_output=True,
                           text=True).stdout.replace("\n", "").replace(",", "")
    with open(path, "rb") as f:
        enc = re.search(rb"x264 - core[^\x00]{0,900}", f.read(8 << 20))
    enc = enc.group(0).decode("ascii", "replace") if enc else ""
    pick = {k: (re.search(r"\b%s=([^ ]+)" % k, enc) or [None, "?"])[1]
            for k in ("ref", "me", "subme", "trellis", "bframes", "mbtree", "crf", "bitrate", "rc", "deblock")}
    core = (re.search(r"core (\d+ r\d+|\d+)", enc) or [None, "?"])[1]
    pts = sorted(float(v) for v in subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0",
         path], check=True, capture_output=True, text=True).stdout.split() if v.strip(","))
    odd = [[i + 1, round(pts[i + 1] - pts[i], 4)] for i in range(len(pts) - 1) if abs(pts[i + 1] - pts[i] - 1 / 24) > 1e-3]
    t = np.arange(T0 + 1, len(types))
    pcount = [int(sum(types[i] == "P" for i in t[t % 4 == p])) for p in range(4)]
    return dict(codec=m.get("codec_name"), profile=m.get("profile"), w=int(m["width"]), h=int(m["height"]),
                rate=m.get("r_frame_rate"), avg_rate=m.get("avg_frame_rate"), frames=len(types),
                nb_frames=m.get("nb_frames"), bitrate=int(m.get("bit_rate") or 0), bytes=os.path.getsize(path),
                types={k: types.count(k) for k in "IPB"}, p_by_phase4=pcount, odd_steps=odd, x264=core, enc=pick)


def load_y(path):
    """The stored frames (-vsync 0): ffmpeg's default made 244 of the 243 by repeating one to fill the timeline."""
    raw = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-map", "0:v:0",
                                        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], check=True,
                                       capture_output=True).stdout, np.uint8)
    fs = W * H * 3 // 2
    return None if raw.size % fs else raw.reshape(-1, fs)[:, :W * H].reshape(-1, H, W)


def shifts17(s):
    """R at each of the 17 shifts of our layout (shift 0 is the read; the others are for information)."""
    out = []
    for k in range(17):
        lat = tuple((p + k) % 17 for p in S.LATENT)
        allp = tuple((p + k) % 17 for p in S.JOIN + S.LATENT)
        out.append(S.level(s, lat) / max(S.level(s, allp, inside=False), 0.02))
    return [round(v, 4) for v in out]


def period(s, n):
    t = np.arange(T0 + 1, len(s))
    m = [float(s[t[t % n == p]].mean()) for p in range(n)]
    return [m[p] / max((sum(m) - m[p]) / (n - 1), 0.02) for p in range(n)]


def read(s):
    """Reads 17 and 4 of one series of change per frame."""
    lv = S.level(s, S.LATENT)
    plain = S.level(s, S.JOIN + S.LATENT, inside=False)
    r4 = period(s, 4)
    return dict(L=lv, plain=plain, R=lv / max(plain, 0.02), sh17=shifts17(s), R4=[round(v, 4) for v in r4],
                c3=max(period(s, 3)), c5=max(period(s, 5)), F=float(s[T0 + 1:].mean()))


def compensated(y, wins):
    """s_c[t] and the fitted shift per window: d fitted on [1, gx, gy, X*gx + Y*gy] over the window's interior."""
    n = len(y)
    sc = np.full((len(wins), n), np.nan)
    sh = np.full((len(wins), n), np.nan)
    ax = (np.arange(1, Q - 1) - (Q - 1) / 2) / (Q / 2)                  # position from the centre, edge = 1
    X, Y = np.meshgrid(ax, ax)
    prev = y[0].astype(np.float64)
    for t in range(1, n):
        cur = y[t].astype(np.float64)
        d, m = cur - prev, (cur + prev) / 2
        for i, (a, b, q) in enumerate(wins):
            mw = m[b:b + q, a:a + q]
            gx = (mw[1:-1, 2:] - mw[1:-1, :-2]) / 2
            gy = (mw[2:, 1:-1] - mw[:-2, 1:-1]) / 2
            g = np.stack([np.ones(gx.size), gx.ravel(), gy.ravel(), (X * gx + Y * gy).ravel()], 1)
            dw = d[b + 1:b + q - 1, a + 1:a + q - 1].ravel()
            c = np.linalg.lstsq(g.T @ g, g.T @ dw, rcond=None)[0]
            sc[i, t] = np.abs(dw - g @ c).mean()
            sh[i, t] = float(np.hypot(c[1], c[2]) + abs(c[3]))          # px; the zoom term at the window edge
        prev = cur
    return sc, sh


def window(y, win, sc, sh):
    a, b, q = win
    m = S.measure(y, a, b, q)                                            # task 1360's row: R, L, plain, still
    plain = read(S.series(np.asarray(y[:, b:b + q, a:a + q])))
    comp = read(sc)
    ok = sh[T0 + 1:] <= 1.0
    return dict(win=list(win), still=m["still"], c133=round(m["c133"], 4), c242=round(m["c242"], 4),
                detail24=S.lap(y[24, b:b + q, a:a + q]), R1360=m["R"], L1360=m["L"], plain1360=m["plain"],
                L_step=m["L_step"], raw=plain, comp=comp, valid=bool(ok.mean() >= 0.95),
                shift_ok=round(float(ok.mean()), 4), shift_med=round(float(np.median(sh[T0 + 1:])), 4))


def rows(out, *clips):
    done = set()
    if os.path.exists(out):
        done = {json.loads(line)["tag"] for line in open(out)}
    for item in clips:
        tag, path = item.split("=", 1)
        if tag in done:
            continue
        mt = meta(path)
        row = dict(tag=tag, path=path, meta=mt)
        fits = mt["frames"] == NF and mt["rate"] == "24/1" and (mt["w"], mt["h"]) == (W, H)
        y = load_y(path) if fits else None
        if y is None or len(y) != NF:
            row["fits"] = False
            row["decoded"] = None if y is None else len(y)
        else:
            row["fits"] = True
            wins = list(S.WINDOWS.values()) + TILES
            sc, sh = compensated(y, wins)
            for i, name in enumerate(S.WINDOWS):
                row[name] = window(y, wins[i], sc[i], sh[i])
            row["tiles"] = [window(y, wins[i], sc[i], sh[i]) for i in range(len(S.WINDOWS), len(wins))]
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("row", tag, flush=True)
    print("ROWS-DONE", flush=True)


if __name__ == "__main__":
    {"rows": rows}[sys.argv[1]](*sys.argv[2:])
