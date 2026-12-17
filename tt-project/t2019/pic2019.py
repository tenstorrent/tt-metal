#!/usr/bin/env python3
"""Task 2019: clip read + sheet for same-noise pairs of H3 clips (left = arm A, right = the arm).

pic1971.py (task 1971) with the measures unchanged. Changed for task 2019 only: it runs on blx04 through fasth3-cpu
(one process at a time: background stability is read before the frame reads, or taken from --bg-rows, the first
stage's rows), the sound rate is the rows' sampling_rate (--rate, default 32000 as in 1971), the picture's own
Laplacian variance is kept (pic_lap), the pair encode uses 2 encoder threads. Below: pic1971.py's text.


pic1966.py's form (task 1966) with the two sides named by the caller, pictures optional (a text clip has none), the
first-pass pair numbers and the sound rows added. Runs on yyz2-c31u02 (CPU only) through stage-pic1971.sh. The
project's own measure code, unchanged, from h3tools/ (h3_clip_measures.py, h3_bg_stability.py, measure1923.py).
Per side:
  luma       frame mean at frames 0/8/24/120/last; with pictures also frame mean minus the picture's mean and the
             first_frames lines. Luma lines are read on raw clips; the serving host corrects them for users.
  detail     Laplacian variance and bands() finest (hair scale) / mid (edge scale) of the whole frame at frames
             0/8/24/120/last; with pictures as a share of the picture's (last against the last picture)
  flicker    h3 still_flicker and measure1923.flick (stillest quarter of 32 px blocks); cadence held / pulse
  sound      from the exported track (npy, 32 kHz): gated LUFS, peak, clip share (>= 0.999), RMS, floor
Per pair:
  first pass luma PSNR of right against left per frame (mean, min, the worst frame), PCC, audio cosine
  bg         h3_bg_stability.pair(dense=left, arm=right): swim of each and ratio (right / left)

    pic1971.py measure --label L --names A B --out DIR --bgpy PY --pairs-file TSV
    pic1971.py sheet   --names A B --labels "left text" "right text" --out DIR --ffmpeg BIN --pairs-file TSV [--diff]
                       [--rows rows-L.jsonl]
TSV: left mp4, right mp4, tag, left audio npy, right audio npy, first picture, last picture ('-' = none).
Sheet: DIR/<TAG>.mp4 = left | right (640x366 each, 1280 wide; with --diff the difference |left - right| x4 (luma)
beneath), one libx264 encode, the LEFT's sound; DIR/<TAG>-f{8,24,120,last,worst}.png = left | right stills.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "h3tools"))

NOTE = "luma lines are read on raw clips; the serving host corrects them for users"
FRAMES = (0, 8, 24, 120)
RATE = 32000


def probe(path):
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        return int(s.codec_context.width), int(s.codec_context.height), s.codec_context.color_range == 2


def load_h3():
    import h3_clip_measures as m

    m.probe = probe  # no ffprobe on the host
    return m


def r(v, n=3):
    return None if v is None else round(float(v), n)


def arm_read(m, clip, pic_first, pic_last):
    """All picture reads of one clip (frames from ffmpeg gray, as the project's first_frames read them)."""
    import numpy as np

    w, h, full = m.probe(clip)
    y = m.read_luma(clip, None, (w, h))
    n = len(y)
    last = n - 1
    at = [(str(f), f) for f in FRAMES if f < n] + [("last", last)]
    mean = y.mean((1, 2))
    out = {"clip": str(clip), "frames": n, "size": [w, h], "full_range_flag": bool(full)}
    out["luma_mean"] = {k: r(mean[i], 2) for k, i in at}
    out["lap"] = {k: r(m.lap(y[i], 16), 1) for k, i in at}
    ba = {}
    for k, i in at:
        bv = m.band_vars(m.trim(y[i : i + 1], 16, None)[0][0])
        ba[k] = {"hair": r(bv[0], 2), "edge": r(bv[1], 2), "coarse": r(bv[2], 2)}
    out["bands_abs"] = ba
    out["flicker"] = r(m.still_flicker(y, 16), 4)
    cd = m.cadence(y.reshape(n, h // 2, 2, w // 2, 2).mean((2, 4)))
    out["held"], out["pulse"] = r(cd.get("held"), 4), r(cd.get("pulse"), 3)
    if pic_first:
        pf = m.picture_luma(pic_first, w, h, True)
        pl = m.picture_luma(pic_last, w, h, True) if pic_last else pf
        ff = m.first_frames(y, pf, 16)
        out["luma0"] = r(ff["luma0"])
        out["pic_lap"] = r(m.lap(pf, 16), 1)  # t2019: the picture's own, for the share lines of the table
        out["luma_delta"] = {str(k): r(v) for k, v in ff["luma_delta"].items()}
        out["soft"] = {str(k): r(v, 3) for k, v in ff["soft"].items()}
        fit = {k: r(mean[i] - pf.mean(), 2) for k, i in at if k != "last"}
        fit["last"] = r(mean[last] - pl.mean(), 2)
        out["luma_fit"] = fit  # frame mean minus picture mean (first picture; 'last' against the last picture)
        d = {}
        pbs = {t: m.band_vars(m.trim(y[:1], 16, None, pic)[1]) for t, pic in (("first", pf), ("last", pl))}
        for k, i in at:
            pb = pbs["last" if (k == "last" and pic_last) else "first"]
            bv = m.band_vars(m.trim(y[i : i + 1], 16, None)[0][0])
            d[k] = {"hair": r(bv[0] / pb[0]), "edge": r(bv[1] / pb[1])}
        out["bands"] = d
        if pic_last:
            ly = y[last]
            mse = float(np.mean((ly.astype(np.float32) - np.rint(pl)) ** 2, dtype=np.float64))
            out["last_vs_pic"] = {
                "psnr_y": r(10 * np.log10(255.0**2 / mse) if mse else 99.0, 2),
                "lap_share": r(m.lap(ly, 16) / m.lap(pl, 16)),
            }
    return out, y


def flick1923(clip):
    import measure1923

    return {k: r(v, 4) for k, v in measure1923.flick(str(clip)).items()}


def kw(x, fs=RATE):  # fs is always passed by sound() below
    """K-weighting (BS.1770), loud1966.py's coefficients."""
    import numpy as np
    from scipy import signal

    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = 10 ** (G / 20)
    w = np.tan(np.pi * f0 / fs)
    vb = K**0.499666774155
    a0 = 1 + w / Q + w * w
    sh = (
        np.array([(K + vb * w / Q + w * w) / a0, 2 * (w * w - K) / a0, (K - vb * w / Q + w * w) / a0]),
        np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]),
    )
    f0, Q = 38.13547087602444, 0.5003270373238773
    w = np.tan(np.pi * f0 / fs)
    a0 = 1 + w / Q + w * w
    hp = (np.array([1, -2, 1.0]), np.array([1, 2 * (w * w - 1) / a0, (1 - w / Q + w * w) / a0]))
    return signal.lfilter(hp[0], hp[1], signal.lfilter(sh[0], sh[1], x))


def track(path):
    import numpy as np

    x = np.load(str(path), allow_pickle=False).astype(np.float64)
    x = x.reshape(-1, x.shape[-1]) if x.ndim > 2 else x
    if x.ndim == 2:
        x = x.mean(axis=0 if x.shape[0] < x.shape[1] else 1)
    return x


def sound(x, RATE=RATE):
    """extra1946.py's peak, clip share, RMS and floor; loud1966.py's gated LUFS. RATE 32000: pic1971.py's numbers
    (its 1600-sample floor frame is 50 ms)."""
    import numpy as np

    F = 1600 * RATE // 32000
    db = lambda v: round(float(20 * np.log10(v + 1e-9)), 2)
    fr = x[: x.size // F * F].reshape(-1, F)
    y = kw(x, RATE)
    n, hop = int(0.4 * RATE), int(0.1 * RATE)
    z = np.array([np.mean(y[i : i + n] ** 2) for i in range(0, y.size - n + 1, hop)])
    L = -0.691 + 10 * np.log10(z + 1e-12)
    g = z[L > -70]
    lufs = None
    if g.size:
        sp = L > max(-70, -0.691 + 10 * np.log10(g.mean()) - 10)
        lufs = round(float(-0.691 + 10 * np.log10(z[sp].mean())), 2)
    return {
        "lufs": lufs,
        "peak": round(float(np.abs(x).max()), 4),
        "clip_share": float((np.abs(x) >= 0.999).mean()),
        "rms_dbfs": db(np.sqrt((x**2).mean())),
        "floor_dbfs": db(np.percentile(np.sqrt((fr**2).mean(axis=1)), 5)),
        "dur_s": round(x.size / RATE, 2),
    }


def first_pass(ya, yb, xa, xb):
    import numpy as np

    n = min(len(ya), len(yb))
    mse = ((ya[:n].astype(np.float32) - yb[:n].astype(np.float32)) ** 2).mean((1, 2), dtype=np.float64)
    ps = np.where(mse > 0, 10 * np.log10(255.0**2 / np.maximum(mse, 1e-12)), 99.0)
    out = {
        "frames": [len(ya), len(yb)],
        "psnr_mean": r(ps.mean(), 2),
        "psnr_min": r(ps.min(), 2),
        "worst_frame": int(ps.argmin()),
        "psnr_at": {str(f): r(ps[f], 2) for f in FRAMES + (n - 1,) if f < n},
        "pcc": r(np.corrcoef(ya[:n:8].ravel(), yb[:n:8].ravel())[0, 1], 5),
    }
    if xa is not None and xb is not None:
        k = min(xa.size, xb.size)
        out["audio_cosine"] = r(xa[:k] @ xb[:k] / (np.linalg.norm(xa[:k]) * np.linalg.norm(xb[:k]) + 1e-12), 5)
    return out


def bg_pair(bgpy, left, right):
    p = subprocess.run(
        ["nice", "-n", "19", bgpy, "-I", str(HERE / "h3tools" / "h3_bg_stability.py"), "--pair", str(left), str(right)],
        capture_output=True,
        text=True,
        env=dict(os.environ, OMP_NUM_THREADS="4"),
    )
    if p.returncode:
        return {"valid": False, "why": (p.stderr or "")[-300:]}
    d = json.loads(p.stdout.strip().splitlines()[-1])
    keep = ("swim_mean", "swim_p95", "warp_err", "cam_px", "mask_frac", "stride", "no_fit", "valid")
    return {
        "valid": d.get("valid"),
        "ratio_mean": d.get("ratio_mean"),
        "ratio_own": d.get("ratio_own"),
        "left": {k: d.get("dense", {}).get(k) for k in keep},
        "right": {k: d.get("arm", {}).get(k) for k in keep},
        "right_mask_iou": d.get("arm", {}).get("mask_iou"),
        "why": d.get("why"),
    }


def pairs_from(a):
    ps = []
    for line in open(a.pairs_file):
        if line.strip() and not line.startswith("#"):
            c = line.rstrip("\n").split("\t")
            c += ["-"] * (7 - len(c))
            ps.append([None if v in ("-", "") else v for v in c[:7]])
    return ps


def f2(v, n=2):
    return "-" if v is None else ("%." + str(n) + "f") % v


def table(label, names, rows):
    A, B = names
    pics = any("luma_fit" in row[A] for row in rows)
    ks = ("0", "8", "24", "120", "last")
    L = [
        "# %s: clip read, %s (left) vs %s (right)" % (label, A, B),
        "",
        NOTE + ".",
        "",
        "Detail: Laplacian variance and the finest (hair) band of the whole frame%s."
        % ("; 'share' lines are a share of the picture's (last frame against the last picture)" if pics else ""),
        "",
        "| pair | side | luma 0/8/24/120/last | lap 0/8/24/120/last | hair 8/24/120/last | flicker (h3) | flick1923 | held | pulse |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        for arm in names:
            a = row[arm]
            L.append(
                "| %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                % (
                    row["tag"],
                    arm,
                    " / ".join(f2(a["luma_mean"].get(k), 1) for k in ks),
                    " / ".join(f2(a["lap"].get(k), 0) for k in ks),
                    " / ".join(f2(a["bands_abs"].get(k, {}).get("hair"), 1) for k in ks[1:]),
                    f2(a["flicker"], 3),
                    f2(a["flick1923"].get("still_quarter"), 3),
                    f2(a["held"], 3),
                    f2(a["pulse"]),
                )
            )
    if pics:
        L += [
            "",
            "## Against the pictures",
            "",
            "| pair | side | luma fit 0/8/24/120/last | sharp share f0/8/12/16/24 | hair share 8/24/120/last | last: psnr / lap share |",
            "|---|---|---|---|---|---|",
        ]
        for row in rows:
            for arm in names:
                a = row[arm]
                if "luma_fit" not in a:
                    continue
                lv = a.get("last_vs_pic") or {}
                L.append(
                    "| %s | %s | %s | %s | %s | %s / %s |"
                    % (
                        row["tag"],
                        arm,
                        " / ".join(f2(a["luma_fit"].get(k), 1) for k in ks),
                        " / ".join(f2(a["soft"].get(k)) for k in ("0", "8", "12", "16", "24")),
                        " / ".join(f2(a["bands"].get(k, {}).get("hair")) for k in ks[1:]),
                        f2(lv.get("psnr_y"), 1),
                        f2(lv.get("lap_share")),
                    )
                )
    L += [
        "",
        "## Pair: first pass (right against left) and background stability (ratio = right swim / left swim)",
        "",
        "| pair | psnr mean | psnr min (frame) | pcc | audio cosine | left swim | right swim | bg ratio | valid |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        p, g = row["pair"], row["bg"]
        L.append(
            "| %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s |"
            % (
                row["tag"],
                f2(p["psnr_mean"]),
                f2(p["psnr_min"]),
                p["worst_frame"],
                f2(p["pcc"], 4),
                f2(p.get("audio_cosine"), 4),
                f2((g.get("left") or {}).get("swim_mean"), 4),
                f2((g.get("right") or {}).get("swim_mean"), 4),
                f2(g.get("ratio_mean"), 3),
                g.get("valid"),
            )
        )
    L += [
        "",
        "## Sound (exported track)",
        "",
        "| pair | side | LUFS | peak | clip share | RMS dBFS | floor dBFS |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        for arm in names:
            s = row[arm].get("sound")
            if s:
                L.append(
                    "| %s | %s | %s | %s | %s | %s | %s |"
                    % (
                        row["tag"],
                        arm,
                        f2(s["lufs"]),
                        f2(s["peak"], 3),
                        "%.2e" % s["clip_share"],
                        f2(s["rms_dbfs"]),
                        f2(s["floor_dbfs"]),
                    )
                )
    return "\n".join(L) + "\n"


def measure(a):
    m = load_h3()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ps = pairs_from(a)
    t0 = time.time()
    have = {}
    if a.bg_rows and Path(a.bg_rows).exists():  # t2019: the first stage's background rows (bg2019.py), same bg_pair()
        have = {json.loads(l)["tag"]: json.loads(l)["bg"] for l in open(a.bg_rows) if l.strip()}
    rows = []
    for left, right, tag, al, ar, pf, pl in ps:
        row = {"label": a.label, "tag": tag, "note": NOTE, "names": a.names}
        bg = have[tag] if tag in have else bg_pair(a.bgpy, left, right)  # one process at a time (fasth3-cpu)
        ys, xs = [], []
        for arm, clip, au in ((a.names[0], left, al), (a.names[1], right, ar)):
            row[arm], y = arm_read(m, clip, pf, pl)
            row[arm]["flick1923"] = flick1923(clip)
            x = track(au) if au else None
            if x is not None:
                row[arm]["sound"] = sound(x, a.rate)
            ys.append(y)
            xs.append(x)
        row["pair"] = first_pass(ys[0], ys[1], xs[0], xs[1])
        del ys
        row["bg"] = bg
        rows.append(row)
        print("done %s %.0fs" % (tag, time.time() - t0), flush=True)
    with open(out / ("rows-%s.jsonl" % a.label), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    (out / ("table-%s.md" % a.label)).write_text(table(a.label, a.names, rows))
    print("wrote rows+table", flush=True)


# ---- sheet ----------------------------------------------------------------------------------------------------
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def dt(text, x=8, y=8, size=18):
    return (
        "drawtext=fontfile=%s:text='%s':x=%d:y=%d:fontsize=%d:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4"
        % (FONT, text, x, y, size)
    )


def encode(ff, left, right, dst, labels, diff):
    w, h = 640, 366
    if diff:
        g = (
            "[0:v]scale=%d:%d:flags=area,setsar=1,format=yuv420p,split=2[h][h2];"
            "[1:v]scale=%d:%d:flags=area,setsar=1,format=yuv420p,split=2[c][c2];"
            "[h]%s[hl];[c]%s[cl];[hl][cl]hstack=shortest=1[top];"
            "[h2][c2]blend=all_mode=difference,lutyuv=y='clip(val*4\\,0\\,255)':u=128:v=128,%s,pad=1280:%d:320:0:black[bot];"
            "[top][bot]vstack=shortest=1,format=yuv420p[v]"
        ) % (w, h, w, h, dt(labels[0] + "  f%{n}"), dt(labels[1] + "  f%{n}"), dt("|left - right| x4 (luma)"), h)
    else:
        g = (
            "[0:v]scale=%d:%d:flags=area,setsar=1,format=yuv420p,%s[hl];[1:v]scale=%d:%d:flags=area,setsar=1,format=yuv420p,%s[cl];"
            "[hl][cl]hstack=shortest=1,format=yuv420p[v]"
        ) % (w, h, dt(labels[0] + "  f%{n}"), w, h, dt(labels[1] + "  f%{n}"))
    cmd = [
        "nice",
        "-n",
        "19",
        ff,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(left),
        "-i",
        str(right),
        "-filter_complex",
        g,
        "-map",
        "[v]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def stills(left, right, tag, out, labels, worst):
    import av
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    def grab(path):
        with av.open(str(path)) as c:
            fs = [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]
        return fs

    fl, fr_ = grab(left), grab(right)
    n = min(len(fl), len(fr_))
    font = ImageFont.truetype(FONT, 20) if Path(FONT).exists() else ImageFont.load_default()
    names = []
    for k, i in (
        [(str(f), f) for f in FRAMES[1:] if f < n]
        + [("last", n - 1)]
        + ([("worst", worst)] if worst is not None and worst < n else [])
    ):
        sides = []
        for g, lab in ((fl, labels[0]), (fr_, labels[1])):
            im = Image.fromarray(g[i]).resize((960, 549), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            text = "%s  frame %s" % (lab, i)
            d.rectangle((0, 0, 14 + int(d.textlength(text, font=font)), 28), fill=(0, 0, 0))
            d.text((6, 3), text, fill=(255, 255, 255), font=font)
            sides.append(np.asarray(im))
        nm = "%s-f%s.png" % (tag, k)
        Image.fromarray(np.concatenate(sides, axis=1)).save(Path(out) / nm, optimize=False)
        names.append(nm)
    return names


def sheet(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    worst = {}
    if a.rows and Path(a.rows).exists():
        worst = {json.loads(l)["tag"]: json.loads(l)["pair"]["worst_frame"] for l in open(a.rows) if l.strip()}
    for left, right, tag, *_ in pairs_from(a):
        t0 = time.time()
        encode(a.ffmpeg, left, right, out / (tag + ".mp4"), a.labels, a.diff)
        import av

        with av.open(str(out / (tag + ".mp4"))) as c:
            v = c.streams.video[0]
            info = "%dx%d %s %d frames, audio %s" % (
                v.width,
                v.height,
                v.codec_context.pix_fmt,
                v.frames,
                "%s %dHz" % (c.streams.audio[0].codec_context.name, c.streams.audio[0].rate)
                if c.streams.audio
                else "none",
            )
        names = stills(left, right, tag, out, a.labels, worst.get(tag))
        print("check", tag, info, flush=True)
        print("sheet %s %.0fs %s" % (tag, time.time() - t0, " ".join(names)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("measure", "sheet"))
    ap.add_argument("--label", default="pic")
    ap.add_argument("--names", nargs=2, required=True, metavar=("LEFT", "RIGHT"))
    ap.add_argument("--labels", nargs=2, metavar=("LEFT_TEXT", "RIGHT_TEXT"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--bgpy", help="python with cv2 (measure)")
    ap.add_argument("--ffmpeg", help="ffmpeg binary with libx264 (sheet)")
    ap.add_argument("--diff", action="store_true", help="sheet: the difference pane beneath")
    ap.add_argument("--rows", help="sheet: rows file of measure, for the worst frame's still")
    ap.add_argument("--pairs-file", required=True)
    ap.add_argument(
        "--bg-rows", help="measure: jsonl of {tag, bg} rows to take instead of reading the background again"
    )
    ap.add_argument("--rate", type=int, default=RATE, help="measure: the sound tracks' sampling rate")
    a = ap.parse_args()
    a.labels = a.labels or a.names
    (measure if a.cmd == "measure" else sheet)(a)


if __name__ == "__main__":
    main()
