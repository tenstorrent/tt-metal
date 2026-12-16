#!/usr/bin/env python3
"""Task 1966: picture read + sheet for pairs of H3 clips (hybrid = left/'before', card's file = right/'after').

Runs on yyz2-c31u02 (CPU only) through stage-pic1966.sh. Uses the project's own measure code, unchanged, from
h3tools/ (h3_clip_measures.py, h3_bg_stability.py = the ported bgstab, measure1923.py):
  luma       frame mean minus the picture's mean at frames 0/8/24/120 (first picture) and the last frame (last
             picture); same as the t1952 'luma fit' lines (first_frames luma + the picture's mean, full range);
             picture_offsets gives the same on still pixels (json only). Luma lines are read on raw clips; the
             serving host corrects them for users.
  sharpness  first_frames 'soft': Laplacian variance of frames 0-24 as a share of the picture's
  detail     bands() finest (hair scale) / mid (edge scale) as a share of the picture's, in the subject window
             (SUBJECT, 1344x768 units) at frames 0/8/24/120/last (last against the last picture)
  flicker    h3 still_flicker (t1952's) and measure1923.flick (stillest quarter of 32 px blocks)
  cadence    held / pulse (h3 cadence)
  last       last frame against the last picture: luma offset, psnr, Laplacian share, bands
  bg         h3_bg_stability.pair(dense=hybrid, arm=card): swim_mean of each and ratio_mean (card/hybrid); needs
             OpenCV, run with --bgpy <python with cv2> as a subprocess.

    pic1966.py measure --label L --first P --last P --out DIR --bgpy PY (--pair HYB CARD TAG)... [--pairs-file TSV]
    pic1966.py sheet   --first P --last P --out DIR --ffmpeg BIN (--pair HYB CARD TAG)... [--pairs-file TSV]
Sheet: DIR/<TAG>.mp4 = hybrid | card on top (640x366 each), the difference |hybrid - card| x4 (luma) beneath,
1280x732, one libx264 encode (yuv420p, crf 22), the HYBRID's sound (audio track copied); DIR/<TAG>-f{0,8,24,120,last}.png
= hybrid | card stills (960 px per side).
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

SUBJECT = (440, 30, 460, 520)  # x, y, w, h in 1344x768 units: hair, face and neck of the woman (not the jacket)
LABELS = ("hybrid (served v1t)", "card file")
NOTE = "luma lines are read on raw clips; the serving host corrects them for users"
FRAMES = (0, 8, 24, 120)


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
    """All reads of one clip (frames from ffmpeg gray, as the project's first_frames read them)."""
    import numpy as np
    w, h, full = m.probe(clip)
    y = m.read_luma(clip, None, (w, h))
    n = len(y)
    last = n - 1
    pf = m.picture_luma(pic_first, w, h, True)
    pl = m.picture_luma(pic_last, w, h, True)
    out = {"clip": str(clip), "frames": n, "size": [w, h], "full_range_flag": bool(full)}
    ff = m.first_frames(y, pf, 16)
    out["luma0"] = r(ff["luma0"])
    out["luma_delta"] = {str(k): r(v) for k, v in ff["luma_delta"].items()}
    mean = y.mean((1, 2))
    out["pic_luma"] = {"first": r(pf.mean()), "last": r(pl.mean())}
    fit = {str(f): r(mean[f] - pf.mean(), 2) for f in FRAMES if f < n}
    fit["last"] = r(mean[last] - pl.mean(), 2)
    out["luma_fit"] = fit  # frame mean minus picture mean (first picture; 'last' against the last picture)
    out["soft"] = {str(k): r(v, 3) for k, v in ff["soft"].items()}
    po = m.picture_offsets(y, m.picture_luma(pic_first, w, h, full), 16)
    out["still_share"] = r(po["still"])
    out["still_luma_offset"] = {str(f): r(v, 2) for f, v in zip(po["frames"], po["luma"]) if f in FRAMES}
    # subject-window detail by band, frames 0/8/24/120 against the first picture, last against the last
    det = {}
    for name, box in (("subject", SUBJECT), ("whole", None)):
        d = {}
        pbs = {}
        for tag, pic in (("first", pf), ("last", pl)):
            _, pt = m.trim(y[:1], 16, box, pic)
            pbs[tag] = m.band_vars(pt)
        for f in list(FRAMES) + ["last"]:
            if f != "last" and f >= n:
                continue
            i = last if f == "last" else f
            pb = pbs["last" if f == "last" else "first"]
            ft = m.trim(y[i:i + 1], 16, box)[0][0]
            bv = m.band_vars(ft)
            d[str(f)] = {"hair": r(bv[0] / pb[0]), "edge": r(bv[1] / pb[1]), "coarse": r(bv[2] / pb[2])}
        det[name] = d
    out["bands"] = det
    # last frame against the last picture
    ly = y[last]
    t = ly.astype(np.float32) - pl
    mse = float(np.mean((ly.astype(np.float32) - np.rint(pl)) ** 2, dtype=np.float64))
    out["last_vs_pic"] = {
        "luma_offset_inner": r(t[16:-16, 16:-16].mean(), 2),
        "psnr_y": r(10 * np.log10(255.0 ** 2 / mse) if mse else 99.0, 2),
        "lap_share": r(m.lap(ly, 16) / m.lap(pl, 16)),
        "luma_fit_vs_first_pic": r(mean[last] - pf.mean(), 2),
    }
    out["flicker"] = r(m.still_flicker(y, 16), 4)
    cd = m.cadence(y.reshape(n, h // 2, 2, w // 2, 2).mean((2, 4)))
    out["held"], out["pulse"] = r(cd.get("held"), 4), r(cd.get("pulse"), 3)
    return out


def flick1923(clip):
    import measure1923
    f = measure1923.flick(str(clip))
    return {k: r(v, 4) for k, v in f.items()}


def bg_pair(bgpy, hyb, card):
    p = subprocess.run(["nice", "-n", "19", bgpy, "-I", str(HERE / "h3tools" / "h3_bg_stability.py"), "--pair", str(hyb), str(card)],
                       capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="4"))
    if p.returncode:
        return {"valid": False, "why": (p.stderr or "")[-300:]}
    d = json.loads(p.stdout.strip().splitlines()[-1])
    keep = ("swim_mean", "swim_p95", "warp_err", "cam_px", "mask_frac", "stride", "no_fit", "valid")
    return {"valid": d.get("valid"), "ratio_mean": d.get("ratio_mean"), "ratio_own": d.get("ratio_own"),
            "hybrid": {k: d.get("dense", {}).get(k) for k in keep}, "card": {k: d.get("arm", {}).get(k) for k in keep},
            "card_mask_iou": d.get("arm", {}).get("mask_iou"), "why": d.get("why")}


def pairs_from(a):
    ps = [tuple(p) for p in a.pair or []]
    if a.pairs_file:
        ps += [tuple(l.rstrip("\n").split("\t")[:3]) for l in open(a.pairs_file) if l.strip() and not l.startswith("#")]
    return ps


def f2(v, n=2):
    return "-" if v is None else ("%." + str(n) + "f") % v


def table(label, rows):
    L = ["# %s: picture read, hybrid vs card file" % label, "",
         "Note: " + NOTE + ".", "",
         "Subject window (1344x768 units, x,y,w,h): %s. Detail = share of the picture's (hair = finest band, edge = mid band); "
         "the last frame is read against the last picture. Luma fit = frame mean minus the picture's mean." % (SUBJECT,), "",
         "| pair | arm | luma fit 0/8/24/120/last | sharp (f0/8/12/16/24) | hair f24/f120/last | edge f24/f120/last | flicker (h3) | flick1923 | last: psnr / lap share |",
         "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        for arm in ("hybrid", "card"):
            a = row[arm]
            b = a["bands"]["subject"]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                row["tag"], arm,
                " / ".join(f2(a["luma_fit"].get(k), 1) for k in ("0", "8", "24", "120", "last")),
                " / ".join(f2(a["soft"].get(k)) for k in ("0", "8", "12", "16", "24")),
                " / ".join(f2(b.get(k, {}).get("hair")) for k in ("24", "120", "last")),
                " / ".join(f2(b.get(k, {}).get("edge")) for k in ("24", "120", "last")),
                f2(a["flicker"]), f2(a["flick1923"]["still_quarter"]),
                "%s / %s" % (f2(a["last_vs_pic"]["psnr_y"], 1), f2(a["last_vs_pic"]["lap_share"]))))
    L += ["", "## First frames luma (frame 0 mean; change at 8, 24, 120) and held/pulse", "",
          "| pair | arm | luma0 | d8 | d24 | d120 | held | pulse |", "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        for arm in ("hybrid", "card"):
            a = row[arm]
            d = a["luma_delta"]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (row["tag"], arm, f2(a["luma0"], 1), f2(d.get("8")), f2(d.get("24")),
                                                                    f2(d.get("120")), f2(a["held"], 3), f2(a["pulse"])))
    L += ["", "## Background stability (card scored against hybrid, same seed; ratio = card swim / hybrid swim; the earlier "
          "bg rows read it the same way)", "",
          "| pair | hybrid swim | card swim | ratio | card in own mask | stride | valid |", "|---|---|---|---|---|---|---|"]
    for row in rows:
        g = row["bg"]
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (row["tag"], f2((g.get("hybrid") or {}).get("swim_mean"), 4),
                                                         f2((g.get("card") or {}).get("swim_mean"), 4), f2(g.get("ratio_mean"), 3),
                                                         f2(g.get("ratio_own"), 3), (g.get("hybrid") or {}).get("stride"), g.get("valid")))
    return "\n".join(L) + "\n"


def measure(a):
    m = load_h3()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ps = pairs_from(a)
    t0 = time.time()
    with cf.ThreadPoolExecutor(2) as ex:  # background stability (OpenCV, own process) runs beside the frame reads
        bgs = {p[2]: ex.submit(bg_pair, a.bgpy, p[0], p[1]) for p in ps}
        rows = []
        for hyb, card, tag in ps:
            row = {"label": a.label, "tag": tag, "note": NOTE, "subject_window": list(SUBJECT)}
            for arm, clip in (("hybrid", hyb), ("card", card)):
                row[arm] = arm_read(m, clip, a.first, a.last)
                row[arm]["flick1923"] = flick1923(clip)
            row["bg"] = bgs[tag].result()
            rows.append(row)
            print("done %s %.0fs" % (tag, time.time() - t0), flush=True)
    with open(out / ("rows-%s.jsonl" % a.label), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    (out / ("table-%s.md" % a.label)).write_text(table(a.label, rows))
    print("wrote rows+table", flush=True)


# ---- sheet ----------------------------------------------------------------------------------------------------
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def dt(text, x=8, y=8, size=18):
    return "drawtext=fontfile=%s:text='%s':x=%d:y=%d:fontsize=%d:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4" % (FONT, text, x, y, size)


def encode(ff, hyb, card, dst):
    w, h = 640, 366
    g = (
        "[0:v]scale=%d:%d:flags=area,setsar=1,format=yuv420p,split=2[h][h2];"
        "[1:v]scale=%d:%d:flags=area,setsar=1,format=yuv420p,split=2[c][c2];"
        "[h]%s[hl];[c]%s[cl];[hl][cl]hstack=shortest=1[top];"
        "[h2][c2]blend=all_mode=difference,lutyuv=y='clip(val*4\\,0\\,255)':u=128:v=128,%s,pad=1280:%d:320:0:black[bot];"
        "[top][bot]vstack=shortest=1,format=yuv420p[v]"
    ) % (w, h, w, h, dt(LABELS[0] + "  f%{n}"), dt(LABELS[1] + "  f%{n}"), dt("|hybrid - card| x4 (luma)"), h)
    cmd = ["nice", "-n", "19", ff, "-nostdin", "-v", "error", "-y", "-i", str(hyb), "-i", str(card), "-filter_complex", g,
           "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
           "-threads", "4", "-c:a", "copy", "-movflags", "+faststart", "-shortest", str(dst)]
    subprocess.run(cmd, check=True)


def stills(hyb, card, tag, out):
    import av
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    def grab(path):
        got = {}
        with av.open(str(path)) as c:
            fs = [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]
        n = len(fs)
        return {k: fs[(n - 1) if k == "last" else k] for k in FRAMES + ("last",) if k == "last" or k < n}, n

    gh, nh = grab(hyb)
    gc, nc = grab(card)
    font = ImageFont.truetype(FONT, 20) if Path(FONT).exists() else ImageFont.load_default()
    names = []
    for k in FRAMES + ("last",):
        if k not in gh or k not in gc:
            continue
        sides = []
        for i, (g, lab) in enumerate(((gh, LABELS[0]), (gc, LABELS[1]))):
            im = Image.fromarray(g[k]).resize((960, 549), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 330, 28), fill=(0, 0, 0))
            d.text((6, 3), "%s  frame %s" % (lab, (nh if i == 0 else nc) - 1 if k == "last" else k), fill=(255, 255, 255), font=font)
            sides.append(np.asarray(im))
        nm = "%s-f%s.png" % (tag, k)
        Image.fromarray(np.concatenate(sides, axis=1)).save(Path(out) / nm, optimize=False)
        names.append(nm)
    return names


def sheet(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for hyb, card, tag in pairs_from(a):
        t0 = time.time()
        encode(a.ffmpeg, hyb, card, out / (tag + ".mp4"))
        import av
        with av.open(str(out / (tag + ".mp4"))) as c:
            v = c.streams.video[0]
            info = "%dx%d %s %d frames, audio %s" % (v.width, v.height, v.codec_context.pix_fmt, v.frames,
                                                    "%s %dHz" % (c.streams.audio[0].codec_context.name, c.streams.audio[0].rate) if c.streams.audio else "none")
        names = stills(hyb, card, tag, out)
        print("check", tag, info, flush=True)
        print("sheet %s %.0fs %s" % (tag, time.time() - t0, " ".join(names)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("measure", "sheet"))
    ap.add_argument("--label", default="pic")
    ap.add_argument("--first", required=True)
    ap.add_argument("--last", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bgpy", help="python with cv2 (measure)")
    ap.add_argument("--ffmpeg", help="ffmpeg binary with libx264 (sheet)")
    ap.add_argument("--pair", nargs=3, action="append", metavar=("HYBRID_MP4", "CARD_MP4", "TAG"))
    ap.add_argument("--pairs-file", help="TSV: hybrid mp4, card mp4, tag")
    a = ap.parse_args()
    (measure if a.cmd == "measure" else sheet)(a)


if __name__ == "__main__":
    main()
