#!/usr/bin/env python3
"""Task 1341: ErosMax 768x768 4 s, one pass against two passes, the still-pixel luma reading at the last measured frame
(106) with the still set picked at that frame, by RULE-LUMA-PERFRAME.txt (written before this script ran). CPU only, reads
task 1318's exported clips, renders nothing. Run as `fasth3-cpu python -I perframe1341.py`.
Clip reading, cover crop, luma mapping and the 16-pixel border are perframe.py's (the chat's tool, read here, never written)."""
import hashlib, json, math, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

X18 = "/home/smarton/fasth3/private/two-pass-shapes/three-seeds/clips"
O = "/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export"
PIC = "/home/smarton/fasth3/data/t1318/frames/ex4-first-768x768.png"
SEEDS = [42, 44, 43]
M, F, THR, MIN_SHARE = 16, 106, 3.0, 0.05
CLIPS = {
    "plain": (X18 + "/erosmax-4s-768x768-one-pass-f6-s%d.mp4", X18 + "/erosmax-4s-768x768-two-pass-f8-s%d.mp4"),
    "sharp": (X18 + "/erosmax-4s-768x768-one-pass-f6-sharp-s%d.mp4", O + "/clips/erosmax-4s-768x768-two-pass-f8-sharp-s%d.mp4"),
}
# the table's reading at frame 106 (TABLE-LUMA-STILL-3SEEDS.txt, rows '4 s 768x768', third still-pixel value), stored levels
TABLE = {"plain": {42: 14.0, 44: 4.1, 43: 10.1}, "sharp": {42: 14.0, 44: 4.0, 43: 9.8}}


def cover(img, w, h):  # perframe.py's
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def blur_tool(a, k=5):  # perframe.py's box (not centred, zero-padded), used only for the table's own set
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def box(a, k):  # centred k x k mean, edge-replicated (the border cut later is wider than the 31x31 radius)
    r = k // 2
    p = np.pad(a.astype(np.float64), r, mode="edge")
    c = np.cumsum(np.cumsum(np.pad(p, ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def read(c):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range", "-of", "json", c], capture_output=True, text=True).stdout)["streams"][0]
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w).astype(np.float32), full, s.get("color_range")


def rgb_frame(c, f, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "select=eq(n\\,%d)" % f, "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8)[:w * h * 3].reshape(h, w, 3)


def cut(a):
    return a[..., M:-M, M:-M]


def hp(Yt, k_in=5, k_out=31):
    return box(Yt, k_in) - (box(Yt, k_out) if k_out else 0.0)


def still_at(Y, f, thr=THR, k_out=31):
    a, b, c = hp(Y[8], 5, k_out), hp(Y[f - 8], 5, k_out), hp(Y[f], 5, k_out)
    return cut((np.abs(a - c) < thr) & (np.abs(b - c) < thr))


def main():
    pic = Image.open(PIC).convert("RGB")
    rows, keep = [], {}
    for exp, (p1, p2) in CLIPS.items():
        for seed in SEEDS:
            c1, c2 = p1 % seed, p2 % seed
            Y1, full1, cr1 = read(c1)
            Y2, full2, cr2 = read(c2)
            assert Y1.shape == Y2.shape and Y1.shape[0] == 107, (Y1.shape, Y2.shape)
            assert not full1 and not full2, "clips expected to store 16-235"
            n, h, w = Y1.shape
            prgb = np.asarray(cover(pic, w, h), dtype=np.float32)
            yp = cut(16 + (0.299 * prgb[..., 0] + 0.587 * prgb[..., 1] + 0.114 * prgb[..., 2]) * 219 / 255)
            d1, d2 = cut(Y1[F]) - yp, cut(Y2[F]) - yp
            # the table's reading: each clip its own set from frames 8 and 24 (perframe.py: border cut first, its own box)
            t1 = np.abs(blur_tool(cut(Y1[24])) - blur_tool(cut(Y1[8]))) < 3
            t2 = np.abs(blur_tool(cut(Y2[24])) - blur_tool(cut(Y2[8]))) < 3
            tab = abs(float(d2[t2].mean())) - abs(float(d1[t1].mean()))
            # the per-frame set (rule (a)): still at frame 106 against frame 8 and frame 98, in both arms
            s1, s2 = still_at(Y1, F), still_at(Y2, F)
            S = s1 & s2
            share = float(S.mean())
            o1, o2 = float(d1[S].mean()), float(d2[S].mean())
            r = {
                "cell": "s%d-%s" % (seed, exp), "export": exp, "seed": seed, "frame": F, "unit": "stored levels (16-235)",
                "color_range": [cr1, cr2], "one_pass": c1, "two_pass": c2,
                "table_reading_printed": TABLE[exp][seed], "table_reading_recomputed": tab,
                "table_set_share": [float(t1.mean()), float(t2.mean())],
                "table_set_offsets": [float(d1[t1].mean()), float(d2[t2].mean())],
                "perframe_reading": abs(o2) - abs(o1), "perframe_offset_one_pass": o1, "perframe_offset_two_pass": o2,
                "perframe_set_share": share, "set_share_one_pass_alone": float(s1.mean()), "set_share_two_pass_alone": float(s2.mean()),
                "too_few": share < MIN_SHARE,
                "whole_frame_offsets": [float(d1.mean()), float(d2.mean())],
                "table_set_still_at_106": [float((t1 & S).sum() / max(1, t1.sum())), float((t2 & S).sum() / max(1, t2.sum()))],
                # given beside, decide nothing: other bounds, no surround taken off, and the rule's set at frames 8 and 24
                "extra": {},
            }
            for name, thr, k_out in (("bound2", 2.0, 31), ("bound4", 4.0, 31), ("no-surround", 3.0, 0)):
                Sx = still_at(Y1, F, thr, k_out) & still_at(Y2, F, thr, k_out)
                r["extra"][name] = {"share": float(Sx.mean()), "reading": (abs(float(d2[Sx].mean())) - abs(float(d1[Sx].mean()))) if Sx.any() else None}
            for g in (8, 24):
                r["extra"]["rule-set-at-frame-%d" % g] = abs(float((cut(Y2[g]) - yp)[S].mean())) - abs(float((cut(Y1[g]) - yp)[S].mean()))
            rows.append(r)
            keep[(exp, seed)] = (c1, c2, S, prgb, w, h)
            print("%-10s table %+6.2f (printed %+5.1f) | per-frame %+6.2f  one pass %+6.2f  two passes %+6.2f  share %4.1f%%%s" % (
                r["cell"], tab, TABLE[exp][seed], r["perframe_reading"], o1, o2, 100 * share, "  TOO FEW" if r["too_few"] else ""), flush=True)
    means = {}
    for exp in CLIPS:
        rs = [r for r in rows if r["export"] == exp]
        ok = [r for r in rs if not r["too_few"]]
        means[exp] = {
            "seeds_counted": [r["seed"] for r in ok], "readable": len(ok) >= 2,
            "perframe_mean": float(np.mean([r["perframe_reading"] for r in ok])) if ok else None,
            "table_mean_recomputed": float(np.mean([r["table_reading_recomputed"] for r in rs])),
            "table_mean_printed": float(np.mean([r["table_reading_printed"] for r in rs])),
            "share_mean": float(np.mean([r["perframe_set_share"] for r in rs])),
            "one_pass_offset_mean": float(np.mean([r["perframe_offset_one_pass"] for r in ok])) if ok else None,
            "two_pass_offset_mean": float(np.mean([r["perframe_offset_two_pass"] for r in ok])) if ok else None,
        }
        print("mean %-6s table %+6.2f | per-frame %s over seeds %s" % (exp, means[exp]["table_mean_recomputed"], means[exp]["perframe_mean"], means[exp]["seeds_counted"]), flush=True)
    # the sheet: the seed (and export) with the largest per-frame reading
    top = max(rows, key=lambda r: r["perframe_reading"])
    c1, c2, S, prgb, w, h = keep[(top["export"], top["seed"])]
    full = np.zeros((h, w), bool); full[M:-M, M:-M] = S
    inner = full.copy()
    inner[1:, :] &= full[:-1, :]; inner[:-1, :] &= full[1:, :]; inner[:, 1:] &= full[:, :-1]; inner[:, :-1] &= full[:, 1:]
    edge = full & ~inner
    panels = [("one pass (6 Euler), frame %d" % F, rgb_frame(c1, F, w, h).copy()), ("two passes (8 + 3 LCM), frame %d" % F, rgb_frame(c2, F, w, h).copy()),
              ("start picture, cover-cropped copy", prgb.clip(0, 255).astype(np.uint8).copy())]
    for _, p in panels:
        p[edge] = (255, 0, 255)
    panels.append(("the still set (white), %.1f%% of the frame inside the 16-pixel border" % (100 * top["perframe_set_share"]), np.repeat((full * 255).astype(np.uint8)[..., None], 3, 2)))
    bar = 44
    sheet = Image.new("RGB", (w * len(panels), h + bar), (0, 0, 0))
    dr = ImageDraw.Draw(sheet)
    for i, (label, p) in enumerate(panels):
        sheet.paste(Image.fromarray(p), (i * w, bar))
        dr.text((i * w + 8, 6), label, fill=(255, 255, 255))
    dr.text((8, 24), "ErosMax 768x768 4 s seed %d, %s export; magenta = outline of the still set at frame %d (rule (a)); reading %+.2f stored levels" % (
        top["seed"], "plain" if top["export"] == "plain" else "same (unsharp 0.5 both arms)", F, top["perframe_reading"]), fill=(255, 255, 0))
    sheet_path = O + "/sheet-perframe-sq768x768-4s-s%d-%s-f%d.png" % (top["seed"], top["export"], F)
    sheet.save(sheet_path + ".tmp.png"); import os; os.replace(sheet_path + ".tmp.png", sheet_path)
    out = {"task": 1341, "rule": O + "/RULE-LUMA-PERFRAME.txt", "rule_sha256": hashlib.sha256(open(O + "/RULE-LUMA-PERFRAME.txt", "rb").read()).hexdigest(),
           "perframe_py_sha256": hashlib.sha256(open("/home/smarton/chat-run/perframe.py", "rb").read()).hexdigest(),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "rows": rows, "means": means, "sheet": sheet_path,
           "sheet_cell": top["cell"]}
    json.dump(out, open(O + "/rows-perframe-1341.json.tmp", "w"), indent=1); os.replace(O + "/rows-perframe-1341.json.tmp", O + "/rows-perframe-1341.json")
    print("sheet", sheet_path)


if __name__ == "__main__":
    main()
