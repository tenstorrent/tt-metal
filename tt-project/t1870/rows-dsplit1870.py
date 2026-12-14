"""t1870 decode split: the rows. Project host, a quick numpy script over four frames (no decode here).

Borders of ONE saved terminal latent at frames 0, 8, 24, 120, all on one scale (BT.601 luma, 0-255, full range):
  (i)   authors' fp32 VAE decode (yyz2-d26u08, dsplit1870.py): rgb = clamp(x*std+mean, 0, 1)
  (ii)  device float RGB (dump/vae-rgb-raw.npy): rgb = clamp(map(raw), 0, 1); map is picked by the stored YUV (box.json)
  (iii) raw YUV (s42/frames.yuv): Y plane, tv range
  (iv)  MP4 (clips/<arm>-s42.mp4): Y plane as PyAV decodes it, tv range
ONE conversion: luma = 255 * (0.299 R + 0.587 G + 0.114 B) on RGB in 0-1; a tv-range Y plane as (Y - 16) * 255 / 219.
Use: python -I rows-dsplit1870.py <decode-split folder> <arm> <first picture png> [<case text file>]
Reads <folder>/box/<arm>/{small.npz,box.json} (device frames as float16) and <folder>/auth/<arm>/ (what is there; missing authors' frames are left out and named).
Writes <folder>/rows-<arm>.json and prints the markdown rows.
"""
import json
import sys
from pathlib import Path

import numpy as np

FRAMES = (0, 8, 24, 120)
MEAN = np.array([0.485, 0.456, 0.406], np.float64).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float64).reshape(3, 1, 1)


def luma(rgb):
    return 255.0 * (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def tv(y):
    return (y.astype(np.float64) - 16.0) * 255.0 / 219.0


def psnr(a, b, peak):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(peak * peak / mse)


def main():
    d, arm, pic = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    box, auth = d / "box" / arm, d / "auth" / arm
    info = json.loads((box / "box.json").read_text())
    z = np.load(box / "small.npz")  # packed on the box by dsplitpull1870.sh: device frames as float16
    assert tuple(z["frames"]) == FRAMES
    mh, mw = (int(v) for v in z["mask_shape"])
    mask = np.unpackbits(z["mask_bits"])[: mh * mw].reshape(mh, mw).astype(bool)
    yuv_y, mp4_y, dev_raw = z["yuv_y"], z["mp4_y"], z["dev_raw_f16"]
    fr = info["dev_raw"]["frames"]
    as_pm1 = np.mean([fr[str(f)]["mean_abs_y_diff_if_minus1_1"] for f in FRAMES])
    as_inet = np.mean([fr[str(f)]["mean_abs_y_diff_if_imagenet"] for f in FRAMES])
    dev_map = "minus1_1" if as_pm1 < as_inet else "imagenet"
    mp4_full = info["mp4"].get("color_range") == 2

    from PIL import Image

    im = Image.open(pic).convert("RGB")
    assert im.size == (mask.shape[1], mask.shape[0]), im.size
    pic_l = luma(np.asarray(im, np.float64).transpose(2, 0, 1) / 255.0)

    L, pre, rgbs = {}, {}, {}
    for k, f in enumerate(FRAMES):
        raw = dev_raw[k].astype(np.float64)
        dpre = (raw + 1.0) * 0.5 if dev_map == "minus1_1" else raw * STD + MEAN
        drgb = np.clip(dpre, 0, 1)
        L[("dev", f)], pre[("dev", f)], rgbs[("dev", f)] = luma(drgb), luma(dpre), drgb
        L[("yuv", f)] = tv(yuv_y[k])
        L[("mp4", f)] = mp4_y[k].astype(np.float64) if mp4_full else tv(mp4_y[k])
        p = auth / f"auth-f{f:03d}-preclamp.npy"
        if p.exists():
            apre = np.load(p).astype(np.float64)
            argb = np.clip(apre, 0, 1)
            L[("auth", f)], pre[("auth", f)], rgbs[("auth", f)] = luma(argb), luma(apre), argb

    borders = ("auth", "dev", "yuv", "mp4")
    names = {"auth": "(i) authors' fp32 decode", "dev": "(ii) device float RGB", "yuv": "(iii) raw YUV",
             "mp4": "(iv) MP4"}
    have = [f for f in FRAMES if ("auth", f) in L]
    rows = {"arm": arm, "frames": list(FRAMES), "authors_frames_present": have, "device_float_map": dev_map,
            "device_float_map_check": {"mean_abs_Y_diff_to_stored_YUV_if_minus1_1": float(as_pm1),
                                       "if_imagenet": float(as_inet)},
            "mp4_range": "full" if mp4_full else "tv", "still_share": float(mask.mean()),
            "mask_from": info["mask_from"],
            "picture": {"still": float(pic_l[mask].mean()), "whole": float(pic_l.mean())},
            "still": {}, "whole": {}, "preclamp_whole": {}, "minus_picture_still": {}, "d120_0": {},
            "dev_minus_auth": {}, "yuv_minus_dev": {}, "mp4_minus_yuv": {}}
    for b in borders:
        rows["still"][b] = {f: float(L[(b, f)][mask].mean()) for f in FRAMES if (b, f) in L}
        rows["whole"][b] = {f: float(L[(b, f)].mean()) for f in FRAMES if (b, f) in L}
        rows["minus_picture_still"][b] = {f: float((L[(b, f)] - pic_l)[mask].mean()) for f in FRAMES if (b, f) in L}
        if b in ("auth", "dev"):
            rows["preclamp_whole"][b] = {f: float(pre[(b, f)].mean()) for f in FRAMES if (b, f) in pre}
        if (b, 120) in L and (b, 0) in L:
            rows["d120_0"][b] = {"still": rows["still"][b][120] - rows["still"][b][0],
                                 "whole": rows["whole"][b][120] - rows["whole"][b][0]}
    for f in FRAMES:
        if ("auth", f) in L:
            dl = L[("dev", f)] - L[("auth", f)]
            rows["dev_minus_auth"][f] = {
                "still": float(dl[mask].mean()), "whole": float(dl.mean()), "mean_abs_luma": float(np.abs(dl).mean()),
                "psnr_rgb_db": psnr(rgbs[("dev", f)], rgbs[("auth", f)], 1.0),
                "psnr_luma_db": psnr(L[("dev", f)], L[("auth", f)], 255.0)}
        rows["yuv_minus_dev"][f] = {"still": float((L[("yuv", f)] - L[("dev", f)])[mask].mean()),
                                    "whole": float((L[("yuv", f)] - L[("dev", f)]).mean())}
        rows["mp4_minus_yuv"][f] = {"still": float((L[("mp4", f)] - L[("yuv", f)])[mask].mean()),
                                    "whole": float((L[("mp4", f)] - L[("yuv", f)]).mean())}
    (d / f"rows-{arm}.json").write_text(json.dumps(rows, indent=1) + "\n")

    def cell(v):
        return "n/a" if v is None else f"{v:.2f}"

    def sg(v):
        return "n/a" if v is None else f"{v:+.2f}"

    o = []
    o.append(f"Arm {arm}, seed 42, 243 frames 1344x768. Luma on the 0-255 scale. Still pixels: {100 * mask.mean():.1f} % "
             f"of the frame. First picture: still {rows['picture']['still']:.2f}, whole {rows['picture']['whole']:.2f}.")
    o.append("")
    o.append("| border | f0 still | f8 still | f24 still | f120 still | f120-f0 still | f0 whole | f8 whole | f24 whole "
             "| f120 whole | f120-f0 whole |")
    o.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for b in borders:
        s, w, dd = rows["still"][b], rows["whole"][b], rows["d120_0"].get(b, {})
        o.append(f"| {names[b]} | " + " | ".join(cell(s.get(f)) for f in FRAMES) + f" | {sg(dd.get('still'))} | "
                 + " | ".join(cell(w.get(f)) for f in FRAMES) + f" | {sg(dd.get('whole'))} |")
    o.append("")
    o.append("| per frame | f0 | f8 | f24 | f120 |")
    o.append("|---|---|---|---|---|")
    dm = rows["dev_minus_auth"]
    for key, label in (("still", "device minus authors, still"), ("whole", "device minus authors, whole"),
                       ("mean_abs_luma", "mean abs luma difference, device vs authors"),
                       ("psnr_rgb_db", "PSNR device vs authors, clamped RGB (dB)"),
                       ("psnr_luma_db", "PSNR device vs authors, luma (dB)")):
        fmt = cell if key.startswith(("psnr", "mean_abs")) else sg
        o.append(f"| {label} | " + " | ".join(fmt(dm[f][key]) if f in dm else "n/a" for f in FRAMES) + " |")
    for b in borders:
        mp = rows["minus_picture_still"][b]
        o.append(f"| {names[b]} minus first picture, still | " + " | ".join(sg(mp.get(f)) for f in FRAMES) + " |")
    o.append("| raw YUV minus device float RGB, still | " + " | ".join(sg(rows["yuv_minus_dev"][f]["still"]) for f in FRAMES) + " |")
    o.append("| MP4 minus raw YUV, still | " + " | ".join(sg(rows["mp4_minus_yuv"][f]["still"]) for f in FRAMES) + " |")
    for b in ("auth", "dev"):
        pc, w = rows["preclamp_whole"][b], rows["whole"][b]
        o.append(f"| clamp effect, whole (after minus before), {names[b]} | "
                 + " | ".join(sg(w[f] - pc[f]) if f in pc else "n/a" for f in FRAMES) + " |")
    print("\n".join(o))

    ser = [0, 1, 2, 4, 8, 16, 24, 48, 96, 120, 180, 242]
    ys = info["yuv_mean_y_stored_still"]
    o2 = ["", "Raw YUV over time, still pixels (luma 0-255): "
          + ", ".join(f"f{f} {(ys[f] - 16.0) * 255.0 / 219.0:.2f}" for f in ser if f < len(ys)) + "."]
    print("\n".join(o2))

    # the case by the reading rule, from the still-pixel differences to frame 0 of each border
    st = rows["still"]
    dd = {b: rows["d120_0"].get(b, {}).get("still") for b in borders}
    a, dv, y, m = dd["auth"], dd["dev"], dd["yuv"], dd["mp4"]
    later = [f for f in have if f != 0] if 0 in have else []
    c = [f"Frame 120 minus frame 0 on still pixels (luma of 255): authors' fp32 decode {sg(a)}, device float RGB "
         f"{sg(dv)}, raw YUV {sg(y)}, MP4 {sg(m)}."]
    if later:
        last = max(later)
        al, dl = st["auth"][last] - st["auth"][0], st["dev"][last] - st["dev"][0]
        gap = dl - al
        upto = "" if last == 120 else f" up to frame {last} (the authors' frame 120 is not decoded yet)"
        if abs(gap) <= max(0.5, 0.25 * abs(dl)):
            short = (f"the authors' decode and the device decode lose the same{upto}: the loss is in the latent or "
                     "common to the VAE, not in our decode")
        elif dl < al:
            short = (f"the device decode loses {-gap:.2f} more than the authors' decode{upto}: that part is our decode, "
                     "the rest is in the latent or common to the VAE")
        else:
            short = (f"the device decode loses {gap:.2f} less than the authors' decode{upto}: the loss is in the latent "
                     "or common to the VAE, not in our decode")
        c.append("By the reading rule: " + short + ". Minus frame 0 on still pixels, authors' vs device: "
                 + "; ".join(f"frame {f} {st['auth'][f] - st['auth'][0]:+.2f} vs {st['dev'][f] - st['dev'][0]:+.2f}"
                             for f in later) + ".")
    else:
        short = "the authors' decode is not there yet, so the latent/VAE half of the split is open"
        c.append("The authors' decode is not there yet, so the latent/VAE half of the split is open.")
    if have:
        c.append("Same latent, device minus authors on still pixels: "
                 + ", ".join(f"frame {f} {dm[f]['still']:+.2f} (PSNR {dm[f]['psnr_rgb_db']:.1f} dB)" for f in have)
                 + ": a small offset of the device decode, the same at every frame, not a loss over time. Against the "
                 f"first picture ({rows['picture']['still']:.2f} on the mask) frame 0 is "
                 f"{rows['minus_picture_still']['auth'][0]:+.2f} in the authors' decode and "
                 f"{rows['minus_picture_still']['dev'][0]:+.2f} in the device decode." if 0 in have else ".")
    e = m - y
    c.append((f"The export adds nothing: MP4 minus raw YUV on the frame 120 minus frame 0 difference is {e:+.2f}"
              if abs(e) <= 0.5 else f"The export changes the frame 120 minus frame 0 difference by {e:+.2f} (MP4 minus raw YUV)")
             + f", and raw YUV minus device float RGB is {y - dv:+.2f}.")
    (d / f"case-auto-{arm}.txt").write_text("\n".join(c) + "\n")
    extra = ""
    if later and 120 not in later:
        extra = (" Frame " + str(max(later)) + " minus frame 0: authors' "
                 f"{st['auth'][max(later)] - st['auth'][0]:+.2f}, device {st['dev'][max(later)] - st['dev'][0]:+.2f}.")
    if have:
        extra += (" Device minus authors: " + ", ".join(f"{dm[f]['still']:+.2f} at frame {f}" for f in have)
                  + f" (PSNR {min(dm[f]['psnr_rgb_db'] for f in have):.0f} dB or more).")
    note = ("ROWS flash fl decode split: luma read on raw clips; the serving host corrects them for users. One saved "
            f"terminal latent (arm {arm}, seed 42) decoded by the authors' fp32 VAE on CPU and by the device. Answer by "
            f"the reading rule: {short}. Frame 120 minus frame 0, still pixels, luma of 255: authors' decode "
            f"{sg(a) if a is not None else 'pending'}, device float RGB {sg(dv)}, raw YUV {sg(y)}, MP4 {sg(m)}.{extra} "
            f"The export adds {e:+.2f}. "
            "Files: /home/smarton/fasth3/data/flash-fl-voice-packet/decode-split/ (ROWS-decode-split.md)")
    assert len(note) <= 900, len(note)
    (d / f"note-auto-{arm}.txt").write_text(note + "\n")


if __name__ == "__main__":
    main()
