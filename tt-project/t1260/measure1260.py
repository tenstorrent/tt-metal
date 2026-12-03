#!/usr/bin/env python3
"""measure1260.py rows|look: task #1260, the chain of four first+last-frame clips, one pass 4 as served (1p4) against
4 small + 2 full (4+2), read by tt-project/t1260/RULE-CHAIN.txt on the served exports (stream-split/chain/clips).
rows: the table body (pictures, seconds per clip, head region, joins, holds, growth, detail and luma, flicker, last
      frame) on stdout and rows/rows-chain.json.
look: pairs/ (side-by-side clips, the whole chain, the join windows with a difference video under the colour video),
      sheets/ (join sheets for the look J5) and crops/ (head and fur windows).
Luma is the Y plane on the 0..255 scale ((Y-16)*255/219); a picture's Y is 0.299R+0.587G+0.114B. Run with python -I."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

X = Path(os.environ.get("T1260_X") or "/home/smarton/fasth3/private/stream-split/chain")
O = Path(os.environ.get("T1260_O") or "/home/smarton/fasth3/data/t1260/out/v1tc")
PIC = Path("/home/smarton/fasth3/data/t1236/frames")
L, W, H, FPS, GAIN, N = "v1tc", 1344, 768, 24, 8, 243
ARMS = [("1p4", "f4-eu"), ("4+2", "f4r2-2p")]
LONG = {"1p4": "one pass 4 as served", "4+2": "4 small + 2 full"}
CLIPS = (1, 2, 3, 4)
FRAMES = (0, 2, 4, 8, 24, 120)
FUR = (256, 464, 176, 176)  # x0, y0, w, h
HEAD = (240, 328, 224, 208)
TEXT = (1150, 300, 192)  # x0, y0, side (first.py's windows)
LEAVES = (0, 270, 192)
ACC = "accurate_rnd+full_chroma_int"
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)


def name(tok, k):
    return f"{L}-ex4fl-10-{tok}-s44-c{k}"


def clip(tok, k):
    return X / "clips" / f"{name(tok, k)}.mp4"


def start_path(tok, k):
    return PIC / "ex4-first.png" if k == 1 else X / "clips" / f"{name(tok, k)}.start.png"


def decode(path, pix, w=W, h=H, vf=None):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)] + (["-vf", vf] if vf else []) + ["-f", "rawvideo", "-pix_fmt", pix, "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    if pix == "yuv420p":
        return np.ascontiguousarray(np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:, :h])
    c = 1 if pix == "gray" else 3
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, c)
    return a[..., 0] if c == 1 else a


def luma(y8):  # TV-range Y plane -> 0..255 float
    return np.clip((y8.astype(np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)


def picture(path):
    im = Image.open(path).convert("RGB")
    assert im.size == (W, H), (path, im.size)
    a = np.asarray(im, np.float32)
    return a @ np.array([0.299, 0.587, 0.114], np.float32), np.asarray(im, np.uint8)


def bands(y):  # the hair band and the edge band of one frame, squared
    b1 = gaussian_filter(y, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(y, 3.0, mode="reflect", truncate=4.0)
    return (y - b1) ** 2, (b1 - b3) ** 2


def win(a, box):
    x0, y0, w, h = box
    return a[..., y0:y0 + h, x0:x0 + w]


def flicker(g, box):  # first.py's static number: frames 24..last, each pair's mean step removed
    x0, y0, s = box
    w = g[24:, y0:y0 + s, x0:x0 + s].astype(np.float32)
    d = w[1:] - w[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return float(np.abs(d).mean())


def shift(a0, yt):  # rule h3: where the head window of frame 0 sits in frame t, whole pixels, each within -24..24
    x0, y0, w, h = HEAD
    best = None
    for dy in range(-24, 25):
        for dx in range(-24, 25):
            m = float(np.mean((yt[y0 + dy:y0 + dy + h, x0 + dx:x0 + dx + w] - a0) ** 2))
            key = (m, dx * dx + dy * dy)
            if best is None or key < best[0]:
                best = (key, dx, dy)
    return best[1], best[2]


def step(a, b):  # mean |a - b| with the mean step removed
    d = a - b
    return float(np.abs(d - d.mean()).mean())


def cost(r):  # the parts of one clip's seconds, from the job's own record
    s, st = r["sections_s"], r["step_s"]
    c = {"whole": r["render_s"], "footing": r["prompt_encode"], "text": s["encoder"], "pic": s["vae_encode"],
         "before": r["to_denoise_s"] - s["encoder"] - s["vae_encode"], "outside": s["denoising"] - sum(st),
         "sound": s["audio"], "video": s["vae"], "load1": r["host"]["load1"], "steps": st,
         "residue": r["render_s"] - r["to_denoise_s"] - s["denoising"] - s["audio"] - s["vae"]}
    if r["arm"] == "2p":
        low, ref = st[:4], st[4:]
        m = [re.search(r"learned latent upscale to [^:]*: ([0-9.]+)\s*s", x) for x in r.get("upscale_log", [])]
        c["up"] = float([x for x in m if x][0].group(1))
        c["fw1"] = float(np.median(low[1:]))
        c["set1"] = sum(low) - 4 * c["fw1"]
        c["fw2"] = float(np.mean(ref[1:]))
        c["set2"] = sum(ref) - c["up"] - len(ref) * c["fw2"]
        c["forwards"] = sum(st)
    else:
        c["fw"] = float(np.median(st[1:]))
        c["set"] = sum(st) - len(st) * c["fw"]
        c["forwards"] = sum(st)
    return c


def word(ratio):
    return "removed" if ratio <= 0.60 else "reduced" if ratio <= 0.85 else "no change" if ratio < 1.15 else "worse"


def do_rows():
    first_y, _ = picture(PIC / "ex4-first.png")
    last_y, _ = picture(PIC / "ex4-last.png")
    fh, fe = bands(first_y)
    Y, R, C = {}, {}, {}
    for arm, tok in ARMS:
        for k in CLIPS:
            y8 = decode(clip(tok, k), "yuv420p")
            assert len(y8) == N, (arm, k, len(y8))
            Y[arm, k] = y8
            R[arm, k] = json.load(open(O / f"{name(tok, k)}.json"))
    out = {"clips": {}, "joins": {}, "holds": {}, "growth": {}, "times": {}}
    p = print

    p("== A. the pictures each clip got and the start noise (from the blx04 job's own records) ==")
    for arm, tok in ARMS:
        for k in CLIPS:
            r = R[arm, k]
            n = r["picture_notes"]
            p(f"{arm:>3} c{k}: start picture = {n['image']['from']} (sha256 {n['image']['sha256']}); last picture = "
              f"{n['last_image']['from']} (sha256 {n['last_image']['sha256']}); video noise {r['noise_sha256'][0]['video']}"
              + (f", second pass {r['noise_sha256'][1]['video']}" if len(r["noise_sha256"]) > 1 else "")
              + f"; frames crc32 {r['crc32']}; program-cache misses {sum(r['program_cache_misses'].values())}; warnings {len(r['warnings'])}")
    r2 = R["4+2", 2]["picture_notes"]
    p(f"why (start, c2-c4): {r2['image']['why']}")
    p(f"why (last): {r2['last_image']['why']}")
    same = len({R[a, k]["noise_sha256"][0]["video"] for a, _ in ARMS for k in CLIPS}) == 1
    p(f"same start noise on all eight clips: {'yes' if same else 'NO'}")

    p("")
    p("== B. seconds per clip (blx04's, job 488; every figure from that job's own records) ==")
    p("whole = text encode + picture encode + other before the first forward + forwards + in the denoise section outside")
    p("the forwards + sound decode + video decode + residue. forwards, 1p4: 4 x per-forward + set-up; 4+2: pass 1")
    p("(4 x small forward + set-up) + the learned upscaler + pass 2 (2 x full forward + set-up).")
    for arm, tok in ARMS:
        for k in CLIPS:
            c = C[arm, k] = cost(R[arm, k])
            out["times"][f"{arm} c{k}"] = c
            if arm == "1p4":
                fw = f"forwards {c['forwards']:.3f} (4 x {c['fw']:.3f} + set-up {c['set']:.3f})"
            else:
                fw = (f"forwards {c['forwards']:.3f} (pass 1: 4 x {c['fw1']:.3f} + set-up {c['set1']:.3f}; upscaler {c['up']:.3f}; "
                      f"pass 2: 2 x {c['fw2']:.3f} + set-up {c['set2']:.3f})")
            parts = c["text"] + c["pic"] + c["before"] + c["forwards"] + c["outside"] + c["sound"] + c["video"]
            p(f"{arm:>3} c{k}: whole {c['whole']:.3f} s | text encode {c['text']:.3f} ({c['footing']}) | picture encode {c['pic']:.3f} | "
              f"other before {c['before']:.3f} | {fw} | outside the forwards {c['outside']:.3f} | sound decode {c['sound']:.3f} | "
              f"video decode {c['video']:.3f} | parts {parts:.3f} | residue {c['residue']:+.3f} | host load {c['load1']:.0f}")
    for k in CLIPS:
        a, b = C["1p4", k], C["4+2", k]
        p(f"c{k}: 4+2 - 1p4 = {b['whole'] - a['whole']:+.3f} s (text encode {a['footing']} / {b['footing']}); with the text encode "
          f"taken out {b['whole'] - b['text'] - a['whole'] + a['text']:+.3f} s; with the text encode and the time outside the forwards "
          f"taken out {b['whole'] - b['text'] - b['outside'] - a['whole'] + a['text'] + a['outside']:+.3f} s")
    for arm, _ in ARMS:
        w = [C[arm, k]["whole"] for k in CLIPS]
        p(f"{arm:>3}: c1 {w[0]:.3f} s (text encode reused); c2-c4 mean {np.mean(w[1:]):.3f} s (text encode paid), lowest {min(w[1:]):.3f}, "
          f"highest {max(w[1:]):.3f}")

    p("")
    p("== C. the head region (rule 1; window x 240..463, y 328..535) ==")
    for arm, tok in ARMS:
        for k in CLIPS:
            y8 = Y[arm, k]
            sy, _ = picture(start_path(tok, k))
            sh, se = bands(sy)
            d = out["clips"][f"{arm} c{k}"] = {}
            f0 = luma(y8[0])
            a0 = win(f0, HEAD)
            d["Lh"] = [float(win(luma(y8[t]), HEAD).mean() - win(sy, HEAD).mean()) for t in range(13)]
            d["head_hair"] = {t: float(win(bands(luma(y8[t]))[0], HEAD).mean() / win(sh, HEAD).mean()) for t in (0, 2, 4, 8)}
            d["shift"] = [(0, 0)] + [shift(a0, luma(y8[t])) for t in range(1, 13)]
            d["move"] = [float(np.hypot(dx, dy)) for dx, dy in d["shift"]]
            d["pulse"] = max(d["move"][1:7]) - min(d["move"][7:13])
            d["change"] = [0.0] + [float(np.abs(win(luma(y8[t]), HEAD) - a0).mean()) for t in range(1, 13)]
            d["Lh_max"] = max(abs(v) for v in d["Lh"][:9])
            d["Lh_swing"] = max(d["Lh"][:9]) - min(d["Lh"][:9])
            # rule 6: detail and luma against the clip's own start picture and against first.jpg
            d["rows"] = {}
            for t in FRAMES:
                f = luma(y8[t])
                h, e = bands(f)
                d["rows"][t] = {
                    "own": {"hair": float(h.mean() / sh.mean()), "hair_fur": float(win(h, FUR).mean() / win(sh, FUR).mean()),
                            "edge": float(e.mean() / se.mean()), "edge_fur": float(win(e, FUR).mean() / win(se, FUR).mean()),
                            "luma": float(f.mean() - sy.mean())},
                    "first": {"hair": float(h.mean() / fh.mean()), "hair_fur": float(win(h, FUR).mean() / win(fh, FUR).mean()),
                              "edge": float(e.mean() / fe.mean()), "edge_fur": float(win(e, FUR).mean() / win(fe, FUR).mean()),
                              "luma": float(f.mean() - first_y.mean())}}
            lf = luma(y8[N - 1])
            dl = lf - last_y
            d["last"] = {"psnr": float(10 * np.log10(255.0 ** 2 / float((dl ** 2).mean()))), "offset": float(dl.mean())}
            g = decode(clip(tok, k), "gray")
            d["flicker"] = {"text": flicker(g, TEXT), "leaves": flicker(g, LEAVES)}
            del g
    p("h1 head luma against the clip's own start picture, grey levels, frames 0..12:")
    for k in CLIPS:
        for arm, _ in ARMS:
            d = out["clips"][f"{arm} c{k}"]
            p(f"  c{k} {arm:>3}: " + " ".join(f"{v:+.1f}" for v in d["Lh"]) + f" | largest |Lh| over 0..8 {d['Lh_max']:.1f}, swing {d['Lh_swing']:.1f}")
    p("h2 head hair share against the clip's own start picture, frames 0, 2, 4, 8:")
    for k in CLIPS:
        for arm, _ in ARMS:
            d = out["clips"][f"{arm} c{k}"]
            p(f"  c{k} {arm:>3}: " + " ".join(f"{t}:{v:.2f}" for t, v in d["head_hair"].items()))
    p("h3 head move against frame 0 (dx,dy in px; dy > 0 is down), frames 1..12, and the pulse (largest move over 1..6")
    p("   minus smallest over 7..12; 3 px or more counts as a head dip):")
    for k in CLIPS:
        for arm, _ in ARMS:
            d = out["clips"][f"{arm} c{k}"]
            p(f"  c{k} {arm:>3}: " + " ".join(f"{dx},{dy}" for dx, dy in d["shift"][1:]) + f" | pulse {d['pulse']:+.1f} px"
              + (" (a head dip)" if d["pulse"] >= 3 else ""))
    p("h4 head change, mean |Y[t] - Y[0]| over the window, grey levels, frames 1..12 (no threshold):")
    for k in CLIPS:
        for arm, _ in ARMS:
            d = out["clips"][f"{arm} c{k}"]
            p(f"  c{k} {arm:>3}: " + " ".join(f"{v:.1f}" for v in d["change"][1:]))

    p("")
    p("== D. the joins (rule 2): clip k-1's last frame (242) to clip k's frame 0, on the exports ==")
    for k in (2, 3, 4):
        for arm, _ in ARMS:
            prev, cur = luma(Y[arm, k - 1][N - 1]), luma(Y[arm, k][0])
            ph, pe = bands(prev)
            ch, ce = bands(cur)
            before = [step(luma(Y[arm, k - 1][t + 1]), luma(Y[arm, k - 1][t])) for t in range(N - 25, N - 1)]
            after = [step(luma(Y[arm, k][t + 1]), luma(Y[arm, k][t])) for t in range(0, 12)]
            hb = [step(win(luma(Y[arm, k - 1][t + 1]), HEAD), win(luma(Y[arm, k - 1][t]), HEAD)) for t in range(N - 25, N - 1)]
            j = out["joins"][f"{arm} c{k}"] = {
                "luma": float(cur.mean() - prev.mean()), "luma_head": float(win(cur, HEAD).mean() - win(prev, HEAD).mean()),
                "hair": float(ch.mean() / ph.mean()), "hair_fur": float(win(ch, FUR).mean() / win(ph, FUR).mean()),
                "edge": float(ce.mean() / pe.mean()), "edge_fur": float(win(ce, FUR).mean() / win(pe, FUR).mean()),
                "j3": step(cur, prev), "j3_before": float(np.median(before)), "j3_head": step(win(cur, HEAD), win(prev, HEAD)),
                "j3_head_before": float(np.median(hb)), "after": after,
                "luma_before": [float(luma(Y[arm, k - 1][t + 1]).mean() - luma(Y[arm, k - 1][t]).mean()) for t in range(N - 7, N - 1)],
                "luma_after": [float(luma(Y[arm, k][t + 1]).mean() - luma(Y[arm, k][t]).mean()) for t in range(0, 8)]}
            p(f"  c{k - 1}->c{k} {arm:>3}: j1 luma step whole frame {j['luma']:+.2f}, head {j['luma_head']:+.2f} grey levels | j2 hair whole "
              f"{j['hair']:.2f}, fur {j['hair_fur']:.2f}; edge whole {j['edge']:.2f}, fur {j['edge_fur']:.2f} | j3 change at the join "
              f"{j['j3']:.2f} (median of the 24 pairs before it {j['j3_before']:.2f}); head window {j['j3_head']:.2f} (before {j['j3_head_before']:.2f})")
            p(f"       frame-to-frame luma steps: last 6 pairs of c{k - 1} " + " ".join(f"{v:+.2f}" for v in j["luma_before"])
              + f" | JOIN {j['luma']:+.2f} | first 8 pairs of c{k} " + " ".join(f"{v:+.2f}" for v in j["luma_after"]))
            p(f"       frame-to-frame change (mean step removed): JOIN {j['j3']:.2f} | first 12 pairs of c{k} " + " ".join(f"{v:.2f}" for v in after))

    p("")
    p("== E. holds at a join (rule 3; numbers only, J5 is the look) and growth (rule 4) ==")
    for k in (2, 3, 4):
        a, b = out["clips"][f"1p4 c{k}"], out["clips"][f"4+2 c{k}"]
        ja, jb = out["joins"][f"1p4 c{k}"], out["joins"][f"4+2 c{k}"]
        J1 = b["pulse"] < 3 or b["pulse"] <= a["pulse"] + 2
        J2 = b["Lh_max"] <= a["Lh_max"] + 2.0 and b["Lh_swing"] <= a["Lh_swing"] + 2.0
        J3 = all(b["head_hair"][t] >= 0.90 * a["head_hair"][t] for t in (2, 4, 8))
        J4a = abs(jb["luma"]) <= abs(ja["luma"]) + 1.0
        J4b = abs(jb["hair"] - 1.0) <= abs(ja["hair"] - 1.0) + 0.10
        J4c = jb["j3"] <= 1.25 * ja["j3"]
        J4 = J4a and J4b and J4c
        out["holds"][f"c{k}"] = {"J1": J1, "J2": J2, "J3": J3, "J4": J4, "J4_luma": J4a, "J4_hair": J4b, "J4_j3": J4c,
                                 "both_dip": a["pulse"] >= 3 and b["pulse"] >= 3}
        ok = lambda v: "pass" if v else "FAIL"  # noqa: E731
        p(f"  join c{k - 1}->c{k}: J1 {ok(J1)} (pulse 4+2 {b['pulse']:+.1f} px, 1p4 {a['pulse']:+.1f} px) | J2 {ok(J2)} (largest |Lh| 4+2 "
          f"{b['Lh_max']:.1f}, 1p4 {a['Lh_max']:.1f}; swing 4+2 {b['Lh_swing']:.1f}, 1p4 {a['Lh_swing']:.1f}) | J3 {ok(J3)} (head hair share "
          f"4+2 / 1p4 at 2, 4, 8: " + ", ".join(f"{b['head_hair'][t] / a['head_hair'][t]:.2f}" for t in (2, 4, 8)) + f") | J4 {ok(J4)} "
          f"(|luma step| 4+2 {abs(jb['luma']):.2f}, 1p4 {abs(ja['luma']):.2f}: {ok(J4a)}; hair ratio 4+2 {jb['hair']:.2f}, 1p4 {ja['hair']:.2f}: "
          f"{ok(J4b)}; change 4+2 {jb['j3']:.2f}, 1p4 {ja['j3']:.2f}, ratio {jb['j3'] / ja['j3']:.2f}: {ok(J4c)})"
          + (" | both arms dip" if a["pulse"] >= 3 and b["pulse"] >= 3 else ""))
    a1, b1 = out["clips"]["1p4 c1"], out["clips"]["4+2 c1"]
    p(f"  clip 1 (beside them, not part of the verdict): pulse 4+2 {b1['pulse']:+.1f} px, 1p4 {a1['pulse']:+.1f} px; largest |Lh| 4+2 "
      f"{b1['Lh_max']:.1f}, 1p4 {a1['Lh_max']:.1f}; swing 4+2 {b1['Lh_swing']:.1f}, 1p4 {a1['Lh_swing']:.1f}; head hair share 4+2 / 1p4 at 2, 4, 8: "
      + ", ".join(f"{b1['head_hair'][t] / a1['head_hair'][t]:.2f}" for t in (2, 4, 8)))
    b2, b4 = out["clips"]["4+2 c2"], out["clips"]["4+2 c4"]
    a2, a4 = out["clips"]["1p4 c2"], out["clips"]["1p4 c4"]
    hs = lambda d: d["rows"][0]["first"]["hair"]  # noqa: E731
    lu = lambda d: d["rows"][0]["first"]["luma"]  # noqa: E731
    g1 = b4["pulse"] - b2["pulse"] >= 2
    g2 = b4["Lh_max"] - b2["Lh_max"] >= 2.0
    g3 = hs(b4) < 0.90 * hs(a4) and not hs(b2) < 0.90 * hs(a2)
    g4 = abs(lu(b4) - lu(a4)) - abs(lu(b2) - lu(a2)) > 3.0
    out["growth"] = {"pulse": g1, "Lh": g2, "hair": g3, "luma": g4}
    gw = lambda v: "GROWS" if v else "does not grow"  # noqa: E731
    p(f"  growth, 4+2, clip 4 against clip 2: pulse {b4['pulse']:+.1f} against {b2['pulse']:+.1f} px: {gw(g1)} | largest |Lh| {b4['Lh_max']:.1f} "
      f"against {b2['Lh_max']:.1f}: {gw(g2)} | whole-frame hair share against first.jpg at frame 0, 4+2 / 1p4: c4 {hs(b4) / hs(a4):.2f}, c2 "
      f"{hs(b2) / hs(a2):.2f}: {gw(g3)} | whole-frame luma against first.jpg at frame 0, 4+2 - 1p4: c4 {lu(b4) - lu(a4):+.2f}, c2 "
      f"{lu(b2) - lu(a2):+.2f}: {gw(g4)}")
    joins = all(out["holds"][f"c{k}"][j] for k in (2, 3, 4) for j in ("J1", "J2", "J3", "J4"))
    out["numbers_hold"] = bool(joins and not (g1 or g2 or g3 or g4))
    p(f"  by the numbers (J1-J4 at all three joins, nothing grows): {'holds' if out['numbers_hold'] else 'does not hold'}")

    p("")
    p("== F. detail and luma (rule 6), frames " + ", ".join(str(t) for t in FRAMES) + " ==")
    p("hair and edge: share of the picture's energy in that band (1.00 = as much as the picture); luma: frame - picture, grey levels.")
    for ref, text in (("own", "against the clip's own start picture"), ("first", "against first.jpg (ex4-first.png)")):
        p(f"{text}:")
        for k in CLIPS:
            for arm, _ in ARMS:
                rows = out["clips"][f"{arm} c{k}"]["rows"]
                p(f"  c{k} {arm:>3}: hair whole " + " ".join(f"{rows[t][ref]['hair']:.2f}" for t in FRAMES)
                  + " | hair fur " + " ".join(f"{rows[t][ref]['hair_fur']:.2f}" for t in FRAMES)
                  + " | edge whole " + " ".join(f"{rows[t][ref]['edge']:.2f}" for t in FRAMES)
                  + " | edge fur " + " ".join(f"{rows[t][ref]['edge_fur']:.2f}" for t in FRAMES)
                  + " | luma " + " ".join(f"{rows[t][ref]['luma']:+.1f}" for t in FRAMES))

    p("")
    p("== G. still-pixel flicker, frames 24..last (first.py's number, grey levels), 4+2 / 1p4 ==")
    for k in CLIPS:
        a, b = out["clips"][f"1p4 c{k}"]["flicker"], out["clips"][f"4+2 c{k}"]["flicker"]
        p(f"  c{k}: sign text 1p4 {a['text']:.2f}, 4+2 {b['text']:.2f}, ratio {b['text'] / a['text']:.2f} ({word(b['text'] / a['text'])}) | "
          f"leaves 1p4 {a['leaves']:.2f}, 4+2 {b['leaves']:.2f}, ratio {b['leaves'] / a['leaves']:.2f} ({word(b['leaves'] / a['leaves'])})")

    p("")
    p("== H. the last frame (242) against the last picture (ex4-last.png) ==")
    for k in CLIPS:
        a, b = out["clips"][f"1p4 c{k}"]["last"], out["clips"][f"4+2 c{k}"]["last"]
        meets = b["psnr"] >= a["psnr"] - 1.0 and abs(b["offset"]) <= abs(a["offset"]) + 2.0
        out["clips"][f"4+2 c{k}"]["last"]["meets"] = bool(meets)
        p(f"  c{k}: 1p4 {a['psnr']:.2f} dB, offset {a['offset']:+.2f} | 4+2 {b['psnr']:.2f} dB, offset {b['offset']:+.2f} | 4+2 "
          f"{'meets it as well' if meets else 'does NOT meet it as well'}")
    p("")
    p("VBench is not run here.")
    (X / "rows").mkdir(exist_ok=True)
    tmp = X / "rows" / "rows-chain.tmp.json"
    tmp.write_text(json.dumps(out, indent=1, default=str))
    tmp.replace(X / "rows" / "rows-chain.json")


def band(width, height, texts, font=FONT):
    im = Image.new("RGB", (width, height), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for x, text in texts:
        d.text((x + 4, 2), text, fill=(255, 255, 255), font=font)
    return np.asarray(im, np.uint8)


def half(a):
    a = a.astype(np.float32)
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def grey3(a):
    return np.repeat(np.asarray(a, np.float32)[..., None], 3, 2)


def big(a, k):
    return np.repeat(np.repeat(a, k, 0), k, 1)


def encode(frames, w, h, out, fps=FPS):
    tmp = out.with_suffix(".tmp.mp4")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                          "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)  # fmt: skip
    for f in frames:
        assert f.shape == (h, w, 3), (f.shape, w, h)
        p.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0, out
    tmp.replace(out)


def save(arr, out):
    tmp = out.with_suffix(".tmp.png")
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(tmp)
    tmp.replace(out)


def do_look():
    for d in ("pairs", "sheets", "crops"):
        (X / d).mkdir(exist_ok=True)
    pw, ph, bh = 640, 366, 22
    # 1. each clip side by side, one pass 4 left, 4 small + 2 full right, and the whole chain played through
    small = {}
    for arm, tok in ARMS:
        for k in CLIPS:
            small[arm, k] = decode(clip(tok, k), "rgb24", pw, ph, f"scale={pw}:{ph}:flags=lanczos+{ACC}")
            assert len(small[arm, k]) == N

    def pair(k):
        for t in range(N):
            yield np.concatenate([band(2 * pw, bh, [(0, f"{LONG['1p4']} | clip {k} frame {t}"), (pw, f"{LONG['4+2']} | clip {k} frame {t}")]),
                                  np.concatenate([small["1p4", k][t], small["4+2", k][t]], 1)], 0)

    def chain():
        for k in CLIPS:
            yield from pair(k)

    for k in CLIPS:
        encode(pair(k), 2 * pw, bh + ph, X / "pairs" / f"clip{k}.mp4")
    encode(chain(), 2 * pw, bh + ph, X / "pairs" / "chain-c1-c4.mp4")
    del small

    C = {(arm, k): decode(clip(tok, k), "rgb24", vf=f"scale=flags={ACC}") for arm, tok in ARMS for k in CLIPS}
    Y = {(arm, k): decode(clip(tok, k), "yuv420p") for arm, tok in ARMS for k in CLIPS}
    S = {(arm, k): picture(start_path(tok, k))[1] for arm, tok in ARMS for k in CLIPS}

    def at(arm, k, i):  # the join window of clip k: i < 0 is clip k-1's frame 243+i, i >= 0 is clip k's frame i
        return (k - 1, N + i) if i < 0 else (k, i)

    def col(arm, k, i):
        kk, t = at(arm, k, i)
        return C[arm, kk][t]

    def dif(arm, k, i, box=None):  # frame minus the frame before it (across the join too), x8 around mid grey
        kk, t = at(arm, k, i)
        k0, t0 = at(arm, k, i - 1) if i != 0 else (k - 1, N - 1)
        a, b = luma(Y[arm, kk][t]), luma(Y[arm, k0][t0])
        d = a - b
        if box:
            d = win(d, box)
        return np.clip(128.0 + GAIN * d, 0, 255)

    def tag(arm, k, i):
        kk, t = at(arm, k, i)
        return f"{arm} c{kk} f{t}" + (" JOIN" if i == 0 else "")

    hw, hh = W // 2, H // 2
    for k in (2, 3, 4):
        # 2. the join window: the last 12 frames of clip k-1, then the first 24 of clip k; colour above, difference below
        def join():
            for i in range(-12, 24):
                top = band(W, 20, [(0, f"{LONG['1p4']} | " + tag("1p4", k, i)), (hw, f"{LONG['4+2']} | " + tag("4+2", k, i))])
                mid = band(W, 20, [(0, "frame minus the frame before it, x8 around mid grey"), (hw, "frame minus the frame before it, x8 around mid grey")])
                yield np.concatenate([top, np.concatenate([half(col("1p4", k, i)), half(col("4+2", k, i))], 1), mid,
                                      np.concatenate([grey3(half(dif("1p4", k, i))), grey3(half(dif("4+2", k, i)))], 1)], 0)

        encode(join(), W, 40 + 2 * hh, X / "pairs" / f"join-c{k - 1}-c{k}.mp4")
        encode(join(), W, 40 + 2 * hh, X / "pairs" / f"join-c{k - 1}-c{k}-slow.mp4", fps=6)

        # 3. the head window at the join, native size: colour and difference, both arms
        x0, y0, w, h = HEAD
        idx = (-2, -1, 0, 2, 4, 6, 8, 12)
        rows = []
        for arm, _ in ARMS:
            rows.append(band(len(idx) * w, 16, [(j * w, tag(arm, k, i)) for j, i in enumerate(idx)], SMALL))
            rows.append(np.concatenate([win(col(arm, k, i).transpose(2, 0, 1), HEAD).transpose(1, 2, 0) for i in idx], 1))
        for arm, _ in ARMS:
            rows.append(band(len(idx) * w, 16, [(j * w, tag(arm, k, i) + " diff x8") for j, i in enumerate(idx)], SMALL))
            rows.append(np.concatenate([grey3(dif(arm, k, i, HEAD)) for i in idx], 1))
        save(np.concatenate(rows, 0), X / "sheets" / f"join-head-c{k - 1}-c{k}.png")

        # 4. the whole frame at the join, a third of the size: colour and difference, both arms
        cw, ch = 448, 256
        sm = lambda a: np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((cw, ch), Image.LANCZOS))  # noqa: E731
        idx = (-1, 0, 4, 8)
        rows = []
        for arm, _ in ARMS:
            rows.append(band(len(idx) * cw, 16, [(j * cw, tag(arm, k, i)) for j, i in enumerate(idx)], SMALL))
            rows.append(np.concatenate([sm(col(arm, k, i)) for i in idx], 1))
        for arm, _ in ARMS:
            rows.append(band(len(idx) * cw, 16, [(j * cw, tag(arm, k, i) + " diff x8") for j, i in enumerate(idx)], SMALL))
            rows.append(np.concatenate([sm(grey3(dif(arm, k, i))) for i in idx], 1))
        save(np.concatenate(rows, 0), X / "sheets" / f"join-whole-c{k - 1}-c{k}.png")

    for k in CLIPS:
        # 5. the head window of each clip beside its own start picture, frames 0..12
        x0, y0, w, h = HEAD
        idx = (0, 2, 4, 6, 8, 12)
        rows = []
        for arm, _ in ARMS:
            rows.append(band((len(idx) + 1) * w, 16, [(0, f"{arm} c{k} start picture")] + [((j + 1) * w, f"{arm} c{k} f{t}") for j, t in enumerate(idx)], SMALL))
            rows.append(np.concatenate([S[arm, k][y0:y0 + h, x0:x0 + w]] + [C[arm, k][t][y0:y0 + h, x0:x0 + w] for t in idx], 1))
        save(np.concatenate(rows, 0), X / "crops" / f"head-c{k}.png")
        # 6. the fur window of each clip beside its own start picture, twice the size (pixels doubled), frames 0, 8, 24, 120
        x0, y0, w, h = FUR
        idx = (0, 8, 24, 120)
        rows = []
        for arm, _ in ARMS:
            rows.append(band((len(idx) + 1) * 2 * w, 16, [(0, f"{arm} c{k} start picture")] + [((j + 1) * 2 * w, f"{arm} c{k} f{t}") for j, t in enumerate(idx)], SMALL))
            rows.append(np.concatenate([big(S[arm, k][y0:y0 + h, x0:x0 + w], 2)] + [big(C[arm, k][t][y0:y0 + h, x0:x0 + w], 2) for t in idx], 1))
        save(np.concatenate(rows, 0), X / "crops" / f"fur-c{k}.png")
    print("LOOK1260 done: " + ", ".join(sorted(x.name for d in ("pairs", "sheets", "crops") for x in (X / d).iterdir())))


if __name__ == "__main__":
    {"rows": do_rows, "look": do_look}[sys.argv[1]]()
