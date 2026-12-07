#!/usr/bin/env python3
"""measure1427.py (FastH3 task 1427): exports, pairs and rows of the cell re-render, one scene at a time.

  export S   raw x264 export of every clip of scene S (veryfast crf 17 mbtree=0, no filter), its page copy with
             sound (-15 dB, as task 1422's page clips) and its frame-diff video (|frame - frame before| per colour
             channel, times 8)
  pairs S    side-by-side pairs, D left and the arm right, 1280 px wide, each half titled with arm, scene, seed,
             tree, date and box: <scene>-<arm>-s<seed>.mp4 (colour), -diff.mp4 (the two diff videos) and
             -stack.mp4 (colour over diff); also bg/pairs-S.txt for t990/bgstab.py
  rows S     per clip (read from the raw export): detail of the whole frame, luma against frame 0, still-region
             flicker (grey levels a frame), decode-join step, pulse; per pair against D of the same seed: PSNR,
             PCC, audio cosine, detail at hair scale (full size) and edge scale (half size) in a window on the
             subject at frames 8, 24 and 120, with a sheet of 2x crops; audio by its own quality for every clip
  table S    the per-seed table, the seconds per arm and the checks of the records, as text

Scene S is the driver's label (hh, mo). Clips: /home/smarton/fasth3/data/t1427/out/S/. Results:
/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07/. Run whole under harness/bin/fasth3-cpu.
An optional boxes.json beside this file ({clip name: [x, y]}) fixes a clip's subject window by hand.
"""
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1344, 768, 24
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("T1427_OUT", "/home/smarton/fasth3/data/t1427/out")
RES = os.environ.get("T1427_RES", "/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0", "-r", str(FPS)]  # fmt: skip
EXPORT = "raw x264 veryfast crf 17 mbtree=0, no filter"
DIFF = r"format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p"
SCENES = {"hh": "hedgehog", "mo": "motion"}
ARMS = {"D": ("eu", "f4", "D dense 4 forwards"), "L": ("lr", "f4", "L first 2 of 4 at 2/3 size"),
        "T": ("2e", "f3r1", "T 3 small + 1 refine")}  # fmt: skip
SEEDS = (44, 42, 43)
WARM = (42, 43)  # each arm's first clip (seed 44) is left out of the seconds
FRAMES = (8, 24, 120)
BOX = (320, 240)


def r3(x):
    return round(float(x), 3)


def name(s, arm, seed):
    a, f, _ = ARMS[arm]
    return f"{s}-{s}t-10-{f}-{a}-s{seed}"


def rec(s, arm, seed):
    p = f"{OUT}/{s}/{name(s, arm, seed)}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def have(s, arm, seed):
    """A clip counts when its record and frames exist and, for T, the tree did not refuse the recipe."""
    r = rec(s, arm, seed)
    if r is None or r.get("error") or not os.path.exists(f"{OUT}/{s}/{name(s, arm, seed)}.yuv"):
        return False
    return not (arm == "T" and r.get("no_lowres_log"))


def raw(s, arm, seed):
    return f"{RES}/clips/{name(s, arm, seed)}-raw.mp4"


def ff(args):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", *args], stdin=subprocess.DEVNULL,
                       capture_output=True, text=True)  # fmt: skip
    if r.returncode:
        raise RuntimeError("ffmpeg: " + r.stderr[-400:])


def made(path, args):
    """Run ffmpeg into a temp file beside `path` and rename it, unless `path` is there already."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    tmp = path[:-4] + ".tmp.mp4"
    ff([*args, tmp])
    os.replace(tmp, path)


def title(s, arm, seed, lead=""):
    r = rec(s, arm, seed)
    return (f"{lead}{ARMS[arm][2]}  {SCENES[s]} seed {seed}  tree {str(r.get('tree'))[:12]}  "
            f"{str(r.get('rendered_pst'))[:10]}  blx04")  # fmt: skip


def cmd_export(s):
    os.makedirs(f"{RES}/clips", exist_ok=True)
    os.makedirs(f"{OUT}/tmp-{s}", exist_ok=True)
    x = load_mod("extra1422", os.path.join(HERE, "..", "t1422", "extra1422.py"))
    for arm in ARMS:
        for seed in SEEDS:
            if not have(s, arm, seed):
                continue
            n, r = name(s, arm, seed), rec(s, arm, seed)
            made(raw(s, arm, seed), ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS),
                                     "-i", f"{OUT}/{s}/{n}.yuv", *X264, "-an"])  # fmt: skip
            made(f"{RES}/clips/{n}-diff.mp4", ["-i", raw(s, arm, seed), "-vf", DIFF, *X264, "-an"])
            wav = f"{OUT}/tmp-{s}/{n}.wav"
            if not os.path.exists(f"{RES}/clips/{n}-page.mp4") and os.path.exists(f"{OUT}/{s}/{n}.aud.npy"):
                x.write_wav(np.load(f"{OUT}/{s}/{n}.aud.npy"), int(r["sampling_rate"]), wav)
                made(f"{RES}/clips/{n}-page.mp4", ["-i", raw(s, arm, seed), "-i", wav, "-c:v", "copy", "-af",
                                                   "volume=-15dB", "-c:a", "aac", "-b:a", "192k", "-shortest"])  # fmt: skip
                os.remove(wav)
            print(f"export {n}: {EXPORT}", flush=True)


def cmd_pairs(s):
    os.makedirs(f"{RES}/pairs", exist_ok=True)
    os.makedirs(f"{RES}/bg", exist_ok=True)
    lines = []
    for arm in ("L", "T"):
        for seed in SEEDS:
            if not (have(s, "D", seed) and have(s, arm, seed)):
                continue
            d, a = raw(s, "D", seed), raw(s, arm, seed)
            base = f"{RES}/pairs/{SCENES[s]}-{arm}-s{seed}"
            lines.append(f"{s}-{arm}-s{seed} {d} {a}")

            def half(src, dst, text, diff=False, bar=True):
                t = f"drawtext=fontfile={FONT}:text='{text}':x=6:y=8:fontsize=12:fontcolor=white"
                return (f"[{src}]{DIFF + ',' if diff else ''}scale=640:366:flags=lanczos"
                        + (f",pad=640:394:0:28:black,{t}" if bar else "") + f"[{dst}]")  # fmt: skip

            td, ta = title(s, "D", seed), title(s, arm, seed)
            made(base + ".mp4", ["-i", d, "-i", a, "-filter_complex",
                                 f"{half('0:v', 'l', td)};{half('1:v', 'r', ta)};[l][r]hstack=2", *X264, "-an"])  # fmt: skip
            made(base + "-diff.mp4", ["-i", d, "-i", a, "-filter_complex",
                                      f"{half('0:v', 'l', 'frame diff x8  ' + td, True)};"
                                      f"{half('1:v', 'r', 'frame diff x8  ' + ta, True)};[l][r]hstack=2", *X264, "-an"])  # fmt: skip
            made(base + "-stack.mp4", ["-i", d, "-i", a, "-filter_complex",
                                       f"[0:v]split=2[a0][a1];[1:v]split=2[b0][b1];{half('a0', 'lc', td)};"
                                       f"{half('b0', 'rc', ta)};{half('a1', 'ld', '', True, False)};"
                                       f"{half('b1', 'rd', '', True, False)};[lc][rc]hstack=2[top];[ld][rd]hstack=2[bot];"
                                       "[top][bot]vstack=2", *X264, "-an"])  # fmt: skip
            print(f"pair {base}.mp4 (+ -diff, -stack)", flush=True)
    with open(f"{RES}/bg/pairs-{s}.txt", "w") as f:
        f.write("".join(x + "\n" for x in lines))


def load(mp4):
    """The raw export's decoded frames (yuv420p planes, uint8): what a viewer of the export sees."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                       stdin=subprocess.DEVNULL, capture_output=True)  # fmt: skip
    if r.returncode:
        raise RuntimeError("ffmpeg: " + r.stderr.decode()[-300:])
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, H * 3 // 2, W)


def load_mod(tag, path):
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lap_map(f):
    return -4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]


def lap(f):
    """Detail: variance of the 4-neighbour Laplacian of the luma."""
    return float(lap_map(f).var())


def half_size(f):
    h, w = f.shape[0] // 2 * 2, f.shape[1] // 2 * 2
    return f[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def blur(a, k=5):
    """k x k box mean by cumulative sums."""
    p = np.pad(a.astype(np.float64), k // 2, mode="edge")
    c = np.cumsum(np.cumsum(np.pad(p, ((1, 0), (1, 0))), axis=0), axis=1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def spike(p, k):
    """Each sample over the median of its k neighbours on each side."""
    p = np.asarray(p, dtype=np.float64)
    out = np.ones(len(p))
    for i in range(k, len(p) - k):
        out[i] = p[i] / max(float(np.median(np.r_[p[i - k:i], p[i + 1:i + k + 1]])), 1e-6)
    return out


def rgb(v, t):
    y = v[t, :H].astype(np.float32)
    u = v[t, H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    c = v[t, H + H // 4:].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    y = 1.164 * (y - 16)
    return np.clip(np.stack([y + 1.596 * c, y - 0.392 * u - 0.813 * c, y + 2.017 * u], -1), 0, 255).astype(np.uint8)


def window(v, n_frames, fixed=None):
    """The subject window: the 320x240 window (step 32) with the most hair-scale detail over frames 8, 24, 120."""
    if fixed:
        return int(fixed[0]), int(fixed[1])
    bw, bh = BOX
    best, total = None, 0
    for t in FRAMES:
        m = lap_map(v[min(t, n_frames - 1), :H].astype(np.float64))
        c1 = np.cumsum(np.cumsum(np.pad(m, ((1, 0), (1, 0))), axis=0), axis=1)
        c2 = np.cumsum(np.cumsum(np.pad(m * m, ((1, 0), (1, 0))), axis=0), axis=1)

        def box(c):
            return (c[bh:, bw:] - c[:-bh, bw:] - c[bh:, :-bw] + c[:-bh, :-bw]) / (bw * bh)

        total = total + (box(c2) - box(c1) ** 2)[::32, ::32]
    best = np.unravel_index(int(np.argmax(total)), total.shape)
    return int(best[1]) * 32 + 1, int(best[0]) * 32 + 1


def clip_row(v):
    n = len(v)
    Y = v[:, :H]

    def f(t):
        return Y[min(t, n - 1)].astype(np.float32)

    mean = np.array([float(Y[t].mean()) for t in range(n)])
    row = {"frames": n, "detail_frame": {str(t): r3(lap(f(t))) for t in (0, *FRAMES, n - 1)},
           "luma": {str(t): r3(mean[min(t, n - 1)]) for t in (0, *FRAMES, n - 1)},
           "luma_vs_frame0": {str(t): r3(mean[min(t, n - 1)] - mean[0]) for t in (*FRAMES, n - 1)}}  # fmt: skip
    step = np.abs(np.diff(mean))
    row["mean_step"] = r3(step[24:n - 8].mean())
    row["mean_step_max"] = r3(step[24:n - 8].max())
    # still regions: (a) the project's mask of frames 8 and 24, (b) pixels that stay within 6 grey levels all clip long
    samples = np.stack([blur(f(t)) for t in range(8, n, 8)])
    masks = {"8_24": np.abs(blur(f(24)) - blur(f(8))) < 3, "clip": (samples.max(0) - samples.min(0)) < 6}
    del samples
    for k, m in masks.items():
        m[:16], m[-16:], m[:, :16], m[:, -16:] = False, False, False, False
        share = float(m.mean())
        row[f"still_share_{k}"] = r3(share)
        if share < 0.05:
            row[f"still_flicker_{k}"] = None  # under 5% of the frame is still: not read
            continue
        series = np.array([float(np.abs(Y[i + 1].astype(np.int16) - Y[i].astype(np.int16))[m].mean()) for i in range(n - 1)])
        row[f"still_flicker_{k}"] = r3(np.mean([series[i] for i in range(24, n - 1, 4)]))
        if k == "clip" or "pulse" not in row:
            sp = spike(series, 4)
            body = sp[9:n - 8]
            top = np.argsort(body)[::-1][:3] + 9
            row["join_top"] = [[int(i) + 1, r3(sp[i])] for i in top]  # frame number, its step over its neighbours
            phase = [float(np.mean(sp[9:n - 8][(np.arange(9, n - 8) % 8) == p])) for p in range(8)]
            row["join_phase8"] = [r3(max(phase)), int(np.argmax(phase))]  # 1.0 = no step every 8 frames
            row["pulse"] = r3(series[24:].max() / max(float(np.median(series[24:])), 1e-6))
            row["flicker_mask"] = k
    whole = np.array([float(np.abs(Y[i + 1].astype(np.int16) - Y[i].astype(np.int16)).mean()) for i in range(24, n - 1, 4)])
    row["frame_change"] = r3(whole.mean())  # whole frame, motion included: context for the flicker rows
    return row


def detail(v, x, y):
    bw, bh = BOX
    out = {}
    for t in FRAMES:
        w = v[min(t, len(v) - 1), y:y + bh, x:x + bw].astype(np.float32)
        out[str(t)] = {"hair": r3(lap(w)), "edge": r3(lap(half_size(w)))}
    return out


def cmd_rows(s):
    os.makedirs(f"{RES}/crops", exist_ok=True)
    x = load_mod("extra1422", os.path.join(HERE, "..", "t1422", "extra1422.py"))
    boxes = json.load(open(f"{HERE}/boxes.json")) if os.path.exists(f"{HERE}/boxes.json") else {}
    font = ImageFont.truetype(FONT, 20)
    rows, pairs = [], []
    for seed in SEEDS:
        if not have(s, "D", seed):
            continue
        clips, tiles = {}, {}
        for arm in ARMS:
            if not have(s, arm, seed):
                continue
            n, r = name(s, arm, seed), rec(s, arm, seed)
            v = load(raw(s, arm, seed))
            # one window per seed: the dense clip's (or the one boxes.json names for it), so arm and dense are read
            # on the same pixels; an arm's own entry in boxes.json overrides it
            if arm == "D" or n in boxes:
                bx = window(v, len(v), boxes.get(n))
            if arm == "D":
                seed_bx = bx
            elif n not in boxes:
                bx = seed_bx
            row = {"clip": n, "scene": SCENES[s], "arm": arm, "seed": seed, "export": EXPORT, "tree": r.get("tree"),
                   "box": r.get("box"), "rendered_pst": r.get("rendered_pst"), "noise_sha256": r.get("noise_sha256"),
                   "latent_sha256": r.get("latent_sha256"), "warnings": r.get("warnings"), **clip_row(v),
                   "window": [*bx, *BOX], "window_by_hand": n in boxes or name(s, "D", seed) in boxes, "detail": detail(v, *bx)}  # fmt: skip
            aud = f"{OUT}/{s}/{n}.aud.npy"
            if os.path.exists(aud):
                row["audio"] = x.audio(aud, int(r["sampling_rate"]))
            rows.append(row)
            clips[arm] = (v, row)
            tiles[arm] = [Image.fromarray(rgb(v, min(t, len(v) - 1))[bx[1]:bx[1] + BOX[1], bx[0]:bx[0] + BOX[0]])
                          .resize((BOX[0] * 2, BOX[1] * 2), Image.NEAREST) for t in FRAMES]  # fmt: skip
            print(f"row {n}: window {bx}, still {row['still_share_clip']}", flush=True)
        dv, dr = clips["D"]
        for arm in ("L", "T"):
            if arm not in clips:
                continue
            av, ar = clips[arm]
            n = min(len(dv), len(av))
            se, pc = [], []
            for t in range(n):
                a, d = av[t, :H].astype(np.float32), dv[t, :H].astype(np.float32)
                se.append(float(np.mean((a - d) ** 2)))
                if t % 4 == 0:
                    pc.append(float(np.corrcoef(a.ravel(), d.ravel())[0, 1]))
            mse, pcc = float(np.mean(se)), float(np.mean(pc))
            pair = {"label": f"{s}-{arm}-s{seed}", "scene": SCENES[s], "arm": arm, "seed": seed, "export": EXPORT,
                    "psnr": r3(10 * np.log10(255 ** 2 / max(mse, 1e-9))), "pcc": r3(pcc),
                    "detail_ratio": {t: {k: r3(ar["detail"][t][k] / max(dr["detail"][t][k], 1e-6)) for k in ("hair", "edge")}
                                     for t in ar["detail"]},
                    "detail_frame_ratio": {t: r3(ar["detail_frame"][t] / max(dr["detail_frame"][t], 1e-6))
                                           for t in ar["detail_frame"]},
                    "luma_vs_dense": {t: r3(ar["luma"][t] - dr["luma"][t]) for t in ar["luma"]},
                    "same_noise": ar["noise_sha256"] == dr["noise_sha256"],
                    "first_noise_same": bool(ar["noise_sha256"] and dr["noise_sha256"]
                                             and ar["noise_sha256"][0] == dr["noise_sha256"][0])}  # fmt: skip
            pa, pd = (f"{OUT}/{s}/{name(s, k, seed)}.aud.npy" for k in (arm, "D"))
            if os.path.exists(pa) and os.path.exists(pd):
                p, q = np.load(pa).astype(np.float64).ravel(), np.load(pd).astype(np.float64).ravel()
                m = min(len(p), len(q))
                pair["audio_cosine"] = r3(np.dot(p[:m], q[:m]) / max(np.linalg.norm(p[:m]) * np.linalg.norm(q[:m]), 1e-12))
            pairs.append(pair)
        # the 2x crops: a row per frame (8, 24, 120), a column per arm, all on the dense clip's window
        cols = [k for k in ARMS if k in tiles]
        tw, th = BOX[0] * 2, BOX[1] * 2
        sheet = Image.new("RGB", (tw * len(cols), (th + 30) * len(FRAMES)), "black")
        draw = ImageDraw.Draw(sheet)
        for j, t in enumerate(FRAMES):
            for i, k in enumerate(cols):
                sheet.paste(tiles[k][j], (i * tw, j * (th + 30) + 30))
                row = clips[k][1]
                draw.text((i * tw + 6, j * (th + 30) + 4),
                          f"{ARMS[k][2]}  seed {seed}  frame {t}  2x  hair {row['detail'][str(t)]['hair']:.0f}"
                          f" edge {row['detail'][str(t)]['edge']:.0f}", fill="white", font=font)  # fmt: skip
        sheet.save(f"{RES}/crops/{SCENES[s]}-s{seed}-crops.png")
        del clips, tiles
    for path, data in ((f"{RES}/rows-{s}.jsonl", rows), (f"{RES}/pairs-{s}.jsonl", pairs)):
        with open(path + ".tmp", "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in data))
        os.replace(path + ".tmp", path)


def jl(path):
    return [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []


def secs(s):
    """Warm device seconds per arm from the driver's records (seeds 42 and 43; each arm's first clip left out)."""
    out = {}
    for arm in ARMS:
        rs = [rec(s, arm, seed) for seed in WARM if have(s, arm, seed)]
        if not rs:
            continue
        def m(f):
            return float(np.mean([f(r) for r in rs]))

        def sec(r, k):
            return float((r.get("sections_s") or {}).get(k, 0.0))

        names = sorted({k for r in rs for k in (r.get("sections_s") or {})})
        fw, den, tot = m(lambda r: sum(r["step_s"])), m(lambda r: sec(r, "denoising")), m(lambda r: r["render_s"])
        other = {k: m(lambda r, k=k: sec(r, k)) for k in names if k not in ("denoising", "vae")}
        out[arm] = {"clips": len(rs), "forwards_s": r3(fw), "steps": [r3(x) for x in np.mean([r["step_s"] for r in rs], 0)],
                    "setup_s": r3(den - fw),  # the denoising section less its forwards: tables, upscale, re-noise
                    "decode_s": r3(m(lambda r: sec(r, "vae"))), "other_s": {k: r3(x) for k, x in other.items()},
                    "total_s": r3(tot), "residue_s": r3(tot - den - m(lambda r: sec(r, "vae")) - sum(other.values())),
                    "to_first_forward_s": r3(m(lambda r: r.get("to_denoise_s") or 0.0)),
                    "decode_device_s": r3(m(lambda r: (r.get("decode_profile") or {}).get("device", 0.0))),
                    "host_load1": r3(m(lambda r: (r.get("host") or {}).get("load1", 0.0)))}  # fmt: skip
    return out


def cmd_table(s):
    rows = {(r["arm"], r["seed"]): r for r in jl(f"{RES}/rows-{s}.jsonl")}
    pairs = {(r["arm"], r["seed"]): r for r in jl(f"{RES}/pairs-{s}.jsonl")}
    bg = {r["label"]: r for r in jl(f"{RES}/bg/rows-{s}.jsonl")}
    vb = {}
    for p in glob.glob(f"{RES}/vb/{s}-*.log"):
        for ln in open(p):
            if ln.startswith("VB "):
                vb[os.path.basename(p).split(".")[0]] = json.loads(ln[3:])
    any_rec = next((rec(s, a, sd) for a in ARMS for sd in SEEDS if rec(s, a, sd)), {})
    print(f"scene {SCENES[s]} ({s}): tree {str(any_rec.get('tree'))[:12]}, box blx04, rendered {any_rec.get('rendered_pst')}, export: {EXPORT}")
    ref = f"{OUT}/{s}/{s}-T-refused.txt"
    if os.path.exists(ref):
        print("T refused by the tree: " + open(ref).read().strip()[:300])
    print("\nrecords")
    for (arm, seed), r in sorted(rows.items(), key=lambda kv: (SEEDS.index(kv[0][1]), kv[0][0])):
        q = rec(s, arm, seed)
        ns = [str(x.get("video") if isinstance(x, dict) else x)[:10] for x in (r.get("noise_sha256") or [])]
        print(f"  {arm} s{seed}: noise {','.join(ns)} latent {r.get('latent_sha256')} low-res {q.get('lowres_forwards')} at "
              f"{q.get('lowres_latent')} refine {q.get('refine_forwards')} forwards {len(q.get('step_s') or [])} warnings {r.get('warnings')}")  # fmt: skip
    print("\nper clip (raw export): still flicker in grey levels a frame (mask: still all clip long, share of frame); "
          "join = biggest step over its neighbours [frame, ratio] and the 8-frame phase; pulse; luma against frame 0 at 8/24/120/last")
    for (arm, seed), r in sorted(rows.items(), key=lambda kv: (SEEDS.index(kv[0][1]), kv[0][0])):
        lv = r["luma_vs_frame0"]
        a = r.get("audio") or {}
        print(f"  {arm} s{seed}: flicker {r.get('still_flicker_clip')} (share {r['still_share_clip']}; 8/24 mask "
              f"{r.get('still_flicker_8_24')}, share {r['still_share_8_24']}) join {r.get('join_top', [['-', '-']])[0]} phase8 "
              f"{r.get('join_phase8')} pulse {r.get('pulse')} mean step {r['mean_step']} (max {r['mean_step_max']}) "
              f"luma {'/'.join(str(x) for x in lv.values())} frame change {r['frame_change']} | audio lufs {a.get('lufs')} "
              f"peak {a.get('peak')} clipped {a.get('clipped_share')} dc {r3(a.get('dc', 0))} quietest s {a.get('quietest_s_dbfs')} "
              f"above 8k {a.get('share_above_8k')}")  # fmt: skip
    print("\nper pair, arm against D of the same seed: PSNR dB / PCC / audio cosine; detail arm/D in the subject window "
          "(hair = full size, edge = half size) at frames 8/24/120; whole-frame detail arm/D; luma arm minus D at 8/24/120; "
          "background (bgstab): swim px a frame D / arm in its own mask, ratio, camera px a frame, mask overlap")
    for (arm, seed), p in sorted(pairs.items(), key=lambda kv: (kv[0][0], SEEDS.index(kv[0][1]))):
        dr = p["detail_ratio"]
        b = bg.get(p["label"], {})
        if b.get("valid"):
            d_, a_ = b["dense"], b["arm"]
            own = a_.get("own", {})
            cams = (d_.get("cam_px", 0), own.get("cam_px", a_.get("cam_px", 0)))
            counted = min(cams) >= 0.5 and max(cams) <= 3 * max(min(cams), 1e-6) and min(d_["static_frac"], a_["static_frac"]) >= 0.05
            bgs = (f"swim {d_['swim_mean']} / {own.get('swim_mean')} ratio {b.get('ratio_own')} cam {cams[0]}/{cams[1]} "
                   f"static {d_['static_frac']}/{a_['static_frac']} overlap {a_.get('mask_iou')} "
                   + ("counted" if counted else "not counted: " + ("camera still" if min(cams) < 0.5 else "speeds or mask")))  # fmt: skip
        else:
            bgs = "no row: " + str(b.get("why", "not run or not valid"))
        v = ""
        da = vb.get(name(s, "D", seed)), vb.get(name(s, arm, seed))
        if all(da):
            v = " | VBench arm minus D: " + ", ".join(f"{k} {da[1][k] - da[0][k]:+.4f}" for k in da[0] if k in da[1] and isinstance(da[0][k], float))
        print(f"  {arm} s{seed}: {p['psnr']} / {p['pcc']} / {p.get('audio_cosine')} | hair "
              f"{'/'.join(str(dr[str(t)]['hair']) for t in FRAMES)} edge {'/'.join(str(dr[str(t)]['edge']) for t in FRAMES)} "
              f"| frame {'/'.join(str(p['detail_frame_ratio'][str(t)]) for t in FRAMES)} | luma "
              f"{'/'.join(str(p['luma_vs_dense'][str(t)]) for t in FRAMES)} | {bgs} | same noise {p['same_noise']} "
              f"(first draw {p['first_noise_same']}){v}")  # fmt: skip
    print("\nseconds per clip on the device, warm (seeds 42 and 43; each arm's first clip left out)")
    for arm, x in secs(s).items():
        print(f"  {arm} ({x['clips']} clips): forwards {x['forwards_s']} ({' + '.join(str(v) for v in x['steps'])}) + set-up "
              f"{x['setup_s']} + decode {x['decode_s']} (device part {x['decode_device_s']}) + "
              f"{' + '.join(f'{k} {v}' for k, v in x['other_s'].items())} + residue {x['residue_s']} = total {x['total_s']} s; "
              f"to first forward {x['to_first_forward_s']}; host load {x['host_load1']}")  # fmt: skip
    first = {arm: rec(s, arm, SEEDS[0]) for arm in ARMS if have(s, arm, SEEDS[0])}
    print("  first clip of each arm (seed 44, not in the means): "
          + ", ".join(f"{a} {r['render_s']} (forwards {r3(sum(r['step_s']))})" for a, r in first.items()))
    print("\nfiles")
    for arm in ("L", "T"):
        for seed in SEEDS:
            p = f"{RES}/pairs/{SCENES[s]}-{arm}-s{seed}.mp4"
            if os.path.exists(p):
                print(f"  {p} (+ -diff.mp4, -stack.mp4)")
    for seed in SEEDS:
        p = f"{RES}/crops/{SCENES[s]}-s{seed}-crops.png"
        if os.path.exists(p):
            print(f"  {p}")


def cmd_ref(pairs):
    """Rows of clips from elsewhere (label=mp4 ...), read as delivered: not our export, never like for like by itself."""
    os.makedirs(RES, exist_ok=True)
    rows = []
    for p in pairs:
        label, mp4 = p.split("=", 1)
        v = load(mp4)
        bx = window(v, len(v))
        rows.append({"clip": label, "file": mp4, "export": "as delivered (the sender's own encode)", **clip_row(v),
                     "window": [*bx, *BOX], "detail": detail(v, *bx)})  # fmt: skip
        r = rows[-1]
        print(f"{label}: frames {r['frames']} flicker {r['still_flicker_clip']} (share {r['still_share_clip']}; 8/24 mask "
              f"{r['still_flicker_8_24']}, share {r['still_share_8_24']}) join {r.get('join_top', [None])[0]} phase8 "
              f"{r.get('join_phase8')} pulse {r.get('pulse')} mean step {r['mean_step']} luma "
              + "/".join(str(x) for x in r["luma_vs_frame0"].values()) + f" frame change {r['frame_change']} | whole-frame "
              "detail " + "/".join(str(r["detail_frame"][str(t)]) for t in FRAMES), flush=True)  # fmt: skip
        del v
    with open(f"{RES}/ref-console.jsonl.tmp", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(f"{RES}/ref-console.jsonl.tmp", f"{RES}/ref-console.jsonl")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "ref":
        cmd_ref(sys.argv[2:])
        sys.exit(0)
    if len(sys.argv) != 3 or not re.fullmatch("hh|mo", sys.argv[2]):
        sys.exit(__doc__)
    {"export": cmd_export, "pairs": cmd_pairs, "rows": cmd_rows, "table": cmd_table}[sys.argv[1]](sys.argv[2])
