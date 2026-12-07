#!/usr/bin/env python3
"""measure1459.py (task 1459): the rows of /home/smarton/fasth3/private/head-dip/RULE.txt (R1-R8, first pass, audio).

  post <out dir>      per clip of a job: raw export (x264 veryfast crf 17 mbtree=0, the clip's sound), the colour
                      video with its frame difference x8 below, stills of frames 0-12, 2x crops, one rows file
  table <model>       ErosMax | Mystic: every arm against S and P of the same seed, the rule's lines, the verdict
                      -> rows-<model>.txt and .json, sheets per seed

Run with python -I through harness/bin/fasth3-cpu. Everything is written under
/home/smarton/fasth3/private/head-dip/t1459 (T1459_X moves it for a test); nothing of another task is written.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

X = Path(os.environ.get("T1459_X") or "/home/smarton/fasth3/private/head-dip/t1459")
PIC = os.environ.get("T1459_PIC") or "/home/smarton/fasth3/data/t1431/frames/ex4-first.png"
ROOT = "/home/smarton/fasth3/tt-metal/tt-project"
os.environ.setdefault("T1324_X", str(X))
sys.path.insert(0, ROOT + "/t1324")
import measure1324 as m  # noqa: E402  (search at +-24 px, seconds, the export's encoder line)

TOOLS = {"perframe": "/home/smarton/chat-run/perframe.py", "bands": "/home/smarton/chat-run/bands.py"}
BG = ROOT + "/t990/bgstab.py"
NAME = re.compile(r"^(v1t[bcsp]?|mysb?)-ex4s-10-f8-(2p|lc|eu|2m|2k|2f|2d|2s|2t|2j|2u|2v)-s(\d+)$")
MODEL = {"v1t": "ErosMax", "v1tb": "ErosMax", "v1tc": "ErosMax", "v1ts": "ErosMax", "v1tp": "ErosMax", "mys": "Mystic", "mysb": "Mystic"}
ARM = {"2p": "S", "lc": "P", "eu": "E", "2m": "A", "2k": "B1", "2f": "B2", "2d": "B3", "2s": "B4", "2t": "B5", "2j": "B6", "2u": "B7", "2v": "B8"}
LONG = {"S": "two passes as served: 8 LCM at 896x512, learned upscaler, 3 LCM at 1344x768",
        "P": "one pass, 8 LCM forwards at 1344x768 (control)",
        "E": "one pass, 8 Euler forwards at 1344x768 (how serving renders Mystic)",
        "A": "S with the small pass at 5/6 size (1120x640)",
        "B1": "S with the start picture's latent held in every forward (MINIMAX_H3_FIRST_LATENT_HOLD=1)",
        "B2": "S with a fresh full-size encode of the start picture put back before the refine",
        "B3": "S with the refine's denoise at 0.5 instead of 0.3 (MINIMAX_H3_REFINE_DENOISE=0.5)",
        "B4": "S with the small pass at 1/2 size (672x384, MINIMAX_H3_LOWRES_SCALE=1/2)",
        "B5": "S with 12 small forwards instead of 8 (MINIMAX_H3_LOWRES_STEPS=12)",
        "B6": "S with the start picture's latent held in the small pass's forwards only (MINIMAX_H3_FIRST_LATENT_HOLD=small, commit 7c2391aefdba)",
        "B7": "S with the start picture's latent held in the first 4 of the 8 small forwards only (MINIMAX_H3_FIRST_LATENT_HOLD=small:4, commit 1159a1ab1349)",
        "B8": "S with the start picture's latent held in the first 2 of the 8 small forwards only (MINIMAX_H3_FIRST_LATENT_HOLD=small:2, commit 1159a1ab1349)"}  # fmt: skip
# task 1431's rows of the same start noise (jobs 537, 592, 635), read only: P is R1's control (RULE.txt Addendum 8)
REF_ROWS = Path("/home/smarton/fasth3/private/head-dip/t1431/rows")
REF = {("v1t", "lc"): "P", ("v1tb", "2k"): "B1", ("v1ts", "2j"): "B6", ("v1ts", "2p"): "S'''"}
SEEDS = (44, 42, 43)
W, H = m.W, m.H
WIN = {"fur": (100, 330, 320, 240), "sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)}
FR = (8, 24, 120)
LFR = (0, 8, 24, 120)
MARGIN = 16
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def ff(*args, **kw):
    return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", *map(str, args)], check=True, **kw)


def save(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(obj if isinstance(obj, str) else json.dumps(obj, indent=1))
    tmp.replace(path)


def export(src, name, rec, yuv):
    """the raw export: x264 veryfast crf 17 mbtree=0 of the lossless frames, with the clip's sound. No sharpen."""
    dst = X / "clips" / f"{name}.mp4"
    if dst.exists():
        return dst
    w, h = rec["size"]
    assert yuv.stat().st_size == rec["frames"] * w * h * 3 // 2, (name, yuv.stat().st_size)
    tmp, wav, aud = X / "clips" / f".{name}.v.mp4", X / "clips" / f".{name}.wav", src / f"{name}.aud.npy"
    rate = int(rec.get("sampling_rate") or 0)
    ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", m.FPS, "-i", yuv, "-an", *m.ENC, tmp)
    if aud.exists() and rate > 0:
        a = sound(aud)
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(a.shape[1]), f.setsampwidth(2), f.setframerate(rate)
            f.writeframes(np.clip(np.rint(a * 32767.0), -32768, 32767).astype("<i2").tobytes())
        out = X / "clips" / f".{name}.a.mp4"
        ff("-i", tmp, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out)
        tmp.unlink(), wav.unlink()
        tmp = out
    tmp.replace(dst)
    return dst


def sound(path):
    a = np.load(path).astype(np.float32)
    a = a.reshape(-1, a.shape[-1]) if a.ndim > 2 else a
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[0] < a.shape[1]:
        a = a.T
    return a.reshape(a.shape[0], -1)


def over_diff(mp4, name):
    """the colour video with |frame - the one before| x8 per channel directly below it."""
    dst = X / "clips" / f"{name}-over-diff.mp4"
    if dst.exists():
        return dst
    lut = "lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)'"
    fc = f"[0:v]split[a][b];[b]format=gbrp,tblend=all_mode=difference,{lut},format=yuv420p[d];[a][d]vstack=inputs=2[v]"
    tmp = X / "clips" / f".{name}-over-diff.mp4"
    ff("-i", mp4, "-filter_complex", fc, "-map", "[v]", "-map", "0:a?", "-c:a", "copy", *m.ENC, tmp)
    tmp.replace(dst)
    return dst


def grey(mp4, vf=None, w=W, h=H):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0"]
    cmd += ["-vf", vf, "-vsync", "0"] if vf else []
    raw = subprocess.run(cmd + ["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def shift(a0, yt, x0, y0, r=24):
    """best whole-pixel place of window a0 (taken at x0, y0) in yt within r px each way: (dx, dy), dy > 0 is down."""
    h, w = a0.shape
    best = None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ys, xs = y0 + dy, x0 + dx
            if ys < 0 or xs < 0 or ys + h > yt.shape[0] or xs + w > yt.shape[1]:
                continue
            key = (float(np.mean((yt[ys : ys + h, xs : xs + w] - a0) ** 2)), dx * dx + dy * dy)
            if best is None or key < best[0]:
                best = (key, dx, dy)
    return [best[1], best[2]]


def dip(frames, a0=None):
    """R1: the head window of the reference (own frame 0, or a0 from the start picture) followed over frames 1..12."""
    x0, y0, w, h = m.HEAD
    a0 = frames[0][y0 : y0 + h, x0 : x0 + w] if a0 is None else a0
    sh = {t: shift(a0, frames[t], x0, y0) for t in range(1, 13)}
    return {"shift": {str(t): sh[t] for t in sh}, "D": max(0, max(sh[t][1] for t in range(1, 9))),
            "D12": max(0, max(sh[t][1] for t in range(1, 13))),
            "edge": any(abs(v) == 24 for t in sh for v in sh[t])}  # fmt: skip


def flicker(g, win):
    x0, y0, w, h = win
    c = g[24:, y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    d = c[1:] - c[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return float(np.abs(d).mean())


def small(f):
    import cv2

    return cv2.resize(f, (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()


def tool(name, clip, box=None):
    env = dict(os.environ, MARGIN=str(MARGIN))
    if box:
        env["BOX"] = ",".join(map(str, box))
    p = subprocess.run([sys.executable, "-I", TOOLS[name], PIC, str(clip)], capture_output=True, text=True, env=env)
    if p.returncode:
        print(f"{name} rc {p.returncode}: {p.stderr[-300:]}", file=sys.stderr)
    return p.stdout


def num(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_perframe(out):
    cur = {}
    for ln in out.splitlines():
        g = re.match(r"(\S+\.mp4) frames (\d+) still (\S+)% flicker (\S+)", ln)
        if g:
            cur.update(still=num(g.group(3)), flicker=num(g.group(4)))
            continue
        g = re.match(r"\s*(frame|detail|luma)\s*:\s*(.*)", ln)
        if g:
            cur[g.group(1)] = [num(v) for v in g.group(2).split()]
    idx = {int(f): i for i, f in enumerate(cur.pop("frame", []))}
    for k in ("detail", "luma"):
        row = cur.get(k, [])
        cur[k] = {str(f): row[idx[f]] for f in LFR if f in idx and idx[f] < len(row)}
    return cur


def parse_bands(out):
    cur = {}
    for ln in out.splitlines():
        g = re.match(r"(finest|mid|coarse)\s+(.*)", ln.strip())
        if g:
            cur[g.group(1)] = {a: num(b) for a, b in re.findall(r"f(\d+)\s+(\S+)", g.group(2))}
    return cur


def stills(mp4, name):
    """frames 0..12 of the head and fur area in one strip, and 2x crops of the head and fur windows at 8 / 24 / 120."""
    (X / "stills").mkdir(parents=True, exist_ok=True)
    strip, head, fur = (X / "stills" / f"{name}-{k}.png" for k in ("f0-12", "head2x", "fur2x"))
    x0, y0, w, h = m.HEAD
    fx, fy, fw, fh = WIN["fur"]
    sel = "+".join(f"eq(n\\,{f})" for f in FR)
    if not strip.exists():
        ff("-i", mp4, "-vf", "select='lt(n\\,13)',crop=384:288:160:290,scale=256:192:flags=bicubic,tile=13x1",
           "-frames:v", "1", "-vsync", "0", "-f", "image2", strip)  # fmt: skip
    for dst, c in ((head, f"crop={w}:{h}:{x0}:{y0},scale={2 * w}:{2 * h}"), (fur, f"crop={fw}:{fh}:{fx}:{fy},scale={2 * fw}:{2 * fh}")):
        if not dst.exists():
            ff("-i", mp4, "-vf", f"select='{sel}',{c}:flags=bicubic,tile=3x1", "-frames:v", "1", "-vsync", "0", "-f", "image2", dst)
    return [str(strip), str(head), str(fur)]


def do_post(src):
    src = Path(src)
    for d in ("rows", "clips", "stills"):
        (X / d).mkdir(parents=True, exist_ok=True)
    pic = grey(PIC, f"scale={W}:{H}:flags=bicubic")[0].astype(np.float32)
    x0, y0, w, h = m.HEAD
    done = 0
    for p in sorted(src.glob("*.json")):
        name = p.stem
        got = NAME.match(name)
        if not got:
            continue
        rec = json.loads(p.read_text())
        rows, yuv, mp4 = X / "rows" / f"{name}.json", src / f"{name}.yuv", X / "clips" / f"{name}.mp4"
        if rows.exists():
            done += 1
            continue
        if not (yuv.exists() or mp4.exists()):
            print(f"post: {name} has no lossless frames and no export, left out", flush=True)
            continue
        t0 = time.time()
        fw, fh = rec["size"]
        assert (fw, fh) == (W, H), (name, fw, fh)
        mp4 = export(src, name, rec, yuv) if not mp4.exists() else mp4
        g = grey(mp4)
        assert len(g) == rec["frames"], (name, len(g))
        ex = [f.astype(np.float32) for f in g[:13]]
        d = {"name": name, "label": got.group(1), "model": MODEL[got.group(1)], "arm": ARM[got.group(2)], "token": got.group(2),
             "seed": int(got.group(3)), "frames": rec["frames"], "src": str(src), "clip": str(mp4),
             "R1": {"export": dip(ex), "picture": dip(ex, pic[y0 : y0 + h, x0 : x0 + w])}}  # fmt: skip
        d["R1"]["picture"]["frame0"] = shift(pic[y0 : y0 + h, x0 : x0 + w], ex[0], x0, y0)
        if yuv.exists():
            with open(yuv, "rb") as f:
                lo = np.frombuffer(f.read(13 * W * H * 3 // 2), np.uint8).reshape(13, H * 3 // 2, W)[:, :H].astype(np.float32)
            d["R1"]["lossless"] = dip(list(lo))
        d["R2"] = {k: round(flicker(g, v), 4) for k, v in WIN.items()}
        d["R3"] = {"bands": parse_bands(tool("bands", mp4)), "perframe_fur": parse_perframe(tool("perframe", mp4, WIN["fur"]))}
        inner = (slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN))
        d["R4"] = {str(f): round(float(g[f][inner].mean() - pic[inner].mean()), 3) for f in LFR}
        sx, sy, sw, sh_ = WIN["sign"]
        s0 = g[0][sy : sy + sh_, sx : sx + sw].astype(np.float32)
        d["R5_sign_shift"] = {str(f): shift(s0, g[f].astype(np.float32), sx, sy) for f in (120, 239)}
        mse = float(np.mean((g[0].astype(np.float32) - pic) ** 2))
        d["R6"] = round(10 * np.log10(255.0**2 / max(mse, 1e-9)), 3)
        f0 = small(g[0])
        d["R7"] = {str(f): round(float(np.corrcoef(f0, small(g[f]))[0, 1]), 4) for f in (24, 120, 239)}
        d["R8"] = dict(m.seconds(rec), timed=bool(rec.get("arm_renders_before_in_process", 0) >= 1 and not rec.get("warmup")),
                       before=rec.get("arm_renders_before_in_process"))  # fmt: skip
        aud = src / f"{name}.aud.npy"
        if aud.exists():
            a = sound(aud)
            d["audio"] = {"path": str(aud), "rms_db": round(float(20 * np.log10(max(np.sqrt(np.mean(a**2)), 1e-9))), 2),
                          "peak": round(float(np.abs(a).max()), 4), "samples": int(a.shape[0])}  # fmt: skip
        d["over_diff"] = str(over_diff(mp4, name))
        d["stills"] = stills(mp4, name)
        d["export_sha256"] = hashlib.sha256(mp4.read_bytes()).hexdigest()
        d["record"] = {k: rec.get(k) for k in ("sampler", "request_env", "noise_sha256", "small_latent", "handoff_sigma",
                                               "handoff_first_latent", "putback", "latent_shape", "lowres_latent", "crc32",
                                               "upscale_log", "warnings", "render_s", "job") if k in rec}  # fmt: skip
        d["rendered"] = time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(p.stat().st_mtime - 8 * 3600))
        save(rows, d)
        done += 1
        print(f"rows {name}: D {d['R1']['export']['D']} D12 {d['R1']['export']['D12']} "
              f"lossless {d['R1'].get('lossless', {}).get('D')} ({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
    print(f"post: {done} clips have rows under {X}/rows", flush=True)


# ---------------------------------------------------------------- table
def mean(v):
    v = [x for x in v if x is not None and x == x]
    return sum(v) / len(v) if v else float("nan")


def first_pass(a, b):
    """PSNR and PCC of two exports over every 4th frame at 672x384 grey."""
    vf = "select='not(mod(n\\,4))',scale=672:384:flags=area"
    x, y = (grey(c, vf, 672, 384).astype(np.float32) for c in (a, b))
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    mse = float(np.mean((x - y) ** 2))
    return round(10 * np.log10(255.0**2 / max(mse, 1e-9)), 2), round(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 4)


def background(model, pairs):
    """bgstab.py on (label, dense clip, arm clip): ratio_own per label."""
    pf, rows = X / f"bg-{model}.pairs", X / f"bg-{model}.jsonl"
    pf.write_text("".join(f"{a} {b} {c}\n" for a, b, c in pairs))
    rows.unlink(missing_ok=True)
    p = subprocess.run([sys.executable, BG, "--pairs", str(pf), "--out", str(rows), "--viz", str(X / f"bg-{model}-viz")],
                       capture_output=True, text=True)  # fmt: skip
    if p.returncode:
        print(f"bgstab rc {p.returncode}: {p.stderr[-400:]}", file=sys.stderr)
    res = {}
    for i, ln in enumerate(rows.read_text().splitlines() if rows.exists() else []):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        label = next((r[k] for k in ("label", "cell", "name", "pair") if isinstance(r.get(k), str)), None) or pairs[i][0]
        res[label] = find(r, "ratio_own")
    return res


def find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def sheet(model, seed, arms, kind):
    """one picture per seed: the arms' strips (or crops) one above the other, each with its name."""
    rows = [(a, next(s for s in d["stills"] if s.endswith(f"-{kind}.png"))) for a, d in arms]
    rows = [(a, Image.open(s)) for a, s in rows if Path(s).exists()]  # a reference arm's still may be gone
    if not rows:
        return None
    wd, bar = max(im.width for _, im in rows), 22
    out = Image.new("RGB", (wd, sum(im.height + bar for _, im in rows)), "black")
    dr, y = ImageDraw.Draw(out), 0
    for a, im in rows:
        dr.text((6, y + 4), f"{model} seed {seed}  {a}: {LONG[a.rstrip(chr(39))]}  ({kind})", fill="white")
        out.paste(im, (0, y + bar))
        y += im.height + bar
    dst = X / "stills" / f"{model}-s{seed}-{kind}.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    return str(dst)


def do_table(model):
    R = {}
    for p in sorted((X / "rows").glob("*.json")):
        d = json.loads(p.read_text())
        if d["model"] != model:
            continue
        # S of a later job (label ...b) is a repeat of S: kept beside as S' and not used as the base
        arm = {"b": "S'", "c": "S''", "s": "S'''"}.get(d["label"][-1], "S") if d["arm"] == "S" else d["arm"]  # label ...c: the third job's repeat
        R[(arm, d["seed"])] = d
    ref = set()
    if model == "ErosMax" and REF_ROWS.is_dir():  # task 1431's rows of the same start noise, read only
        for p in sorted(REF_ROWS.glob("*.json")):
            d = json.loads(p.read_text())
            arm = REF.get((d.get("label"), d.get("token")))
            if arm and (arm, d["seed"]) not in R:
                R[(arm, d["seed"])] = d
                ref.add(arm)
    arms = [a for a in ("S", "S'", "S''", "S'''", "P", "E", "A", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8") if any(k[0] == a for k in R)]  # fmt: skip
    seeds = [s for s in SEEDS if ("S", s) in R]
    CTL = "P" if any(k[0] == "P" for k in R) else "E"  # Mystic has no P clips: dense E stands in P's place (RULE Addendum 4)
    out, verdict, L = {"model": model, "arms": {}}, {}, []
    L.append(f"{model}, hedgehog ex4 start picture, 10 s 1344x768, start-picture job, seeds {' '.join(map(str, seeds))}; written "
             + time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(time.time() - 8 * 3600)))
    for a in arms:
        L.append(f"  {a}: {LONG[a.rstrip(chr(39))]}" + (" [task 1431's clip of the same start noise, read only]" if a in ref else ""))
    bgp = [(f"{a}-s{s}", R[(CTL, s)]["clip"], R[(a, s)]["clip"]) for a in arms if a != CTL and a not in ref for s in seeds if (CTL, s) in R and (a, s) in R]
    bg = background(model, bgp) if bgp else {}
    if CTL != "P":
        L.append("  control: no P clips, so dense E stands in P's place wherever a row says P (RULE Addendum 4)")
    for a in arms:
        o = out["arms"][a] = {"seeds": {}}
        for s in SEEDS:
            d = R.get((a, s))
            if not d:
                continue
            base, ctl = R.get(("S", s)), R.get((CTL, s))
            q = o["seeds"][s] = {
                "D": d["R1"]["export"]["D"], "D12": d["R1"]["export"]["D12"], "D_lossless": d["R1"].get("lossless", {}).get("D"),
                "D12_lossless": d["R1"].get("lossless", {}).get("D12"), "D_picture": d["R1"]["picture"]["D"],
                "D12_picture": d["R1"]["picture"]["D12"], "frame0_picture": d["R1"]["picture"]["frame0"],
                "dy": [d["R1"]["export"]["shift"][str(t)][1] for t in range(1, 13)],
                "flicker": d["R2"], "band": {str(f): d["R3"]["bands"].get("finest", {}).get(str(f)) for f in FR},
                "band_mean": mean([d["R3"]["bands"].get("finest", {}).get(str(f)) for f in FR]),
                "fur_detail": d["R3"]["perframe_fur"].get("detail"), "luma": d["R4"], "sign_shift": d["R5_sign_shift"],
                "bg_ratio_own": bg.get(f"{a}-s{s}"), "psnr0": d["R6"], "corr": d["R7"], "render_s": d["R8"]["render_s"],
                "timed": d["R8"]["timed"], "step_s": d["R8"]["step_s"], "sections_s": d["R8"]["sections_s"],
                "residue_s": d["R8"]["residue_s"], "noise": (d["record"].get("noise_sha256") or [None])[0],
                "noise_all": d["record"].get("noise_sha256"), "handoff_first_latent": d["record"].get("handoff_first_latent"),
                "warnings": d["record"].get("warnings"), "clip": d["clip"], "over_diff": d["over_diff"], "audio": d.get("audio")}  # fmt: skip
            q["same_noise_as_S"] = bool(base and q["noise"] == (base["record"].get("noise_sha256") or [None])[0])
            for tag, other in (("S", base), ("P", ctl)):
                if other and other is not d and a not in ref and Path(d["clip"]).exists() and Path(other["clip"]).exists():
                    q[f"psnr_pcc_vs_{tag}"] = first_pass(d["clip"], other["clip"])
            if base and base is not d and d.get("audio") and base.get("audio") and Path(d["audio"]["path"]).exists() and Path(base["audio"]["path"]).exists():  # fmt: skip
                x, y = sound(d["audio"]["path"]), sound(base["audio"]["path"])
                n = min(len(x), len(y))
                q["audio_pcc_vs_S"] = round(float(np.corrcoef(x[:n].ravel(), y[:n].ravel())[0, 1]), 4)
        timed = [q["render_s"] for q in o["seeds"].values() if q["timed"]]
        o["seconds"] = round(mean(timed), 3) if timed else None
        o["seconds_n"] = len(timed)
    S, P = out["arms"].get("S", {"seeds": {}}), out["arms"].get(CTL, {"seeds": {}})

    def col(a, f):
        return [f(out["arms"][a]["seeds"][s]) if s in out["arms"][a]["seeds"] else None for s in seeds]

    def fmt(v, n=2):
        return " ".join("-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x)) for x in v)

    L.append("")
    L.append("R1 dip, px down of the head window (best match within +-24 px), seeds " + " ".join(map(str, seeds)))
    L.append("  arm   D frames 1-8 (export | lossless | against the start picture)   D12 (export | lossless | picture)   dy of frames 1..12, export, per seed")
    for a in arms:
        L.append(f"  {a:3}   {fmt(col(a, lambda q: q['D']))} | {fmt(col(a, lambda q: q['D_lossless']))} | {fmt(col(a, lambda q: q['D_picture']))}"
                 f"      {fmt(col(a, lambda q: q['D12']))} | {fmt(col(a, lambda q: q['D12_lossless']))} | {fmt(col(a, lambda q: q['D12_picture']))}"
                 f"      {' / '.join(' '.join(map(str, x)) if x else '-' for x in col(a, lambda q: q['dy']))}")  # fmt: skip
    L.append("")
    L.append("arm   R2 flicker fur | sign | leaves (3-seed mean)   R3 finest band f8 f24 f120 (mean) | per-seed mean   R4 luma - picture f0 f8 f24 f120   R6 PSNR f0 per seed   R7 corr with own f0 at 120 | 239 per seed   R8 s/clip (timed n)")
    for a in arms:
        se = out["arms"][a]["seeds"]
        ok = [s for s in seeds if s in se]
        if not ok:
            continue
        L.append(f"  {a:3} " + " | ".join(f"{mean([se[s]['flicker'][k] for s in ok]):.4f}" for k in WIN)
                 + "   " + " ".join(f"{mean([se[s]['band'][str(f)] for s in ok]):.3f}" for f in FR)
                 + " | " + fmt([se[s]["band_mean"] for s in ok], 3)
                 + "   " + " ".join(f"{mean([se[s]['luma'][str(f)] for s in ok]):+.2f}" for f in LFR)
                 + "   " + fmt([se[s]["psnr0"] for s in ok])
                 + "   " + fmt([se[s]["corr"]["120"] for s in ok], 3) + " | " + fmt([se[s]["corr"]["239"] for s in ok], 3)
                 + f"   {out['arms'][a]['seconds']} ({out['arms'][a]['seconds_n']})")  # fmt: skip
    L.append("")
    L.append("arm   R5 background ratio_own against P per seed | sign-window shift (dx,dy) at 120 and 239 per seed   first pass PSNR dB / PCC against S per seed | against P per seed   same start noise as S   audio PCC against S | rms dB")
    for a in arms:
        se = out["arms"][a]["seeds"]
        ok = [s for s in seeds if s in se]
        if not ok:
            continue
        L.append(f"  {a:3} " + fmt([se[s]["bg_ratio_own"] for s in ok], 3) + " | "
                 + " ".join(f"{tuple(se[s]['sign_shift']['120'])}{tuple(se[s]['sign_shift']['239'])}".replace(" ", "") for s in ok)
                 + "   " + " ".join("/".join(map(str, se[s].get("psnr_pcc_vs_S", ["-"]))) for s in ok)
                 + " | " + " ".join("/".join(map(str, se[s].get("psnr_pcc_vs_P", ["-"]))) for s in ok)
                 + "   " + " ".join("yes" if se[s]["same_noise_as_S"] else "NO" for s in ok)
                 + "   " + fmt([se[s].get("audio_pcc_vs_S") for s in ok], 3) + " | " + fmt([(se[s].get("audio") or {}).get("rms_db") for s in ok]))  # fmt: skip
    L.append("")
    L.append("fur-detail number of perframe.py (BOX=100,330,320,240 MARGIN=16), frames 0 8 24 120, 3-seed mean: REWARDS GRAIN, decides nothing")
    for a in arms:
        se = out["arms"][a]["seeds"]
        ok = [s for s in seeds if s in se and se[s]["fur_detail"]]
        if ok:
            L.append(f"  {a:3} " + " ".join(f"{mean([se[s]['fur_detail'].get(str(f)) for s in ok]):.2f}" for f in LFR))
    L.append("  TT Console LightX2V 2.39 / 2.45 / 2.31 (frames 8 / 24 / 120): NOT LIKE FOR LIKE (another model, another recipe)")
    L.append("")
    L.append("Seconds, per clip (last timed seed): forwards summed (= the denoising stage) + the other stages = clip, residue named")
    for a in arms:
        se = out["arms"][a]["seeds"]
        t = [s for s in seeds if s in se and se[s]["timed"]]
        if t:
            q = se[t[-1]]
            L.append(f"  {a:3} seed {t[-1]}: forwards {' '.join(f'{x:.2f}' for x in q['step_s'])} = {sum(q['step_s']):.2f} s; other stages "
                     + " ".join(f"{k} {v:.2f}" for k, v in q["sections_s"].items() if k != "denoising")
                     + f"; clip {q['render_s']:.2f} s; residue {q['residue_s']:.2f} s")  # fmt: skip
    L.append("")
    L.append("Verdict lines of the rule (arm against S; R1 against P of the same seed)")
    for a in arms:
        if a in ("S", "S'", "S''", "S'''", "P", "E") or a in ref:
            continue
        se, v = out["arms"][a]["seeds"], {}
        ok = [s for s in seeds if s in se]
        if len(ok) < 2:  # RULE.txt Addendum 8: the seeds rendered, at least 2
            L.append(f"  {a}: only seeds {ok} rendered: no verdict yet")
            continue
        if P and all(s in P["seeds"] for s in ok):
            v["R1"] = all(se[s]["D"] <= max(2, P["seeds"][s]["D"] + 1) and se[s]["D12"] <= max(2, P["seeds"][s]["D12"] + 1) for s in ok)
        v["R2"] = all(mean([se[s]["flicker"][k] for s in ok]) <= 1.03 * mean([S["seeds"][s]["flicker"][k] for s in ok]) for k in WIN)
        bm, bs = [se[s]["band_mean"] for s in ok], [S["seeds"][s]["band_mean"] for s in ok]
        v["R3 band (the look is read apart)"] = mean(bm) >= mean(bs) - 0.05 and all(x >= y - 0.10 for x, y in zip(bm, bs))
        v["R4"] = all(abs(mean([se[s]["luma"][str(f)] for s in ok]) - mean([S["seeds"][s]["luma"][str(f)] for s in ok])) <= 1.0 for f in LFR)
        r5 = []
        for s in ok:
            x, y = se[s]["bg_ratio_own"], S["seeds"][s]["bg_ratio_own"]
            if x is not None:
                r5.append(x <= 1.15 or (y is not None and y > 1.15 and x <= y))
            else:
                r5.append(all(max(abs(se[s]["sign_shift"][f][i]) - abs(S["seeds"][s]["sign_shift"][f][i]) for i in (0, 1)) <= 2 for f in ("120", "239")))
        v["R5"] = all(r5)
        v["R6"] = all(se[s]["psnr0"] >= S["seeds"][s]["psnr0"] - 0.5 for s in ok)
        v["R7"] = all(mean([se[s]["corr"][f] for s in ok]) <= mean([S["seeds"][s]["corr"][f] for s in ok]) + 0.03
                      and all(se[s]["corr"][f] <= S["seeds"][s]["corr"][f] + 0.10 for s in ok) for f in ("120", "239"))  # fmt: skip
        if out["arms"][a]["seconds"] is not None and S.get("seconds") is not None:
            v["R8"] = out["arms"][a]["seconds"] <= S["seconds"] + 0.20
        verdict[a] = v
        L.append(f"  {a} (seeds {ok}): " + ", ".join(f"{k} {'pass' if x else 'MISS'}" for k, x in v.items())
                 + (f"; seconds {out['arms'][a]['seconds']} against S {S.get('seconds')}" if "R8" in v else "; R8 not read"))  # fmt: skip
    out["verdict"] = verdict
    L.append("  R8 is a row beside S and decides nothing for B7 and B8 (RULE.txt Addendum 8); m1-m6 and the motion of frames 1-4 are in rows-cmp-*.txt")
    L.append("")
    L.append("Files (raw x264 veryfast crf 17 mbtree=0; <clip>-over-diff.mp4 = the colour video with |frame - the one before| x8 below)")
    for s in seeds:
        have = [(a, R[(a, s)]) for a in arms if (a, s) in R]
        for kind in ("f0-12", "head2x", "fur2x"):
            L.append(f"  seed {s} {kind}: {sheet(model, s, have, kind)}")
        for a, d in have:
            L.append(f"  seed {s} {a}: {d['clip']}  {d['over_diff']}")
    save(X / f"rows-{model}.json", out)
    save(X / f"rows-{model}.txt", "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1:2] == ["post"] and len(sys.argv) == 3:
        do_post(sys.argv[2])
    elif sys.argv[1:2] == ["table"] and len(sys.argv) == 3:
        do_table(sys.argv[2])
    else:
        raise SystemExit(__doc__)
