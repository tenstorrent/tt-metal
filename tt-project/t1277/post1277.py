#!/usr/bin/env python3
"""Task 1277: the still-camera alley clips at full steps, by RULE-STILL.txt: export, boxes, measures, sheets,
table and page. CPU only; run with `python -I` through tt-project/harness/bin/fasth3-cpu, one step a call:

  export                       check each record (crc32, start noise), encode the clip and its difference video
  boxes                        propose the boxes on frame 120 and draw boxcheck-<arm>.png
  crop ARM X0 Y0 W H ZOOM      a zoomed piece of frame 120 with the 16-pixel grid (to place a box by eye)
  freeze                       write BOXES-STILL.json from box-notes.json, once, and print its sha256
  measure                      camera check, the rows of rule 5 and 6, the nulls and the sheets (prints no flicker figure)
  table                        TABLE-STILL.txt with the lines of rule 8 (needs look.json)
  page                         index.html
  selftest                     the whole route on made-up frames in a temporary folder

The measuring code that RULE-PLANTS.txt already used comes from tt-project/t1273/plants1273.py unchanged
(propose, global_fit, bands_rms, diff_index, lum); what is new here has no motion fit in it.
"""
import hashlib
import html
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import wave
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
_sp = importlib.util.spec_from_file_location("plants1273", HERE.parent / "t1273" / "plants1273.py")
P73 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(P73)
cv2.setNumThreads(4)

W, H, NF, S = P73.W, P73.H, P73.NF, P73.S
DATA = Path(os.environ.get("POST1277_DATA", "/home/smarton/fasth3/data/t1277"))
OUT = Path(os.environ.get("POST1277_OUT", "/home/smarton/fasth3/private/full-steps/plants-still"))
NOTES = Path(os.environ.get("POST1277_NOTES", str(HERE)))  # box-notes.json and look.json, written by the worker
RULE = Path("/home/smarton/fasth3/private/full-steps/plants-still/RULE-STILL.txt")
AMEND = RULE.with_name("RULE-STILL-AMEND-1.txt")
PLAN = "still-10-f49-d-s6"
HEAD = "4e1ea29b1714b0c15ccbcf8f19fb4981a3c03b08"
BOX = "blx04"
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params", X264]
DIFF_VF = ("format=gbrp,tblend=all_mode=difference,lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':"
           "b='clip(val*8,0,255)',format=yuv420p")
ARMS = [  # key (the model of the record), job label, name, cell
    ("h3", "h3.d", "base H3 full", "h3-full-still"),
    ("v1n", "v1n.d", "ErosMax full (v1n)", "erosmax-full-still"),
    ("v1nm025", "v1nm025.d", "ErosMax full + Mystic 0.25 (v1nm025)", "erosmax-mystic025-still"),
]
BASE = "h3"
NOT_RENDERED = {"sulphur3-still": "Sulphur 3 at 50 steps: not rendered. No converted weight leaf of it is left on blx04, "
                                  "and the task leaves out an arm that would need a leaf build."}
NAME = {a[0]: a[2] for a in ARMS}
FIRST, LAST = 24, NF - 1
CAM_FRAMES = [48, 72, 96, 120, 144, 168, 192, 216, 242]
SHEET_FRAMES = (0, 8, 24, 120)
STRIP_FRAMES = (30, 60, 90, 120, 150, 180, 210, 240)
NULL_N, FLOOR = 25, 0.5
FACE = 64


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def now_pst(fmt="%Y-%m-%d %H:%M %Z", t=None):
    env = dict(os.environ, TZ="America/Los_Angeles")
    arg = ["date", f"+{fmt}"] + ([f"--date=@{int(t)}"] if t is not None else [])
    return subprocess.run(arg, capture_output=True, text=True, env=env).stdout.strip()


def sha_file(path):
    return P73.sha_file(path)


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            crc = zlib.crc32(b, crc)
    return f"{crc:08x}"


def paths(arm):
    label = next(a[1] for a in ARMS if a[0] == arm)
    d = DATA / "out" / label
    stem = f"{arm}-{PLAN}"
    return {"dir": d, "raw": d / f"{stem}.yuv", "rec": d / f"{stem}.json", "aud": d / f"{stem}.aud.npy",
            "clip": OUT / "clips" / f"{stem}.mp4", "diff": OUT / "clips" / f"diff-{stem}.mp4",
            "null": OUT / "null" / f"null-{stem}.mp4"}


def rendered():
    return [a[0] for a in ARMS if paths(a[0])["rec"].is_file() and paths(a[0])["raw"].is_file()]


def ffraw(args):
    return subprocess.run([FF, "-v", "error", "-threads", "4"] + args, capture_output=True, check=True).stdout


def decode_all(path):
    raw = ffraw(["-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)


def decode_rgb(path, frames):
    sel = "+".join(f"eq(n,{n})" for n in frames)
    raw = ffraw(["-i", str(path), "-vf", f"select='{sel}',{P73.FLAGS}", "-vsync", "0", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-"])
    a = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(a) == len(frames), (path, len(a))
    return dict(zip(frames, a))


def encode(src_args, dst, audio=None):
    """The one export line of this task: x264 veryfast crf 17, yuv420p, 24 fps, no sharpen, from lossless frames."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("." + dst.name)
    cmd = [FF, "-v", "error", "-y"] + src_args
    if audio:
        cmd += ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    else:
        cmd += ["-an"]
    run(cmd + EXPORT + ["-threads", "4", "-f", "mp4", str(tmp)])
    return tmp


def probe(path):
    return subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                           "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", str(path)],
                          capture_output=True, text=True, check=True).stdout.strip()


# ---- export ----
def step_export():
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    doc, noise = {}, {}
    for arm in rendered():
        p = paths(arm)
        rec = json.loads(p["rec"].read_text())
        n = rec["frames"]
        assert n == NF and rec["raw"]["shape"] == [n, H * 3 // 2, W], rec["raw"]
        assert p["raw"].stat().st_size == n * W * H * 3 // 2
        assert rec["seed"] == 6 and rec["num_inference_steps"] == 50 and rec["token"] == PLAN, (arm, rec["token"])
        crc = crc_file(p["raw"])
        assert crc == rec["crc32"], f"{arm}: the frames on disk are not the record's ({crc} != {rec['crc32']})"
        noise[arm] = (rec.get("noise_sha256") or [{}])[0]
        if not p["clip"].exists():
            wav = None
            if p["aud"].is_file():
                x = np.load(p["aud"]).astype(np.float32)
                x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
                wav = OUT / "clips" / f".{arm}.wav"
                with wave.open(str(wav), "wb") as wv:
                    wv.setnchannels(x.shape[1])
                    wv.setsampwidth(2)
                    wv.setframerate(int(rec["sampling_rate"]))
                    wv.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            tmp = encode(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", str(p["raw"])],
                         p["clip"], wav)
            assert probe(tmp).startswith(f"{W},{H},24/1,{n}"), probe(tmp)
            os.replace(tmp, p["clip"])
            if wav:
                wav.unlink()
        if not p["diff"].exists():
            tmp = encode(["-i", str(p["clip"]), "-vf", DIFF_VF], p["diff"])
            os.replace(tmp, p["diff"])
        doc[arm] = {"name": NAME[arm], "job": rec.get("job"), "label": rec.get("label"), "crc32": crc,
                    "rendered": now_pst("%Y-%m-%d %H:%M %Z", p["raw"].stat().st_mtime), "box": BOX, "head": HEAD,
                    "noise_sha256": noise[arm], "seed": rec["seed"], "steps": rec["num_inference_steps"],
                    "forwards": rec.get("forwards"), "video_shift": rec.get("video_shift"),
                    "audio_shift": rec.get("audio_shift"), "prompt_sha256": rec.get("prompt_sha256"),
                    "load_env": rec.get("load_env"), "arm_env": rec.get("arm_env"), "adapter": rec.get("adapter"),
                    "warnings": rec.get("warnings"), "clip": str(p["clip"]), "clip_sha256": sha_file(p["clip"]),
                    "diff": str(p["diff"]), "diff_sha256": sha_file(p["diff"]), "probe": probe(p["clip"])}
        print(f"POST1277 export {arm}: job {rec.get('job')} crc32 ok, noise {noise[arm]}, {p['clip'].name}", flush=True)
    same = len({json.dumps(v, sort_keys=True) for v in noise.values()}) == 1 if noise else False
    prompts = {v["prompt_sha256"] for v in doc.values()}
    doc["_check"] = {"equal_noise": same, "equal_prompt": len(prompts) == 1, "arms": list(noise),
                     "export": " ".join(EXPORT), "written": now_pst()}
    (OUT / "clips.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"POST1277 export: {len(noise)} arm(s) {list(noise)}; equal start noise {same}; equal prompt {len(prompts) == 1}")


# ---- boxes ----
def frame120(arm):
    return decode_rgb(paths(arm)["clip"], [120])[120]


def inside(b):
    x0, y0, s = b
    return x0 % 16 == 0 and y0 % 16 == 0 and x0 >= 16 and y0 >= 16 and x0 + s <= W - 16 and y0 + s <= H - 16


def draw_check(arm, rgb, boxes, dst, title):
    m = 40
    im = Image.new("RGB", (W + m, H + m + 18), (20, 20, 20))
    im.paste(Image.fromarray(rgb), (m, m))
    d = ImageDraw.Draw(im)
    for x in range(0, W + 1, 96):
        d.line([(m + x, m - 6), (m + x, m + H)], fill=(90, 90, 90), width=1)
        d.text((m + x - 8, m - 20), str(x), fill=(220, 220, 220))
    for y in range(0, H + 1, 96):
        d.line([(m - 6, m + y), (m + W, m + y)], fill=(90, 90, 90), width=1)
        d.text((2, m + y - 5), str(y), fill=(220, 220, 220))
    for key, col in (("plants", (0, 255, 0)), ("wall", (255, 255, 0)), ("face", (255, 0, 0))):
        b = boxes.get(key)
        if b:
            x0, y0, s = b
            d.rectangle([m + x0, m + y0, m + x0 + s - 1, m + y0 + s - 1], outline=col, width=2)
            d.text((m + x0 + 3, m + y0 + 3), f"{key} {x0},{y0},{s}", fill=col)
    d.text((m, 4), title, fill=(255, 255, 255))
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)


def step_boxes():
    """Proposals on frame 120 of each arm's own export; the check pictures show box-notes.json once it names the arm."""
    assert not (OUT / "rows.json").exists(), "residuals exist: the boxes are frozen"
    notes = json.loads((NOTES / "box-notes.json").read_text()) if (NOTES / "box-notes.json").exists() else {}
    prop = {}
    for arm in rendered():
        rgb = frame120(arm)
        plants, pc, wall = P73.propose(rgb, rgb)
        mask = P73.foliage(rgb)[0]
        prop[arm] = {"plants": plants, "leaf_share_by_mask": round(pc[0], 3), "wall": wall}
        use = dict(prop[arm])
        if arm in notes:
            use = {k: notes[arm].get(k) for k in ("plants", "wall", "face")}
        share = None
        if use.get("plants"):
            x0, y0, s = use["plants"]
            share = round(float(mask[y0:y0 + s, x0:x0 + s].mean()), 3)
        draw_check(arm, rgb, use, OUT / f"boxcheck-{arm}.png",
                   f"{NAME[arm]}: frame 120 of its export; {'boxes of box-notes.json' if arm in notes else 'proposed boxes'}; "
                   f"leaf share of the plants box by the mask {share}")
        print(f"POST1277 boxes {arm}: proposed {prop[arm]}; drawn {use}; leaf share by the mask {share}", flush=True)
    (OUT / "boxes-proposed.json").write_text(json.dumps(prop, indent=1) + "\n")


def step_crop(arm, x0, y0, w, h, zoom):
    """A zoomed piece of frame 120 (the only frame looked at before the boxes are frozen) with the 16-pixel grid."""
    x0, y0, w, h, zoom = (int(v) for v in (x0, y0, w, h, zoom))
    rgb = frame120(arm)[y0:y0 + h, x0:x0 + w]
    im = Image.fromarray(rgb).resize((w * zoom, h * zoom), Image.LANCZOS)
    m = 40
    can = Image.new("RGB", (w * zoom + m, h * zoom + m), (20, 20, 20))
    can.paste(im, (m, m))
    d = ImageDraw.Draw(can)
    for x in range((-x0) % 16, w + 1, 16):
        big = (x0 + x) % 64 == 0
        d.line([(m + x * zoom, m - 4), (m + x * zoom, m + h * zoom)], fill=(255, 255, 255) if big else (120, 120, 120), width=1)
        if big:
            d.text((m + x * zoom - 8, m - 18), str(x0 + x), fill=(230, 230, 230))
    for y in range((-y0) % 16, h + 1, 16):
        big = (y0 + y) % 64 == 0
        d.line([(m - 4, m + y * zoom), (m + w * zoom, m + y * zoom)], fill=(255, 255, 255) if big else (120, 120, 120), width=1)
        if big:
            d.text((2, m + y * zoom - 5), str(y0 + y), fill=(230, 230, 230))
    dst = OUT / "boxcheck" / f"zoom-{arm}-{x0}-{y0}-{w}x{h}.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    can.save(dst)
    print(f"POST1277 crop {dst}")


def step_freeze():
    dst = OUT / "BOXES-STILL.json"
    assert not dst.exists(), "BOXES-STILL.json is already written and is not changed"
    assert not (OUT / "rows.json").exists()
    notes = json.loads((NOTES / "box-notes.json").read_text())
    prop = json.loads((OUT / "boxes-proposed.json").read_text())
    arms = {}
    for arm in rendered():
        n = notes[arm]
        for k, s in (("plants", S), ("wall", S), ("face", FACE)):
            b = n.get(k)
            assert b is None or (len(b) == 3 and b[2] == s and inside(b)), (arm, k, b)
        arms[arm] = {"plants": n.get("plants"), "wall": n.get("wall"), "face": n.get("face"),
                     "proposed": prop.get(arm), "moved_by_eye": {k: n.get(k) != (prop.get(arm) or {}).get(k) for k in ("plants", "wall")},
                     "note": n["note"], "check_picture": f"boxcheck-{arm}.png",
                     "check_picture_sha256": sha_file(OUT / f"boxcheck-{arm}.png")}
    doc = {"written": now_pst(), "rule": "RULE-STILL.txt", "rule_sha256": sha_file(RULE),
           "placed_on": "frame 120 of each arm's own export; no other frame was looked at before this file",
           "who": notes.get("who"), "arms": arms}
    dst.write_text(json.dumps(doc, indent=1) + "\n")
    h = sha_file(dst)
    (OUT / "BOXES-STILL.sha256").write_text(f"{h}  BOXES-STILL.json\n")
    print(f"POST1277 freeze BOXES-STILL.json sha256 {h}")


# ---- measure ----
def measure_box(Lb, lo, hi):
    """RULE-STILL.txt 5 on the luma crops Lb[frame] of one box, pairs over frames lo..hi. No pair is left out."""
    d = Lb[lo + 1:hi + 1] - Lb[lo:hi]  # d[i]: t = lo+1+i, t = lo+1..hi
    r = Lb[lo + 1:hi] - (Lb[lo:hi - 1] + Lb[lo + 2:hi + 1]) / 2.0  # r[i]: t = lo+1+i, t = lo+1..hi-1
    change = [float(np.abs(x).mean()) for x in d]
    b1 = [P73.mabs(x) for x in d]
    b2 = [P73.mabs(x) for x in r]
    g = []
    for t in range(lo + 1, hi):
        gy, gx = np.gradient(Lb[t])
        g.append(float((np.abs(gx) + np.abs(gy)).mean() / 2.0))
    B1, B2, B1c, G = float(np.mean(b1)), float(np.mean(b2)), float(np.mean(b1[:len(b2)])), float(np.mean(g))
    return {"change": float(np.mean(change)), "B1": B1, "B2": B2, "rho": B2 / B1c if B1c > 0 else None, "G": G,
            "F": B2 / G if G > 0 else None, "pairs": len(d), "centres": len(r), "B2_series": [round(x, 4) for x in b2],
            "change_series": [round(x, 4) for x in change]}


def crops(y8, box):
    x0, y0, s = box
    return P73.lum(y8[:, y0:y0 + s, x0:x0 + s])


def within(p):
    return abs(p[0] - 1) <= 0.005 and abs(p[1]) <= 2.0 and abs(p[2]) <= 2.0


def settle(prev, cur, p):
    """RULE-STILL-AMEND-1.txt: four more single iterations of the 1/2-size fit from a result that has not ended."""
    c = ((P73.C[0] - 0.5) / 2, (P73.C[1] - 0.5) / 2)  # global_fit's centre and region at f = 2
    region = (8, 8, W // 2 - 16, H // 2 - 16)
    half = 0.5 * float(np.hypot(W, H))
    q = np.array([p[0], p[1] / 2, p[2] / 2])
    ok, steps = within(p), []
    for _ in range(4):
        q1, _ = P73.fit(prev[2], cur[2], c, region, list(q), iters=1, prior=0.0)
        steps.append(max(abs(q1[0] - q[0]) * half, 2 * float(np.hypot(q1[1] - q[1], q1[2] - q[2]))))
        q = q1
        ok = ok and steps[-1] < 0.25 and within((q[0], q[1] * 2, q[2] * 2))
    return bool(ok), float(max(steps))


def camera(y8):
    """RULE-STILL.txt 3 with RULE-STILL-AMEND-1.txt: the whole-frame fit of nine frames against frame 24."""
    def pyr(t):
        lb = cv2.GaussianBlur(P73.lum(y8[t]), (0, 0), 1.5)
        return {2: P73.level(lb, 2), 4: P73.level(lb, 4)}
    ref = pyr(FIRST)
    fits = []
    for t in CAM_FRAMES:
        cur = pyr(t)
        p, ok, res = P73.global_fit(ref, cur)
        f = {"frame": t, "q": float(p[0]), "ex": float(p[1]), "ey": float(p[2]), "ended": bool(ok), "residual": res,
             "settled": None, "largest_later_step": None}
        if not ok:
            f["settled"], f["largest_later_step"] = settle(ref, cur, p)
        fits.append(f)
    written = all(f["ended"] and within((f["q"], f["ex"], f["ey"])) for f in fits)
    amended = all((f["ended"] or f["settled"]) and within((f["q"], f["ex"], f["ey"])) for f in fits)
    p, ok, res = P73.global_fit(pyr(0), ref)
    info = {"frame_24_against_0": {"q": float(p[0]), "ex": float(p[1]), "ey": float(p[2]), "ended": bool(ok)}}
    zq, zs, bad, prev = 0.0, 0.0, 0, pyr(0)
    for t in range(1, len(y8)):
        cur = pyr(t)
        p, ok, _ = P73.global_fit(prev, cur)
        bad += 0 if ok else 1
        zq, zs = max(zq, abs(float(p[0]) - 1)), max(zs, float(np.hypot(p[1], p[2])))
        prev = cur
    info["frame_to_frame"] = {"largest_zoom_step": zq, "largest_shift": zs, "fits_not_ended": bad, "pairs": len(y8) - 1}
    return {"verdict": "camera still" if amended else "camera moved",
            "verdict_as_first_written": "camera still" if written else "camera moved", "fits": fits, "info": info}


def make_null(arm):
    """Frame 120 of the arm's own export, repeated for 25 frames and exported again with the same line."""
    p = paths(arm)
    sel = ffraw(["-i", str(p["clip"]), "-vf", "select='eq(n,120)'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    assert len(sel) == W * H * 3 // 2, len(sel)
    p["null"].parent.mkdir(parents=True, exist_ok=True)
    tmp = p["null"].with_name("." + p["null"].name)
    run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-an"]
        + EXPORT + ["-threads", "4", "-f", "mp4", str(tmp)], input=sel * NULL_N)
    os.replace(tmp, p["null"])
    return decode_all(p["null"])[:, :H]


def label(text, w, h=14):
    im = Image.new("RGB", (w, h), (0, 0, 0))
    ImageDraw.Draw(im).text((2, 1), text, fill=(255, 255, 255))
    return im


def grid(rows, dst, title, cell=S):
    """rows: [(row label, [tile or None, ...])]; tiles are cell x cell pictures."""
    ncol = max(len(r[1]) for r in rows)
    lw = 250
    im = Image.new("RGB", (lw + ncol * (cell + 4), 18 + len(rows) * (cell + 4)), (30, 30, 30))
    d = ImageDraw.Draw(im)
    d.text((4, 3), title, fill=(255, 255, 255))
    for i, (lab, tiles) in enumerate(rows):
        y = 18 + i * (cell + 4)
        for k, line in enumerate(lab.split("\n")):
            d.text((4, y + 4 + 13 * k), line, fill=(230, 230, 230))
        for j, t in enumerate(tiles):
            if t is not None:
                im.paste(t, (lw + j * (cell + 4), y))
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)


def cut(a, box, up=1):
    x0, y0, s = box
    t = P73.tile(np.ascontiguousarray(a[y0:y0 + s, x0:x0 + s]))
    return t.resize((s * up, s * up), Image.NEAREST) if up != 1 else t


def step_measure():
    bx = OUT / "BOXES-STILL.json"
    assert sha_file(bx) == (OUT / "BOXES-STILL.sha256").read_text().split()[0], "BOXES-STILL.json was changed"
    boxes = json.loads(bx.read_text())["arms"]
    rows = {}
    for arm in rendered():
        p, b = paths(arm), boxes[arm]
        y8 = decode_all(p["clip"])[:, :H]
        assert len(y8) == NF, len(y8)
        row = {"name": NAME[arm], "boxes": {k: b.get(k) for k in ("plants", "wall", "face")}, "camera": camera(y8)}
        null8 = make_null(arm)
        assert len(null8) == NULL_N, len(null8)
        for key in ("plants", "wall"):
            if not b.get(key):
                row[key] = None
                continue
            m = measure_box(crops(y8, b[key]), FIRST, LAST)
            n = measure_box(crops(null8, b[key]), 0, NULL_N - 1)
            m["null"] = {k: n[k] for k in ("change", "B1", "B2", "G", "pairs", "centres")}
            m["N"] = m["B2"] / max(n["B2"], FLOOR)
            row[key] = m
        det = {}
        for key in ("plants", "face"):
            if b.get(key):
                det[key] = {str(f): dict(zip(("hair", "edge"), P73.bands_rms(P73.lum(y8[f]), b[key]))) for f in SHEET_FRAMES}
        row["detail"] = det
        # sheets: the colour crops from the export, the differences from its luma, and the page's difference video itself
        rgb = decode_rgb(p["clip"], sorted(set(SHEET_FRAMES)))
        dy = decode_all(p["diff"])[:, :H]
        o, cc = P73.diff_index(dy, y8)
        row["difference_video"] = {"index_offset": o, "correlation_with_luma_difference": cc, "frames": len(dy)}
        drgb = decode_rgb(p["diff"], sorted({max(f, 1) + o for f in SHEET_FRAMES}))

        def first(f, box):
            f = max(f, 1)
            return cut(P73.x8(P73.lum(y8[f]) - P73.lum(y8[f - 1])), box)

        def second(src, f, box):
            f = min(max(f, 1), len(src) - 2)
            return cut(P73.x8(P73.lum(src[f]) - (P73.lum(src[f - 1]) + P73.lum(src[f + 1])) / 2.0), box)

        heads = "   ".join(f"frame {f}" + (" (differences: frame 1)" if f == 0 else "") for f in SHEET_FRAMES)
        sh = []
        for key in ("plants", "wall"):
            if not b.get(key):
                continue
            sh.append((f"{key} box {b[key]}\ncolour", [cut(rgb[f], b[key]) for f in SHEET_FRAMES]))
            sh.append((f"{key}: first difference x8\n|L(t) - L(t-1)|", [first(f, b[key]) for f in SHEET_FRAMES]))
            sh.append((f"{key}: second difference x8\n|L(t) - (L(t-1)+L(t+1))/2|", [second(y8, f, b[key]) for f in SHEET_FRAMES]))
            sh.append((f"{key}: the page's difference\nvideo, same frames", [cut(drgb[max(f, 1) + o], b[key]) for f in SHEET_FRAMES]))
        sh.append(("null (frame 120 repeated,\nsame export): second\ndifference x8 at its frame 12;\nplants box, then wall box",
                   [second(null8, 12, b[k]) if b.get(k) else None for k in ("plants", "wall")]))
        grid(sh, OUT / "sheets" / f"sheet-{arm}.png", f"{NAME[arm]} | columns: {heads}")
        st = []
        if b.get("plants"):
            st.append(("plants: second difference x8\nframes 30, 60, 90, 120", [second(y8, f, b["plants"]) for f in STRIP_FRAMES[:4]]))
            st.append(("plants: second difference x8\nframes 150, 180, 210, 240", [second(y8, f, b["plants"]) for f in STRIP_FRAMES[4:]]))
        if b.get("face"):
            st.append((f"face box {b['face']} x3\nframes 0, 8, 24, 120", [cut(rgb[f], b["face"], 3) for f in SHEET_FRAMES]))
        grid(st, OUT / "sheets" / f"strip-{arm}.png", f"{NAME[arm]} | strip of the plants second difference, and the face")
        rows[arm] = row
        print(f"POST1277 measure {arm}: {row['camera']['verdict']}; boxes {row['boxes']}; difference video offset {o} "
              f"(corr {cc:.3f}); sheets written", flush=True)
        del y8, dy
    # each arm beside base H3 full: the plants and the face crop at the four frames
    det = []
    for arm in rendered():
        b = boxes[arm]
        rgb = decode_rgb(paths(arm)["clip"], sorted(set(SHEET_FRAMES)))
        det.append((f"{NAME[arm]}\nplants {b.get('plants')} at frames\n0, 8, 24, 120; then the face\n{b.get('face')} x3",
                    ([cut(rgb[f], b["plants"]) for f in SHEET_FRAMES] if b.get("plants") else [None] * 4)
                    + ([cut(rgb[f], b["face"], 3) for f in SHEET_FRAMES] if b.get("face") else [])))
    grid(det, OUT / "sheets" / "detail-crops.png", "Plants and face crops, native size (face x3), frames 0, 8, 24, 120; base H3 full first")
    doc = {"written": now_pst(), "rule_sha256": sha_file(RULE), "amend_sha256": sha_file(AMEND), "boxes_sha256": sha_file(bx), "arms": rows}
    (OUT / "rows.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"POST1277 measure: rows.json written for {list(rows)} (no flicker figure printed: the look comes first)")


# ---- table ----
def fm(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def verdicts(rows, look, equal_noise):
    """RULE-STILL.txt 8. look: {arm: {"leaves": speckle|none|unclear, "against_base": more|alike|less|unclear}}."""
    l1, l2, why = {}, {}, {}
    for arm, r in rows.items():
        m = r.get("plants")
        if r["camera"]["verdict"] != "camera still":
            l1[arm] = "camera moved"
        elif not m:
            l1[arm] = "no plants box"
        else:
            sp = (look.get(arm) or {}).get("leaves", "unclear")
            if m["N"] >= 2.0 and (m["rho"] or 0) >= 0.6 and sp == "speckle":
                l1[arm] = "flickers"
            elif m["N"] <= 1.3 and sp == "none":
                l1[arm] = "does not"
            else:
                l1[arm] = "undecided"
    base = rows.get(BASE)
    for arm, r in rows.items():
        if arm == BASE:
            continue
        if base is None:
            l2[arm], why[arm] = "no verdict", "base H3 full was not rendered"
            continue
        if l1[arm] in ("camera moved", "no plants box") or l1[BASE] in ("camera moved", "no plants box"):
            l2[arm], why[arm] = "no verdict", f"{NAME[arm]}: {l1[arm]}; base H3 full: {l1[BASE]}"
            continue
        if not equal_noise:
            l2[arm], why[arm] = "no verdict", "the start noise of the arms is not equal"
            continue
        rB = r["plants"]["B2"] / base["plants"]["B2"]
        rF = r["plants"]["F"] / base["plants"]["F"]
        lk = (look.get(arm) or {}).get("against_base", "unclear")
        lo = 1 / 1.2
        if rB > 1.5 and rF > 1.5 and lk == "more":
            v = "flickers more than base H3 full"
        elif rB <= 1.2 and rF <= 1.2 and ((rB < lo and rF < lo and lk == "less") or (rB >= lo and rF >= lo and lk == "alike")
                                         or ((rB < lo) != (rF < lo) and lk in ("less", "alike"))):
            v = "not more than base H3 full"
        elif l1[arm] == "does not" and l1[BASE] == "does not":
            v = "not more than base H3 full"
        else:
            v = "undecided"
        l2[arm], why[arm] = v, f"rB {rB:.2f}, rF {rF:.2f}, look: {lk}; line (1): {l1[arm]} against base H3 full {l1[BASE]}"
        r["rB"], r["rF"] = rB, rF
    return l1, l2, why


def step_table():
    doc = json.loads((OUT / "rows.json").read_text())
    rows = doc["arms"]
    clips = json.loads((OUT / "clips.json").read_text())
    look = json.loads((NOTES / "look.json").read_text())
    l1, l2, why = verdicts(rows, look["arms"], clips["_check"]["equal_noise"])
    T = []
    T.append("TABLE-STILL: the alley scene with a still camera at full steps (task 1277)")
    T.append(f"written {now_pst()}; rule RULE-STILL.txt sha256 {doc['rule_sha256']}; boxes BOXES-STILL.json sha256 {doc['boxes_sha256']}")
    T.append("Clips: text only, seed 6, 10 s, 1344x768, 24 fps, 50 steps, one clip per arm, rendered on blx04 at ltx-rt head "
             f"{HEAD[:12]}.")
    T.append(f"Measured on the export ({' '.join(EXPORT)}), luma in grey levels 0..255, boxes fixed for all frames, no motion fit.")
    T.append("")
    T.append("ARMS")
    for arm, r in rows.items():
        c = clips[arm]
        T.append(f"  {NAME[arm]:38s} job {c['job']}, rendered {c['rendered']}, start noise {c['noise_sha256'].get('video')}; "
                 f"{r['camera']['verdict']}; plants {r['boxes']['plants']}, wall {r['boxes']['wall']}, face {r['boxes']['face']}")
    for cell, txt in NOT_RENDERED.items():
        T.append(f"  {txt}")
    T.append(f"  start noise equal across the rendered arms: {'yes' if clips['_check']['equal_noise'] else 'NO'} "
             "(noise_sha256 of each job's record)")
    for key, head in (("plants", "PLANTS BOX"), ("wall", "WALL BOX")):
        T.append("")
        T.append(f"{head} (pairs over frames 24..242: 218 pairs, 217 centres)")
        T.append(f"  {'arm':38s} {'change':>7s} {'B1':>6s} {'B2':>6s} {'rho':>5s} {'G':>6s} {'F':>6s} {'null B2':>8s} {'N':>6s}"
                 + (f" {'rB':>5s} {'rF':>5s}" if key == "plants" else ""))
        for arm, r in rows.items():
            m = r.get(key)
            if not m:
                T.append(f"  {NAME[arm]:38s} no {key} box")
                continue
            T.append(f"  {NAME[arm]:38s} {fm(m['change']):>7s} {fm(m['B1']):>6s} {fm(m['B2']):>6s} {fm(m['rho']):>5s} {fm(m['G']):>6s} "
                     f"{fm(m['F'], 3):>6s} {fm(m['null']['B2'], 3):>8s} {fm(m['N']):>6s}"
                     + (f" {fm(r.get('rB')):>5s} {fm(r.get('rF')):>5s}" if key == "plants" else ""))
    T.append("  change: mean |L(t) - L(t-1)|, the still-pixel change per frame. B1, B2: first and second difference with the mean")
    T.append(f"  step removed. rho = B2/B1 (frame noise gives 0.87). G: texture. F = B2/G. N = B2 / max(null B2, {FLOOR}).")
    T.append("  rB, rF: the arm's plants B2 and F over base H3 full's. null: frame 120 repeated 25 frames, same export.")
    T.append("")
    T.append("CAMERA CHECK (whole-frame fit of frames 48..242 against frame 24; still: |zoom - 1| <= 0.005, |shift| <= 2 px each way;")
    T.append(f"  'ended or settled' by RULE-STILL-AMEND-1.txt, sha256 {sha_file(AMEND)})")
    for arm, r in rows.items():
        f = r["camera"]["fits"]
        i = r["camera"]["info"]
        T.append(f"  {NAME[arm]:38s} {r['camera']['verdict']}: largest |zoom - 1| {max(abs(x['q'] - 1) for x in f):.4f}, "
                 f"largest |ex| {max(abs(x['ex']) for x in f):.2f}, largest |ey| {max(abs(x['ey']) for x in f):.2f} px; "
                 f"fits ended {sum(x['ended'] for x in f)}/9, ended or settled {sum(bool(x['ended'] or x['settled']) for x in f)}/9; "
                 f"by the rule as first written: {r['camera']['verdict_as_first_written']}")
        a, b = i["frame_24_against_0"], i["frame_to_frame"]
        T.append(f"  {'':38s} information: frame 24 against 0: zoom {a['q']:.4f}, shift {a['ex']:.2f}, {a['ey']:.2f} px; frame to frame: "
                 f"largest zoom step {b['largest_zoom_step']:.4f}, largest shift {b['largest_shift']:.2f} px")
    if any(r["camera"]["verdict"] != r["camera"]["verdict_as_first_written"] for r in rows.values()):
        T.append("  NOTE: for an arm above the camera verdict by RULE-STILL-AMEND-1.txt differs from the one by the rule as first")
        T.append("  written: a fit did not reach its 0.002-pixel step in 30 iterations but stayed put within 0.25 pixels. The lines")
        T.append("  below use the amended verdict.")
    T.append("")
    T.append("DETAIL ROWS (information, no line on them): hair band / edge band in grey levels rms, frames 0, 8, 24, 120")
    for key in ("plants", "face"):
        for arm, r in rows.items():
            d = r["detail"].get(key)
            T.append(f"  {key:6s} {NAME[arm]:38s} " + ("no box" if not d else
                     "   ".join(f"{fm(d[str(f)]['hair'])} / {fm(d[str(f)]['edge'])}" for f in SHEET_FRAMES)))
    T.append("")
    T.append(f"LOOK (by an AI, the task's worker, on the sheets; no person looked). {look.get('when', '')}")
    for arm in rows:
        k = look["arms"].get(arm) or {}
        T.append(f"  {NAME[arm]:38s} leaves in the second-difference crops: {k.get('leaves', 'unclear')}"
                 + (f"; against base H3 full: {k.get('against_base', 'unclear')}" if arm != BASE else "") + f". {k.get('note', '')}")
    T.append("")
    T.append("VERDICTS (RULE-STILL.txt 8)")
    for arm in rows:
        T.append(f"  line (1) {NAME[arm]:38s} {l1[arm]}")
    for arm in rows:
        if arm != BASE:
            T.append(f"  line (2) {NAME[arm]:38s} {l2[arm]} ({why[arm]})")
    for cell, txt in NOT_RENDERED.items():
        T.append(f"  line (2) Sulphur 3: no verdict, not rendered")
    T.append("")
    T.append("LIMITS: one seed, one prompt, one clip per arm; the boxes sit on each arm's own leaves and walls; the null floor")
    T.append("and the camera bounds were set without calibration footage; the look is an AI's read of pictures.")
    (OUT / "TABLE-STILL.txt").write_text("\n".join(T) + "\n")
    out = {"line1": l1, "line2": l2, "why": why, "written": now_pst(), "table_sha256": sha_file(OUT / "TABLE-STILL.txt")}
    (OUT / "verdicts.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(T[:70]))


# ---- page ----
def step_page():
    clips = json.loads((OUT / "clips.json").read_text())
    e = html.escape
    out = ["<!doctype html><meta charset=utf-8><title>Alley, still camera, full steps: do the plants flicker? (task 1277)</title>",
           "<style>body{font:14px sans-serif;background:#111;color:#ddd;margin:16px}video{width:640px;display:block;margin:2px 0}"
           ".c{display:inline-block;vertical-align:top;width:650px;margin:0 10px 24px 0}small{color:#aaa}h2{margin-top:28px}"
           "pre{font:12px monospace;background:#1b1b1b;padding:8px;overflow-x:auto}img{max-width:100%}a{color:#8cf}</style>",
           "<h1>Alley with a still camera at full steps: do the plants flicker more in the finetunes than in base H3 full?</h1>",
           "<p>Text only, seed 6, 10 s, 1344x768, 24 fps, 50 steps, the same start noise in every arm. Each clip has its difference "
           "video directly below it: each frame minus the one before, absolute value per colour channel, x8. Every clip is encoded "
           f"the same way from lossless frames: <code>{e(' '.join(EXPORT))}</code>, 24 fps, no sharpen; the difference videos are "
           "made from those files with the same line.</p>",
           f"<p><small>Prompt: {e(json.loads((DATA / 'cases.json').read_text())['still']['video_prompt']) if (DATA / 'cases.json').exists() else ''}</small></p>"]
    for arm in [a[0] for a in ARMS if a[0] in clips]:
        c = clips[arm]
        sw = "; ".join(f"{k}={v}" for k, v in sorted({**(c.get("load_env") or {}), **(c.get("arm_env") or {})}.items()))
        out.append(
            f"<div class=c><b>{e(c['name'])}</b><br>"
            f"<small>rendered {e(c['rendered'])} on {BOX}, ltx-rt head {HEAD[:12]}, broker job {e(str(c['job']))}</small>"
            f"<video controls loop muted preload=metadata src='clips/{Path(c['clip']).name}'></video>"
            f"<small>difference video (frame minus the one before, x8) of the clip above</small>"
            f"<video controls loop muted preload=metadata src='clips/{Path(c['diff']).name}'></video>"
            f"<small>50 steps ({c.get('forwards')} forwards), video shift {c.get('video_shift')}, audio shift {c.get('audio_shift')}; "
            f"start noise {e(str(c['noise_sha256'].get('video')))}<br>switches of this job, from its record: {e(sw)}</small></div>")
    for txt in NOT_RENDERED.values():
        out.append(f"<p><b>{e(txt)}</b></p>")
    out.append("<p><small>Model cards: none of the cards gives a full-steps recipe (task 1268), so every arm runs 50 steps with our "
               "full-steps settings; that differs from the ErosMax and Mystic cards, whose workflows are low-step.</small></p>")
    t = OUT / "TABLE-STILL.txt"
    if t.exists():
        out.append(f"<h2>Table (<a href='TABLE-STILL.txt'>TABLE-STILL.txt</a>), by <a href='RULE-STILL.txt'>RULE-STILL.txt</a> and "
                   f"<a href='RULE-STILL-AMEND-1.txt'>RULE-STILL-AMEND-1.txt</a></h2>"
                   f"<pre>{e(t.read_text())}</pre>")
    out.append("<h2>Sheets the look was made on</h2>")
    for name in ["detail-crops.png"] + [f"{k}-{a[0]}.png" for a in ARMS for k in ("sheet", "strip")]:
        if (OUT / "sheets" / name).exists():
            out.append(f"<p><small>{name}</small><br><img src='sheets/{name}'></p>")
    out.append("<h2>Boxes (frozen in <a href='BOXES-STILL.json'>BOXES-STILL.json</a> before any residual)</h2>")
    for a in ARMS:
        if (OUT / f"boxcheck-{a[0]}.png").exists():
            out.append(f"<p><small>boxcheck-{a[0]}.png</small><br><img src='boxcheck-{a[0]}.png'></p>")
    tmp = OUT / ".index.html"
    tmp.write_text("\n".join(out) + "\n")
    os.replace(tmp, OUT / "index.html")
    print(f"POST1277 page {OUT / 'index.html'}")


# ---- self-test on made-up frames (no clip of any model is opened) ----
def step_selftest():
    root = Path(os.environ["POST1277_SELFTEST_DIR"])
    assert "selftest" in str(root) and str(DATA).startswith(str(root)) and str(OUT).startswith(str(root)) and str(NOTES).startswith(str(root))
    rng = np.random.default_rng(1)
    # measure_box: a fixed picture plus frame noise of sigma 2 gives rho 0.87 and change 2*2/sqrt(pi)
    pic = rng.normal(120, 20, (S, S)).astype(np.float32)
    Lb = pic[None] + rng.normal(0, 2.0, (60, S, S)).astype(np.float32)
    m = measure_box(Lb, 10, 59)
    assert abs(m["rho"] - 0.866) < 0.01 and abs(m["change"] - 4 / np.sqrt(np.pi)) < 0.03 and m["pairs"] == 49 and m["centres"] == 48, m
    z = measure_box(np.repeat(pic[None], 25, 0), 0, 24)
    assert z["B2"] == 0 and z["pairs"] == 24 and z["centres"] == 23
    # the whole route: a wall, a leafy patch that flickers by arm, a face-like blob
    yy, xx = np.mgrid[0:H, 0:W]
    for i, (arm, lab, _, _) in enumerate(ARMS[:2]):
        d = DATA / "out" / lab
        d.mkdir(parents=True, exist_ok=True)
        y0 = (200 + 10 * np.sin(xx / 90.0)).astype(np.float32)
        u0, v0 = np.full((H // 2, W // 2), 128, np.float32), np.full((H // 2, W // 2), 128, np.float32)
        tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.0) * 120
        leaf = (xx > 200) & (xx < 600) & (yy > 300) & (yy < 650)
        y0[leaf] = 90 + tex[leaf]
        u0[leaf[::2, ::2]], v0[leaf[::2, ::2]] = 100, 100
        with open(d / f"{arm}-{PLAN}.yuv", "wb") as f:
            for t in range(NF):
                y = y0.copy()
                y[leaf] += rng.normal(0, 2.0 + 4.0 * i, int(leaf.sum()))
                f.write(np.clip(y, 16, 235).astype(np.uint8).tobytes() + u0.astype(np.uint8).tobytes() + v0.astype(np.uint8).tobytes())
        rec = {"job": 900 + i, "label": lab, "token": PLAN, "seed": 6, "frames": NF, "num_inference_steps": 50, "forwards": 49,
               "raw": {"shape": [NF, H * 3 // 2, W], "dtype": "uint8"}, "crc32": crc_file(d / f"{arm}-{PLAN}.yuv"),
               "noise_sha256": [{"video": "selftest", "audio": "selftest"}], "prompt_sha256": "selftest", "sampling_rate": 32000,
               "load_env": {"A": "1"}, "arm_env": {"B": "0"}, "video_shift": 12.0, "audio_shift": 3.0}
        (d / f"{arm}-{PLAN}.json").write_text(json.dumps(rec))
        np.save(d / f"{arm}-{PLAN}.aud.npy", np.zeros((2, 32000), np.float32))
    step_export()
    step_boxes()
    prop = json.loads((OUT / "boxes-proposed.json").read_text())
    step_crop("h3", 192, 288, 256, 192, 3)
    notes = {"who": "selftest"}
    for arm in rendered():
        notes[arm] = {"plants": prop[arm]["plants"], "wall": prop[arm]["wall"] or [848, 96, S], "face": [640, 320, FACE], "note": "selftest"}
    NOTES.mkdir(parents=True, exist_ok=True)
    (NOTES / "box-notes.json").write_text(json.dumps(notes))
    step_boxes()
    step_freeze()
    step_measure()
    (NOTES / "look.json").write_text(json.dumps({"when": "selftest", "arms": {"h3": {"leaves": "speckle", "note": "made up"},
                                                 "v1n": {"leaves": "speckle", "against_base": "more", "note": "made up"}}}))
    step_table()
    step_page()
    v = json.loads((OUT / "verdicts.json").read_text())
    r = json.loads((OUT / "rows.json").read_text())["arms"]
    print("SELFTEST", json.dumps(v["line1"]), json.dumps(v["line2"]),
          {a: {k: round(r[a]["plants"][k], 3) for k in ("change", "B1", "B2", "rho", "N")} for a in r},
          {a: (r[a]["camera"]["verdict"], r[a]["camera"]["verdict_as_first_written"],
               [(f["frame"], f["ended"], f["settled"], f["largest_later_step"]) for f in r[a]["camera"]["fits"] if not f["ended"]][:3]) for a in r})


if __name__ == "__main__":
    step = sys.argv[1]
    t0 = time.time()
    {"export": step_export, "boxes": step_boxes, "freeze": step_freeze, "measure": step_measure, "table": step_table,
     "page": step_page, "selftest": step_selftest, "crop": lambda: step_crop(*sys.argv[2:8])}[step]()
