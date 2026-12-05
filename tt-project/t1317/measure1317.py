#!/usr/bin/env python3
"""Task 1317: exports, the check of B, rows, crops, table and page of the head-dip job, by RULE-DIP.txt. CPU only.

  measure1317.py export [keys]   the stream export of each rendered view (x264 veryfast, crf 17, mbtree=0, no sharpen)
  measure1317.py rows [keys]     rows/<key>.json: head shift (export and lossless frames), texture, brightness, flicker
  measure1317.py check           check.json: B's final latent against the small pass's, crc32 and noise against task 1280
  measure1317.py look            2x crops (start picture | C | arm), sheets, head strips, head videos
  measure1317.py table           TABLE-DIP.txt with the reading by the rule
  measure1317.py page            index.html

Every step skips what is already there, so a cut run goes on where it stopped. Figures and lines are task 1280's
(k8p3.py), fixed in RULE-DIP.txt before a clip existed. Run through harness/bin/fasth3-cpu.
"""
import hashlib
import html
import json
import math
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1260"))
import measure1260 as m  # noqa: E402  the shift, bands and picture helpers of the earlier tasks

O = Path(os.environ.get("T1317_O") or "/home/smarton/fasth3/data/t1317/out/v1t")
X = Path(os.environ.get("T1317_X") or "/home/smarton/fasth3/private/head-dip")
PIC = Path("/home/smarton/fasth3/data/t1317/frames/ex4-first.png")
REF = Path("/home/smarton/fasth3/data/t1280/out/v1te")  # task 1280's clips (tree 51a4e808fa4c), read only
COMMIT, JOB = "f08d45a1ebf1", os.environ.get("T1317_JOB", "723")
W, H, FPS = 1344, 768, 24
SW, SH = 896, 512
ENC = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p "
       "-x264-params mbtree=0:colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24").split()
HEAD = (240, 328, 224, 208)
FUR = (256, 464, 176, 176)
TF = (6, 12, 24)  # the texture line's frames
XF = (0, 8, 120)  # reported too
BF = (0, 6, 8, 12, 24, 120)
SF = list(range(1, 13)) + [24]
NOISE = {42: ("8373e3a614", "349daab088"), 44: ("3cf73970d8", "2661cf4b2d")}  # task 1280's draws: video, audio
CRC1280 = {"2e-s42": "12483502", "2p-s44": "4df03d40", "2e-s44": "ef60c06a", "2p-s42": "d68a2497"}
# key, the rule's name, arm token, seed, kind (main | small | u | ref), control of its lines, what
VIEWS = [
    ("C42", "C", "2e", 42, "main", None, "8 small Euler + learned upscaler + 3 full (the control)"),
    ("A42", "A", "2b", 42, "main", "C42", "C with the bicubic upscaler [cell two-pass-euler-bicubic-s42]"),
    ("B42", "B", "se", 42, "small", "C42", "one pass of 8 Euler forwards at 896x512 [cell small-pass-euler-s42]"),
    ("U42", "U", "2e", 42, "u", "C42", "C's small pass through the learned upscaler, decoded before any refine forward"),
    ("A44", "A", "2b", 44, "main", "R44", "seed 44: 8 small Euler + bicubic + 3 full"),
    ("B44", "B", "se", 44, "small", "R44", "seed 44: one pass of 8 Euler forwards at 896x512"),
    ("BL44", "B-LCM", "sl", 44, "small", "CL44", "seed 44: one pass of 8 LCM forwards at 896x512"),
    ("CL44", "C-LCM", "2p", 44, "main", None, "seed 44: 8 small LCM + learned + 3 full (as served)"),
    ("UL44", "U-LCM", "2p", 44, "u", "CL44", "seed 44: the as-served clip's small pass through the upscaler, no refine"),
    ("AL44", "A-LCM", "2q", 44, "main", "CL44", "seed 44: 8 small LCM + bicubic + 3 full"),
    ("R42", "1280 C", "2e", 42, "ref", None, "task 1280's clip (tree 51a4e808fa4c): 8+3 Euler learned, seed 42"),
    ("R44", "1280 C", "2e", 44, "ref", None, "task 1280's clip (tree 51a4e808fa4c): 8+3 Euler learned, seed 44"),
    ("RL44", "1280 C-LCM", "2p", 44, "ref", None, "task 1280's clip (tree 51a4e808fa4c): 8+3 LCM learned, seed 44"),
]


class View:
    def __init__(self, key, rule, arm, seed, kind, control, what):
        self.key, self.rule, self.arm, self.seed, self.kind, self.control, self.what = key, rule, arm, seed, kind, control, what
        root, label = (REF, "v1te") if kind == "ref" else (O, "v1t")
        self.name = f"{label}-ex4s-10-f8-{arm}-s{seed}"
        self.rec = root / f"{self.name}.json"
        self.yuv = root / (self.name + (".u.yuv" if kind == "u" else ".yuv"))
        self.aud = root / f"{self.name}.aud.npy"
        self.w, self.h = (SW, SH) if kind == "small" else (W, H)
        self.fsz = self.w * self.h * 3 // 2
        self.mp4 = X / "clips" / (("ref1280-" if kind == "ref" else "") + self.name + (".u" if kind == "u" else "") + ".mp4")
        self.rows = X / "rows" / f"{key}.json"

    def there(self):
        return self.rec.exists() and self.yuv.exists() and self.yuv.stat().st_size >= self.fsz and self.yuv.stat().st_size % self.fsz == 0

    def record(self):
        return json.load(open(self.rec))


ALL = [View(*v) for v in VIEWS]
BY = {v.key: v for v in ALL}


def picked(args):
    return [v for v in ALL if (not args or v.key in args) and v.there()]


class Frames:  # yuv420p frames of one view, native size; y() is at the measuring size (B resized to 1344x768, bicubic)
    def __init__(self, mm, v, src):
        self.mm, self.v, self.src = mm, v, src

    def __len__(self):
        return len(self.mm)

    def yn(self, t):
        return np.asarray(self.mm[t, :self.v.h], np.float32)

    def y(self, t):
        a = self.yn(t)
        if self.v.kind != "small":
            return a
        return np.asarray(Image.fromarray(a, "F").resize((W, H), Image.BICUBIC), np.float32)

    def rgb(self, t):  # BT.601 matrix, TV range (the export's tags); B resized to 1344x768
        w, h = self.v.w, self.v.h
        f = np.asarray(self.mm[t])
        y = f[:h].astype(np.float32) - 16.0
        u = np.repeat(np.repeat(f[h:h + h // 4].reshape(h // 2, w // 2).astype(np.float32) - 128.0, 2, 0), 2, 1)
        c = np.repeat(np.repeat(f[h + h // 4:].reshape(h // 2, w // 2).astype(np.float32) - 128.0, 2, 0), 2, 1)
        out = np.clip(np.stack([1.164 * y + 1.596 * c, 1.164 * y - 0.392 * u - 0.813 * c, 1.164 * y + 2.017 * u], -1) + 0.5, 0, 255).astype(np.uint8)
        if self.v.kind == "small":
            out = np.asarray(Image.fromarray(out).resize((W, H), Image.BICUBIC), np.uint8)
        return out


def lossless(v):
    return Frames(np.memmap(v.yuv, np.uint8, "r").reshape(-1, v.h * 3 // 2, v.w), v, "lossless frames")


def exported(v):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(v.mp4), "-map", "0:v:0", "-vf", f"scale=flags={m.ACC}",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return Frames(np.frombuffer(raw, np.uint8).reshape(-1, v.h * 3 // 2, v.w), v, "the export")


def do_export(args):
    (X / "clips").mkdir(parents=True, exist_ok=True)
    for v in picked(args):
        if v.mp4.exists() and v.mp4.stat().st_mtime >= v.yuv.stat().st_mtime:
            continue
        t0, tmp, wav = time.time(), v.mp4.with_suffix(".v.tmp.mp4"), v.mp4.with_suffix(".tmp.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{v.w}x{v.h}",
                        "-r", str(FPS), "-i", str(v.yuv), "-an", *ENC, str(tmp)], check=True)  # fmt: skip
        rate = int(v.record().get("sampling_rate") or 0)
        if v.kind != "u" and v.aud.exists() and rate > 0:  # the clip's own sound, as task 1280 muxed it
            a = np.load(v.aud).astype(np.float32)
            if a.ndim == 2 and a.shape[0] <= 8 and a.shape[0] < a.shape[1]:
                a = a.T
            a = a.reshape(a.shape[0], -1)
            with wave.open(str(wav), "wb") as f:
                f.setnchannels(a.shape[1]), f.setsampwidth(2), f.setframerate(rate)
                f.writeframes((np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
            out = v.mp4.with_suffix(".a.tmp.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                            "-c:a", "aac", "-b:a", "192k", str(out)], check=True)  # fmt: skip
            tmp.unlink(), wav.unlink()
            tmp = out
        tmp.replace(v.mp4)
        print(f"export {v.key} {v.mp4.name} {v.mp4.stat().st_size} bytes {time.time() - t0:.0f} s", flush=True)


def shifts(f):
    m.HEAD = HEAD
    a0 = m.win(f.y(0), HEAD)
    sh = {0: (0, 0)}
    for t in SF:
        sh[t] = m.shift(a0, f.y(t))
    mv = {t: math.hypot(*sh[t]) for t in sh}
    return {"shift": {str(t): list(sh[t]) for t in sh}, "D": max(0, max(sh[t][1] for t in range(1, 9))),
            "sink": max(0, max(sh[t][1] for t in range(1, 7))),
            "pulse": max(mv[t] for t in range(1, 7)) - min(mv[t] for t in range(7, 13))}  # fmt: skip


def flick(f, box):  # measure1260.flicker in full-range grey levels; B's windows at its own size
    x0, y0, s = box if f.v.kind != "small" else tuple(int(round(k * SW / W)) for k in box)
    w = m.luma(np.asarray(f.mm[24:, y0:y0 + s, x0:x0 + s]))
    d = w[1:] - w[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return float(np.abs(d).mean())


def pic():
    py, prgb = m.picture(PIC)
    return 0.859 * py + 16.0, prgb  # the picture as the job gets it, TV-range Y


def do_rows(args):
    (X / "rows").mkdir(parents=True, exist_ok=True)
    ptv, prgb = pic()
    ph, pe = m.bands(ptv)
    small = np.asarray(Image.fromarray(prgb).resize((SW, SH), Image.BICUBIC), np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    pmean = {"full": float(ptv.mean()), "small": float((0.859 * small + 16.0).mean())}
    for v in picked(args):
        if not v.mp4.exists() or (v.rows.exists() and v.rows.stat().st_mtime >= v.mp4.stat().st_mtime):
            continue
        t0, f = time.time(), exported(v)
        n = len(f)
        d = {"key": v.key, "rule": v.rule, "name": v.name, "kind": v.kind, "seed": v.seed, "what": v.what, "frames": n,
             "size": [v.w, v.h], "source": f.src, **shifts(f), "texture": {}}  # fmt: skip
        for t in sorted(TF + XF):
            hh, ee = m.bands(f.y(t))
            d["texture"][str(t)] = {"hair": float(m.win(hh, FUR).mean() / m.win(ph, FUR).mean()),
                                    "edge": float(m.win(ee, FUR).mean() / m.win(pe, FUR).mean())}  # fmt: skip
        pm = pmean["small" if v.kind == "small" else "full"]
        d["curve"] = [float(np.asarray(f.mm[t, :v.h]).mean() - pm) for t in range(n)]
        d["offset"] = {str(t): d["curve"][t] for t in BF if t < n}
        d["flicker"] = {"text": flick(f, m.TEXT), "leaves": flick(f, m.LEAVES)}
        del f
        d["lossless"] = shifts(lossless(v))
        r = v.record()
        keep = ("sampler", "request_env", "noise_sha256", "num_inference_steps", "render_s", "to_denoise_s", "step_s", "crc32",
                "u_crc32", "u_decode_s", "u_error", "handoff_sigma", "handoff_mode", "handoff_latent", "canvas_asked",
                "small_noise", "warnings", "raw", "u_raw", "latent_sha256", "latent_shape", "trace_captures",
                "program_cache_misses", "arm_renders_before_in_process", "weights", "upscale_log", "sampler_log")  # fmt: skip
        d["record"] = {k: r.get(k) for k in keep if k in r}
        if "render_s" in r:  # the job's own seconds for this clip, the extra decode of U left out
            d["seconds"] = round(float(r["render_s"]) - float(r.get("u_decode_s") or 0.0), 3)
        d["rendered"] = time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(v.rec.stat().st_mtime - 8 * 3600))
        d["export_sha256"] = hashlib.sha256(v.mp4.read_bytes()).hexdigest()
        tmp = v.rows.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(v.rows)
        print(f"rows {v.key}: D {d['D']} (lossless {d['lossless']['D']}) sink {d['sink']} pulse {d['pulse']:.1f} "
              f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip


def pcc(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def do_check():  # B's final latent against the clean latent the two-pass clip's small pass hands to the upscaler
    out = {"b": [], "small_pass_twice": [], "records": {}}
    pairs = [("B42", "C42"), ("B42", "A42"), ("B44", "A44"), ("BL44", "CL44"), ("BL44", "AL44")]
    for b, c in pairs:
        fb, fc = O / f"{BY[b].name}.rows.npy", O / f"{BY[c].name}.small.npy"
        if not (fb.exists() and fc.exists()):
            continue
        rb, rc = np.load(fb), np.load(fc)
        e = {"b": b, "two_pass": c, "b_rows": list(rb.shape), "small_rows": list(rc.shape)}
        if rb.shape[1:] == rc.shape[1:] and rb.shape[0] >= rc.shape[0] and rc.shape[0] % 72 == 0:
            tail, per = rb[-rc.shape[0]:], rc.shape[0] // 72
            e.update(equal=bool(np.array_equal(tail, rc)), pcc=pcc(tail, rc), pcc_first4=pcc(tail[:4 * per], rc[:4 * per]),
                     max_abs=float(np.abs(tail.astype(np.float64) - rc).max()), rms=float(np.sqrt(np.mean(rc.astype(np.float64) ** 2))))  # fmt: skip
            e["stands"] = bool(e["equal"] or (e["pcc"] >= 0.999 and e["pcc_first4"] >= 0.999))
        else:
            e["stands"], e["why"] = False, "shapes do not line up"
        out["b"].append(e)
    for a, b in (("C42", "A42"), ("CL44", "AL44")):  # the same small pass rendered twice: how far two device runs differ
        fa, fb = O / f"{BY[a].name}.small.npy", O / f"{BY[b].name}.small.npy"
        if fa.exists() and fb.exists():
            ra, rb = np.load(fa), np.load(fb)
            out["small_pass_twice"].append({"a": a, "b": b, "equal": bool(np.array_equal(ra, rb)),
                                            "pcc": pcc(ra, rb) if ra.shape == rb.shape else None})  # fmt: skip
    for v in ALL:
        if v.kind in ("u", "ref") or not v.rec.exists():
            continue
        r = v.record()
        draws = r.get("noise_sha256") or []
        e = {"warnings": r.get("warnings"), "error": r.get("error"), "crc32": r.get("crc32"), "u_crc32": r.get("u_crc32"),
             "u_error": r.get("u_error"), "handoff_sigma": r.get("handoff_sigma"), "handoff_mode": r.get("handoff_mode"),
             "noise": draws, "noise_is_1280s": bool(draws) and str(draws[0].get("video", "")).startswith(NOISE[v.seed][0])
             and str(draws[0].get("audio", "")).startswith(NOISE[v.seed][1])}  # fmt: skip
        want = CRC1280.get(f"{v.arm}-s{v.seed}")
        if want:
            e["crc32_of_1280"], e["same_frames_as_1280"] = want, str(r.get("crc32")) == want
        out["records"][v.key] = e
    for name in ("renders.jsonl", "setup.jsonl"):
        p = O / name
        out[name] = sum(1 for _ in open(p)) if p.exists() else None
    (X / "check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:3000])


def rows_of():
    return {v.key: json.load(open(v.rows)) for v in ALL if v.rows.exists()}


def duck(r):  # the rule's line: D of 3 px or more, on the export and on the lossless frames
    e, l = r["D"] >= 3, r["lossless"]["D"] >= 3
    return "UNDECIDED" if e != l else ("ducks" if e else "no duck")


def lines(arm, c):  # RULE-DIP.txt part 3, the arm against the control from the same noise
    out = {}
    for k in ("hair", "edge"):
        q = [arm["texture"][str(t)][k] / c["texture"][str(t)][k] for t in TF]
        out[k] = {"ratios": q, "mean": float(np.mean(q)), "min": float(min(q))}
    out["T_numbers"] = all(out[k]["mean"] >= 0.90 and out[k]["min"] >= 0.80 for k in ("hair", "edge"))
    a = [abs(arm["offset"][str(t)]) for t in BF]
    b = [abs(c["offset"][str(t)]) for t in BF]
    out["B"] = {"arm": float(np.mean(a)), "control": float(np.mean(b)), "worst_over": float(max(x - y for x, y in zip(a, b)))}
    out["B_holds"] = out["B"]["arm"] <= out["B"]["control"] + 2.0 and out["B"]["worst_over"] <= 4.0
    out["removes"] = duck(c) == "ducks" and arm["D"] < 3 and arm["pulse"] < 3 and arm["lossless"]["D"] < 3 and arm["lossless"]["pulse"] < 3
    return out


def reading(R, chk, c="C42", a="A42", b="B42", u="U42"):
    miss = [k for k in (c, a, b) if k not in R]
    if miss:
        return "not read: no rows of " + ", ".join(miss)
    dc, da, db = duck(R[c]), duck(R[a]), duck(R[b])
    du = duck(R[u]) if u in R else None
    stands = any(e["b"] == b and e["stands"] for e in chk.get("b", []))
    tail = "" if stands else " (B did not pass its check against the small pass: it is a one-pass 896x512 clip from the small pass's noise)"
    split = {None: "U was not rendered: the split is left open", "ducks": "U ducks: already there before the refine (the upscaler's output)",
             "no duck": "U does not duck: the refine on the upscaler's output", "UNDECIDED": "U is UNDECIDED"}[du]  # fmt: skip
    if "UNDECIDED" in (dc, db) or (dc == "ducks" and db == "no duck" and da == "UNDECIDED"):
        return f"UNDECIDED: C {dc}, A {da}, B {db}" + tail
    if dc == "no duck":
        return f"R0: C does not duck on this tree; nothing is placed (A {da}, B {db})" + tail
    if db == "ducks":
        return "R1: B ducks: the dip enters in the small pass" + tail
    if da == "ducks":
        return "R2: B does not duck, C and A duck: the dip enters after the small pass, in the refine. " + split + tail
    return "R3: B does not duck, C ducks, A does not: the dip comes with the learned upscaler's hand-off. " + split + tail


def do_table():
    R = rows_of()
    chk = json.load(open(X / "check.json")) if (X / "check.json").exists() else {}
    L = [f"Head dip of the 8+3 recipe on ErosMax (v1t.safetensors), hedgehog ex4 start picture, 10 s, 1344x768: task 1317, blx04 job {JOB},",
         f"tree ltx-rt {COMMIT}. Rule: RULE-DIP.txt (written before any clip). Measured on the export (x264 veryfast crf 17, mbtree=0,",
         "no sharpen); D also on the lossless frames. A duck is D of 3 px or more. No person has watched these clips.",
         "", "1. Head shift (px; dy > 0 is down). D = largest down-shift over frames 1-8.",
         f"{'view':<6}{'arm':<11}{'D exp':>6}{'D lossl':>8}{'sink':>5}{'pulse':>6}  {'reads':<10} dy at frames 1..8 (export)   what"]  # fmt: skip
    for v in ALL:
        r = R.get(v.key)
        if r is None:
            L.append(f"{v.key:<6}{v.rule:<11}not rendered{'':<29}{v.what}" if v.kind != "ref" else f"{v.key:<6}{v.rule:<11}not on disk")
            continue
        dys = " ".join(f"{r['shift'][str(t)][1]:>3}" for t in range(1, 9))
        L.append(f"{v.key:<6}{v.rule:<11}{r['D']:>6}{r['lossless']['D']:>8}{r['sink']:>5}{r['pulse']:>6.1f}  {duck(r):<10} {dys}   {v.what}")
    L += ["", "2. Fur texture, share of the start picture's (hair scale | edge scale), window (256, 464, 176, 176); B on its resized frames,",
          "   for information only.", f"{'view':<6}" + "".join(f"{'frame ' + str(t):>15}" for t in sorted(TF + XF))]  # fmt: skip
    for v in ALL:
        r = R.get(v.key)
        if r:
            L.append(f"{v.key:<6}" + "".join(f"{r['texture'][str(t)]['hair']:>8.2f}|{r['texture'][str(t)]['edge']:<6.2f}" for t in sorted(TF + XF)))
    L += ["", "3. Brightness: mean Y minus the start picture's (grey levels; B against the picture at 896x512). Still-pixel flicker for",
          "   information (frames 24 to the end; B's windows at its own size). Seconds: the job's own, per clip (U's extra decode left out).",
          f"{'view':<6}" + "".join(f"{'f' + str(t):>7}" for t in BF) + f"{'sign':>7}{'leaves':>7}{'seconds':>9}"]  # fmt: skip
    for v in ALL:
        r = R.get(v.key)
        if r:
            sec = f"{r['seconds']:>9.2f}" if "seconds" in r and v.kind in ("main", "small") else f"{'-':>9}"
            L.append(f"{v.key:<6}" + "".join(f"{r['offset'][str(t)]:>7.1f}" for t in BF) + f"{r['flicker']['text']:>7.2f}{r['flicker']['leaves']:>7.2f}" + sec)
    L += ["", "4. The arm against its control from the same noise (lines T and B of the rule; the 2x crops are read beside these)."]
    for v in ALL:
        if v.control and v.key in R and v.control in R:
            q = lines(R[v.key], R[v.control])
            L.append(f"{v.key:<6}vs {v.control:<5} hair {q['hair']['mean']:.2f} (min {q['hair']['min']:.2f}) edge {q['edge']['mean']:.2f} (min "
                     f"{q['edge']['min']:.2f}) T numbers {'hold' if q['T_numbers'] else 'MISS'}; |offset| {q['B']['arm']:.1f} vs {q['B']['control']:.1f}, "
                     f"worst over {q['B']['worst_over']:.1f}: B {'holds' if q['B_holds'] else 'MISS'}; removes the dip: {'yes' if q['removes'] else 'no'}")  # fmt: skip
    L += ["", "5. Checks"]
    for e in chk.get("b", []):
        if "pcc" in e:
            L.append(f"B check {e['b']} against the small pass of {e['two_pass']}: byte-equal {e['equal']}, PCC {e['pcc']:.6f}, first 4 latent "
                     f"frames {e['pcc_first4']:.6f}, largest difference {e['max_abs']:.4f} (rms of the latent {e['rms']:.3f}): "
                     f"{'B stands for the small pass' if e['stands'] else 'B does NOT stand for the small pass'}")  # fmt: skip
        else:
            L.append(f"B check {e['b']} against {e['two_pass']}: {e.get('why')} ({e['b_rows']} against {e['small_rows']})")
    for e in chk.get("small_pass_twice", []):
        L.append(f"small pass rendered twice ({e['a']}, {e['b']}): byte-equal {e['equal']}, PCC {e['pcc']}")
    for k, e in chk.get("records", {}).items():
        bits = [f"noise is task 1280's: {e['noise_is_1280s']}"]
        if "crc32_of_1280" in e:
            bits.append(f"frames crc32 {e['crc32']} (task 1280's {e['crc32_of_1280']}: {'same' if e['same_frames_as_1280'] else 'differs'})")
        if e.get("handoff_mode") is not None:
            bits.append(f"hand-off {e['handoff_mode']} at sigma {e['handoff_sigma']}")
        if e.get("u_crc32"):
            bits.append(f"U crc32 {e['u_crc32']}")
        for w in ("u_error", "error"):
            if e.get(w):
                bits.append(f"{w}: {e[w]}")
        bits.append("warnings: " + ("; ".join(e["warnings"]) if e.get("warnings") else "none"))
        L.append(f"{k:<6}" + "; ".join(bits))
    L += ["", "6. Reading by the rule", "seed 42, Euler: " + reading(R, chk)]
    if "CL44" in R:
        L.append("seed 44, LCM (for information): " + reading(R, chk, "CL44", "AL44", "BL44", "UL44"))
    for k in ("A44", "B44", "BL44"):
        if k in R:
            L.append(f"seed 44 {BY[k].rule}: {duck(R[k])} (D {R[k]['D']} px export, {R[k]['lossless']['D']} px lossless)")
    (X / "TABLE-DIP.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def label(img, texts):
    return np.concatenate([m.band(img.shape[1], 20, texts), img], 0)


def do_look():
    R = rows_of()
    (X / "crops").mkdir(parents=True, exist_ok=True)
    (X / "head").mkdir(parents=True, exist_ok=True)
    _, prgb = pic()
    x0, y0, w, h = FUR
    pcrop = m.big(prgb[y0:y0 + h, x0:x0 + w], 2)
    hx, hy, hw, hh = HEAD[0] - 32, HEAD[1] - 32, HEAD[2] + 64, HEAD[3] + 64
    for seed in (42, 44):
        views = [v for v in ALL if v.seed == seed and v.key in R]
        if not views:
            continue
        fr = {v.key: (exported(v) if v.kind != "ref" else lossless(v)) for v in views}
        crop = {(v.key, t): m.big(fr[v.key].rgb(t)[y0:y0 + h, x0:x0 + w], 2) for v in views for t in sorted(TF + XF)}
        for v in views:  # the rule's crops: start picture | C | arm, one PNG per frame
            if not v.control or v.control not in fr:
                continue
            for t in sorted(TF + XF):
                img = np.concatenate([pcrop, crop[(v.control, t)], crop[(v.key, t)]], 1)
                m.save(label(img, [(0, "start picture"), (2 * w, f"{v.control} frame {t}"), (4 * w, f"{v.key} ({v.rule}) frame {t}")]),
                       X / "crops" / f"fur-{v.key}-f{t}.png")  # fmt: skip
        sheet = []  # one sheet per seed: rows = frames 6, 12, 24; columns = start picture and every view
        for t in TF:
            row = np.concatenate([pcrop] + [crop[(v.key, t)] for v in views], 1)
            sheet.append(label(row, [(0, f"start picture | frame {t}")] + [(2 * w * (i + 1), f"{v.key} ({v.rule})") for i, v in enumerate(views)]))
        m.save(np.concatenate(sheet, 0), X / "crops" / f"sheet-s{seed}.png")
        strip = []  # head strips: frames 0, 2, 4, 6, 8, 12 with a level line at the head window's top edge in frame 0
        for v in views:
            cells = []
            for t in (0, 2, 4, 6, 8, 12):
                c = fr[v.key].rgb(t)[hy:hy + hh, hx:hx + hw].copy()
                c[32:33, :] = (255, 255, 0)
                cells.append(c)
            row = np.concatenate(cells, 1)
            r = R[v.key]
            strip.append(label(row, [(0, f"{v.key} ({v.rule}): D {r['D']} px, {duck(r)}; frames 0, 2, 4, 6, 8, 12; the line is the head "
                                         f"window's top edge")]))  # fmt: skip
        m.save(np.concatenate(strip, 0), X / "head" / f"strip-s{seed}.png")
        n = min(36, min(len(fr[v.key]) for v in views))
        pw = (hw * 2) * len(views)

        def gen():
            for t in range(n):
                cells = []
                for v in views:
                    c = fr[v.key].rgb(t)[hy:hy + hh, hx:hx + hw].copy()
                    c[32:33, :] = (255, 255, 0)
                    cells.append(m.big(c, 2))
                yield label(np.concatenate(cells, 1), [(2 * hw * i, f"{v.key} ({v.rule}) frame {t}") for i, v in enumerate(views)])

        m.encode(gen(), pw, hh * 2 + 20, X / "head" / f"head-s{seed}.mp4", fps=6)
        print(f"look seed {seed}: {len(views)} views", flush=True)
        del fr


def do_page():
    R = rows_of()
    table = (X / "TABLE-DIP.txt").read_text() if (X / "TABLE-DIP.txt").exists() else ""
    P = ["<!doctype html><meta charset=utf-8><title>Head dip of the 8+3 recipe (task 1317)</title>",
         "<style>body{font:14px sans-serif;margin:16px;background:#111;color:#ddd}pre{font-size:12px;overflow-x:auto}"
         "video,img{max-width:100%}.g{display:flex;flex-wrap:wrap;gap:12px}.c{width:448px}a{color:#8cf}</style>",
         f"<h2>Head dip of the 8+3 recipe on ErosMax: task 1317, blx04 job {html.escape(JOB)}, tree ltx-rt {COMMIT}</h2>",
         "<p>Rule: <a href='RULE-DIP.txt'>RULE-DIP.txt</a> (written before any clip). Table: <a href='TABLE-DIP.txt'>TABLE-DIP.txt</a>. "
         "Clips are the stream export (x264 veryfast, crf 17, mbtree=0, no sharpen). No person has watched them.</p>",
         f"<pre>{html.escape(table)}</pre>"]  # fmt: skip
    for seed in (42, 44):
        views = [v for v in ALL if v.seed == seed and v.key in R]
        if not views:
            continue
        P.append(f"<h3>Seed {seed}: clips</h3><div class=g>")
        for v in views:
            r = R[v.key]
            P.append(f"<div class=c><video controls loop preload=none width=448 src='clips/{v.mp4.name}'></video><br>"
                     f"<b>{v.key}</b> ({html.escape(v.rule)}): D {r['D']} px, {duck(r)}<br>{html.escape(v.what)}</div>")  # fmt: skip
        P.append("</div>")
        if (X / "head" / f"head-s{seed}.mp4").exists():
            P.append(f"<h3>Seed {seed}: the head, first 36 frames at 6 fps, 2x</h3><video controls loop preload=none src='head/head-s{seed}.mp4'></video>")
        if (X / "head" / f"strip-s{seed}.png").exists():
            P.append(f"<h3>Seed {seed}: head strips</h3><img src='head/strip-s{seed}.png'>")
        if (X / "crops" / f"sheet-s{seed}.png").exists():
            P.append(f"<h3>Seed {seed}: fur, 2x crops at frames 6, 12, 24</h3><img src='crops/sheet-s{seed}.png'>")
        for v in views:
            got = [t for t in sorted(TF + XF) if (X / "crops" / f"fur-{v.key}-f{t}.png").exists()]
            if got:
                P.append(f"<h4>{v.key} against {v.control}: start picture | {v.control} | {v.key}</h4>"
                         + "".join(f"<img src='crops/fur-{v.key}-f{t}.png'><br>" for t in got))  # fmt: skip
    (X / "index.html").write_text("\n".join(P) + "\n")
    print("page", X / "index.html")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"export": lambda: do_export(rest), "rows": lambda: do_rows(rest), "check": do_check, "look": do_look, "table": do_table,
     "page": do_page}[cmd]()  # fmt: skip
