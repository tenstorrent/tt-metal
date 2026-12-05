#!/usr/bin/env python3
"""Task 1324: exports, the head rows of RULE-RATE.txt, the table and the page (helpers after tasks 1316 and 1317).

  measure1324.py post <clip folder> [NAME...]
      for every timed clip of the folder (<name>.json + <name>.yuv + <name>.aud.npy), each step skipped when done:
      export  <result>/clips/<name>.mp4 (x264 veryfast crf 17 mbtree=0, from the lossless frames, raw; a one-pass
              clip also <name>.sharp.mp4 with serving's unsharp=5:5:0.5:5:5:0)
      cut     <clip folder>/<name>.f0-12.yuv, lossless frames 0..12
      rows    <result>/rows/<name>.json: the head window's shift in frames 1..12 against the clip's own frame 0,
              searched 24 px and 48 px each way, on the export and on the lossless frames; D, sink, pulse, travel T;
              the job's own seconds and their parts
      trim    the whole lossless dump is deleted (only under /home/smarton/fasth3/data/t1324/) once the three exist
  measure1324.py table     <result>/table.txt and table.json by RULE-RATE.txt parts 1-5
  measure1324.py page      <result>/index.html

Shift: measure1260.shift (whole pixels, smallest mean squared luma difference, ties to the smaller move), dy > 0 is
down. Clips smaller than 1344x768 are resized (bicubic) to 1344x768 before measuring. <result> is T1324_X or
/home/smarton/fasth3/private/head-dip-rate.
"""
import hashlib
import html
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image

W, H, FPS, KEEP = 1344, 768, 24, 13
HEAD = (240, 328, 224, 208)  # x, y, w, h
ENC = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p "
       "-x264-params mbtree=0:colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24").split()
SHARPEN = "unsharp=5:5:0.5:5:5:0"
ACC = "accurate_rnd+full_chroma_int"
DATA = "/home/smarton/fasth3/data/t1324/"
X = Path(os.environ.get("T1324_X") or "/home/smarton/fasth3/private/head-dip-rate")
TREE = os.environ.get("T1324_TREE") or "f08d45a1ebf1"
SEEDS = list(range(42, 52))
NAME = re.compile(r"^(?P<label>[a-z0-9]+)-(?P<case>ex\d)(?P<kind>s|fl)-10-f(?P<f>\d)(?:r(?P<r>\d))?-(?P<arm>[a-z0-9]+)-s(?P<seed>\d+)$")
ARM = {("fl", "4", None, "eu"): "SRV", ("fl", "3", "1", "2e"): "3+1", ("fl", "3", "1", "2p"): "3+1 LCM",
       ("s", "8", None, "se"): "S-E", ("s", "8", None, "sl"): "S-L", ("s", "8", None, "eu"): "F-E",
       ("s", "8", None, "lc"): "F-L", ("s", "8", None, "me"): "M-E", ("s", "8", None, "ml"): "M-L"}  # fmt: skip
LONG = {"SRV": "one pass, 4 forwards at 1344x768, Euler (as served)",
        "3+1": "two passes: 3 forwards at 896x512, learned upscaler, 1 forward at 1344x768, Euler",
        "3+1 LCM": "two passes 3 small + 1 full with the LCM step",
        "S-E": "one pass, 8 forwards at 896x512, Euler", "S-L": "one pass, 8 forwards at 896x512, LCM",
        "F-E": "one pass, 8 forwards at 1344x768, Euler", "F-L": "one pass, 8 forwards at 1344x768, LCM",
        "M-E": "one pass, 8 forwards at 1120x640, Euler", "M-L": "one pass, 8 forwards at 1120x640, LCM"}  # fmt: skip


def arm_of(name):
    m = NAME.match(name)
    if not m:
        return None, None
    return ARM.get((m["kind"], m["f"], m["r"], m["arm"])), int(m["seed"])


def search(a0, yt):
    """measure1260.shift at 24 px and at 48 px each way from one pass over the 48 px window."""
    x0, y0, w, h = HEAD
    best = {24: None, 48: None}
    for dy in range(-48, 49):
        for dx in range(-48, 49):
            m = float(np.mean((yt[y0 + dy:y0 + dy + h, x0 + dx:x0 + dx + w] - a0) ** 2))
            key = (m, dx * dx + dy * dy)
            for r in (24, 48):
                if abs(dx) <= r and abs(dy) <= r and (best[r] is None or key < best[r][0]):
                    best[r] = (key, dx, dy)
    return {r: (best[r][1], best[r][2]) for r in best}


def reading(frames):
    """frames: 13 float32 luma planes at 1344x768 (frames 0..12)."""
    x0, y0, w, h = HEAD
    a0 = frames[0][y0:y0 + h, x0:x0 + w]
    sh = {24: {0: (0, 0)}, 48: {0: (0, 0)}}
    for t in range(1, KEEP):
        got = search(a0, frames[t])
        for r in got:
            sh[r][t] = got[r]
    out = {}
    for r, s in sh.items():
        mv = {t: math.hypot(*s[t]) for t in s}
        out[f"r{r}"] = {"shift": {str(t): list(s[t]) for t in s},
                        "D": max(0, max(s[t][1] for t in range(1, 9))),
                        "sink": max(0, max(s[t][1] for t in range(1, 7))),
                        "pulse": round(max(mv[t] for t in range(1, 7)) - min(mv[t] for t in range(7, 13)), 3),
                        "T": round(max(mv[t] for t in range(1, 9)), 3),
                        "edge": any(abs(v) == r for t in range(1, 9) for v in s[t])}  # fmt: skip
    return out


def planes(raw, w, h):
    a = np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:KEEP, :h].astype(np.float32)
    assert len(a) == KEEP, len(a)
    if (w, h) == (W, H):
        return list(a)
    return [np.asarray(Image.fromarray(f, "F").resize((W, H), Image.BICUBIC), np.float32) for f in a]


def ff(*args, **kw):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", *map(str, args)], check=True, **kw)


def export(src, name, rec, yuv):
    clips = X / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    w, h = rec["size"]
    tags = [("", [])] + ([(".sharp", ["-vf", SHARPEN])] if not rec.get("refine_forwards") else [])
    todo = [(t, vf) for t, vf in tags if not (clips / f"{name}{t}.mp4").exists()]
    if not todo:
        return
    assert yuv.stat().st_size == rec["frames"] * w * h * 3 // 2, (name, yuv.stat().st_size)
    wav, rate = clips / f".{name}.wav", int(rec.get("sampling_rate") or 0)
    aud = src / f"{name}.aud.npy"
    sound = aud.exists() and rate > 0
    if sound:
        a = np.load(aud).astype(np.float32)
        a = a.reshape(-1, a.shape[-1]) if a.ndim > 2 else a
        if a.ndim == 2 and a.shape[0] < a.shape[1]:
            a = a.T
        a = a.reshape(a.shape[0], -1)
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(a.shape[1]), f.setsampwidth(2), f.setframerate(rate)
            f.writeframes(np.clip(np.rint(a * 32767.0), -32768, 32767).astype("<i2").tobytes())
    for tag, vf in todo:
        dst, tmp, out = clips / f"{name}{tag}.mp4", clips / f".{name}{tag}.v.mp4", clips / f".{name}{tag}.a.mp4"
        ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", FPS, "-i", yuv, *vf, "-an", *ENC, tmp)
        if sound:
            ff("-i", tmp, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out)
            tmp.unlink()
            tmp = out
        tmp.replace(dst)
        print("export", dst.name, dst.stat().st_size, flush=True)
    if sound:
        wav.unlink()


def seconds(rec):
    s = {k: float(v) for k, v in (rec.get("sections_s") or {}).items()}
    steps = [float(v) for v in rec.get("step_s") or []]
    up = 0.0
    for line in rec.get("upscale_log") or []:
        m = re.search(r"upscale[^:]*:\s*([0-9.]+)\s*s", line)
        up += float(m.group(1)) if m else 0.0
    return {"render_s": float(rec["render_s"]), "sections_s": s, "step_s": steps, "upscaler_s": round(up, 3),
            "lowres_forwards": int(rec.get("lowres_forwards") or 0), "refine_forwards": int(rec.get("refine_forwards") or 0),
            "residue_s": round(float(rec["render_s"]) - sum(s.values()), 3), "host": rec.get("host"),
            "decode_profile": rec.get("decode_profile")}  # fmt: skip


def do_post(src, names):
    src = Path(src)
    (X / "rows").mkdir(parents=True, exist_ok=True)
    jobs, warm, seen = {}, {}, set()
    if (src / "renders.jsonl").exists():
        for line in (src / "renders.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                jobs[r.get("name")] = r.get("job")
                k = (r.get("job"), re.sub(r"-s\d+(-\w+)?$", "", r.get("name") or ""))
                warm[r.get("name")] = k in seen  # False: the arm's first clip in that job
                seen.add(k)
    recs = sorted(src.glob("*.json"))
    for p in recs:
        name = p.stem
        key, seed = arm_of(name)
        if key is None or (names and name not in names):
            continue
        rec = json.loads(p.read_text())
        if not rec.get("timed", True) or rec.get("warmup"):
            dump = src / f"{name}.yuv"  # a warm-up render repeats seed 42 untimed: its record stays, its frames do not
            if dump.exists() and str(dump.resolve()).startswith(DATA):
                dump.unlink()
                print("trim warm-up", dump.name, flush=True)
            continue
        t0 = time.time()
        w, h = rec["size"]
        yuv, cut, rows, mp4 = src / f"{name}.yuv", src / f"{name}.f0-12.yuv", X / "rows" / f"{name}.json", X / "clips" / f"{name}.mp4"
        if yuv.exists():
            export(src, name, rec, yuv)
            if not cut.exists():
                with open(yuv, "rb") as f:
                    head = f.read(KEEP * w * h * 3 // 2)
                tmp = cut.with_suffix(".tmp")
                tmp.write_bytes(head)
                tmp.replace(cut)
        if not (mp4.exists() and cut.exists()):
            print(f"post: {name} has no lossless frames and no export, left out", flush=True)
            continue
        if not rows.exists():
            raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0", "-frames:v", str(KEEP),
                                  "-vf", f"scale=flags={ACC}", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                                 capture_output=True, check=True).stdout  # fmt: skip
            d = {"name": name, "arm": key, "seed": seed, "label": name.split("-")[0], "size": [w, h], "frames": rec["frames"],
                 "export": reading(planes(raw, w, h)), "lossless": reading(planes(cut.read_bytes(), w, h)),
                 "seconds": seconds(rec), "job": jobs.get(name), "warm_before": warm.get(name, True), "box": "blx04", "tree": TREE,
                 "rendered": time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(p.stat().st_mtime - 8 * 3600)),
                 "export_sha256": hashlib.sha256(mp4.read_bytes()).hexdigest(), "crc32": rec.get("crc32"),
                 "record": {k: rec.get(k) for k in ("sampler", "request_env", "noise_sha256", "video_sigmas", "refine_video_sigmas",
                                                    "upscale_log", "sampler_log", "weights", "lowres_latent", "pictures",
                                                    "program_cache_misses", "warnings") if k in rec}}  # fmt: skip
            tmp = rows.with_suffix(".tmp")
            tmp.write_text(json.dumps(d))
            tmp.replace(rows)
            e, lo = d["export"], d["lossless"]
            print(f"rows {name}: {key} seed {seed} D {e['r24']['D']} (lossless {lo['r24']['D']}) T48 {e['r48']['T']} "
                  f"(lossless {lo['r48']['T']}) pulse {e['r24']['pulse']} render {rec['render_s']} s, {time.time() - t0:.0f} s",
                  flush=True)  # fmt: skip
        if yuv.exists() and str(yuv.resolve()).startswith(DATA) and rows.exists() and mp4.stat().st_size > 0 \
                and cut.stat().st_size == KEEP * w * h * 3 // 2:
            yuv.unlink()
            print("trim", yuv.name, flush=True)


def load_rows():
    by = {}
    for p in sorted((X / "rows").glob("*.json")):
        d = json.loads(p.read_text())
        by.setdefault(d["arm"], {})[d["seed"]] = d
    return by


def ducks(d, src="export"):
    return d[src]["r24"]["D"] >= 3


def dtext(d):
    e, lo = d["export"], d["lossless"]
    s = f"{e['r24']['D']}"
    if e["r24"]["edge"]:
        s += f"+ (48 px search: {e['r48']['D']})"
    s += f"|{lo['r24']['D']}"
    if ducks(d) != ducks(d, "lossless"):
        s += " UNDECIDED"
    return s


def rate(arm, src="export"):
    return sum(1 for s in SEEDS if s in arm and ducks(arm[s], src))


def steady(by, key):  # per-forward seconds of a pass: the steps after a pass's first, over the arm's clips
    v = [x for d in by.get(key, {}).values() for x in d["seconds"]["step_s"][1:]]
    return statistics.mean(v) if v else None


def secs_of(by, key, full_fw=None):
    """Mean seconds per clip of an arm and its parts. Warm-up clips are the block's first clip and are not here; a
    clip that is its arm's first timed clip in a job with no warm-up before it is left out as well (A3)."""
    arm = by.get(key, {})
    keep = [arm[s] for s in sorted(arm) if arm[s].get("warm_before", True)]
    if not keep:
        return None
    out = {"clips": len(keep), "mean": statistics.mean(d["seconds"]["render_s"] for d in keep),
           "min": min(d["seconds"]["render_s"] for d in keep), "max": max(d["seconds"]["render_s"] for d in keep)}
    sec = [d["seconds"] for d in keep]
    mean = lambda f: statistics.mean(f(x) for x in sec)  # noqa: E731
    n_small, n_ref = sec[0]["lowres_forwards"], sec[0]["refine_forwards"]
    den = mean(lambda x: x["sections_s"].get("denoising", 0.0))
    up = mean(lambda x: x["upscaler_s"])
    if n_small:  # two passes: small forwards from the pass's own later steps, the full forward from full_fw
        small = statistics.mean(v for x in sec for v in x["step_s"][1:n_small])
        fw = n_small * small + n_ref * (full_fw or 0.0)
        out["per_forward"] = {"small": round(small, 3), "full (from the one-pass arm)": round(full_fw or 0.0, 3)}
    else:
        one = statistics.mean(v for x in sec for v in x["step_s"][1:])
        fw = one * len(sec[0]["step_s"])
        out["per_forward"] = {"full": round(one, 3)}
    out["parts"] = {"text": mean(lambda x: x["sections_s"].get("encoder", 0.0)),
                    "picture": mean(lambda x: x["sections_s"].get("vae_encode", 0.0)),
                    "forwards": fw, "set-up": den - fw - up, "upscaler": up,
                    "sound": mean(lambda x: x["sections_s"].get("audio", 0.0)),
                    "decode": mean(lambda x: x["sections_s"].get("vae", 0.0)),
                    "residue": mean(lambda x: x["residue_s"])}  # fmt: skip
    out["parts"] = {k: round(v, 3) for k, v in out["parts"].items()}
    out["sum_of_parts"] = round(sum(out["parts"].values()), 3)
    out["decode_device_s"] = round(mean(lambda x: (x.get("decode_profile") or {}).get("device", 0.0)), 3)
    out["host_load1"] = round(mean(lambda x: (x.get("host") or {}).get("load1", 0.0)), 1)
    for k in ("mean", "min", "max"):
        out[k] = round(out[k], 3)
    return out


def part3(by):
    out, L = {}, []
    for smp, s, f in (("Euler", "S-E", "F-E"), ("LCM", "S-L", "F-L")):
        a, b = by.get(s, {}), by.get(f, {})
        full = all(k in a and k in b for k in SEEDS)
        ra, rb = rate(a), rate(b)
        only_s = [k for k in SEEDS if k in a and k in b and ducks(a[k]) and not ducks(b[k])]
        only_f = [k for k in SEEDS if k in a and k in b and ducks(b[k]) and not ducks(a[k])]
        out[smp] = {"S": ra, "F": rb, "n_S": len(a), "n_F": len(b), "complete": full, "only_S": only_s, "only_F": only_f,
                    "S_lossless": rate(a, "lossless"), "F_lossless": rate(b, "lossless")}  # fmt: skip
        L.append(f"  {smp}: {s} ducks on {ra} of {len(a)}, {f} on {rb} of {len(b)} (lossless reading {out[smp]['S_lossless']} and "
                 f"{out[smp]['F_lossless']}); only the small pass ducks on seeds {only_s or 'none'}, only full size on {only_f or 'none'}")  # fmt: skip

    def verdict(src):
        r = {smp: (rate(by.get(s, {}), src) - rate(by.get(f, {}), src)) for smp, s, f in (("Euler", "S-E", "F-E"), ("LCM", "S-L", "F-L"))}
        pooled = r["Euler"] + r["LCM"]
        for sign, name in ((1, "SMALL DUCKS MORE"), (-1, "FULL DUCKS MORE")):
            e, l, p = sign * r["Euler"], sign * r["LCM"], sign * pooled
            if p >= 4 or (e >= 3 and l >= 0) or (l >= 3 and e >= 0):
                weak = p < 4
                return name + (" (weak: it rests on one sampler)" if weak else ""), r, pooled
        return "ALIKE", r, pooled

    if all(v["complete"] for v in out.values()):
        v, r, pooled = verdict("export")
        v2 = verdict("lossless")[0]
        out["verdict"] = v if v.split(" (")[0] == v2.split(" (")[0] else f"OPEN (export reading: {v}; lossless reading: {v2})"
        out["difference"] = {"Euler": r["Euler"], "LCM": r["LCM"], "pooled": pooled}
    else:
        out["verdict"] = "OPEN (an arm has fewer than 10 clips)"
    L.append(f"  verdict of part 3: {out['verdict']}" + (f"; rate(S) - rate(F): {out['difference']}" if "difference" in out else ""))
    return out, L


def part4(by, key="3+1"):
    a, b = by.get(key, {}), by.get("SRV", {})
    seeds = [s for s in SEEDS if s in a and s in b]
    if not seeds:
        return None, []
    L, per = [], []
    L.append(f"  seed | SRV: D export|lossless, T 48 px (24 px), pulse | {key}: D, T 48 px (24 px), pulse | T({key}) - T(SRV) | reading")
    for s in seeds:
        x, y = a[s], b[s]
        dt = x["export"]["r48"]["T"] - y["export"]["r48"]["T"]
        dl = x["lossless"]["r48"]["T"] - y["lossless"]["r48"]["T"]
        side = lambda v: "WORSE" if v > 1.0 else ("BETTER" if v < -1.0 else "SAME")  # noqa: E731
        m1316 = (x["export"]["r24"]["T"] > y["export"]["r24"]["T"] + 1.0) or \
                (x["export"]["r24"]["pulse"] >= 3.0 and x["export"]["r24"]["pulse"] > y["export"]["r24"]["pulse"])
        per.append({"seed": s, "dT": round(dt, 3), "dT_lossless": round(dl, 3), "side": side(dt), "side_lossless": side(dl),
                    "D_arm": x["export"]["r24"]["D"], "D_srv": y["export"]["r24"]["D"], "duck_arm": ducks(x), "duck_srv": ducks(y),
                    "T_arm": x["export"]["r48"]["T"], "T_srv": y["export"]["r48"]["T"], "miss_1316": bool(m1316)})  # fmt: skip
        L.append(f"  {s} | {dtext(y)}, {y['export']['r48']['T']:.1f} ({y['export']['r24']['T']:.1f}), {y['export']['r24']['pulse']:.1f} | "
                 f"{dtext(x)}, {x['export']['r48']['T']:.1f} ({x['export']['r24']['T']:.1f}), {x['export']['r24']['pulse']:.1f} | "
                 f"{dt:+.1f} | {side(dt)}" + ("" if side(dt) == side(dl) else f" (lossless reading {dl:+.1f}: {side(dl)})"))  # fmt: skip

    def verdict(src):
        w = sum(1 for p in per if p["side" + src] == "WORSE")
        be = sum(1 for p in per if p["side" + src] == "BETTER")
        da = sum(1 for s in seeds if ducks(a[s], "lossless" if src else "export"))
        ds = sum(1 for s in seeds if ducks(b[s], "lossless" if src else "export"))
        if w - be >= 3 or da - ds >= 3:
            v = "MISS"
        else:
            v = "PASS" + (" (narrow)" if 2 in (w - be, da - ds) else "")
        return v, w, be, da, ds

    v, w, be, da, ds = verdict("")
    v2 = verdict("_lossless")[0]
    out = {"arm": key, "seeds": seeds, "per_seed": per, "worse": w, "better": be, "same": len(per) - w - be,
           "ducks_arm": da, "ducks_srv": ds, "ducks_arm_lossless": verdict("_lossless")[3], "ducks_srv_lossless": verdict("_lossless")[4],
           "median_dT": round(statistics.median(p["dT"] for p in per), 3), "miss_1316": sum(p["miss_1316"] for p in per)}  # fmt: skip
    if len(seeds) < 10:
        out["verdict"] = f"OPEN ({len(seeds)} of 10 seeds; on these: {v})"
    elif v.split(" ")[0] != v2.split(" ")[0]:
        out["verdict"] = f"OPEN (export reading {v}, lossless reading {v2})"
    else:
        out["verdict"] = v
    L.append(f"  {key} ducks (D >= 3 px) on {da} of {len(seeds)} seeds, as served on {ds} of {len(seeds)} (lossless reading: "
             f"{out['ducks_arm_lossless']} and {out['ducks_srv_lossless']})")  # fmt: skip
    L.append(f"  head travel: WORSE on {w}, BETTER on {be}, SAME on {out['same']} seeds; median of T({key}) - T(SRV) {out['median_dT']:+.1f} px; "
             f"task 1316's per-seed reading misses on {out['miss_1316']} of {len(seeds)} seeds")  # fmt: skip
    L.append(f"  head row of {key} against one pass 4 as served: {out['verdict']}")
    return out, L


def worst_path(arm):
    if not arm:
        return None
    s = max(arm, key=lambda k: (arm[k]["export"]["r24"]["D"], arm[k]["export"]["r48"]["T"]))
    sh = arm[s]["export"]["r24"]["shift"]
    return s, " ".join(f"{t}:({sh[str(t)][0]:+d},{sh[str(t)][1]:+d})" for t in range(1, 9))


def do_table():
    by = load_rows()
    T, L = {"made": time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(time.time() - 8 * 3600)), "arms": {}}, []
    L.append(f"Task 1324, head dip rate. Table made {T['made']}. Rule: RULE-RATE.txt (this folder). Box blx04, tree {TREE}.")
    L.append("D = largest downward shift (px) of the head window in frames 1..8 against the clip's own frame 0; a clip ducks at")
    L.append("D >= 3 px. Each cell: export reading|lossless reading. '+' = at the 24 px edge of the search.")
    L.append("")
    L.append("STREAM PAIR (first + last picture, Euler), RULE-RATE part 4")
    for key in ("3+1", "3+1 LCM"):
        p4, lines = part4(by, key)
        if p4:
            T.setdefault("part4", {})[key] = p4
            L += lines + [""]
    if "part4" not in T:
        L += ["  no stream pair rows yet", ""]
    full_fw = steady(by, "SRV")
    L.append("SECONDS PER CLIP (the job's own timers; warm-up clip of each block left out), RULE-RATE part 5")
    for key in ("SRV", "3+1", "3+1 LCM", "S-E", "S-L", "F-E", "F-L", "M-E", "M-L"):
        sc = secs_of(by, key, full_fw)
        if not sc:
            continue
        T.setdefault("seconds", {})[key] = sc
        gap = f"; against 8.0 s: {sc['mean'] - 8.0:+.2f} s" if key in ("SRV", "3+1", "3+1 LCM") else ""
        L.append(f"  {key}: mean {sc['mean']:.2f} s ({sc['min']:.2f}-{sc['max']:.2f}, {sc['clips']} clips){gap}; per forward {sc['per_forward']}")
        L.append("     parts: " + ", ".join(f"{k} {v:.2f}" for k, v in sc["parts"].items()) + f" = {sc['sum_of_parts']:.2f} s"
                 f" (decode's device part {sc['decode_device_s']:.2f} s; host load {sc['host_load1']})")  # fmt: skip
    L += ["", "D PER SEED, every arm (export|lossless), RULE-RATE parts 1-3; the start-picture arms (one pass of 8 forwards) are S-E, F-E, S-L, F-L and M-E",
          "  arm  | " + " | ".join(str(s) for s in SEEDS) + " | ducks"]
    for key in ("S-E", "F-E", "S-L", "F-L", "M-E", "M-L", "SRV", "3+1", "3+1 LCM"):
        arm = by.get(key, {})
        if not arm:
            continue
        n = len([s for s in SEEDS if s in arm])
        T["arms"][key] = {"what": LONG[key], "clips": n, "ducks": rate(arm), "ducks_lossless": rate(arm, "lossless"),
                          "D": {str(s): [arm[s]["export"]["r24"]["D"], arm[s]["lossless"]["r24"]["D"]] for s in SEEDS if s in arm},
                          "undecided": [s for s in SEEDS if s in arm and ducks(arm[s]) != ducks(arm[s], "lossless")],
                          "worst": worst_path(arm)}  # fmt: skip
        L.append(f"  {key:5}| " + " | ".join(dtext(arm[s]) if s in arm else "-" for s in SEEDS) + f" | {rate(arm)} of {n}"
                 + ("" if n == 10 else " (no rate: fewer than 10 clips)"))  # fmt: skip
    for key, a in T["arms"].items():
        if a["worst"]:
            L.append(f"  {key} worst seed {a['worst'][0]}, head path frames 1-8 (dx,dy px): {a['worst'][1]}")
    p3, lines = part3(by)
    T["part3"] = p3
    L += [""] + lines
    for m, s in (("M-E", "S-E"), ("M-L", "S-L")):
        if len(by.get(m, {})) >= 10 and len(by.get(s, {})) >= 10:
            d = rate(by[s]) - rate(by[m])
            T.setdefault("candidate", {})[m] = {"rate": rate(by[m]), "S": rate(by[s]),
                                                "reading": "NAMED AS THE FIX" if d >= 3 else "no finding on 10 seeds"}
            L.append(f"  candidate {m}: ducks on {rate(by[m])} of 10 against {s} {rate(by[s])} of 10: {T['candidate'][m]['reading']}")
    (X / "table.json").write_text(json.dumps(T, indent=1))
    (X / "table.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def do_page():
    by = load_rows()
    T = json.loads((X / "table.json").read_text()) if (X / "table.json").exists() else {}
    css = ("body{font:14px sans-serif;margin:16px;max-width:1300px}video{width:632px;background:#000}"
           ".p{display:flex;gap:8px;margin:6px 0 18px}.c{width:632px}.q video{width:312px}.q .c{width:312px}"
           "pre{background:#f4f4f4;padding:8px;overflow:auto}small{color:#555}")
    out = [f"<!doctype html><meta charset=utf-8><title>Task 1324: head dip rate</title><style>{css}</style>",
           "<h2>Task 1324: how often the head dips (ErosMax v1t, hedgehog ex4, 10 s, seeds 42-51)</h2>",
           f"<p>Box blx04, tree {TREE}, device-side renders of the driver (no ToneHold, no export sharpen). "
           "Exports: x264 veryfast crf 17 mbtree=0 from the lossless frames. Rule: <a href=RULE-RATE.txt>RULE-RATE.txt</a>; "
           "table: <a href=table.txt>table.txt</a>, <a href=table.json>table.json</a>.</p>"]
    if (X / "pose.html").exists():
        out.append("<p><b>Pose jump at frames 1-2</b> (count per seed, one sheet per seed of frames 0-11 with an AI look): "
                   "<a href=pose.html>pose.html</a>, <a href=pose.txt>pose.txt</a>.</p>")
    if (X / "table.txt").exists():
        out.append("<pre>" + html.escape((X / "table.txt").read_text()) + "</pre>")

    def cell(d, label):
        if d is None:
            return f"<div class=c><b>{html.escape(label)}</b><br><small>not rendered</small></div>"
        e = d["export"]
        return (f"<div class=c><video controls loop muted preload=none src='clips/{d['name']}.mp4'></video><br><b>{html.escape(label)}</b> "
                f"seed {d['seed']}: D {e['r24']['D']} px, travel {e['r48']['T']:.1f} px, {d['seconds']['render_s']:.2f} s"
                f"<br><small>rendered {d['rendered']}, blx04 job {d.get('job')}, tree {d['tree']}</small></div>")  # fmt: skip

    for key in ("3+1", "3+1 LCM"):
        if not by.get(key):
            continue
        out.append(f"<h3>Stream pair: one pass 4 as served (left) against {html.escape(LONG[key])} (right)</h3>")
        for s in SEEDS:
            if s in by.get("SRV", {}) or s in by[key]:
                out.append("<div class=p>" + cell(by.get("SRV", {}).get(s), "as served, one pass 4") + cell(by[key].get(s), key) + "</div>")
    if any(by.get(k) for k in ("S-E", "F-E", "S-L", "F-L")):
        out.append("<h3>Start-picture arms, one pass of 8 forwards: full size Euler, small Euler, full size LCM, small LCM</h3>")
        for s in SEEDS:
            out.append("<div class='p q'>" + "".join(cell(by.get(k, {}).get(s), k) for k in ("F-E", "S-E", "F-L", "S-L")) + "</div>")
    for m, sm in (("M-E", "S-E"), ("M-L", "S-L")):
        if by.get(m):
            out.append(f"<h3>Candidate {m} ({html.escape(LONG[m])}): small pass left, candidate right</h3>")
            for s in SEEDS:
                out.append("<div class=p>" + cell(by.get(sm, {}).get(s), sm) + cell(by[m].get(s), m) + "</div>")
    out.append(f"<p><small>Page made {T.get('made', '')}. No person has watched these clips unless the hand-off says so.</small></p>")
    (X / "index.html").write_text("\n".join(out) + "\n")
    print("page", X / "index.html")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "post":
        do_post(rest[0], set(rest[1:]))
    elif cmd == "table":
        do_table()
    elif cmd == "page":
        do_page()
    else:
        sys.exit(__doc__)
