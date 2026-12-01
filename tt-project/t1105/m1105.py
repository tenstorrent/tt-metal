#!/usr/bin/env python3
"""t1105 measures, by /home/smarton/fasth3/private/fine-noise/two-pass-seeds/RULE.txt (written 11:46 PST 12-01 before any
clip; remark 11:58 PST and addition 12:10 PST, both before any clip). Resumable. Made from tt-project/t1104/m1104.py.

  m1105.py ref    export and shimmer of the reference clips (hedgehog seed 42, alley seed 6: each arm and dddd), then
                  per size: time by stage, shimmer beside task 1101's numbers, the choice of the addition's point 3 ->
                  out/choice-<W>.json (the driver of the next job reads it), report-ref-<W>.txt, measures/ref-<W>.done
  m1105.py rest   export and shimmer of every other kept clip, then per (dddd, arm) pair of a scene and seed: first
                  pass (PSNR, PCC, sound cosine), sound quality, stills, playable pairs, background (t990/bgstab.py)

  export   x264 veryfast crf 17, no sharpen, aac 192k, straight from the job's raw yuv420p frames (size and crc32
           checked against the job's record), the raw file deleted after the export's frame count is checked
  shimmer  /home/smarton/chat-run/shimmer.py (unchanged, `python -I`, from an empty folder) on the whole frame and on
           the scene's fixed window (a lossless crop of the export)
"""
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import wave
import zlib

import numpy as np

R = os.environ.get("T1105_R", "/home/smarton/fasth3/data/t1105")  # the two overrides are for the dry run on made-up clips
O, EXP, OUT = f"{R}/out", f"{R}/exports", f"{R}/measures"
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS, PY, FF = "/home/smarton/chat-run", "/home/smarton/fasth3/tt-metal/python_env/bin/python", "/usr/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GIVE = os.environ.get("T1105_GIVE", "/home/smarton/fasth3/private/fine-noise/two-pass-seeds")
REP = os.environ.get("T1105_GIVE", HERE)  # where the report text goes
HEIGHT, FRAMES = 768, 243
SCENE = {"4": "hedgehog", "a": "alley", "x": "ex1"}
REF = (("4", 42), ("a", 6))
LIMIT = {1344: 9.3, 1024: 7.0}
ARMS = {1344: ("arm", "up"), 1024: ("arm",)}
LOW = {(1344, "arm"): 672, (1344, "up"): 896, (1024, "arm"): 640, (1024, "up"): 768}
FIRST = {(1344, "arm"): "672x384, latent 24x42", (1344, "up"): "896x512, latent 32x56",
         (1024, "arm"): "640x480, latent 30x40", (1024, "up"): "768x576, latent 36x48"}
WINDOWS = {(1344, "4"): (160, 0, 512, 256), (1344, "a"): (864, 64, 320, 384), (1344, "x"): (768, 384, 576, 320),
           (1024, "4"): (0, 0, 512, 256), (1024, "a"): (704, 64, 320, 384), (1024, "x"): (608, 384, 416, 320)}
BOX = {120: (560, 320), 140: (580, 330), 160: (590, 340), 180: (620, 370), 200: (640, 384)}  # 448x384 at 1344x768
LOOK = (0, 40, 80, 100, 120, 160, 200, 242)
HEAD_IS = {1344: "task #1104's landing on ltx-rt", 1024: "task #1106's head with the row fix (on ltx-rt since 13:57 PST 12-01, with one more upscaler commit above it)"}
LIKE = {1344: "another first-pass size, so not like for like", 1024: "the same first-pass size; one request here, two calls there"}
# task 1101: one seed, two calls, the learned upscale on the host CPU; shimmer_p90 whole frame / window
T1101 = {1344: {"recipe": "P4-736-S2-learned (first pass 736x416)", "stages_s": 8.13,
                "4": ((0.014, 0.009), (0.028, 0.025)), "a": ((0.146, 0.164), (0.168, 0.195))},
         1024: {"recipe": "P4-640-S2-learned (first pass 640x480)", "stages_s": 6.99,
                "4": ((0.018, 0.007), (0.028, 0.017)), "a": ((0.110, 0.147), (0.138, 0.204))}}


def label(width, kind):
    return "dddd" if kind == "d4" else f"P4-{LOW[(width, kind)]}-S2-learned"


def name_of(width, kind, case, seed):
    return f"{'d4' if kind == 'd4' else f'p4s2l{LOW[(width, kind)]}'}-{width}-c{case}-s{seed}"


def stamp():
    return time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))


def load(path):
    return [json.loads(ln) for ln in open(path) if ln.strip()] if os.path.exists(path) else []


def append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def kept():
    """{name: the job's record} of every kept clip (the last row of a name wins)."""
    return {r["name"]: r for r in load(f"{O}/results.jsonl") if r.get("kept")}


def tool(scr, *cmd):
    p = subprocess.run([PY, "-I", *cmd], capture_output=True, text=True, cwd=scr)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {p.stderr[-600:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def ff(*args):
    subprocess.run([FF, "-v", "error", "-y", *args], check=True)


def step(what, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - one failed side step does not hold the others
        print(f"{stamp()} {what} FAILED: {str(e)[-500:]}", flush=True)
        append(f"{OUT}/failed.jsonl", {"what": what, "at": stamp(), "error": str(e)[-500:]})


def probe(clip):
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,nb_read_frames,r_frame_rate", "-of", "csv=p=0", clip], capture_output=True, text=True)
    return p.stdout.strip()


def export(rec):
    name, w = rec["name"], rec["width"]
    raw, aud, clip = f"{O}/{name}.yuv", f"{O}/{name}.aud.npy", f"{EXP}/{name}.mp4"
    if name in {r["name"] for r in load(f"{EXP}/index.jsonl")}:
        return True
    if not os.path.exists(raw):
        return False
    want = [FRAMES, HEIGHT * 3 // 2, w]
    if rec["raw"]["shape"] != want or os.path.getsize(raw) != math.prod(want):
        raise RuntimeError(f"{name}: raw frames are {rec['raw']['shape']}, {os.path.getsize(raw)} bytes; wanted {want}")
    crc = 0
    with open(raw, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    if f"{crc:08x}" != rec["crc32"]:
        raise RuntimeError(f"{name}: raw frames crc {crc:08x} is not the job's {rec['crc32']}")
    x = np.load(aud)
    x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    wav = f"{EXP}/wav/{name}.wav"
    with wave.open(wav, "wb") as f:
        f.setnchannels(pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(int(rec["sampling_rate"]))
        f.writeframes(pcm.tobytes())
    tmp = f"{EXP}/{name}.tmp.mp4"
    ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{HEIGHT}", "-r", "24", "-i", raw, "-i", wav, "-map", "0:v", "-map", "1:a",
       "-c:a", "aac", "-b:a", "192k", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4", tmp)
    got = probe(tmp)
    if not got.startswith(f"{w},{HEIGHT},24/1,{FRAMES}"):
        raise RuntimeError(f"{name}: the export is not {w}x{HEIGHT}, 24 fps, {FRAMES} frames: {got!r}")
    os.replace(tmp, clip)
    append(f"{EXP}/index.jsonl", {"name": name, "arm": rec["arm"], "flag": rec["flag"], "case": rec["case"], "seed": rec["seed"],
                                  "width": w, "crc32": rec["crc32"], "job": rec.get("job"), "commit": rec.get("commit"),
                                  "clip": clip, "bytes": os.path.getsize(clip), "at": stamp(),
                                  "export": "x264 veryfast crf 17, no sharpen, aac 192k, from the job's raw yuv420p frames"})
    os.remove(raw)
    print(f"{stamp()} export {name}: {os.path.getsize(clip) / 1e6:.1f} MB", flush=True)
    return True


def shimmer(rec):
    name, clip = rec["name"], f"{EXP}/{rec['name']}.mp4"
    x, y, w, h = WINDOWS[(rec["width"], rec["case"])]
    if name in {m["id"] for m in load(f"{OUT}/measures.jsonl")} or not os.path.exists(clip):
        return
    with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
        crop = f"{OUT}/crops/{name}.win.mp4"
        ff("-i", clip, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
           "-pix_fmt", "yuv420p", "-threads", "4", crop)
        m = {"id": name, "arm": rec["arm"], "case": rec["case"], "seed": rec["seed"], "width": rec["width"], "clip": clip,
             "at": stamp(), "window_box": [x, y, w, h], "full": tool(scr, f"{TOOLS}/shimmer.py", clip),
             "window": tool(scr, f"{TOOLS}/shimmer.py", crop), "load1": round(os.getloadavg()[0], 1)}
    append(f"{OUT}/measures.jsonl", m)
    print(f"{stamp()} shimmer {name}: whole {m['full']} window {m['window']}", flush=True)


def clips_first(rows, names):
    for n in names:
        if n in rows:
            step(f"export {n}", lambda: export(rows[n]))
            step(f"shimmer {n}", lambda: shimmer(rows[n]))


# ---- the reference check ----
def parts_of(rec):
    """One request's wall time in the parts the rule names; they sum to it."""
    sec, st, dp = rec["sections_s"], rec["step_s"], rec.get("decode_profile") or {}
    up = rec["upscale_s"][0] if rec.get("upscale_s") else 0.0
    n1 = rec["first_forwards"]
    p = {"prompt": sec.get("encoder", 0.0), "frames": sec.get("vae_encode", 0.0), "first pass": sum(st[:n1]), "upscaler": up,
         "second pass": sum(st[n1:]) - up, "denoise rest": sec["denoising"] - rec["step_end_s"][-1], "sound": sec.get("audio", 0.0)}
    dev = dp.get("device", 0.0)
    join = sum(dp.get(k, 0.0) for k in ("readback_join", "blend", "concat", "stitch"))
    p.update({"decode device": dev, "decode joining": join, "decode other": sec.get("vae", 0.0) - dev - join})
    known = ("encoder", "vae_encode", "denoising", "audio", "vae")
    p["rest"] = rec["wall_s"] - sum(sec[k] for k in known if k in sec)
    p["_first"] = st[:n1]
    p["_second"] = [st[n1] - up, *st[n1 + 1:]] if len(st) > n1 else []
    return p


def time_of(recs):
    """Median, mean, min, max, count and the mean parts of the steady clips among `recs`."""
    good = [r for r in recs if not r.get("not_steady")]
    if not good:
        return None
    ts, ps = [r["render_s"] for r in good], [parts_of(r) for r in good]
    mean = {k: statistics.mean(p[k] for p in ps) for k in ps[0] if not k.startswith("_")}
    each = {k: [statistics.mean(v) for v in zip(*(p[k] for p in ps))] for k in ("_first", "_second")}
    return {"median": round(statistics.median(ts), 2), "mean": round(statistics.mean(ts), 3), "min": min(ts), "max": max(ts),
            "n": len(ts), "parts": mean, "each": each, "sum_check": round(sum(mean.values()) - statistics.mean(ts), 3),
            "load1": [r.get("load1") for r in good], "names": [r["name"] for r in good]}


def time_line(t):
    p, e = t["parts"], t["each"]
    fw = lambda xs: ", ".join(f"{x:.2f}" for x in xs)  # noqa: E731
    s = f"{t['median']:.2f} s = prompt {p['prompt']:.2f} + frames {p['frames']:.2f} + first pass {p['first pass']:.2f} ({fw(e['_first'])})"
    if e["_second"]:
        s += f" + upscaler {p['upscaler']:.2f} + second pass {p['second pass']:.2f} ({fw(e['_second'])})"
    s += (f" + sound {p['sound']:.2f} + decode {p['decode device'] + p['decode joining'] + p['decode other']:.2f}"
          f" (device {p['decode device']:.2f}, host joining {p['decode joining']:.2f})"
          f" + rest {p['denoise rest'] + p['rest']:.2f}")
    return s + f"; {t['n']} clips, {t['min']:.2f} to {t['max']:.2f} s"


def p90(m):
    return round(float(m["full"]["shimmer_p90"]), 3), round(float(m["window"]["shimmer_p90"]), 3)


def ref(width):
    """The reference check of one size, once all its reference clips are measured. Returns True when it is written."""
    rows, kinds = kept(), (*ARMS[width], "d4")
    names = {(k, c, s): name_of(width, k, c, s) for k in kinds for c, s in REF}
    if not any(n in rows for n in names.values()) or os.path.exists(f"{OUT}/ref-{width}.done"):
        return os.path.exists(f"{OUT}/ref-{width}.done")
    clips_first(rows, names.values())
    meas = {m["id"]: m for m in load(f"{OUT}/measures.jsonl")}
    missing = [n for n in names.values() if n not in meas]
    lim, t11 = LIMIT[width], T1101[width]
    times = {k: time_of([rows[names[(k, c, s)]] for c, s in REF if names[(k, c, s)] in rows]) for k in kinds}
    sh = {(k, c): p90(meas[names[(k, c, s)]]) for k in kinds for c, s in REF if names[(k, c, s)] in meas}
    jobs = sorted({str(rows[n].get("job")) for n in names.values() if n in rows})
    commits = sorted({str(rows[n].get("commit"))[:12] for n in names.values() if n in rows})
    L = [f"Shimmer fix, short two-pass as ONE request with the upscaler on the device (task #1105), {width}x{HEIGHT}: the reference "
         f"pair is measured ({stamp()}; blx04 job {', '.join(jobs)}, commit {', '.join(commits)}, {HEAD_IS[width]}; Mystic 0.25, "
         f"10 s with sound, start and last frame, every forward dense (H3_SOL_ATTN=0 at load); export x264 veryfast crf 17, no sharpen)."]
    if width == 1344:
        L.append("Not rendered: task #1101's first pass 736x416 (latent 26x46). The device upscaler takes only latent heights that split "
                 "over the 4 mesh rows, and one scale gives no 26x46. Rendered instead: the size below it (672x384) and the one above (896x512).")
    else:
        L.append("The arm is the task's own, task #1101's first-pass size 640x480 (latent 30x40): task #1106's row fix lets the device "
                 "upscaler take a height that does not split over the 4 mesh rows (its parity check passed, blx04 job 990).")
    L.append(f"Time of one request, steady clips, by stage (limit {lim} s):")
    fits = {}
    for k in kinds:
        t = times[k]
        if t is None:
            L.append(f"  {label(width, k)}: no steady clip ({[rows[n].get('not_steady') for n in names.values() if n in rows and rows[n]['arm'] == k]})")
            continue
        word = ""
        if k != "d4":
            fits[k] = t["median"] <= lim
            word = ": FITS" if fits[k] else f": OVER by {t['median'] - lim:.2f} s"
            word += f" (first pass {FIRST[(width, k)]})"
        else:
            word = " (what streams render now)"
        L.append(f"  {label(width, k)}{word}: {time_line(t)}")
    L.append("shimmer_p90, whole frame / window (the worst tenth; lower is steadier):")
    over = {k: [] for k in ARMS[width]}
    for c, s in REF:
        d = sh.get(("d4", c))
        row = [f"  {SCENE[c]} seed {s}:"]
        for k in kinds:
            v = sh.get((k, c))
            row.append(f"{label(width, k)} {v[0]:.3f} / {v[1]:.3f}" if v else f"{label(width, k)} not run")
            if k != "d4" and v and d:
                over[k].append(v[0] > d[0] and v[1] > d[1])
                near = [w for w, a, b in (("whole frame", v[0], d[0]), ("window", v[1], d[1])) if abs(a - b) <= 0.001]
                if near:
                    row[-1] += f" (at the line on {' and '.join(near)})"
        a, b = t11[c]
        gap = "; ".join(f"{label(width, k)} {sh[(k, c)][0] - a[0]:+.3f} / {sh[(k, c)][1] - a[1]:+.3f}" for k in ARMS[width] if (k, c) in sh)
        gap += f", dddd {d[0] - b[0]:+.3f} / {d[1] - b[1]:+.3f}" if d else ""
        L.append(", ".join(row).replace(":,", ":") + f". Task #1101, {t11['recipe']}, two calls with the host upscaler, one seed: "
                 f"{a[0]:.3f} / {a[1]:.3f} beside its dddd {b[0]:.3f} / {b[1]:.3f}. Gap to task #1101's arm ({LIKE[width]}): {gap}.")
    # the choice (addition 12:10 PST, point 3): fits, and not over dddd on both numbers in both scenes
    cand = [k for k in ARMS[width] if fits.get(k) and len(over[k]) == len(REF) and not all(over[k])]
    arm, why = None, ""
    if missing:
        why = f"not all reference clips exist ({', '.join(missing)} not run): no choice yet"
    elif not cand:
        bad = "; ".join(f"{label(width, k)} " + ("is over the limit" if not fits.get(k) else "is over dddd on both numbers in both scenes")
                        for k in ARMS[width])
        why = f"stop condition: {bad}. No further seeds at this size; a proposal with these numbers follows."
    else:
        cand.sort(key=lambda k: (sh[(k, "4")][0], times[k]["median"]))
        if len(cand) > 1 and abs(sh[(cand[0], "4")][0] - sh[(cand[1], "4")][0]) <= 0.001:
            cand.sort(key=lambda k: times[k]["median"])
            why = "a tie on the hedgehog whole-frame number (within 0.001): the faster"
        elif len(cand) > 1:
            why = "both qualify: the lower hedgehog whole-frame number"
        else:
            other = [k for k in ARMS[width] if k != cand[0]]
            why = "the only arm that fits the limit and is not over dddd on both numbers in both scenes" + (
                f" ({label(width, other[0])} " + ("is over the limit" if not fits.get(other[0]) else "is over dddd on both numbers in both scenes") + ")"
                if other else "")
        arm = cand[0]
    if width == 1344:
        L.append(f"Choice (rule addition 12:10 PST, written before any clip): " + (f"the other seeds go to {label(width, arm)}: {why}." if arm else why))
        L.append("Next: the other seeds of the chosen arm and of dddd (hedgehog, alley, ex1; 5 seeds a scene), then the table of this size."
                 if arm else "Next: the proposal with these numbers and the playable pairs.")
    else:
        t = times.get("arm")
        L.append((f"Stop condition (time at or under {lim} s; not over dddd on both numbers in both scenes): not met, the other seeds of "
                  f"{label(width, arm)} and of dddd count ({why})." if arm else why[:1].upper() + why[1:])
                 + (f" Its time is {'inside' if fits.get('arm') else 'over'} the {lim} s limit by {abs(t['median'] - lim):.2f} s." if t else ""))
        L.append("Next: the other seeds (hedgehog, alley, ex1; 5 seeds a scene) were rendered in the same job where its time gate let them; "
                 "then the table of this size." if arm else "Next: the proposal with these numbers and the playable pairs; no further seeds at this size.")
    L.append("These are two clips a kind, measured by a program; no person and no AI has looked at them yet. Nothing changes in serving.")
    L.append(f"Rule, written first: {GIVE}/RULE.txt")
    rec = {"width": width, "at": stamp(), "jobs": jobs, "commits": commits, "times": times, "shimmer": {f"{k}-c{c}": v for (k, c), v in sh.items()},
           "fits": fits, "over_both_in_scene": over, "arm": arm, "why": why, "missing": missing}
    open(f"{OUT}/ref-{width}.json", "w").write(json.dumps(rec, indent=1) + "\n")
    open(f"{REP}/report-ref-{width}.txt.tmp", "w").write("\n".join(L) + "\n")
    os.replace(f"{REP}/report-ref-{width}.txt.tmp", f"{REP}/report-ref-{width}.txt")
    print("\n".join(L), flush=True)
    if missing:
        return False
    if True:  # both sizes: a later job of the same cell reads the choice
        open(f"{O}/choice-{width}.json.tmp", "w").write(json.dumps({"arm": arm, "why": why, "at": stamp()}) + "\n")
        os.replace(f"{O}/choice-{width}.json.tmp", f"{O}/choice-{width}.json")
    open(f"{OUT}/ref-{width}.done", "w").write(stamp() + "\n")
    return True


# ---- the rest ----
def pairs_of(rows):
    """(arm record, dddd record) of every exported pair of the same size, scene and seed; reference pairs first."""
    done = {r["name"] for r in load(f"{EXP}/index.jsonl")}
    out = []
    for r in rows.values():
        d = name_of(r["width"], "d4", r["case"], r["seed"])
        if r["arm"] != "d4" and r["name"] in done and d in done and d in rows:
            out.append((r, rows[d]))
    return sorted(out, key=lambda p: (p[0]["width"] != 1344, (p[0]["case"], p[0]["seed"]) not in REF, p[0]["case"], p[0]["seed"], p[0]["arm"]))


def luma(clip, w):
    p = subprocess.run([FF, "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "gray", "-threads", "4", "-"], capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, HEIGHT, w)


def pcm_of(name):
    with wave.open(f"{EXP}/wav/{name}.wav", "rb") as f:
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, f.getnchannels())
    return x.astype(np.float64) / 32767.0


def first_pass(a, d):
    pid = a["name"]
    if pid in {m["id"] for m in load(f"{OUT}/first.jsonl")}:
        return
    x, y = luma(f"{EXP}/{a['name']}.mp4", a["width"]), luma(f"{EXP}/{d['name']}.mp4", d["width"])
    se = sx = sy = sxx = syy = sxy = 0.0
    for fx, fy in zip(x, y):
        fx, fy = fx.astype(np.float64), fy.astype(np.float64)
        se += float(((fx - fy) ** 2).sum())
        sx, sy, sxx, syy, sxy = sx + fx.sum(), sy + fy.sum(), sxx + (fx * fx).sum(), syy + (fy * fy).sum(), sxy + (fx * fy).sum()
    n = float(x.size)
    pcc = (sxy - sx * sy / n) / math.sqrt(max((sxx - sx * sx / n) * (syy - sy * sy / n), 1e-12))
    u, v = pcm_of(a["name"]).mean(axis=1), pcm_of(d["name"]).mean(axis=1)
    k = min(len(u), len(v))
    cos = float(np.dot(u[:k], v[:k]) / max(np.linalg.norm(u[:k]) * np.linalg.norm(v[:k]), 1e-12))
    m = {"id": pid, "dddd": d["name"], "psnr_luma_db": round(10 * math.log10(255.0 ** 2 / max(se / n, 1e-12)), 2), "pcc_luma": round(float(pcc), 4),
         "sound_cosine": round(cos, 4), "frames": [int(len(x)), int(len(y))], "at": stamp()}
    append(f"{OUT}/first.jsonl", m)
    print(f"{stamp()} first pass {pid}: {m}", flush=True)


def sound(rec):
    name = rec["name"]
    if name in {m["id"] for m in load(f"{OUT}/sound.jsonl")}:
        return
    p = subprocess.run([FF, "-hide_banner", "-nostats", "-i", f"{EXP}/wav/{name}.wav", "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    tail = p.stderr[p.stderr.rfind("Summary:"):]
    num = lambda pat: (lambda mm: float(mm.group(1)) if mm else None)(re.search(pat, tail))  # noqa: E731
    x = pcm_of(name)
    m = {"id": name, "lufs": num(r"I:\s+(-?[\d.]+) LUFS"), "true_peak_dbfs": num(r"Peak:\s+(-?[\d.]+) dBFS"), "lra": num(r"LRA:\s+(-?[\d.]+) LU"),
         "full_scale_share": round(float((np.abs(x) >= 0.9999).mean()), 6), "rms": round(float(np.sqrt((x ** 2).mean())), 5),
         "seconds": round(len(x) / float(rec["sampling_rate"]), 3), "channels": int(x.shape[1]), "at": stamp()}
    append(f"{OUT}/sound.jsonl", m)
    print(f"{stamp()} sound {name}: {m}", flush=True)


def pair_dir(a):
    d = f"{GIVE}/for-the-page/{SCENE[a['case']]}-s{a['seed']}-{a['width']}"
    os.makedirs(d, exist_ok=True)
    return d


def grab(clip, frames, scr, tag):
    sel = "+".join(f"eq(n,{n})" for n in frames)
    ff("-threads", "4", "-i", clip, "-an", "-vf", f"select='{sel}'", "-vsync", "0", f"{scr}/{tag}-%02d.png")
    return {n: f"{scr}/{tag}-{i + 1:02d}.png" for i, n in enumerate(frames)}


def stills(a, d):
    from PIL import Image, ImageDraw, ImageFont
    w, case = a["width"], a["case"]
    base = f"{pair_dir(a)}/{a['name']}"
    if os.path.exists(f"{base}.whole.jpg"):
        return
    frames = sorted(set(LOOK) | (set(BOX) if case == "a" else set()))
    font = ImageFont.truetype(FONT, 18)
    names = ("dddd", label(w, a["arm"]))
    with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
        got = [grab(f"{EXP}/{r['name']}.mp4", frames, scr, t) for r, t in ((d, "d"), (a, "a"))]

        def sheet(rows_, crop, scale, path):
            tiles = []
            for n in rows_:
                for side in (0, 1):
                    im = Image.open(got[side][n]).convert("RGB")
                    if crop:
                        x, y, cw, ch = crop(n)
                        im = im.crop((x, y, x + cw, y + ch))
                    if scale != 1:
                        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
                    dr = ImageDraw.Draw(im)
                    dr.rectangle((0, 0, 12 + 10 * len(names[side]) + 60, 26), fill=(0, 0, 0))
                    dr.text((6, 3), f"{names[side]} f{n}", font=font, fill=(255, 255, 255))
                    tiles.append(im)
            tw, th = tiles[0].size
            out = Image.new("RGB", (2 * tw, th * len(rows_)))
            for i, im in enumerate(tiles):
                out.paste(im, ((i % 2) * tw, (i // 2) * th))
            out.save(path + ".tmp.jpg", quality=92)
            os.replace(path + ".tmp.jpg", path)

        win = WINDOWS[(w, case)]
        sheet((40, 100, 120, 200), lambda n: win, 1, f"{base}.window.jpg")
        if case == "a":
            off = 0 if w == 1344 else 160
            sheet(tuple(BOX), lambda n: (BOX[n][0] - off, BOX[n][1], 448, 384), 1, f"{base}.ghost.jpg")
        sheet((80, 160), None, 1, f"{base}.full-f80-f160.jpg")
        sheet(LOOK[4:], None, 0.5, f"{base}.whole-f120-f242.jpg")
        sheet(LOOK[:4], None, 0.5, f"{base}.whole.jpg")
    print(f"{stamp()} stills {a['name']}", flush=True)


def text(t):
    return f"drawtext=fontfile={FONT}:text='{t}':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6"


def pair_clip(a, d):
    w = a["width"]
    full = f"{GIVE}/pairs/{a['name']}.dddd-left.arm-right.mp4"
    small = f"{GIVE}/pairs/{a['name']}.dddd-left.arm-right.1280.mp4"
    lab = (f"dddd - what streams render now - {SCENE[a['case']]} seed {a['seed']}", f"{label(w, a['arm'])} - one request - seed {a['seed']}")
    for path, tail in ((full, ""), (small, ",scale=1280:-2")):
        if os.path.exists(path):
            continue
        vf = f"[0:v]{text(lab[0])}[a];[1:v]{text(lab[1])}[b];[a][b]hstack=inputs=2{tail}[v]"
        ff("-i", f"{EXP}/{d['name']}.mp4", "-i", f"{EXP}/{a['name']}.mp4", "-filter_complex", vf, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-threads", "4", path + ".tmp.mp4")
        os.replace(path + ".tmp.mp4", path)
    for r in (a, d):
        dst = f"{GIVE}/clips/{r['name']}.mp4"
        if not os.path.exists(dst):
            shutil.copyfile(f"{EXP}/{r['name']}.mp4", dst + ".tmp")
            os.replace(dst + ".tmp", dst)
    print(f"{stamp()} pair {a['name']}", flush=True)


def background(a, d):
    pid = a["name"]
    if os.path.exists(f"{OUT}/bg/{pid}.jsonl"):
        return
    with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
        with open(f"{scr}/pairs.txt", "w") as f:
            f.write(f"{pid} {EXP}/{d['name']}.mp4 {EXP}/{a['name']}.mp4\n")
        p = subprocess.run([PY, f"{HERE}/../t990/bgstab.py", "--pairs", f"{scr}/pairs.txt", "--out", f"{OUT}/bg/{pid}.jsonl.tmp",
                            "--viz", f"{OUT}/bg/viz"], cwd=scr, capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-500:])
        os.replace(f"{OUT}/bg/{pid}.jsonl.tmp", f"{OUT}/bg/{pid}.jsonl")
    r = json.loads(open(f"{OUT}/bg/{pid}.jsonl").read().splitlines()[-1])
    print(f"{stamp()} background {pid}: valid {r.get('valid')} ratio_own {r.get('ratio_own')} ratio_mean {r.get('ratio_mean')}", flush=True)


def rest():
    rows = kept()
    order = sorted(rows.values(), key=lambda r: (r["width"] != 1344, (r["case"], r["seed"]) not in REF, r["case"], r["seed"], r["arm"]))
    clips_first(rows, [r["name"] for r in order])
    for a, d in pairs_of(rows):
        step(f"first pass {a['name']}", lambda: first_pass(a, d))
        for r in (a, d):
            step(f"sound {r['name']}", lambda: sound(r))
        step(f"stills {a['name']}", lambda: stills(a, d))
        step(f"pair {a['name']}", lambda: pair_clip(a, d))
        step(f"background {a['name']}", lambda: background(a, d))
    left = sorted(os.path.basename(p) for p in os.listdir(O) if p.endswith(".yuv"))
    open(f"{OUT}/rest.done", "w").write(f"{stamp()} clips exported {len(load(f'{EXP}/index.jsonl'))}, measured "
                                        f"{len(load(f'{OUT}/measures.jsonl'))}, raw files left {left}\n")
    print(open(f"{OUT}/rest.done").read(), flush=True)


if __name__ == "__main__":
    for d in (f"{EXP}/wav", f"{OUT}/crops", f"{OUT}/bg", f"{OUT}/tmp", f"{GIVE}/pairs", f"{GIVE}/clips", f"{GIVE}/for-the-page"):
        os.makedirs(d, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "ref"
    if mode == "ref":
        for width in (1344, 1024):
            ref(width)
    elif mode == "rest":
        rest()
    else:
        raise SystemExit(__doc__)
