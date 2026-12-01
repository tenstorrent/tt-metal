#!/usr/bin/env python3
"""t1102 measures, by /home/smarton/fasth3/private/fine-noise/two-pass-request/RULE.txt (written 09:05 PST 12-01, before
any clip of this task was opened, exported or measured). One run, resumable (a number already in a file is not
measured again). Made from tt-project/t1100/m1100.py.

  shimmer   /home/smarton/chat-run/shimmer.py (unchanged, `python -I`, from an empty folder) on the whole frame and on
            the case's fixed window (a lossless crop: hedgehog shelf plants 160,0 512x256, alley right wall 864,64
            320x384) for the one-request clips and, again in this run, their controls: the driver's bicubic and
            trilinear clips (task 1100), the learned-upscaler clip (task 1094), the 8-dense anchor, dddd
  bg        tt-project/t990/bgstab.py, each one-request clip against the 8-dense anchor of its scene
  near      ffmpeg psnr: the one-request clip against the driver's bicubic clip; this head's 4-forward clip against
            task 1086's dddd clip (both crf 17); the sound's level
  stills    frames 0, 40, 80, 100, 120, 160, 200, 242 of every new clip; full-size crops of five clips side by side
  pairs     labelled pairs, full size and 1280 px wide: 8-dense anchor, dddd or the driver's clip left, one request right
export: x264 veryfast crf 17, no sharpen (the served stream recipe), from lossless frames; measures on that export.
"""
import json
import os
import subprocess
import tempfile
import time

R = "/home/smarton/fasth3/data/t1102"
EXP, OUT = f"{R}/exports", f"{R}/measures"
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS, PY, FF = "/home/smarton/chat-run", "/home/smarton/fasth3/tt-metal/python_env/bin/python", "/usr/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CTL = "/home/smarton/fasth3/private/fine-noise/two-pass/clips"  # byte-identical copies of tasks 1094/1100/1066/1086's exports
GIVE = "/home/smarton/fasth3/private/fine-noise/two-pass-request"
WINDOWS = {"c4-s42": (160, 0, 512, 256), "ca-s6": (864, 64, 320, 384)}
LOOK = {"c4-s42": (226, 320), "ca-s6": (800, 64)}  # 448x384 crops for the look: the hedgehog's body, the right wall
FRAMES = (0, 40, 80, 100, 120, 160, 200, 242)
JOB = f"{R}/out/3c029caa2783-v1tm025"
SMALL = f"{EXP}/v1tm025-2p42-1024-fl-c4-s42.mp4"  # 1024x768: the centre crop, so the hedgehog window starts at x 0


def clip_of(kind, cs):
    return {"req": f"{EXP}/v1tm025-2p-fl-{cs}.mp4", "reqtri": f"{EXP}/v1tm025-2ptri-fl-{cs}.mp4", "d4": f"{EXP}/v1tm025-d4-fl-{cs}.mp4",
            "bic": f"{CTL}/v1tm025-2p-bic-fl-{cs}.mp4", "tri": f"{CTL}/v1tm025-2p-tri-fl-{cs}.mp4",
            "learned": f"{CTL}/v1tm025-2p-046-fl-{cs}.mp4", "anchor": f"{CTL}/anchor8-dense-{cs}.mp4",
            "dddd": f"{CTL}/dddd-1344-{cs}.mp4"}[kind]


# the cells' clips first, then the side rows
KINDS = {"c4-s42": ("req", "bic", "anchor", "dddd", "learned", "tri", "d4"), "ca-s6": ("req", "bic", "anchor", "dddd", "learned", "tri", "reqtri")}
NEW = (("req", "c4-s42"), ("req", "ca-s6"), ("reqtri", "ca-s6"), ("d4", "c4-s42"))
LABEL = {"req": "ONE REQUEST two-pass 896x512 8 lcm + bicubic + 3 lcm dense", "reqtri": "ONE REQUEST two-pass, trilinear",
         "bic": "driver two calls, bicubic (task 1100)", "learned": "driver two calls, learned upscaler (task 1094)",
         "anchor": "8 dense forwards one pass (task 1066)", "dddd": "dddd 4 dense forwards (task 1086)"}


def stamp():
    return time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))


def load(path):
    return [json.loads(ln) for ln in open(path) if ln.strip()] if os.path.exists(path) else []


def add(name, rec):
    with open(f"{OUT}/{name}", "a") as f:
        f.write(json.dumps(rec) + "\n")


def tool(scr, *cmd):
    p = subprocess.run([PY, "-I", *cmd], capture_output=True, text=True, cwd=scr)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {p.stderr[-600:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def ff(*args):
    subprocess.run([FF, "-v", "error", "-y", *args], check=True)


def probe(clip):
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,nb_read_frames,r_frame_rate", "-of", "csv=p=0", clip], capture_output=True, text=True)
    return p.stdout.strip()


def step(what, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - one failed side step does not hold the others
        print(f"{stamp()} {what} failed: {str(e)[-500:]}", flush=True)


def text(t):
    return f"drawtext=fontfile={FONT}:text='{t}':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6"


def shimmer_one(cid, kind, cs, clip, box, size="1344,768"):
    if cid in {m["id"] for m in load(f"{OUT}/measures.jsonl")}:
        return
    got = probe(clip)
    if not got.startswith(f"{size},24/1,243"):
        raise SystemExit(f"{cid}: {clip} is not {size}, 24 fps, 243 frames: {got!r}")
    with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
        x, y, w, h = box
        crop = f"{OUT}/crops/{cid}.win.mp4"
        ff("-i", clip, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast",
           "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4", crop)
        rec = {"id": cid, "kind": kind, "case": cs, "clip": clip, "at": stamp(), "probe": got, "window_box": list(box),
               "full": tool(scr, f"{TOOLS}/shimmer.py", clip), "window": tool(scr, f"{TOOLS}/shimmer.py", crop),
               "load1": round(os.getloadavg()[0], 1)}
    add("measures.jsonl", rec)
    print(f"{stamp()} shimmer {cid}: whole {rec['full']} window {rec['window']}", flush=True)


def shimmer(kinds):
    for cs in WINDOWS:
        for kind in KINDS[cs]:
            if kind in kinds:
                shimmer_one(f"{kind}-{cs}", kind, cs, clip_of(kind, cs), WINDOWS[cs])


def times():
    """Each request's time by stage from the driver's own record (seconds)."""
    out = {}
    for r in load(f"{JOB}/results.jsonl"):
        sec, dec = r.get("sections_s") or {}, r.get("decode_profile") or {}
        out[r["name"]] = {
            "job": r.get("job"), "settings": r.get("settings"), "size": [r.get("width"), r.get("height")], "prompt": sec.get("encoder"),
            "frames": sec.get("vae_encode"), "forwards": r.get("step_s"), "first_forwards": r.get("first_forwards"),
            "denoising": sec.get("denoising"), "audio": sec.get("audio"), "decode": sec.get("vae"), "decode_device": dec.get("device"),
            "call": r.get("render_s"), "to_first_forward": r.get("to_denoise_s"), "cache_misses": r.get("cache_misses"),
            "steady": not r.get("not_steady"), "load1": r.get("load1"), "crc32": r.get("crc32"), "at": r.get("pst")}
    json.dump(out, open(f"{OUT}/times.json", "w"), indent=1)


def stills():
    todo = [(f"{k}-{cs}", clip_of(k, cs)) for k, cs in NEW] + [("req1024-c4-s42", SMALL)]
    for cid, clip in todo:
        for half, frames in (("a", FRAMES[:4]), ("b", FRAMES[4:])):  # two sheets a clip, four frames each at 960 px
            path = f"{OUT}/stills/{cid}.{half}.jpg"
            if not os.path.exists(path):
                ff("-i", clip, "-an", "-vf", "select='" + "+".join(f"eq(n,{n})" for n in frames) + "',scale=960:-2,tile=2x2",
                   "-vsync", "0", "-frames:v", "1", "-q:v", "3", path)
    for cs, (lx, ly) in LOOK.items():
        for n in (40, 100, 120, 200):  # full-size crops, five clips side by side: the softness look
            path = f"{OUT}/stills/look-{cs}.f{n}.jpg"
            if os.path.exists(path):
                continue
            kinds, ins, parts = ("anchor", "dddd", "learned", "bic", "req"), [], []
            for i, kind in enumerate(kinds):
                ins += ["-i", clip_of(kind, cs)]
                small = f"drawtext=fontfile={FONT}:text='{kind}':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6"
                parts.append(f"[{i}:v]select='eq(n,{n})',crop=448:384:{lx}:{ly},{small}[v{i}]")
            vf = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(kinds))) + f"hstack=inputs={len(kinds)}[v]"
            ff(*ins, "-filter_complex", vf, "-map", "[v]", "-vsync", "0", "-frames:v", "1", "-q:v", "2", path)
    print(f"{stamp()} stills made", flush=True)


def bg():
    for kind, cs in NEW[:3]:
        cid = f"{kind}-{cs}"
        if os.path.exists(f"{OUT}/bg/{cid}.jsonl"):
            continue
        with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
            with open(f"{scr}/pairs.txt", "w") as f:
                f.write(f"{cid} {clip_of('anchor', cs)} {clip_of(kind, cs)}\n")
            p = subprocess.run([PY, f"{HERE}/../t990/bgstab.py", "--pairs", f"{scr}/pairs.txt", "--out",
                                f"{OUT}/bg/{cid}.jsonl.tmp", "--viz", f"{OUT}/bg/viz"], cwd=scr, capture_output=True, text=True)
            if p.returncode:
                raise RuntimeError(p.stderr[-500:])
            os.replace(f"{OUT}/bg/{cid}.jsonl.tmp", f"{OUT}/bg/{cid}.jsonl")
        r = json.loads(open(f"{OUT}/bg/{cid}.jsonl").read().splitlines()[-1])
        print(f"{stamp()} background {cid}: " + json.dumps({k: (({kk: vv for kk, vv in v.items() if kk != 'series'}) if isinstance(v, dict) else v)
                                                           for k, v in r.items() if k not in ('dense_clip', 'arm_clip')})[:900], flush=True)


def psnr(a, b):
    p = subprocess.run([FF, "-v", "info", "-i", a, "-i", b, "-an", "-lavfi", "psnr", "-threads", "4", "-f", "null", "-"],
                       capture_output=True, text=True)
    line = [ln for ln in p.stderr.splitlines() if "PSNR" in ln and "average" in ln]
    return line[-1].split("]", 1)[-1].strip() if line else None


def near():
    import numpy as np

    done = {m["id"] for m in load(f"{OUT}/near.jsonl")}
    rows = [(f"req-{cs}", clip_of("req", cs), clip_of("bic", cs), "the driver's bicubic two-pass clip (task 1100), both crf 17") for cs in WINDOWS]
    rows.append(("d4-c4-s42", clip_of("d4", "c4-s42"), clip_of("dddd", "c4-s42"), "task 1086's dddd clip (ltx-rt 8f79ff9811f4, another build), both crf 17"))
    rows.append(("reqtri-ca-s6", clip_of("reqtri", "ca-s6"), clip_of("req", "ca-s6"), "the one-request bicubic clip, both crf 17"))
    for cid, a, b, what in rows:
        if cid not in done:
            rec = {"id": cid, "against": what, "at": stamp(), "psnr": psnr(a, b)}
            add("near.jsonl", rec)
            print(f"{stamp()} near {cid}: {rec}", flush=True)
    if "sound" not in done:
        rec = {"id": "sound", "at": stamp()}
        for r in load(f"{JOB}/results.jsonl"):
            x = np.load(f"{JOB}/{r['name']}.aud.npy").astype("float64")
            rec[r["name"]] = {"shape": list(x.shape), "rms": round(float(np.sqrt((x**2).mean())), 4), "peak": round(float(np.abs(x).max()), 3),
                              "crc": f"{__import__('zlib').crc32(x.tobytes()):08x}"}
        add("near.jsonl", rec)
        print(f"{stamp()} sound: {rec}", flush=True)


def pairs():
    os.makedirs(f"{GIVE}/pairs", exist_ok=True)
    for cs in WINDOWS:
        for kind in ("anchor", "dddd", "bic", "learned"):
            full = f"{GIVE}/pairs/v1tm025-2p-request-{cs}.vs-{kind}.full.mp4"
            if not os.path.exists(full):
                vf = f"[0:v]{text(LABEL[kind])}[a];[1:v]{text(LABEL['req'])}[b];[a][b]hstack=inputs=2[v]"
                ff("-i", clip_of(kind, cs), "-i", clip_of("req", cs), "-filter_complex", vf, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-threads", "4", full + ".tmp.mp4")
                os.replace(full + ".tmp.mp4", full)
            small = full.replace(".full.mp4", ".mp4")
            if kind in ("anchor", "dddd") and not os.path.exists(small):  # the 1280 px pair of the look rule
                ff("-i", full, "-vf", "scale=1280:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                   "-c:a", "copy", "-threads", "4", small + ".tmp.mp4")
                os.replace(small + ".tmp.mp4", small)
    print(f"{stamp()} pairs made", flush=True)


if __name__ == "__main__":
    for d in ("crops", "stills", "bg", "tmp"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    times()
    shimmer(("req", "bic", "anchor"))  # the cells' numbers first
    open(f"{OUT}/cells.ready", "w").write(stamp() + "\n")
    step("stills", stills)
    step("background", bg)
    shimmer(("dddd", "learned", "tri", "reqtri", "d4"))
    step("small", lambda: shimmer_one("req1024-c4-s42", "req1024", "c4-s42", SMALL, (0, 0, 512, 256), "1024,768"))
    step("near", near)
    step("pairs", pairs)
    open(f"{OUT}/all.done", "w").write(stamp() + "\n")
