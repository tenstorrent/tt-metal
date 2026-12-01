#!/usr/bin/env python3
"""t1106 measures, by /home/smarton/fasth3/private/fine-noise/two-pass-upscaler-rows/RULE.txt (written 12:37 PST 12-01,
before the device job ran). One run, resumable. Made from tt-project/t1104/m1104.py, at 1024x768 with task 1101's
windows and crops (tt-project/t1101/m1101.py).

  shimmer  /home/smarton/chat-run/shimmer.py (unchanged, `python -I`, from an empty folder) on the whole frame and the
           case's fixed window (a lossless crop) for: dev (one request, learned upscaler on the device, first pass at
           latent 30x40), host (task 1101's two-call clip P4-640-S2-learned, learned upscaler on the host CPU; measured
           again here), anchor (6 dense forwards), dddd (the preset as served, dense)
  bg       tt-project/t990/bgstab.py: dev and host, each against the dense anchor of its scene
  stills   alley frames 120-200: host | dense anchor | dev (the ghost-outline check)
  pairs    host-upscaled left, device-upscaled right, full size; the clips copied beside them
  shimmer-table.txt  the numbers, dev / host ratios and the rule's verdict
"""
import json
import os
import shutil
import subprocess
import tempfile
import time

R = "/home/smarton/fasth3/data/t1106"
EXP, OUT = f"{R}/exports", f"{R}/measures"
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS, PY, FF = "/home/smarton/chat-run", "/home/smarton/fasth3/tt-metal/python_env/bin/python", "/usr/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CTL = "/home/smarton/fasth3/private/streaming/shimmer-dense/clips"  # task 1101's controls at 1024x768
HOST = "/home/smarton/fasth3/data/t1101/exports"
GIVE = "/home/smarton/fasth3/private/fine-noise/two-pass-upscaler-rows"
WINDOWS = {"c4-s42": (0, 0, 512, 256), "ca-s6": (704, 64, 320, 384)}  # task 1101's 1024x768 windows
LOOK = (576, 64)  # task 1101's 448x384 alley crop at 1024x768
GHOST = (120, 140, 160, 180, 200)
KINDS = ("dev", "host", "anchor", "dddd")
LABEL = {"dev": "DEVICE learned upscaler, one request (task 1106)", "host": "HOST learned upscaler, two calls (task 1101)"}


def clip_of(kind, cs):
    return {"dev": f"{EXP}/v1tm025-2pl-1024-fl-{cs}.mp4", "host": f"{HOST}/v1tm025-2p-l-p4x640-s2-fl-{cs}.mp4",
            "anchor": f"{CTL}/dense6-1024-{cs}.mp4", "dddd": f"{CTL}/dddd-1024-{cs}.mp4"}[kind]


def stamp():
    return time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))


def load(path):
    return [json.loads(ln) for ln in open(path) if ln.strip()] if os.path.exists(path) else []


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
        print(f"{stamp()} {what} failed: {str(e)[-500:]}", flush=True)


def text(t):
    return f"drawtext=fontfile={FONT}:text='{t}':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6"


def shimmer_one(kind, cs):
    cid, clip, (x, y, w, h) = f"{kind}-{cs}", clip_of(kind, cs), WINDOWS[cs]
    if cid in {m["id"] for m in load(f"{OUT}/measures.jsonl")}:
        return
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,nb_read_frames,r_frame_rate", "-of", "csv=p=0", clip], capture_output=True, text=True)
    if not p.stdout.strip().startswith("1024,768,24/1,243"):
        raise SystemExit(f"{cid}: {clip} is not 1024x768, 24 fps, 243 frames: {p.stdout!r}")
    with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
        crop = f"{OUT}/crops/{cid}.win.mp4"
        ff("-i", clip, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
           "-pix_fmt", "yuv420p", "-threads", "4", crop)
        rec = {"id": cid, "kind": kind, "case": cs, "clip": clip, "at": stamp(), "window_box": [x, y, w, h],
               "full": tool(scr, f"{TOOLS}/shimmer.py", clip), "window": tool(scr, f"{TOOLS}/shimmer.py", crop),
               "load1": round(os.getloadavg()[0], 1)}
    with open(f"{OUT}/measures.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{stamp()} shimmer {cid}: whole {rec['full']} window {rec['window']}", flush=True)


def table():
    m = {r["id"]: r for r in load(f"{OUT}/measures.jsonl")}
    p90 = lambda r, part: float(r[part]["shimmer_p90"])  # noqa: E731
    lines, ok = [f"shimmer_p90 whole frame / fixed window, measured {stamp()} in one run (tt-project/t1106/m1106.py)"], True
    for cs in WINDOWS:
        for kind in KINDS:
            r = m.get(f"{kind}-{cs}")
            if r:
                lines.append(f"  {cs:7} {kind:7} {p90(r, 'full'):.4f} / {p90(r, 'window'):.4f}   {os.path.basename(r['clip'])}")
        d, h = m.get(f"dev-{cs}"), m.get(f"host-{cs}")
        if not (d and h):
            ok = None
            continue
        ratios = [p90(d, part) / max(p90(h, part), 1e-9) for part in ("full", "window")]
        ok = ok and all(x <= 1.10 for x in ratios)
        lines.append(f"  {cs:7} device / host: {ratios[0]:.3f}x whole frame, {ratios[1]:.3f}x window (rule: both at or under 1.10x)")
    lines.append("RULE verdict: " + {True: "same as the host upscaler (both numbers, both scenes at or under 1.10x)",
                                     False: "MISS: over 1.10x somewhere; a proposal, not 'same'", None: "not all clips measured"}[ok])
    open(f"{OUT}/shimmer-table.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def bg():
    for kind in ("dev", "host"):
        for cs in WINDOWS:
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


def stills():
    clips = (("host learned", clip_of("host", "ca-s6")), ("dense anchor", clip_of("anchor", "ca-s6")), ("DEVICE learned", clip_of("dev", "ca-s6")))
    for n in GHOST:
        x, y = LOOK
        path = f"{GIVE}/ghost-ca-s6.f{n}.jpg"
        if os.path.exists(path):
            continue
        ins, parts = [], []
        for i, (kind, clip) in enumerate(clips):
            ins += ["-i", clip]
            small = f"drawtext=fontfile={FONT}:text='{kind} f{n}':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6"
            parts.append(f"[{i}:v]select='eq(n,{n})',crop=448:384:{x}:{y},{small}[v{i}]")
        vf = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(3)) + "hstack=inputs=3[v]"
        ff("-threads", "4", *ins, "-filter_complex", vf, "-map", "[v]", "-vsync", "0", "-frames:v", "1", "-q:v", "2", path)
    print(f"{stamp()} stills made", flush=True)


def pairs():
    for cs in WINDOWS:
        for kind in ("dev", "host"):
            dst = f"{GIVE}/clips/{kind}-{os.path.basename(clip_of(kind, cs))}"
            if not os.path.exists(dst):
                shutil.copyfile(clip_of(kind, cs), dst + ".tmp")
                os.replace(dst + ".tmp", dst)
        full = f"{GIVE}/pairs/v1tm025-2p-learned-1024-{cs}.host-left.device-right.mp4"
        if not os.path.exists(full):
            vf = f"[0:v]{text(LABEL['host'])}[a];[1:v]{text(LABEL['dev'])}[b];[a][b]hstack=inputs=2[v]"
            ff("-i", clip_of("host", cs), "-i", clip_of("dev", cs), "-filter_complex", vf, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-threads", "4", full + ".tmp.mp4")
            os.replace(full + ".tmp.mp4", full)
    print(f"{stamp()} pairs made", flush=True)


if __name__ == "__main__":
    for d in (f"{OUT}/crops", f"{OUT}/bg", f"{OUT}/tmp", f"{GIVE}/clips", f"{GIVE}/pairs"):
        os.makedirs(d, exist_ok=True)
    for kind in KINDS[:2]:  # the rule's numbers first
        for cs in WINDOWS:
            shimmer_one(kind, cs)
    table()
    step("stills", stills)
    step("pairs", pairs)
    step("background", bg)
    for kind in KINDS[2:]:
        for cs in WINDOWS:
            step(f"shimmer {kind}-{cs}", lambda: shimmer_one(kind, cs))
    table()
    open(f"{OUT}/all.done", "w").write(stamp() + "\n")
