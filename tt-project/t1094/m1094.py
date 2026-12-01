#!/usr/bin/env python3
"""t1094 measures, by /home/smarton/fasth3/private/fine-noise/two-pass/RULE.txt (written before any clip existed).

    m1094.py auto     everything that needs no look: for each new export (and Chili's clips, as delivered)
                      shimmer.py on the whole frame and, for the hedgehog, on the background window of task
                      1086's rule (x 160, y 0, 512 x 256; a lossless crop); stills of frames 0, 100, 242; for each
                      two-pass clip the labelled pair (control left, arm right) and bgstab.py on (control, arm).
                      Writes tt-project/t1094/first.ready once a two-pass clip and its control are measured.
    m1094.py fur      bandnoise.py band b1 in each clip's 128x128 fur window of windows.json (placed by a look at
                      the stills, written before this runs) and on the whole frame.
The chat agent's tools run as they are, `python -I <tool> CLIP`, from an empty folder.
export: x264 veryfast crf 17, no sharpen (the served stream recipe), from lossless frames; measures on that export.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

R = "/home/smarton/fasth3/data/t1094"
EXP, OUT = f"{R}/exports", f"{R}/measures"
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS, PY, FF = "/home/smarton/chat-run", "/home/smarton/fasth3/tt-metal/python_env/bin/python", "/usr/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
WIN = (160, 0, 512, 256)  # hedgehog background window, task 1086's rule
CHILI = {
    "chili-ex4-t2v": "/home/smarton/chili-clips/ex4-t2v-10s_42.mp4",
    "chili-ex4-i2v": "/home/smarton/chili-clips/ex4-i2v-10s_42.mp4",
    "chili-ex1-t2v": "/home/smarton/chili-clips/ex1-t2v-10s_42.mp4",
    "chili-ex1-i2v": "/home/smarton/chili-clips/ex1-i2v-10s_42.mp4",
    "chili-cals4-ex4-t2v": "/home/smarton/chat-run/ref/chili-cals4-ex4-t2v-10s_42.mp4",
    "chili-cals4-ex1-t2v": "/home/smarton/chat-run/ref/chili-cals4-ex1-t2v-10s_42.mp4",
}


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


def clips():
    got = {x["id"]: x["clip"] for x in load(f"{EXP}/index.jsonl")}
    got.update({k: v for k, v in CHILI.items() if os.path.exists(v)})
    ref = f"{R}/ref/ref-2p-030-t-c4-s42-4s.mp4"
    if os.path.exists(ref):
        got["ref-2p-030-t-c4-s42-4s"] = ref
    return got


def hedgehog(cid):
    return "-c4-" in cid or "ex4" in cid


def control_of(cid):  # v1tm025-2p-046-f-c4-s42 -> v1tm025-ctl-f-c4-s42
    file, rest = cid.split("-", 1)
    return f"{file}-ctl-{rest.split('-', 2)[2]}" if rest.startswith("2p-") else None


def step(what, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - one failed side step does not hold the others
        print(f"{stamp()} {what} failed: {str(e)[-500:]}", flush=True)


def auto():
    for d in ("crops", "stills", "pairs", "bg", "tmp"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    all_clips = clips()
    done = {m["id"] for m in load(f"{OUT}/measures.jsonl")}
    for cid, clip in all_clips.items():
        if cid in done:
            continue

        def shimmer(cid=cid, clip=clip):
            with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
                rec = {"id": cid, "clip": clip, "at": stamp(), "full": tool(scr, f"{TOOLS}/shimmer.py", clip)}
                if hedgehog(cid):
                    x, y, w, h = WIN
                    crop = f"{OUT}/crops/{cid}.win.mp4"
                    ff("-i", clip, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast",
                       "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4", crop)
                    rec["window"] = tool(scr, f"{TOOLS}/shimmer.py", crop)
                rec["shimmer_p90"] = rec["full"].get("shimmer_p90")
                rec["window_shimmer_p90"] = rec.get("window", {}).get("shimmer_p90")
                add("measures.jsonl", rec)
                print(f"{stamp()} shimmer {cid}: p90 {rec['shimmer_p90']} window {rec['window_shimmer_p90']}", flush=True)

        def stills(cid=cid, clip=clip):
            last = 242 if "4s" not in cid else 106
            grid = "drawgrid=w=128:h=128:t=1:c=white@0.35"
            ff("-i", clip, "-an", "-vf", f"select='eq(n,0)+eq(n,100)+eq(n,{last})',{grid},scale=672:-2,tile=3x1",
               "-vsync", "0", "-frames:v", "1", "-q:v", "3", f"{OUT}/stills/{cid}.jpg")

        step(f"shimmer {cid}", shimmer)
        step(f"stills {cid}", stills)
    measured = {m["id"] for m in load(f"{OUT}/measures.jsonl")}
    ready = False
    for cid, clip in all_clips.items():
        ctl = control_of(cid)
        if not ctl or ctl not in all_clips or cid not in measured or ctl not in measured:
            continue
        ready = True
        pair = f"{OUT}/pairs/{cid}.mp4"
        if not os.path.exists(pair):

            def make(cid=cid, clip=clip, ctl=ctl, pair=pair):
                arm = cid.split("-")[2]
                text = lambda t: (f"drawtext=fontfile={FONT}:text='{t}':x=16:y=16:fontsize=24:fontcolor=white:"  # noqa: E731
                                  "box=1:boxcolor=black@0.6")
                left = "control\\: one pass, 8 forwards, dense"
                right = f"two-pass {'896x512' if arm == '046' else '736x416'} + upscaler + 3 lcm, dense"
                vf = f"[0:v]scale=640:-2,{text(left)}[a];[1:v]scale=640:-2,{text(right)}[b];[a][b]hstack=inputs=2[v]"
                ff("-i", all_clips[ctl], "-i", clip, "-filter_complex", vf, "-map", "[v]", "-c:v", "libx264", "-preset",
                   "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4", pair + ".tmp.mp4")
                os.replace(pair + ".tmp.mp4", pair)

            step(f"pair {cid}", make)
        if not os.path.exists(f"{OUT}/bg/{cid}.jsonl"):

            def bg(cid=cid, clip=clip, ctl=ctl):
                with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
                    with open(f"{scr}/pairs.txt", "w") as f:
                        f.write(f"{cid} {all_clips[ctl]} {clip}\n")
                    p = subprocess.run([PY, f"{HERE}/../t990/bgstab.py", "--pairs", f"{scr}/pairs.txt", "--out",
                                        f"{OUT}/bg/{cid}.jsonl.tmp", "--viz", f"{OUT}/bg/viz"], cwd=scr, capture_output=True, text=True)
                    if p.returncode:
                        raise RuntimeError(p.stderr[-500:])
                    os.replace(f"{OUT}/bg/{cid}.jsonl.tmp", f"{OUT}/bg/{cid}.jsonl")
                    print(f"{stamp()} background {cid}: {open(f'{OUT}/bg/{cid}.jsonl').read()[:400]}", flush=True)

            step(f"background {cid}", bg)
    if ready and not os.path.exists(f"{HERE}/first.ready"):
        open(f"{HERE}/first.ready", "w").write(stamp() + "\n")


def fur():
    windows = json.load(open(f"{OUT}/windows.json"))  # {id: [x, y]} 128x128, placed before this runs
    done = {m["id"] for m in load(f"{OUT}/fur.jsonl")}
    for cid, clip in clips().items():
        if cid in done or cid not in windows:
            continue
        x, y = windows[cid]
        with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
            rec = {"id": cid, "window": [x, y, 128, 128], "at": stamp(),
                   "win": tool(scr, f"{TOOLS}/bandnoise.py", f"{clip}@{x}:{y}:128:128"),
                   "whole": tool(scr, f"{TOOLS}/bandnoise.py", clip)}
        add("fur.jsonl", rec)
        print(f"{stamp()} fur {cid}: {json.dumps(rec['win'])[:300]}", flush=True)


def first():
    """The first-report note's text: the first two-pass clip measured with its control, beside Chili's clip."""
    ms = {m["id"]: m for m in load(f"{OUT}/measures.jsonl")}
    cid = next((c for c in ms if control_of(c) in ms), None)
    if not cid:
        return
    part = cid.split("-")
    names = (("two-pass", cid), ("one-pass control", control_of(cid)),
             ("Chili, as delivered", f"chili-ex{part[4][1:]}-{'i2v' if part[3] == 'f' else 't2v'}"))
    rows = []
    with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
        for label, k in names:
            if k not in ms:
                continue
            try:
                band = tool(scr, f"{TOOLS}/bandnoise.py", ms[k]["clip"])
                band = band.get("b1", band) if isinstance(band, dict) else band
            except Exception as e:  # noqa: BLE001
                band = f"failed: {str(e)[-80:]}"
            rows.append(f"{label} ({k}): shimmer_p90 {ms[k]['shimmer_p90']}, background window "
                        f"{ms[k]['window_shimmer_p90']}, whole-frame fur band {json.dumps(band)[:160]}")
    print(f"task 1094 first report at {stamp()}, device clip (blx04, Mystic 0.25, dense attention, 10 s, 1344x768; export "
          f"x264 veryfast crf 17, no sharpen): {ms[cid]['clip']} ; pair, control left: {OUT}/pairs/{cid}.mp4 ; stills: "
          f"{OUT}/stills/{cid}.jpg . " + " | ".join(rows) + " . Chili's clip is measured as delivered (its own encode). "
          "Not yet in this note: the look on stills and the fur band in the placed 128x128 window; both follow at the next wake.")


if __name__ == "__main__":
    os.makedirs(f"{OUT}/tmp", exist_ok=True)
    {"auto": auto, "fur": fur, "first": first}[sys.argv[1]]()
