#!/usr/bin/env python3
"""t1094 measures, by /home/smarton/fasth3/private/fine-noise/two-pass/RULE.txt (written before any clip existed).

    m1094.py auto     everything that needs no look, the alley first (AMENDMENT.txt, 06:07 PST 12-01): shimmer.py on
                      the whole frame and on the case's window (a lossless crop; alley right wall 864,64 320x384,
                      hedgehog shelf plants 160,0 512x256 as in task 1086; ex1 from measures/shimmer-windows.json,
                      placed on a control's still before any ex1 clip is measured); stills of frames 0, 100, 242;
                      for each two-pass clip the labelled pairs (control left) against the 8-dense anchor and the
                      dddd clip, and bgstab.py on (anchor, arm). Controls: task 1066's 8-forward all-dense clip and
                      task 1086's dddd clip in task 1086's crf 17 export; for ex1 this task's own ctl and d4 clips.
                      The first alley two-pass clip measured writes tt-project/t1094/alley.verdict (the words of
                      AMENDMENT.txt against the anchor) and first.ready, and the call returns before the other
                      clips so that the first report goes out first.
    m1094.py first    the first report's text.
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
WINDOWS = {"ca": (864, 64, 320, 384), "c4": (160, 0, 512, 256)}  # task 1086's windows at 1344x768; cx: shimmer-windows.json
SD = "/home/smarton/fasth3/private/streaming/shimmer-dense/clips"  # task 1086's crf 17 exports (read only)
EXTERNAL = {f"{a}-{k}": f"{SD}/{b}-{k}.mp4" for a, b in (("anchor8", "anchor8-dense"), ("dddd", "dddd-1344"))
            for k in ("ca-s6", "c4-s42", "c4-s43")}
RANK = {"ca-s6": 0, "c4-s42": 1, "cx-s42": 2}  # cx: the chat agent's ex1 (chat-int's frames and video prompt)
CHILI = {
    "chili-ex4-fl2v": "/home/smarton/chili-clips/ex4-fl2v-10s_42.mp4",
    "chili-ex1-fl2v": "/home/smarton/chili-clips/ex1-fl2v-10s_42.mp4",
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
    # 2s: path check, never measured. fl-c1: our own older case 1, not the chat agent's ex1 (update 06:25 PST 12-01): left out
    got = {x["id"]: x["clip"] for x in load(f"{EXP}/index.jsonl") if "-2s-" not in x["id"] and "-fl-c1-" not in x["id"]}
    got.update({k: v for k, v in {**EXTERNAL, **CHILI}.items() if os.path.exists(v)})
    ref = f"{R}/ref/ref-2p-030-t-c4-s42-4s.mp4"
    if os.path.exists(ref):
        got["ref-2p-030-t-c4-s42-4s"] = ref
    return got


def case_seed(cid):  # v1tm025-2p-046-fl-ca-s6 -> ca-s6
    if cid.startswith("chili"):
        return "c4-s42" if "ex4" in cid else "cx-s42"
    return "c4-s42" if cid.startswith("ref-") else "-".join(cid.split("-")[-2:])


def mode_of(cid):  # this task's exports: 2p, ctl, d4; "" for the reused, Chili's and the reference's clips
    p = cid.split("-")
    return p[1] if p[0].startswith("v1") and len(p) > 3 else ""


def controls_of(cid):
    """The 8-dense anchor and the dddd clip of a two-pass clip's case and seed (start + last frame rows only)."""
    p = cid.split("-")
    if mode_of(cid) != "2p" or p[3] != "fl":
        return {}
    cs = case_seed(cid)
    if cs.startswith("cx-"):  # ex1: rendered by this task, Sol off, same tree, inputs and export
        return {"anchor": f"{p[0]}-ctl-fl-{cs}", "dddd": f"{p[0]}-d4-fl-{cs}"}
    return {"anchor": f"anchor8-{cs}", "dddd": f"dddd-{cs}"}


def window_of(cid):
    case = case_seed(cid).split("-")[0]
    if case in WINDOWS:
        return WINDOWS[case]
    w = json.load(open(f"{OUT}/shimmer-windows.json")) if os.path.exists(f"{OUT}/shimmer-windows.json") else {}
    return tuple(w[case]) if case in w else None


def size_of(clip):
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", clip], capture_output=True, text=True)
    return tuple(int(x) for x in p.stdout.strip().split(",")[:2]) if p.returncode == 0 and p.stdout.strip() else None


def wanted(all_clips):
    """Clips to measure now, the alley first: every two-pass clip; a control or Chili clip once its case has a
    two-pass clip (the alley's controls at once); everything with measures/all.on."""
    have = {case_seed(c) for c in all_clips if mode_of(c) == "2p"} | {"ca-s6"}
    every = os.path.exists(f"{OUT}/all.on")
    ids = [c for c in all_clips if mode_of(c) == "2p" or case_seed(c) in have or c.startswith("ref-")
           or (every and (mode_of(c) or case_seed(c) in {case_seed(x) for x in all_clips if mode_of(x)}))]
    return sorted(ids, key=lambda c: (RANK.get(case_seed(c), 3), mode_of(c) == "2p", "-046-" not in c, c))


def verdict(v, a):
    """AMENDMENT.txt item 3: a clip's (whole frame, window) shimmer_p90 against a control's."""
    if v[0] <= 0.85 * a[0] and v[1] <= 0.85 * a[1]:
        return "clearly steadier"
    return "worse" if v[0] > 1.10 * a[0] or v[1] > 1.10 * a[1] else "not clearly steadier"


def both(m):
    return (m["shimmer_p90"], m["window_shimmer_p90"])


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
    for cid, clip in all_clips.items():  # stills of everything at once: the ex1 window is placed before a clip is measured

        def stills(cid=cid, clip=clip):
            last = 242 if "4s" not in cid else 106
            grid = "drawgrid=w=128:h=128:t=1:c=white@0.35"
            ff("-i", clip, "-an", "-vf", f"select='eq(n,0)+eq(n,100)+eq(n,{last})',{grid},scale=672:-2,tile=3x1",
               "-vsync", "0", "-frames:v", "1", "-q:v", "3", f"{OUT}/stills/{cid}.jpg")
            if case_seed(cid).startswith("cx-"):  # full size, 64 px grid: the car-graphics window
                for n in (100, 200):
                    ff("-i", clip, "-an", "-vf", f"select='eq(n,{n})',drawgrid=w=64:h=64:t=1:c=white@0.3", "-vsync", "0",
                       "-frames:v", "1", "-q:v", "2", f"{OUT}/stills/{cid}.f{n}.jpg")

        def mid5(cid=cid, clip=clip):  # 5 mid-clip frames, no grid: the look for sheet content (update 06:25 PST 12-01)
            ns = (40, 80, 120, 160, 200) if "4s" not in cid else (20, 40, 60, 80, 100)
            ff("-i", clip, "-an", "-vf", "select='" + "+".join(f"eq(n,{n})" for n in ns) + "',scale=640:-2,tile=3x2",
               "-vsync", "0", "-frames:v", "1", "-q:v", "3", f"{OUT}/stills/{cid}.mid5.jpg")

        if not os.path.exists(f"{OUT}/stills/{cid}.jpg"):
            step(f"stills {cid}", stills)
        if not os.path.exists(f"{OUT}/stills/{cid}.mid5.jpg"):
            step(f"mid-clip stills {cid}", mid5)
    if os.path.exists(f"{HERE}/first.ready") and not os.path.exists(f"{HERE}/first.posted"):
        print(f"{stamp()} the first report is not posted yet: no other clip is measured before it", flush=True)
        return
    for cid in wanted(all_clips):
        clip = all_clips[cid]
        if cid in done:
            continue
        box = window_of(cid)
        if box is None:
            print(f"{stamp()} {cid}: no window placed yet for its case: not measured", flush=True)
            continue

        def shimmer(cid=cid, clip=clip, box=box):
            with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
                rec = {"id": cid, "clip": clip, "at": stamp(), "size": size_of(clip), "window_box": list(box),
                       "full": tool(scr, f"{TOOLS}/shimmer.py", clip)}
                if rec["size"] == (1344, 768):  # a window only on a clip of the same pixel size
                    x, y, w, h = box
                    crop = f"{OUT}/crops/{cid}.win.mp4"
                    ff("-i", clip, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast",
                       "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4", crop)
                    rec["window"] = tool(scr, f"{TOOLS}/shimmer.py", crop)
                rec["shimmer_p90"] = rec["full"].get("shimmer_p90")
                rec["window_shimmer_p90"] = rec.get("window", {}).get("shimmer_p90")
                add("measures.jsonl", rec)
                print(f"{stamp()} shimmer {cid}: p90 {rec['shimmer_p90']} window {rec['window_shimmer_p90']}", flush=True)

        step(f"shimmer {cid}", shimmer)
        ms = {m["id"]: m for m in load(f"{OUT}/measures.jsonl")}
        ctl = controls_of(cid)
        if (case_seed(cid) == "ca-s6" and cid in ms and ctl and all(c in ms for c in ctl.values())
                and not os.path.exists(f"{HERE}/first.ready")):
            word = verdict(both(ms[cid]), both(ms[ctl["anchor"]]))
            with open(f"{HERE}/alley.verdict.tmp", "w") as f:
                f.write(f"{word}\n{cid}: shimmer_p90 whole frame {ms[cid]['shimmer_p90']}, window {ms[cid]['window_shimmer_p90']}; "
                        f"8-dense anchor {both(ms[ctl['anchor']])}; dddd {both(ms[ctl['dddd']])}; against dddd: "
                        f"{verdict(both(ms[cid]), both(ms[ctl['dddd']]))}; measured {stamp()}\n")
            os.replace(f"{HERE}/alley.verdict.tmp", f"{HERE}/alley.verdict")
            open(f"{HERE}/first.ready", "w").write(f"{cid}\n{stamp()}\n")
            print(f"{stamp()} first alley two-pass clip {cid}: {word}; the other clips wait for the first report", flush=True)
            if os.path.exists(f"{EXP}/.measured"):
                os.remove(f"{EXP}/.measured")  # the worker calls auto again after the first-report note
            return
    ms = {m["id"]: m for m in load(f"{OUT}/measures.jsonl")}
    for cid, clip in all_clips.items():
        ctl = controls_of(cid)
        if not ctl or cid not in ms or any(c not in ms for c in ctl.values()):
            continue
        arm = cid.split("-")[2]
        own = case_seed(cid).startswith("cx-")
        left = {"anchor": "8 dense forwards one pass " + ("this task" if own else "task 1066"),
                "dddd": "dddd 4 dense forwards " + ("this task" if own else "task 1086")}
        for kind, c in ctl.items():
            pair = f"{OUT}/pairs/{cid}.vs-{kind}.mp4"
            if os.path.exists(pair):
                continue

            def make(cid=cid, clip=clip, c=c, pair=pair, kind=kind, arm=arm):
                text = lambda t: (f"drawtext=fontfile={FONT}:text='{t}':x=16:y=16:fontsize=24:fontcolor=white:"  # noqa: E731
                                  "box=1:boxcolor=black@0.6")
                right = f"two-pass {'896x512' if arm == '046' else '736x416'} + upscaler + 3 lcm dense"
                vf = f"[0:v]scale=640:-2,{text(left[kind])}[a];[1:v]scale=640:-2,{text(right)}[b];[a][b]hstack=inputs=2[v]"
                ff("-i", all_clips[c], "-i", clip, "-filter_complex", vf, "-map", "[v]", "-c:v", "libx264", "-preset",
                   "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4", pair + ".tmp.mp4")
                os.replace(pair + ".tmp.mp4", pair)

            step(f"pair {cid} {kind}", make)
        if not os.path.exists(f"{OUT}/bg/{cid}.jsonl"):

            def bg(cid=cid, clip=clip, c=ctl["anchor"]):
                with tempfile.TemporaryDirectory(dir=f"{OUT}/tmp") as scr:
                    with open(f"{scr}/pairs.txt", "w") as f:
                        f.write(f"{cid} {all_clips[c]} {clip}\n")
                    p = subprocess.run([PY, f"{HERE}/../t990/bgstab.py", "--pairs", f"{scr}/pairs.txt", "--out",
                                        f"{OUT}/bg/{cid}.jsonl.tmp", "--viz", f"{OUT}/bg/viz"], cwd=scr, capture_output=True, text=True)
                    if p.returncode:
                        raise RuntimeError(p.stderr[-500:])
                    os.replace(f"{OUT}/bg/{cid}.jsonl.tmp", f"{OUT}/bg/{cid}.jsonl")
                    print(f"{stamp()} background {cid}: {open(f'{OUT}/bg/{cid}.jsonl').read()[:400]}", flush=True)

            step(f"background {cid}", bg)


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
    """The first report's text: the first alley two-pass clip against the 8-dense anchor and the dddd clip."""
    if not os.path.exists(f"{HERE}/first.ready"):
        return
    cid = open(f"{HERE}/first.ready").read().split()[0]
    ms = {m["id"]: m for m in load(f"{OUT}/measures.jsonl")}
    ctl = controls_of(cid)
    v, a, d = both(ms[cid]), both(ms[ctl["anchor"]]), both(ms[ctl["dddd"]])
    arm, name = cid.split("-")[2], cid.split("-", 1)[1]
    size = "896x512" if arm == "046" else "736x416"
    recs = {r["name"]: r for o in sorted(os.listdir(f"{R}/out")) if o.endswith("-v1tm025") for r in load(f"{R}/out/{o}/results.jsonl")}
    p1, p2 = recs.get(name.replace("2p-", "p1-", 1), {}), recs.get(name, {})
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else float("nan")  # noqa: E731
    f1, f2 = med(p1.get("step_s", [])[1:]), med(p2.get("step_s", [])[1:])
    ups = [u for u in load(f"{HERE}/upscale.jsonl") if name.replace("2p-", "up-", 1) in str(u.get("out", "")).replace("part-", "up-")]
    up_s = ups[-1].get("seconds") if ups else None
    dec = (p2.get("decode_profile") or {}).get("total")
    fw = 8 * f1 + 3 * f2
    lines = [
        f"task 1094 first report, {stamp()}: first alley two-pass clip (device clip, blx04 job {p2.get('job')}, Mystic 0.25, every "
        f"forward dense with Sol off, alley start + last frame seed 6, 10 s, 1344x768; arm 2p-{arm}: 8 lcm forwards at {size}, "
        "learned latent upscaler on the host, 3 lcm forwards at denoise 0.3; export x264 veryfast crf 17, no sharpen).",
        f"shimmer_p90 whole frame {v[0]} against the 8-dense anchor {a[0]} ({v[0] / a[0]:.2f}x) and dddd {d[0]} ({v[0] / d[0]:.2f}x); "
        f"window (right wall, x 864 y 64 320x384) {v[1]} against the anchor {a[1]} ({v[1] / a[1]:.2f}x) and dddd {d[1]} ({v[1] / d[1]:.2f}x).",
        f"By AMENDMENT.txt (written 06:07 PST, before any two-pass clip; clearly steadier = at or under 0.85x the anchor on both): "
        f"{verdict(v, a).upper()} against the anchor, {verdict(v, d)} against dddd."
        + ("" if verdict(v, a) == "clearly steadier" else " So the matrix is cut to the clips already rendered: no further device job."),
        f"Clip time, each pass: pass 1 8 x {f1:.2f} s = {8 * f1:.1f} s of forwards at {size}; pass 2 3 x {f2:.2f} s = {3 * f2:.1f} s at "
        f"1344x768; decode {dec if dec is None else round(dec, 2)} s; the host upscale took {up_s if up_s is None else round(up_s)} s on 4 CPU "
        f"threads (it has no device port). Forwards alone {fw:.1f} s against dddd's 7.6 s; with dddd's other stages and a second start-frame encode (2.4 s) about "
        f"{fw + 2.4:.1f} s a clip before the upscaler, against dddd 9.97 s as a stream clip, the 9.3 s line and the 3.7 s target "
        f"(a sum of measured parts; pass 2 first forward {p2.get('step_s', [None])[0]} s, {p2.get('not_steady') or 'steady'}).",
    ]
    lines.append("Prompt kind: clean prompt on the two-pass clip, on the 8-dense anchor and on the dddd clip (the same 429-character "
                 "video prompt, sha256 e337ddf16f0e, no lock line and no sheet block; checked 06:33 PST).")
    for extra in ("first-look.txt", "first-extra.txt"):
        if os.path.exists(f"{HERE}/{extra}"):
            lines.append(" ".join(open(f"{HERE}/{extra}").read().split()))
    if not os.path.exists(f"{HERE}/first-look.txt"):
        lines.append("Look at the mid-clip frames (by AI): not done yet; nothing in this note is a look.")
    lines.append(f"Clip {ms[cid]['clip']} ; pairs (control left) {OUT}/pairs/{cid}.vs-anchor.mp4 and .vs-dddd.mp4 once made ; stills {OUT}/stills/{cid}.jpg and .mid5.jpg (frames 40, 80, 120, 160, 200)")
    print(" ".join(lines))


if __name__ == "__main__":
    os.makedirs(f"{OUT}/tmp", exist_ok=True)
    {"auto": auto, "fur": fur, "first": first}[sys.argv[1]]()
