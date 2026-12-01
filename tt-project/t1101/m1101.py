#!/usr/bin/env python3
"""t1101 measures and table, by /home/smarton/fasth3/private/fine-noise/two-pass-short/RULE.txt (written 08:49 PST 12-01,
before any clip of this task was decoded). One run, resumable (a number already in a file is not measured again):

  shimmer   /home/smarton/chat-run/shimmer.py (unchanged, `python -I`, from an empty folder) on the whole frame and on
            the scene's fixed window of the size (a lossless crop) for every exported arm and, again in this run, the
            controls of its size. The hedgehog first.
  report 2  report2.draft.txt once every exported plain arm has its numbers (the session checks and sends it)
  bg        tt-project/t990/bgstab.py, each arm (and dddd) against the dense anchor of its size and scene
  stills    frames 0, 40, 80, 100, 120, 160, 200, 242 of every clip (sheets), and full-size 448x384 crops side by
            side (anchor, dddd, the arms of one upscale kind) at frames 40, 120, 200: the softness and artifact look
  pairs     full-size labelled pairs into the output folder: dense anchor left, arm right; dddd left, arm right
  table     TABLE.txt from what exists (a clip that is not there reads 'not run' or 'not yet measured')
`m1101.py table` rewrites only the table (text, no measure); `m1101.py page` adds for-the-page/ and index.html.
The slow side products (bg, stills, pairs) stop after 240 s a call while learned upscales are still to be made, so
that the host's one place goes back to the upscaler; the script then asks to be called again (its own mtime).
export: x264 veryfast crf 17, no sharpen (the served stream recipe), from lossless frames; measures on that export.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

R = "/home/smarton/fasth3/data/t1101"
EXP, M, O = f"{R}/exports", f"{R}/measures", f"{R}/out/ad0eadcc6592-v1tm025"
PRIV = "/home/smarton/fasth3/private"
OUT = f"{PRIV}/fine-noise/two-pass-short"
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS, PY, FF = "/home/smarton/chat-run", "/home/smarton/fasth3/tt-metal/python_env/bin/python", "/usr/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FRAMES = (0, 40, 80, 100, 120, 160, 200, 242)
SCENES = {"c4-s42": "hedgehog seed 42", "ca-s6": "alley seed 6"}
SHORT = {"c4-s42": "hedgehog-s42", "ca-s6": "alley-s6"}
SIZES = ("1344x768", "1024x768")
LINE = {"1344x768": 9.3, "1024x768": 7.0}
TARGET = 3.7
ONE_REQ = 0.77  # s one request saves against two calls: task 1102, 8 + 3 at 1344x768, 15.00 -> 14.23 (09:52 PST order)
GHOST =(120, 140, 160, 180, 200)  # frames looked at for the alley's ghost outline (09:31 PST order)
FIRST = {  # first pass: name, its size, forwards, the second pass's size
    "p4x896": ("P4-896", "896x512", 4, "1344x768"), "p4x736": ("P4-736", "736x416", 4, "1344x768"),
    "p4x640": ("P4-640", "640x480", 4, "1024x768"), "p8x640": ("P8-640", "640x480", 8, "1024x768")}
UPS = {"b": "plain", "l": "learned"}
WIN = {"1344x768": {"c4-s42": (160, 0, 512, 256), "ca-s6": (864, 64, 320, 384)},
       "1024x768": {"c4-s42": (0, 0, 512, 256), "ca-s6": (704, 64, 320, 384)}}
LOOK = {"1344x768": {"c4-s42": (226, 320), "ca-s6": (800, 64)}, "1024x768": {"c4-s42": (66, 320), "ca-s6": (576, 64)}}
CTL = {  # existing clips, nothing rendered: kind, file under private/, what it is
    "1344x768": (("anchor", "fine-noise/two-pass/clips/anchor8-dense-{cs}.mp4", "8 dense forwards, one pass (task 1066): the dense anchor"),
                 ("dddd", "fine-noise/two-pass/clips/dddd-1344-{cs}.mp4", "dddd, 4 dense forwards (task 1086): all dense as served"),
                 ("l83", "fine-noise/two-pass/clips/v1tm025-2p-046-fl-{cs}.mp4", "beside: 8 + 3 two-pass, learned upscaler (task 1094)"),
                 ("b83", "fine-noise/two-pass/clips/v1tm025-2p-bic-fl-{cs}.mp4", "beside: 8 + 3 two-pass, bicubic upscale (task 1100)")),
    "1024x768": (("anchor", "streaming/shimmer-dense/clips/dense6-1024-{cs}.mp4", "6 dense forwards, one pass (task 1086): the nearest dense anchor, no 8-forward clip at this size"),
                 ("dddd", "streaming/shimmer-dense/clips/dddd-1024-{cs}.mp4", "dddd, 4 dense forwards (task 1086): all dense as served"),
                 ("o64", "streaming/dense-lowres/clips/dddd-1024-o64-{cs}.mp4", "beside: dddd 1024x768 (task 1098)"))}
T0 = time.time()
BUDGET = None  # seconds for the slow side products of this call; None = no limit


def arms(size=None, up=None):
    out = []
    for u in UPS:
        for fp, (nm, _, _, sz) in FIRST.items():
            for t in ("s3", "s2"):
                if (fp, t) != ("p8x640", "s2") and size in (None, sz) and up in (None, u):
                    out.append((f"{u}-{fp}-{t}", f"{nm}-{t.upper()}-{UPS[u]}", u, fp, t, sz))
    return out


def arm_clip(aid, cs):
    return f"{EXP}/v1tm025-2p-{aid}-fl-{cs}.mp4"


def ctl_clip(size, kind, cs):
    return f"{PRIV}/" + {k: p for k, p, _ in CTL[size]}[kind].format(cs=cs)


def stamp():
    return time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))


def load(path):
    return [json.loads(ln) for ln in open(path) if ln.strip()] if os.path.exists(path) else []


def add(name, rec):
    with open(f"{M}/{name}", "a") as f:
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


def out_of_time():
    return BUDGET is not None and time.time() - T0 > BUDGET


def step(what, fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - one failed side step does not hold the others
        print(f"{stamp()} {what} failed: {str(e)[-500:]}", flush=True)
        return False


def fid(mid):
    return mid.replace("|", ".")


def clips(cs, size):
    """(measure id, clip, label) of the controls and exported arms of one scene and size."""
    out = [(f"ctl-{size}-{k}|{cs}", ctl_clip(size, k, cs), k) for k, _, _ in CTL[size] if os.path.exists(ctl_clip(size, k, cs))]
    return out + [(f"{a[0]}|{cs}", arm_clip(a[0], cs), a[1]) for a in arms(size) if os.path.exists(arm_clip(a[0], cs))]


def shimmer():
    done = {m["id"] for m in load(f"{M}/measures.jsonl")}
    for cs in SCENES:  # the hedgehog first
        for size in SIZES:
            w, h = size.split("x")
            for mid, clip, _ in clips(cs, size):
                if mid in done:
                    continue
                got = probe(clip)
                if not got.startswith(f"{w},{h},24/1,243"):
                    print(f"{stamp()} {mid}: {clip} is not {size}, 24 fps, 243 frames: {got!r}: not measured", flush=True)
                    continue
                with tempfile.TemporaryDirectory(dir=f"{M}/tmp") as scr:
                    x, y, cw, ch = WIN[size][cs]
                    crop = f"{M}/crops/{fid(mid)}.win.mp4"
                    ff("-i", clip, "-an", "-vf", f"crop={cw}:{ch}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast",
                       "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4", crop)
                    rec = {"id": mid, "case": cs, "size": size, "clip": clip, "at": stamp(), "probe": got, "window_box": [x, y, cw, ch],
                           "full": tool(scr, f"{TOOLS}/shimmer.py", clip), "window": tool(scr, f"{TOOLS}/shimmer.py", crop),
                           "load1": round(os.getloadavg()[0], 1)}
                add("measures.jsonl", rec)
                print(f"{stamp()} shimmer {mid}: whole {rec['full']} window {rec['window']}", flush=True)


def bg():
    """Each arm, dddd and the beside clips against the dense anchor of the size and scene. False = work left."""
    for cs in SCENES:
        for size in SIZES:
            anchor = ctl_clip(size, "anchor", cs)
            for mid, clip, _ in clips(cs, size):
                if (mid.startswith("ctl-") and not mid.startswith(f"ctl-{size}-dddd")) or os.path.exists(f"{M}/bg/{fid(mid)}.jsonl"):
                    continue
                if out_of_time():
                    return False
                with tempfile.TemporaryDirectory(dir=f"{M}/tmp") as scr:
                    with open(f"{scr}/pairs.txt", "w") as f:
                        f.write(f"{fid(mid)} {anchor} {clip}\n")
                    p = subprocess.run([PY, f"{HERE}/../t990/bgstab.py", "--pairs", f"{scr}/pairs.txt", "--out",
                                        f"{M}/bg/{fid(mid)}.jsonl.tmp", "--viz", f"{M}/bg/viz"], cwd=scr, capture_output=True, text=True)
                    if p.returncode:
                        raise RuntimeError(p.stderr[-500:])
                    os.replace(f"{M}/bg/{fid(mid)}.jsonl.tmp", f"{M}/bg/{fid(mid)}.jsonl")
                print(f"{stamp()} background {mid}: {bgline(bgrec(mid))}", flush=True)
    return True


def bgrec(mid):
    path = f"{M}/bg/{fid(mid)}.jsonl"
    return json.loads(open(path).read().splitlines()[-1]) if os.path.exists(path) else None


def bgread(r):
    """RULE.txt's reading of one bgstab pair: (outside, counts, why it does not count, ratio_own, static share)."""
    d, a = r.get("dense") or {}, r.get("arm") or {}
    if not (r.get("valid") and d.get("valid") and a.get("valid")):
        return None, False, "bgstab gave no valid pair", None, None
    ro = r.get("ratio_own")
    sf = round(a["static_frac"] / d["static_frac"], 2) if d.get("static_frac") else None
    cams = (d["cam_px"], a["cam_px"])
    why = ""
    if min(cams) < 0.5:
        why = f"camera {cams[0]} / {cams[1]} px a frame (anchor / arm), under 0.5"
    elif max(cams) > 3 * min(cams):
        why = f"cameras {cams[0]} / {cams[1]} px a frame differ over 3x"
    outside = (ro is not None and ro - 1 > 0.5) or (sf is not None and sf < 0.7)
    return outside, not why, why, ro, sf


def bgline(r):
    if not r:
        return "not measured"
    outside, counts, why, ro, sf = bgread(r)
    if outside is None:
        return why
    d, a = r["dense"], r["arm"]
    s = (f"swim {a['swim_mean']} against the anchor's {d['swim_mean']} px (own mask ratio {ro}), static share "
         f"{a['static_frac']} against {d['static_frac']} ({sf}x)")
    word = "OUTSIDE" if outside else "inside"
    return f"{s}: {word}" if counts else f"{s}: background not judged ({why}); weaker reading: {word}"


def sheet(clip, path):
    if not os.path.exists(path):
        ff("-i", clip, "-an", "-vf", "select='" + "+".join(f"eq(n,{n})" for n in FRAMES) + "',scale=336:-2,tile=4x2",
           "-vsync", "0", "-frames:v", "1", "-q:v", "3", path)


def luma(mid, clip):
    """Mean, 10th and 90th percentile of luma over the 8 still frames (ffmpeg signalstats): beside the look, not in the rule."""
    p = subprocess.run([FF, "-v", "error", "-i", clip, "-an", "-vf", "select='" + "+".join(f"eq(n,{n})" for n in FRAMES) +
                        "',signalstats,metadata=print:file=-", "-vsync", "0", "-f", "null", "-"], capture_output=True, text=True, check=True)
    got = {}
    for ln in p.stdout.splitlines():
        for k in ("YAVG", "YLOW", "YHIGH"):
            if ln.startswith(f"lavfi.signalstats.{k}="):
                got.setdefault(k, []).append(float(ln.split("=")[1]))
    add("luma.jsonl", {"id": mid, **{k.lower(): round(sum(v) / len(v), 1) for k, v in got.items()}, "frames": len(got.get("YAVG", []))})


def small(t, fs=20):
    return f"drawtext=fontfile={FONT}:text='{t}':x=8:y=8:fontsize={fs}:fontcolor=white:box=1:boxcolor=black@0.6"


def grid(cells, path, cols, n=None):
    """One jpg of the cells (clip or still, filter, label filter), cols a row; n = the frame taken from clips."""
    if os.path.exists(path):
        return
    cells = list(cells)
    pad = (-len(cells)) % cols if len(cells) > cols else 0
    ins, parts = [], []
    for i, (src, flt, label) in enumerate(cells + cells[-1:] * pad):
        ins += ["-i", src]
        sel = f"select='eq(n,{n})'," if n is not None else ""
        end = "drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill" if i >= len(cells) else label
        parts.append(f"[{i}:v]{sel}{flt}{end},setsar=1[v{i}]")
    k = len(cells) + pad
    cols = min(cols, k)
    rows = k // cols
    for r in range(rows):
        parts.append("".join(f"[v{r * cols + c}]" for c in range(cols)) + (f"hstack=inputs={cols}" if cols > 1 else "null") + f"[r{r}]")
    parts.append("".join(f"[r{r}]" for r in range(rows)) + (f"vstack=inputs={rows}" if rows > 1 else "null") + "[v]")
    ff(*ins, "-filter_complex", ";".join(parts), "-map", "[v]", "-vsync", "0", "-frames:v", "1", "-update", "1", "-q:v", "2", path + ".tmp.jpg")
    os.replace(path + ".tmp.jpg", path)


def stills():
    """Sheets of every clip, full-size crops side by side, plain beside learned, luma of the stills. False = work left."""
    over = os.path.exists(f"{HERE}/chain1101.done")
    seen = {r["id"] for r in load(f"{M}/luma.jsonl")}
    for cs in SCENES:
        for size in SIZES:
            have = clips(cs, size)
            for mid, clip, _ in have:
                if out_of_time():
                    return False
                sheet(clip, f"{M}/stills/{fid(mid)}.jpg")
                if mid not in seen:
                    luma(mid, clip)
            groups = [("ctl", [c for c in have if c[0].startswith("ctl-")], True)]
            for u in UPS:
                want = [f"{a[0]}|{cs}" for a in arms(size, u)]
                got = [c for c in have if c[0] in want]
                groups.append((u, got, bool(got) and (len(got) == len(want) or over)))
            lx, ly = LOOK[size][cs]
            crop = f"crop=448:384:{lx}:{ly},"
            for u, got, ready in groups:
                if not ready:
                    continue
                if out_of_time():
                    return False
                per = 2 if len(got) == 4 else 3
                for i in range(0, len(got), per):  # the 8 frames of each clip, at most 3 clips a picture
                    grid([(f"{M}/stills/{fid(mid)}.jpg", "", small(label, 22)) for mid, _, label in got[i:i + per]],
                         f"{M}/stills/sheets-{size}-{u}-{cs}.{i // per + 1}.jpg", 1)
                cols = got if u == "ctl" else [c for c in have if c[0].startswith((f"ctl-{size}-anchor", f"ctl-{size}-dddd"))] + got
                if cs == "ca-s6":  # the pale ghost outline task 1102's look found: whole frames at half size, frames 120-200
                    for n in GHOST:
                        if out_of_time():
                            return False
                        grid([(clip, "scale=iw/2:-2,", small(label)) for _, clip, label in cols], f"{M}/stills/halo-{size}-{u}.f{n}.jpg", 3, n)
                    for mid, clip, label in ([] if u == "ctl" else got):  # the anchor beside each arm, full size, for the page folder
                        for n in (160, 200):
                            if out_of_time():
                                return False
                            grid([(ctl_clip(size, "anchor", cs), "", big(f"dense anchor - frame {n}")), (clip, "", big(f"{label} - frame {n}"))],
                                 f"{M}/stills/ghost-{size}-{mid.split('|')[0]}.f{n}.jpg", 2, n)
                if u == "ctl":
                    continue
                for n in (40, 120, 200):  # full-size crops: anchor, dddd, the arms of this upscale kind
                    grid([(clip, crop, small(label)) for _, clip, label in cols], f"{M}/stills/look-{size}-{u}-{cs}.f{n}.jpg", 3, n)
            both = [(a, arm_clip(a[0], cs), arm_clip("l" + a[0][1:], cs)) for a in arms(size, "b")]
            both = [b for b in both if os.path.exists(b[1]) and os.path.exists(b[2])]
            if both and (len(both) == len(arms(size, "b")) or over):
                if out_of_time():
                    return False
                cells = []
                for a, pb, pl in both:
                    cells += [(pb, crop, small(a[1])), (pl, crop, small(a[1][:-5] + "learned"))]
                for n in (40, 120, 200):  # plain beside learned, the same first pass and tail: full-size crops
                    grid(cells, f"{M}/stills/cmp-{size}-{cs}.f{n}.jpg", 2, n)
                for a, pb, pl in both:  # and the whole frame at frame 120, for the page folder
                    grid([(pb, "", big(f"{a[1]} - frame 120")), (pl, "", big(f"{a[1][:-5]}learned - frame 120"))],
                         f"{M}/stills/pl-{size}-{a[0][2:]}-{cs}.f120.jpg", 2, 120)
    return True


def big(t):
    return f"drawtext=fontfile={FONT}:text='{t}':x=16:y=16:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6"


def pairs():
    """Full-size labelled pairs and the arm clips into the output folder. False = work left."""
    for d in ("pairs", "clips"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    left = {"1344x768": {"anchor": "8 dense forwards - one pass - the dense anchor", "dddd": "dddd - 4 dense forwards - all dense as served"},
            "1024x768": {"anchor": "6 dense forwards - one pass - nearest dense anchor", "dddd": "dddd - 4 dense forwards - all dense as served"}}
    for cs in SCENES:
        for aid, name, u, fp, t, size in arms():
            clip = arm_clip(aid, cs)
            if not os.path.exists(clip):
                continue
            copy = f"{OUT}/clips/{name}-{SHORT[cs]}.mp4"
            if not os.path.exists(copy):
                shutil.copy2(clip, copy + ".tmp")
                os.replace(copy + ".tmp", copy)
            right = f"{name} - {FIRST[fp][1]} {FIRST[fp][2]} fwd + {UPS[u]} upscale + {t[1]} fwd at {size}"
            for kind in ("anchor", "dddd"):
                pair = f"{OUT}/pairs/{name}-{SHORT[cs]}.vs-{kind}.mp4"
                if os.path.exists(pair):
                    continue
                if out_of_time():
                    return False
                vf = f"[0:v]{big(left[size][kind])}[a];[1:v]{big(right)}[b];[a][b]hstack=inputs=2[v]"
                ff("-i", ctl_clip(size, kind, cs), "-i", clip, "-filter_complex", vf, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-threads", "4", pair + ".tmp.mp4")
                os.replace(pair + ".tmp.mp4", pair)
    for cs in SCENES:  # plain left, learned right, the same first pass and second pass
        for aid, name, u, fp, t, size in arms(None, "b"):
            lid = "l" + aid[1:]
            pair = f"{OUT}/pairs/{name[:-6]}-{SHORT[cs]}.plain-vs-learned.mp4"
            if os.path.exists(pair) or not (os.path.exists(arm_clip(aid, cs)) and os.path.exists(arm_clip(lid, cs))):
                continue
            if out_of_time():
                return False
            vf = (f"[0:v]{big(name[:-6] + ' - plain (bicubic) upscale')}[a];[1:v]{big(name[:-6] + ' - learned upscaler')}[b];"
                  "[a][b]hstack=inputs=2[v]")
            ff("-i", arm_clip(aid, cs), "-i", arm_clip(lid, cs), "-filter_complex", vf, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-threads", "4", pair + ".tmp.mp4")
            os.replace(pair + ".tmp.mp4", pair)
    return True


# ---- the words -------------------------------------------------------------------------------------------------------

def measures():
    return {m["id"]: m for m in load(f"{M}/measures.jsonl")}


def nums(m):
    return (m["full"]["shimmer_p90"], m["window"]["shimmer_p90"]) if m else None


def pr(n):
    return f"{n[0]:.3f} / {n[1]:.3f}" if n else "not measured"


def under(n, line):
    return all(round(a, 3) <= round(b, 3) for a, b in zip(n, line))


def atline(n, line):
    return any(abs(round(a, 3) - round(b, 3)) <= 0.00101 for a, b in zip(n, line))


def beats(n, line):
    """Strictly under the line on both numbers, at the three places shimmer.py prints."""
    return all(round(x, 3) < round(y, 3) for x, y in zip(n, line))


def ratio(n, line):
    return " / ".join(f"{a / b:.2f}x" if b else "-" for a, b in zip(n, line))


def times():
    """Seconds by stage from the drivers' own records, and one stream clip by RULE.txt's sum."""
    recs = {r["name"]: r for r in load(f"{O}/results.jsonl") if r.get("kept")}
    ups = {}
    for r in load(f"{HERE}/plain.jsonl"):
        ups[os.path.basename(r["out"])[5:-12]] = (r["call_s"], r["interpolate_s"])
    for r in load(f"{HERE}/upscale.jsonl"):
        if r.get("ok"):
            ups[os.path.basename(r["out"])[5:-12]] = (r["total_seconds"], r["seconds"])
    out = {}
    for aid, name, u, fp, t, size in arms():
        per = {}
        for cs in SCENES:
            p1, p2, up = recs.get(f"p1-{fp}-fl-{cs}"), recs.get(f"2p-{aid}-fl-{cs}"), ups.get(f"{u}-{fp}-fl-{cs}")
            if not (p1 and p2):
                continue
            s1, s2 = p1["sections_s"], p2["sections_s"]
            device = p1["render_s"] + p2["render_s"] - s2["encoder"] - s2["audio"]
            per[cs] = {"p1": p1, "p2": p2, "up": up, "device": round(device, 2),
                       "two": p1["render_s"] + p2["render_s"],
                       "clip": round(device + up[0], 2) if up else None,
                       "steady": not p1.get("not_steady") and not p2.get("not_steady"),
                       "why": "; ".join(f"{k}: {r['not_steady']}" for k, r in (("pass 1", p1), ("pass 2", p2)) if r.get("not_steady")),
                       "res1": round(p1["render_s"] - sum(p1["step_s"]) - s1["encoder"] - s1["vae_encode"] - s1["audio"], 2),
                       "res2": round(p2["render_s"] - sum(p2["step_s"]) - s2["encoder"] - s2["vae_encode"] - s2["audio"] - s2["vae"], 2)}
        steady = [v for v in per.values() if v["steady"]]
        row = {"per": per, "n_steady": len(steady)}
        if steady:
            row["device"] = round(sum(v["device"] for v in steady) / len(steady), 2)
            row["two"] = round(sum(v["two"] for v in steady) / len(steady), 2)
            row["onereq"] = round(row["two"] - ONE_REQ, 2)  # an estimate: task 1102's saving applied to this task's two calls
            if all(v["clip"] is not None for v in steady):
                row["upscale"] = round(sum(v["up"][0] for v in steady) / len(steady), 2)
                row["clip"] = round(sum(v["clip"] for v in steady) / len(steady), 2)
        out[aid] = row
    return out


def verdicts():
    """RULE.txt's words for every arm, from the numbers on file; the look comes from look.json (written by hand)."""
    ms, tm = measures(), times()
    look = json.load(open(f"{HERE}/look.json")) if os.path.exists(f"{HERE}/look.json") else None
    out = {}
    for aid, name, u, fp, t, size in arms():
        h, a = nums(ms.get(f"{aid}|c4-s42")), nums(ms.get(f"{aid}|ca-s6"))
        ah, aa = nums(ms.get(f"ctl-{size}-anchor|c4-s42")), nums(ms.get(f"ctl-{size}-anchor|ca-s6"))
        dh, da = nums(ms.get(f"ctl-{size}-dddd|c4-s42")), nums(ms.get(f"ctl-{size}-dddd|ca-s6"))
        v = {"name": name, "size": size, "up": u, "h": h, "a": a, "t": tm.get(aid, {})}
        v["run"] = {cs: os.path.exists(arm_clip(aid, cs)) for cs in SCENES}
        if h and a and ah and da:
            v["h_ok"], v["a_ok"] = under(h, ah), under(a, da)
            v["keeps"] = v["h_ok"] and v["a_ok"]
            v["at_line"] = [w for w, n, ln in (("hedgehog", h, ah), ("alley", a, da)) if atline(n, ln)]
            v["steadier"] = {"hedgehog": under(h, [0.85 * x for x in ah]), "alley": under(a, [0.85 * x for x in aa]) if aa else None}
            v["under023"] = under(h, (0.023, 0.023))
            dets = []
            for cs in SCENES:
                arm_d, anc_d = ms[f"{aid}|{cs}"]["full"]["detail"], ms[f"ctl-{size}-anchor|{cs}"]["full"]["detail"]
                dets.append((cs, arm_d, anc_d, round(arm_d / anc_d, 2)))
            v["detail"], v["soft_num"] = dets, any(d[1] < 0.95 * d[2] for d in dets)
        if h and a and dh and da:  # a report beside the rule's words (09:15 PST update), not part of them
            v["beats_dddd"] = {"hedgehog": beats(h, dh), "alley": beats(a, da)}
        tt = v["t"]
        if "device" in tt:
            if u == "b":
                v["fits"] = "clip" in tt and tt["clip"] <= LINE[size]
            else:
                v["fits_but"] = tt["device"] <= LINE[size]
        bgs = {cs: bgrec(f"{aid}|{cs}") for cs in SCENES}
        if all(bgs.values()):
            reads = {cs: bgread(r) for cs, r in bgs.items()}
            v["swims"] = any(r[0] for r in reads.values())
            v["bg_judged"] = all(r[1] for r in reads.values())
        if look is not None:
            v["look"] = look.get(aid) or look.get(name)
        lk = v.get("look")
        if "keeps" in v and "swims" in v and lk and ("fits" in v or "fits_but" in v):
            good = v["keeps"] and not v["soft_num"] and not lk.get("softer") and not v["swims"] and not lk.get("artifact") and not lk.get("ghost")
            v["servable"] = good and v.get("fits", False)
            v["servable_but"] = good and v.get("fits_but", False)
        out[aid] = v
    return out


def best(vs, size):
    """RULE.txt's best servable arm of a size, or the nearest arm (order stated in the table). -> (aid, kind)."""
    def rank(a):
        return (round(vs[a]["h"][0], 3), vs[a]["t"].get("clip", vs[a]["t"].get("device", 99)))
    cand = [a for a, v in vs.items() if v["size"] == size and v["h"]]
    for kind in ("servable", "servable_but"):
        got = sorted((a for a in cand if vs[a].get(kind)), key=rank)
        if got:
            return got[0], kind
    full = [a for a in cand if "keeps" in vs[a]]
    if not full:
        return None, "none"
    def near(a):  # keeps the fix first, then fits, then the lowest hedgehog whole-frame number, then the time
        v = vs[a]
        return (not v["keeps"], not (v.get("fits") or v.get("fits_but")), ) + rank(a)
    return sorted(full, key=near)[0], "nearest"


def fitword(v):
    tt, line = v["t"], LINE[v["size"]]
    if "device" not in tt:
        return "no steady time"
    if v["up"] == "b":
        if "clip" not in tt:
            return "no upscale time"
        d = tt["clip"] - line
        return f"{tt['clip']:.2f} s: fits ({-d:.2f} s under {line:g} s)" if d <= 0 else f"{tt['clip']:.2f} s: does not fit ({d:.2f} s over {line:g} s)"
    d = tt["device"] - line
    up = f"; its upscale took {tt['upscale']:.0f} s on the host CPU" if "upscale" in tt else ""
    if d <= 0:
        return f"device stages {tt['device']:.2f} s: fits but for the upscaler ({-d:.2f} s left for an upscaler on the device{up})"
    return f"device stages {tt['device']:.2f} s: does not fit even without the upscaler ({d:.2f} s over {line:g} s{up})"


def words(v):
    if not (v["run"]["c4-s42"] or v["run"]["ca-s6"]):
        return "not run"
    if "keeps" not in v:
        return "not yet measured"
    w = ["keeps the fix" if v["keeps"] else "does NOT keep the fix (" + ", ".join(
        n for n, ok in (("hedgehog over the anchor", v["h_ok"]), ("alley over dddd", v["a_ok"])) if not ok) + ")"]
    if v["at_line"]:
        w.append("at the line on the " + " and the ".join(v["at_line"]))
    st = [k for k, ok in v["steadier"].items() if ok]
    if st:
        w.append("clearly steadier than the anchor on the " + " and the ".join(st))
    w.append(fitword(v))
    w.append("softer by the detail line" if v["soft_num"] else "not softer by the detail line")
    if "swims" in v:
        w.append(("swims" if v["swims"] else "does not swim") + ("" if v["bg_judged"] else " (weaker reading: background not judged on at least one scene)"))
    else:
        w.append("background not yet measured")
    lk = v.get("look")
    if lk:
        w.append("stills: " + lk.get("note", ("softer" if lk.get("softer") else "not softer") + (", artifact" if lk.get("artifact") else ", no artifact")))
    else:
        w.append("stills not yet looked at")
    if lk and lk.get("ghost") is not None:
        w.append("ghost outline (alley): " + ("seen" if lk["ghost"] else "not seen"))
    if lk and lk.get("harsher") is not None:
        w.append("harsher than the learned clip of the same first pass on stills" if lk["harsher"] else "like the learned clip of the same first pass on stills")
    if "servable" in v:
        w.append("SERVABLE" if v["servable"] else ("servable but for the upscaler's port" if v["servable_but"] else "not servable"))
    return "; ".join(w)


def section(name):
    path = f"{HERE}/{name}"
    return open(path).read().rstrip() + "\n" if os.path.exists(path) else f"({name} not yet written)\n"


def table():
    ms, vs, tm = measures(), verdicts(), times()
    L = []
    n_meas = sum(1 for a in arms() for cs in SCENES if f"{a[0]}|{cs}" in ms)
    n_run = sum(1 for a in arms() for cs in SCENES if os.path.exists(arm_clip(a[0], cs)))
    looked = os.path.exists(f"{HERE}/look.json")
    lookj = json.load(open(f"{HERE}/look.json")) if looked else {}
    L.append("TABLE for task 1101: the shortened two-pass recipe for stream clips (Mystic 0.25 v1tm025, every forward dense,")
    L.append("ltx-rt ad0eadcc6592 on blx04). Words by RULE.txt (written 08:49 PST 12-01, before any clip was decoded).")
    L.append(f"Written {stamp()}. Clips rendered {n_run} of 28, measured {n_meas}. " +
             ("The look on stills (by AI, not on the playing clip) is in." if looked else "The look on stills is NOT yet in: no arm reads servable before it."))
    L.append("")
    L.append("ANSWER")
    for size in SIZES:
        mine = [a for a in arms(size) if "keeps" in vs[a[0]]]
        keep = [a[1] for a in mine if vs[a[0]]["keeps"]]
        fit = [a[1] for a in mine if vs[a[0]].get("fits")]
        fitb = [a[1] for a in mine if vs[a[0]].get("fits_but")]
        both = [a[1] for a in mine if vs[a[0]]["keeps"] and vs[a[0]].get("fits")]
        L.append(f"  {size} (one stream clip today: {LINE[size]:g} s):")
        L.append(f"    keep the fix: {', '.join(keep) or 'none'}")
        L.append(f"    fit: {', '.join(fit) or 'none'}" + (f"; fit but for the upscaler: {', '.join(fitb)}" if fitb else ""))
        L.append(f"    keep the fix and fit: {', '.join(both) or 'none'}")
        bd = [a[1] for a in mine if "beats_dddd" in vs[a[0]] and all(vs[a[0]]["beats_dddd"].values())]
        L.append(f"    hedgehog AND alley both under one pass all dense (dddd) on both numbers (a report, not the rule): {', '.join(bd) or 'none'}")
        b, kind = best(vs, size)
        if b and looked:
            v = vs[b]
            L.append(f"    {'best servable arm' if kind == 'servable' else ('best arm, servable but for the upscaler port' if kind == 'servable_but' else 'no servable arm; the nearest arm')}: "
                     f"{v['name']}: hedgehog {pr(v['h'])}, alley {pr(v['a'])}; {fitword(v)}")
        one = [(a, tm[a[0]]["onereq"]) for a in mine if "onereq" in tm.get(a[0], {})]
        L.append(f"    as one request (estimate: the two calls - {ONE_REQ} s, task 1102's measured saving; beside the rule's sum, see TIMES): "
                 + ", ".join(f"{a[1]} {x:.2f}" for a, x in one))
        turn = [f"{a[1]} ({x:.2f} s, {'under' if x <= LINE[size] else 'over'} {LINE[size]:g} s"
                + ("" if a[2] == "b" else " without its upscaler") + ")"
                for a, x in one if (x <= LINE[size]) != bool(vs[a[0]].get("fits") or vs[a[0]].get("fits_but"))]
        L.append("      where that estimate reads differently from the rule's word (the rule's word stands): " + ("; ".join(turn) or "nowhere"))
    L.append("")
    L.append("export: x264 veryfast crf 17, no sharpen (the served stream recipe), from lossless frames; measures on that export.")
    L.append("  Every row of every table below is on that one export, arms and controls alike.")
    L.append("attention: every row below is dense ring attention on every forward (H3_SOL_ATTN=0), arms and controls alike.")
    L.append("like-for-like: arms compared only at the same pixel size, length, seed, frames, prompt, attention mode and export; every")
    L.append("  difference named (CONTROLS below).")
    L.append("")
    L.append("RECIPES (start + last frame, 10 s, 243 frames at 24 fps, sound from pass 1, clean prompt, lcm, no CFG, shift 12 video / 3 audio)")
    for fp, (nm, sz, n, s2) in FIRST.items():
        L.append(f"  {nm}: first pass {sz}, {n} lcm forwards to sigma 0; second pass at {s2}")
    L.append("  S3: second pass 3 lcm forwards, sigmas 0.813, 0.618, 0.347, 0.  S2: 2 forwards, 0.861111, 0.536111, 0 (SIGMAS.txt).")
    L.append("  start of the second pass = s0 x noise + (1 - s0) x upscaled latent.")
    L.append("  plain: bicubic on the two spatial axes of the latent, on the host. learned: the workflow's 2D upscaler file, on the host CPU.")
    L.append("")
    for size in SIZES:
        L.append(f"SHIMMER at {size}: shimmer_p90 whole frame / window, as shimmer.py prints it; crf 17 export; all rows dense")
        L.append(f"  windows: hedgehog x {WIN[size]['c4-s42'][0]} y {WIN[size]['c4-s42'][1]} {WIN[size]['c4-s42'][2]}x{WIN[size]['c4-s42'][3]}; "
                 f"alley x {WIN[size]['ca-s6'][0]} y {WIN[size]['ca-s6'][1]} {WIN[size]['ca-s6'][2]}x{WIN[size]['ca-s6'][3]}")
        ah, aa = nums(ms.get(f"ctl-{size}-anchor|c4-s42")), nums(ms.get(f"ctl-{size}-anchor|ca-s6"))
        dh, da = nums(ms.get(f"ctl-{size}-dddd|c4-s42")), nums(ms.get(f"ctl-{size}-dddd|ca-s6"))
        L.append(f"  {'row':<22} {'hedgehog':<14} {'x anchor':<15} {'alley':<14} {'x dddd':<15} {'detail h / a':<14} {'noise h / a':<12} {'under dddd on both (h, a)':<26} ghost outline (alley)")

        def row(label, hm, am, gid=None):
            gh = (lookj.get(gid) or {}).get("ghost")
            gh = "-" if gh is None else ("seen" if gh else "not seen")
            h, a = nums(hm), nums(am)
            bt = ", ".join(("yes" if beats(n, d) else "no") if n and d else "-" for n, d in ((h, dh), (a, da)))
            bt = "(dddd itself)" if label.startswith("dddd as served") else bt
            det = " / ".join(f"{m['full']['detail']:.2f}" if m else "-" for m in (hm, am))
            noi = " / ".join(f"{m['full']['noise_rms']:.2f}" if m else "-" for m in (hm, am))
            L.append(f"  {label:<22} {pr(h) if h else '-':<14} {ratio(h, ah) if h and ah else '-':<15} {pr(a) if a else '-':<14} "
                     f"{ratio(a, da) if a and da else '-':<15} {det:<14} {noi:<12} {bt:<26} {gh}")
        for k, _, what in CTL[size]:
            row({"anchor": "dense anchor", "dddd": "dddd as served", "l83": "8+3 learned (1094)", "b83": "8+3 bicubic (1100)",
                 "o64": "dddd (task 1098)"}[k], ms.get(f"ctl-{size}-{k}|c4-s42"), ms.get(f"ctl-{size}-{k}|ca-s6"), f"ctl-{size}-{k}")
        for a in arms(size):
            if vs[a[0]]["h"] or vs[a[0]]["a"]:
                row(a[1], ms.get(f"{a[0]}|c4-s42"), ms.get(f"{a[0]}|ca-s6"), a[0])
        L.append("  ghost outline (alley): the pale second outline beside the door frame, the seated woman, the letterbox and the scooter")
        L.append("    mirror in frames about 120-200 that task 1102's look found in plain-upscale alley clips; looked for by AI on whole-frame")
        L.append("    stills at frames 120, 140, 160, 180, 200 ('-' = not yet looked at). By RULE.txt's 'no artifact' term a clip where it is")
        L.append("    seen is not a servable arm.")
        if size == "1344x768":
            L.append("  The 8 + 3 plain alley number has two readings (09:52 PST order): 0.168 / 0.194 from the two-call driver (task 1100,")
            L.append("    the '8+3 bicubic (1100)' row above) and 0.192 / 0.218 from task 1102's one-request clip of the same recipe")
            L.append("    (1.14x / 1.12x of the driver's; hedgehog 0.011 / 0.004 against 0.010 / 0.003). The cause is not known from one")
            L.append("    seed (the draw or the path). Both are at or over dddd's 0.168 / 0.195: neither reading changes a word here.")
        else:
            mine = nums(ms.get("b-p4x640-s2|c4-s42"))
            if mine:
                rw, rn = mine[0] / 0.022, mine[1] / 0.005
                L.append("  Beside P4-640-S2-plain (09:52 PST order): task 1102's one-request hedgehog seed 42 clip at 1024x768, 4 + 2 forwards from")
                L.append(f"    a 640x480 first pass, bicubic in the request, reads 0.022 / 0.005 (detail 12.97) against this task's two-call "
                         f"{pr(mine)}")
                L.append(f"    (detail {ms['b-p4x640-s2|c4-s42']['full']['detail']:.2f}): whole frame {rw:.2f}x"
                         + (", over 1.10x, so named as a difference" if rw > 1.10 else ", inside 1.10x")
                         + f"; window {rn:.2f}x" + (", over 1.10x" if rn > 1.10 or rn < 1 / 1.10 else ", the same") + ".")
                L.append("    One clip each, so the cause is not known: one request against two calls, another draw of the first pass, or the")
                L.append("    second pass's two sigmas (task 1102's are not on record; this task's S2 is in SIGMAS.txt). Its clip was the first")
                L.append("    run of its size (no steady time), and no alley clip of that recipe exists as one request. It changes no word:")
                L.append("    either reading is at or under the 6-dense anchor's hedgehog numbers, and the alley is what keeps P4-640-S2-plain")
                L.append("    from 'keeps the fix'.")
        for k, _, what in CTL[size]:
            L.append(f"    {k}: {what}")
        L.append("  The words, arm by arm:")
        for a in arms(size):
            L.append(f"    {a[1]}: {words(vs[a[0]])}")
        bd = [a[1] for a in arms(size) if "beats_dddd" in vs[a[0]] and all(vs[a[0]]["beats_dddd"].values())]
        nb = [a[1] for a in arms(size) if "beats_dddd" in vs[a[0]] and not all(vs[a[0]]["beats_dddd"].values())]
        L.append("  Hedgehog AND alley both under one pass all dense (dddd) on both numbers (last column; a report beside the rule's words,")
        L.append(f"  asked for at 09:15 PST, not a rule):  yes: {', '.join(bd) or 'none'}.  no: {', '.join(nb) or 'none'}.")
        L.append("  Hedgehog at or under the 8-dense anchor's 0.023 / 0.023 on both numbers" +
                 (" (a cross-size reading here: that anchor is a 1344x768 clip)" if size == "1024x768" else "") + ":")
        yes = [a[1] for a in arms(size) if vs[a[0]].get("under023")]
        no = [a[1] for a in arms(size) if vs[a[0]].get("under023") is False]
        L.append(f"    yes: {', '.join(yes) or 'none'}.  no: {', '.join(no) or 'none'}.")
        L.append("")
    L.append("TIMES (seconds, blx04, kept renders; a p1 call = prompt encode + frame encode + forwards + sound decode, no video decode;")
    L.append("a second-pass call = prompt encode + frame encode + forwards + sound decode + video decode)")
    L.append("  One stream clip = pass 1 call + upscale + pass 2 call - the second call's prompt encode - one of the two sound decodes")
    L.append("  (the two subtractions are labelled estimates, taken from the second call's own stage times; one request was not run here).")
    L.append("  As one request (added on the 09:52 PST order; the rule's sum above still gives every word): task 1102 ran the 8 + 3 recipe")
    L.append("  at 1344x768 as one request, 14.23 s against 15.00 s as two calls: 0.77 s saved (one prompt encode 0.34, one audio stage")
    L.append("  0.35, the rest 0.08); it landed on ltx-rt as 3c029caa2783. The one-request time of every arm here is that one saving")
    L.append("  applied to this task's two-call sum (pass 1 call + pass 2 call - 0.77): an estimate, not measured, since no render here")
    L.append("  took that path and the saving was measured at one recipe and size only. The bicubic upscale runs inside the request, so")
    L.append("  the host upscale call is not added; a learned arm's figure is without its upscaler.")
    for size in SIZES:
        L.append(f"  {size}, line {LINE[size]:g} s:")
        for aid, name, u, fp, t, sz in arms(size):
            tt = tm.get(aid, {})
            if not tt.get("per"):
                L.append(f"    {name}: not run")
                continue
            for cs, p in tt["per"].items():
                p1, p2, s1, s2 = p["p1"], p["p2"], p["p1"]["sections_s"], p["p2"]["sections_s"]
                upt = f"{p['up'][0]:.2f}" if p["up"] else "?"
                L.append(f"    {name} {SCENES[cs].split()[0]}: pass 1 {p1['render_s']:.2f} (prompt {s1['encoder']:.2f}, frames {s1['vae_encode']:.2f}, forwards "
                         f"{' '.join(f'{x:.2f}' for x in p1['step_s'])}, sound {s1['audio']:.2f}, residue {p['res1']:.2f}) + upscale {upt}"
                         f" + pass 2 {p2['render_s']:.2f} (prompt {s2['encoder']:.2f}, frames {s2['vae_encode']:.2f}, forwards "
                         f"{' '.join(f'{x:.2f}' for x in p2['step_s'])}, sound {s2['audio']:.2f}, decode {s2['vae']:.2f}, residue {p['res2']:.2f})"
                         f" - {s2['encoder']:.2f} - {s2['audio']:.2f} = " + (f"{p['clip']:.2f}" if p["clip"] is not None and u == "b" else f"{p['device']:.2f} device stages")
                         + ("" if p["steady"] else f"  NOT STEADY, not counted ({p['why']})"))
            L.append(f"      -> {fitword(vs[aid])} (mean of {tt['n_steady']} steady scene{'s' if tt['n_steady'] != 1 else ''})")
            if "onereq" in tt:
                d = tt["onereq"] - LINE[size]
                twin = tm.get("b" + aid[1:], {}).get("onereq") if u == "l" else None
                L.append(f"      as one request (estimate): {tt['two']:.2f} - {ONE_REQ} = {tt['onereq']:.2f} s"
                         + (" without the upscaler" if u == "l" else "") + f": {abs(d):.2f} s {'under' if d <= 0 else 'over'} {LINE[size]:g} s"
                         + (f"; the same two passes in the plain job (job 932): {twin:.2f} s" if twin is not None else "")
                         + ("" if (d <= 0) == bool(vs[aid].get("fits") or vs[aid].get("fits_but")) else "  [reads differently from the rule's word, which stands]"))

    def rng(u, k):
        xs = [v["p2"]["sections_s"][k] for a in arms() if a[2] == u for v in tm.get(a[0], {}).get("per", {}).values()
              if not v["p2"].get("not_steady")]
        return f"{min(xs):.2f}-{max(xs):.2f}" if xs else "-"
    L.append("  Some of the learned job's second calls (job 940) carried slower host stages than the plain job's (steady second calls:")
    L.append(f"  prompt encode {rng('l', 'encoder')} s against {rng('b', 'encoder')} s, sound {rng('l', 'audio')} s against {rng('b', 'audio')} s); the cause was not separated.")
    L.append("  The rule's sum subtracts both stages as measured, the one-request estimate does not: hence the plain job's figure beside")
    L.append("  it (the two passes have the same shapes and forwards with either upscale).")
    L.append("  plain upscale: the whole host call (load, bicubic, save); the interpolation itself is 0.02-0.07 s.")
    L.append("  learned upscale: the workflow's upscaler on 4 host CPU threads, minutes a latent (upscale.jsonl); it has no device port.")
    L.append("")
    L.append("reconcile: per-step x steps + stages = whole clip, residue named: each line above gives a call's stages, its forwards one by")
    L.append("  one and the residue (call - forwards - stages; the driver's own bookkeeping between stages). One stream clip is a sum")
    L.append("  of two calls and the upscale; what one request really takes was not run here (task 1102 measured it at 8 + 3 and")
    L.append("  1344x768 only: 14.23 s = 15.00 s as two calls - 0.77 s; the 'as one request' lines above apply that saving, an estimate).")
    L.append("")
    L.append(f"gap: clip time against the target ({TARGET} s for the 10 s clip); each open cut with seconds per clip, measured or estimated; the gap left:")
    for size in SIZES:
        for a in arms(size, "b"):
            tt = tm.get(a[0], {})
            if "clip" in tt:
                L.append(f"    {a[1]}: {tt['clip']:.2f} s, gap {tt['clip'] - TARGET:.2f} s")
    L.append(section("gap.section.txt").rstrip())
    L.append("")
    L.append("background: the arm against dense full-resolution steps on the same seeds on the background-stability measure, beside the")
    L.append("  speed (tt-project/t990/bgstab.py, pair = dense anchor of the size and scene, arm). A cell that swims does not land.")
    L.append("  Outside = own-mask swim ratio - 1 over 0.5, or static share under 0.7x the anchor's. A pair counts only when both")
    L.append("  cameras move at least 0.5 px a frame and within 3x; else 'background not judged', the same limits as a weaker reading.")
    for size in SIZES:
        for cs in SCENES:
            for mid, _, label in clips(cs, size):
                if not mid.startswith("ctl-") or mid.startswith(f"ctl-{size}-dddd"):
                    sp = f" [{fitword(vs[mid.split('|')[0]]).split(':')[0]}]" if mid.split("|")[0] in vs else ""
                    L.append(f"    {size} {SCENES[cs].split()[0]} {label}{sp}: {bgline(bgrec(mid))}")
    L.append("")
    L.append("softness (shimmer.py detail, whole frame, against the dense anchor of the size; under 0.95x = softer):")
    for size in SIZES:
        for a in arms(size):
            v = vs[a[0]]
            if "detail" in v:
                L.append(f"    {a[1]}: " + ", ".join(f"{SCENES[cs].split()[0]} {d:.2f} against {an:.2f} ({r}x)" for cs, d, an, r in v["detail"])
                         + (": SOFTER" if v["soft_num"] else ": not softer"))
    L.append("")
    L.append("look (by AI on stills, frames 0, 40, 80, 100, 120, 160, 200, 242 and full-size crops at 40, 120, 200; not on the playing clip):")
    L.append("  " + section("look.section.txt").rstrip().replace("\n", "\n  "))
    lum = {r["id"]: r for r in load(f"{M}/luma.jsonl")}
    L.append("  luma of the 8 stills (ffmpeg signalstats, 0-255: mean / 10th / 90th percentile; beside the look, not in the rule):")
    for size in SIZES:
        for cs in SCENES:
            got = [(label, lum.get(mid)) for mid, _, label in clips(cs, size)]
            L.append(f"    {size} {SCENES[cs].split()[0]}: " + "; ".join(f"{label} {r['yavg']:.0f} / {r['ylow']:.0f} / {r['yhigh']:.0f}" for label, r in got if r and "yavg" in r))
    L.append("")
    L.append("CONTROLS (existing clips, nothing rendered; each re-measured here by the same tool on its crf 17 export)")
    L.append("  " + section("controls.section.txt").rstrip().replace("\n", "\n  "))
    L.append("")
    L.append("PLAIN OR LEARNED UPSCALE, and what was not run")
    L.append("  " + section("decisions.section.txt").rstrip().replace("\n", "\n  "))
    L.append("")
    L.append("verdict: PSNR, PCC and audio cosine are a first pass only. Video: VBench not worse than dense plus a side-by-side look")
    L.append("  (visible artifacts or tile seams fail). Audio: its own quality, for dense and the arm alike (the arms' sound is pass 1's,")
    L.append("  so it is the low-resolution first pass's sound, not the anchor's). A first-pass miss is reported, never a drop.")
    L.append("  No VBench run is ordered here; VBench on more seeds is what a default would still need.")
    L.append("sources: " + section("sources.section.txt").rstrip().replace("\n", "\n  "))
    L.append("model card: " + section("modelcard.section.txt").rstrip().replace("\n", "\n  "))
    L.append("open condition: the user's look at the playable clips (for-the-page/) and pairs. A servable arm is a proposal; nothing")
    L.append("  changes in serving or in any default. One clip a scene on one seed: the wider seed check of the best arm is a follow-up.")
    L.append("")
    L.append("Files: RULE.txt, SIGMAS.txt, clips/ (every arm), pairs/ (full size: control left, arm right), for-the-page/, index.html;")
    L.append(f"  records: {M}/measures.jsonl, bg/, stills/; {O}/results.jsonl;")
    L.append("  drivers and notes: tt-project/t1101/ in the project repository.")
    with open(f"{OUT}/TABLE.txt.tmp", "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(f"{OUT}/TABLE.txt.tmp", f"{OUT}/TABLE.txt")
    json.dump({a: {k: v for k, v in x.items() if k not in ("t", "look")} | {"time": {k: v for k, v in x["t"].items() if k != "per"}}
               for a, x in vs.items()}, open(f"{M}/verdicts.json", "w"), indent=1)
    print(f"{stamp()} table written: {n_meas} clips measured", flush=True)


def report2(u="b"):
    """The first second-pass numbers of one upscale kind as a note for the user. Plain: a draft (the session checks and sends
    it). Learned: the same wording, sent by the worker as it exists (09:15 PST update) when it is under 800 characters."""
    tag = "2" if u == "b" else "2l"
    if any(os.path.exists(f"{HERE}/report{tag}{x}") for x in (".draft.txt", ".txt", ".posted")):
        return
    vs = verdicts()
    mine = [a for a in arms(None, u) if vs[a[0]]["run"]["c4-s42"] or vs[a[0]]["run"]["ca-s6"]]
    if not mine or any("keeps" not in vs[a[0]] for a in mine):
        return
    ms = measures()
    cut = len(UPS[u]) + 1
    fit = "fits" if u == "b" else "fits_but"
    both = [a[1][:-cut] for a in mine if vs[a[0]]["keeps"] and vs[a[0]].get(fit)]
    head = ("keeps the shimmer fix and fits a stream clip" if u == "b" else
            "keeps the shimmer fix and its device stages fit a stream clip (the upscaler still runs on the host, minutes a clip)")
    T = [f"Task 1101, short two-pass with the {UPS[u]} upscale, first numbers ({stamp()[:9]}): {head}: {', '.join(both) or 'no arm'}."]
    for size in SIZES:
        ah, da = nums(ms.get(f"ctl-{size}-anchor|c4-s42")), nums(ms.get(f"ctl-{size}-dddd|ca-s6"))
        T.append(f"{size}, line {LINE[size]:g} s; hedgehog anchor {pr(ah)}, alley dddd {pr(da)}:")
        for a in mine:
            v = vs[a[0]]
            if v["size"] == size:
                sec = v["t"].get("clip" if u == "b" else "device")
                T.append(f"{a[1][:-cut]}: {pr(v['h'])}; {pr(v['a'])}; {f'{sec:.1f} s' if sec else 'no steady time'}; "
                         f"{'keeps' if v['keeps'] else 'loses'}, {'fits' if v.get(fit) else 'too slow'}")
    T.append("Hedgehog; alley; " + ("clip time" if u == "b" else "device time without the upscale") + ". Whole frame / window, dense, crf 17. "
             + ("Stills not yet looked at; learned-upscale arms follow." if u == "b" else "Stills not yet looked at; the final table follows."))
    text = "\n".join(T) + "\n"
    if u == "l":  # the compact wording, so that it goes out by itself under 800 characters
        keep = [a for a in mine if vs[a[0]]["keeps"]]
        nfit = sum(1 for a in keep if vs[a[0]].get(fit))
        for win, tail in ((True, " Stills not yet looked at; the final table follows."), (True, ""), (False, " Windows: the table.")):
            sp = (lambda n: pr(n).replace(" / ", "/")) if win else (lambda n: f"{n[0]:.3f}" if n else "not measured")
            T = [f"Short two-pass, learned upscale, first numbers ({stamp()[:9]}): {len(keep) or 'none'} of {len(mine)} arms keep{'' if len(keep) != 1 else 's'} the shimmer fix"
                 + (f", {nfit or 'none'} of them within a stream clip's time" if keep else "") + ". Times are without the upscale (host, minutes a clip)."]
            for size in SIZES:
                ah, da = nums(ms.get(f"ctl-{size}-anchor|c4-s42")), nums(ms.get(f"ctl-{size}-dddd|ca-s6"))
                T.append(f"{size} ({LINE[size]:g} s; hedgehog anchor {sp(ah)}; alley dddd {sp(da)}):")
                for a in mine:
                    v = vs[a[0]]
                    if v["size"] == size:
                        sec = v["t"].get("device")
                        T.append(f"{a[1][:-cut]}: {sp(v['h'])}, {sp(v['a'])}, {f'{sec:.1f} s' if sec else 'no steady time'}, "
                                 + (("keeps, fits" if v.get(fit) else "keeps, slow") if v["keeps"] else "loses"))
            T.append(f"Arm: hedgehog, alley ({'whole frame/window' if win else 'whole frame'}), device time." + tail)
            text = "\n".join(T) + "\n"
            if len(text) < 800:
                break
    name = f"report{tag}.draft.txt" if u == "b" or len(text) >= 800 else f"report{tag}.txt"
    open(f"{HERE}/{name}", "w").write(text)
    print(f"{stamp()} report {tag} written as {name}: {len(text)} characters", flush=True)


def page():
    """for-the-page/<scene>/: three playable clips a size; index.html. Text and copies only."""
    vs = verdicts()
    readme = ["Three playable clips a scene and size (task 1101, Mystic 0.25, every forward dense, x264 veryfast crf 17 no sharpen,",
              "10 s, 243 frames, with sound). 1 = all dense as served (dddd, 4 dense forwards); 2 = the two-pass arm named below;",
              "3 = the dense anchor (8 dense forwards at 1344x768; at 1024x768 the 6-forward clip, the nearest: no 8-forward clip exists).",
              "A servable arm is a proposal: nothing changes in serving until the user has looked. Words: ../RULE.txt, numbers: ../TABLE.txt.", ""]
    html = ["<!doctype html><meta charset=utf-8><title>two-pass short recipe (task 1101)</title>",
            "<style>body{font-family:sans-serif;margin:24px;max-width:1500px} video{width:100%;max-width:1344px} pre{white-space:pre-wrap}</style>",
            "<h1>Shortened two-pass recipe for stream clips (task 1101)</h1>",
            "<p>Mystic 0.25, every forward dense, export x264 veryfast crf 17 without sharpening. Numbers and words: "
            "<a href=TABLE.txt>TABLE.txt</a>, rule written before the clips: <a href=RULE.txt>RULE.txt</a>, sigmas: <a href=SIGMAS.txt>SIGMAS.txt</a>. "
            "Every arm: <a href=clips/>clips/</a>; full-size pairs (control left, arm right): <a href=pairs/>pairs/</a>.</p>"]
    for cs in SCENES:
        os.makedirs(f"{OUT}/for-the-page/{SHORT[cs]}", exist_ok=True)
        for size in SIZES:
            b, kind = best(vs, size)
            if not b or not os.path.exists(arm_clip(b, cs)):
                readme.append(f"{SHORT[cs]} {size}: no two-pass clip to show.")
                continue
            v = vs[b]
            tag = {"servable": "", "servable_but": "-SERVABLE-BUT-FOR-THE-UPSCALER-PORT", "nearest": "-NOT-SERVABLE-nearest-arm"}[kind]
            files = ((f"{size}-1-all-dense-as-served-dddd.mp4", ctl_clip(size, "dddd", cs), "all dense as served (dddd, 4 dense forwards)"),
                     (f"{size}-2-two-pass-{v['name']}{tag}.mp4", arm_clip(b, cs), f"two-pass {v['name']}" + {"servable": " (the best servable arm)",
                      "servable_but": " (servable but for the upscaler's port)", "nearest": " (NOT servable: the nearest arm)"}[kind]),
                     (f"{size}-3-dense-anchor-{'8' if size == '1344x768' else '6'}-forwards.mp4", ctl_clip(size, "anchor", cs),
                      "dense anchor, 8 forwards" if size == "1344x768" else "dense anchor, 6 forwards (the nearest: no 8-forward clip at this size)"))
            html.append(f"<h2>{SCENES[cs]}, {size}</h2>")
            m = measures()
            for name, src, what in files:
                dst = f"{OUT}/for-the-page/{SHORT[cs]}/{name}"
                if not os.path.exists(dst):
                    shutil.copy2(src, dst + ".tmp")
                    os.replace(dst + ".tmp", dst)
                html.append(f"<h3>{what}</h3><video controls loop preload=metadata src='for-the-page/{SHORT[cs]}/{name}'></video>")
            other = ("l" if v["up"] == "b" else "b") + b[1:]
            base = v["name"][:-len(UPS[v["up"]]) - 1]
            extra = []
            if os.path.exists(arm_clip(other, cs)):
                extra.append((f"{size}-2b-same-recipe-{UPS[other[0]]}-upscale-{base}.mp4", arm_clip(other, cs),
                              f"the same recipe ({base}) with the {UPS[other[0]]} upscale, to judge 'harder and darker' against clip 2"))
            pv = f"{OUT}/pairs/{base}-{SHORT[cs]}.plain-vs-learned.mp4"
            if os.path.exists(pv):
                extra.append((f"{size}-2c-side-by-side-plain-left-learned-right-{base}.mp4", pv, f"{base}: plain upscale left, learned upscaler right"))
            if cs == "c4-s42" and size == "1344x768":  # existing clips of tasks 1100 and 1094, copied, no new render
                extra.append(("1344x768-8plus3-plain-bicubic-task-1100.mp4", f"{PRIV}/fine-noise/two-pass/clips/v1tm025-2p-bic-fl-c4-s42.mp4",
                              "8 + 3 forwards (task 1100): plain bicubic upscale of the 896x512 first pass"))
                extra.append(("1344x768-8plus3-learned-task-1094.mp4", f"{PRIV}/fine-noise/two-pass/clips/v1tm025-2p-046-fl-c4-s42.mp4",
                              "8 + 3 forwards (task 1094): the learned upscaler on the same first pass"))
            for name, src, what in extra:
                dst = f"{OUT}/for-the-page/{SHORT[cs]}/{name}"
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.copy2(src, dst + ".tmp")
                    os.replace(dst + ".tmp", dst)
                if os.path.exists(dst):
                    html.append(f"<h3>{what}</h3><video controls loop preload=metadata src='for-the-page/{SHORT[cs]}/{name}'></video>")
                    readme.append(f"{SHORT[cs]} {size}: {name}: {what}.")
            pl = f"{M}/stills/pl-{size}-{b[2:]}-{cs}.f120.jpg"
            if os.path.exists(pl):
                name = f"{size}-still-frame-120-plain-left-learned-right-{v['name'][:-len(UPS[v['up']]) - 1]}.jpg"
                shutil.copy2(pl, f"{OUT}/for-the-page/{SHORT[cs]}/{name}")
                html.append(f"<h3>one still, frame 120: plain upscale left, learned upscale right (the same first pass and second pass)</h3><img style='width:100%' src='for-the-page/{SHORT[cs]}/{name}'>")
            if cs == "ca-s6":
                lk = json.load(open(f"{HERE}/look.json")) if os.path.exists(f"{HERE}/look.json") else {}
                for u in UPS:
                    seen = sorted((a for a in arms(size, u) if (lk.get(a[0]) or {}).get("ghost")), key=lambda a: a[0] != b)
                    for a in seen[:1]:
                        n = lk[a[0]].get("ghost_frame", 160)
                        g = f"{M}/stills/ghost-{size}-{a[0]}.f{n}.jpg"
                        if os.path.exists(g):
                            name = f"{size}-still-frame-{n}-ghost-outline-dense-anchor-left-{a[1]}-right.jpg"
                            shutil.copy2(g, f"{OUT}/for-the-page/{SHORT[cs]}/{name}")
                            html.append(f"<h3>ghost outline, frame {n}: the dense anchor left, {a[1]} right (a pale second outline; seen by AI on stills)</h3>"
                                        f"<img style='width:100%' src='for-the-page/{SHORT[cs]}/{name}'>")
                            readme.append(f"{SHORT[cs]} {size}: {name}: the ghost outline as seen in {a[1]}; {UPS[u]} arms where it is seen: "
                                          + ", ".join(x[1] for x in seen) + ".")
            mine = nums(m.get(f"{b}|{cs}"))
            readme.append(f"{SHORT[cs]} {size}: the two-pass clip is {v['name']} ({ {'servable': 'the best servable arm', 'servable_but': 'servable but for the port of the upscaler to the device', 'nearest': 'NOT servable, the nearest arm'}[kind]}): "
                          f"shimmer whole frame / window {pr(mine)} against all dense as served {pr(nums(m.get(f'ctl-{size}-dddd|{cs}')))} and the dense anchor "
                          f"{pr(nums(m.get(f'ctl-{size}-anchor|{cs}')))}; {fitword(v)}."
                          + (f" As one request (an estimate: its two calls - {ONE_REQ} s, task 1102's measured saving): {v['t']['onereq']:.2f} s"
                             + (" without the upscaler" if v["up"] == "l" else "") + f" against the {LINE[size]:g} s line." if "onereq" in v["t"] else ""))
            if kind == "nearest":
                readme.append(f"    why not servable: {words(v)}")
    readme.append("")
    readme.append(section("page.section.txt").rstrip())
    open(f"{OUT}/for-the-page/README.txt", "w").write("\n".join(readme) + "\n")
    html.append("<h2>Table</h2><pre>" + open(f"{OUT}/TABLE.txt").read().replace("&", "&amp;").replace("<", "&lt;") + "</pre>")
    open(f"{OUT}/index.html", "w").write("\n".join(html) + "\n")
    print(f"{stamp()} page folder and index.html written", flush=True)


if __name__ == "__main__":
    for d in ("crops", "stills", "bg", "tmp"):
        os.makedirs(f"{M}/{d}", exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "table":
        table()
    elif mode == "page":
        table()
        page()
    else:
        n_up = len([f for f in os.listdir(O) if f.startswith("up-l-")])
        early = n_up < 8 and not os.path.exists(f"{HERE}/chain1101.done")
        shimmer()  # the numbers first, with no limit
        step("report 2", report2)
        step("report 2l", lambda: report2("l"))
        step("table", table)
        if any(os.path.exists(f"{HERE}/report{r}.txt") and not os.path.exists(f"{HERE}/report{r}.posted") for r in ("2", "2l")):
            print(f"{stamp()} a report waits to be sent: the side products are left for the next call", flush=True)
            os.utime(os.path.abspath(__file__))
            sys.exit(0)
        T0 = time.time()
        BUDGET = None if os.path.exists(f"{HERE}/chain1101.done") else 240  # short calls while the device job may end
        todo = (("stills", stills),) if early else (("stills", stills), ("background", bg), ("pairs", pairs))
        left = [what for what, fn in todo if step(what, fn) is False] + (["background", "pairs"] if early else [])
        step("table", table)
        if left:
            print(f"{stamp()} left for the next call: {', '.join(left)}", flush=True)
            os.utime(os.path.abspath(__file__))
        else:
            open(f"{M}/all.done", "w").write(stamp() + "\n")
