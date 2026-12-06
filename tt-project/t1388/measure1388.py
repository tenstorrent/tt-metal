#!/usr/bin/env python3
"""Task #1388 (orders o496, o497): the rows of RULE-GRID10.txt and RULE-2P.txt for old Eros (file q7a), ex4 first+last
frame, 10 s, 1344x768, one arm (T1388_ARM) against served (sv, one pass, 4 Euler forwards on nodes 0 8 16 24 32):
  a31 = two passes, 3 small forwards (2/3 size) + learned upscale + 1 full-size forward from the file's node 31
  b41 = the same with 4 small forwards
  tx  = one pass as served with the text-only prompt (MINIMAX_H3_PROMPT_KEYFRAMES=0)
Task 1367's measure1367.py with the arms, the result folder, the seeds (T1388_SEEDS, default 42 43 44) and the lines of
RULE-2P.txt changed. Served's clips are the ones this task's own job rendered beside the arms (same tree, same decode),
exported and measured here like the arms. Their latents equal task 1357's kept served clips on hash (the proof that the
weights file is the same); their frames do not, since the tree's decode of this job changed after task 1357's tree
(97b1dfc1ca7c, 32 px tile overlap), so task 1357's kept exports are not the served side here.
  measure1388.py noise                 the records' start-noise hashes, per seed across the two arms
  measure1388.py pf fur|whole CLIP...  the chat's perframe.py (read only) on each clip: fur window BOX 100,330,320,240
                                       or the whole frame, MARGIN=16; its text is kept in pf/<view>/<clip>.txt
  measure1388.py head CLIP...          task 1324's head reading on frames 0-12 of an export (.mp4) or of the lossless
                                       frames (.yuv)
  measure1388.py pose YUV...           task 1324's pose-jump measure on the lossless frames 0-12
  measure1388.py first CLIP...         the chat's first.py (read only): still-pixel flicker of the text and leaves windows
  measure1388.py pair SEED...          PSNR and PCC of the arm against served on the raw export (task 1332's way) and the
                                       labelled side-by-side clips (served left), raw and as served
  measure1388.py sheets SEED...        per seed: 2x fur crops at frames 8, 24, 120 (served, the arm, Console's where it
                                       has the seed), frames 0-11 (served on top) and stills of the pair
  measure1388.py table                 TABLE-<arm>.txt and verdict-<arm>.json: every line of the rule with its rows

Exports come from task 1345's measure1345.py (raw, as8 = serving's tone lift, pin and 8-frame fade, raw-sharp).
  measure1388.py last CLIP...          the last frame of an export against the last picture (PSNR, luma difference)
Writes only under the result folder twopass (this task's machine change entry)."""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = Path(os.environ.get("T1388_G") or "/home/smarton/fasth3/private/blur-olderos/twopass")
OUT = Path(os.environ.get("T1388_OUT") or "/home/smarton/fasth3/data/t1388/out/q7a")
RULE2 = Path("/home/smarton/fasth3/private/blur-olderos/RULE-2P.txt")
LAST = Path("/home/smarton/fasth3/data/t1388/frames/ex4-last.png")
BLUR = (2.09, 2.15, 2.01)  # RULE-2P line (j): the blur line at frames 8 / 24 / 120
TTC = (2.39, 2.45, 2.31)  # TT Console's row, as RULE-2P quotes it
OUT_SV = Path("/home/smarton/fasth3/data/t1357/out/q7a")  # served's records, task 1357's job (read only here)
RULE = Path("/home/smarton/fasth3/private/blur-olderos/RULE-GRID10.txt")
CHAT = Path("/home/smarton/chat-run")
PIC = CHAT / "chili/ex4-first.jpg"
SEEDS = [int(x) for x in (os.environ.get("T1388_SEEDS") or "42 43 44").split()]
NODES = {"sv": "0 8 16 24 32", "a31": "3 small + 1 full", "b41": "4 small + 1 full", "tx": "one pass, text-only",
         "a31t": "3 small + 1 full, text-only", "f24": "3 small + 1 full from node 24",
         "f24t": "3 small + 1 full from node 24, text-only", "h3t": "one pass, 3 forwards on nodes 0 10 21 32",
         "h3a": "one pass, 3 forwards on nodes 0 12 24 32", "h3b": "one pass, 3 forwards on nodes 0 14 28 32",
         "h3c": "one pass, 3 forwards on nodes 0 8 24 32", "h3o": "nodes 0 10 21 32 with the 32 px decode tile overlap",
         "h3tt": "nodes 0 10 21 32, text-only", "h3co": "nodes 0 8 24 32 with the 32 px decode tile overlap"}
TWO = ("a31", "b41", "a31t")  # a small stage, the learned upscale and a refine pass
LOW = ("f24", "f24t")  # a small stage, the learned upscale and the request's own last step at full size (no refine pass)
# the cut arm of 12-05 23:00 PST: one pass at full size, 3 forwards (job 227, with svr); h3c, h3o and h3tt are the
# arms of the 10-seed job of 12-06 (RULE-2P.txt, addition of 01:20 PST)
ONE3 = ("h3t", "h3a", "h3b", "h3c", "h3o", "h3tt", "h3co")  # h3co: RULE-H3C10.txt
SPEED = TWO + LOW + ONE3  # the arms that are read against 8.0 s and the blur line
FACE = (240, 328, 224, 208)  # x, y, w, h: the head window of RULE-DIP.txt (task 1324's pose1324.py HEAD)
ARM = os.environ.get("T1388_ARM") or "a31"
if ARM not in NODES or ARM == "sv":
    sys.exit(f"T1388_ARM must be one of {' '.join(k for k in NODES if k != 'sv')}, not {ARM}")
ARMS = ("sv", ARM)
# The 10-seed job: seconds are read only from that job's own timed clips. T1388_SEC_SEEDS = the arm's seeds of the job,
# T1388_SVR_SEEDS = svr's (unset: T1388_SEEDS). T1388_JOB names the job in the table's text.
SEC_SEEDS = [int(x) for x in (os.environ.get("T1388_SEC_SEEDS") or "").split()] or SEEDS
SVR_SEEDS = [int(x) for x in (os.environ.get("T1388_SVR_SEEDS") or "").split()] or SEEDS
JOB = os.environ.get("T1388_JOB")
OLD = "g" + "31"  # the table text below still names task 1357's arm; it is replaced by ARM when written
W, H = 1344, 768
FUR_BOX = "100,330,320,240"
FR = (8, 24, 120)
CONSOLE = {s: CHAT / f"cb/b1/ttc-s{s}.mp4" for s in (44, 42, 43)}
JOB759 = {44: ("66c38c4a09d805db", "71125d391cae036e"), 42: ("86f4a49fd5b0211e", "0373310fab9b8f55"),
          43: ("bf2f6280ec4b7960", "a3d9e75b37fc40c2")}
ENC = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
       "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24").split()
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
VB_FAST = ("subject_consistency", "background_consistency", "imaging_quality")
VB_ALL = VB_FAST + ("motion_smoothness", "dynamic_degree")


def stem(arm, seed):
    return f"q7a-ex4fl-10-{arm}-s{seed}"


def clip(arm, seed, exp="raw"):
    return G / "clips" / f"{stem(arm, seed)}-{exp}.mp4"


def rows(name):
    p = G / "rows" / name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def append(name, row):
    p = G / "rows" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ff(*args, capture=False):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", *map(str, args)], capture_output=capture,
                          check=True)


def tool(script, args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("PASS", "BOX", "MARGIN")}
    e.update(env or {})
    return subprocess.run([sys.executable, "-I", str(script), *map(str, args)], capture_output=True, text=True, env=e,
                          check=True).stdout


# ---- noise ----------------------------------------------------------------------------------------------------------
def record(arm, seed, here=False):
    p = (OUT_SV if arm == "sv" and not here else OUT) / f"{stem(arm, seed)}.json"
    return json.loads(p.read_text()) if p.exists() else None


def draw(r):
    return r["noise_sha256"][0] if r and r.get("noise_sha256") else None


def cmd_noise():
    out = {}
    for s in SEEDS:
        r = {a: record(a, s) for a in ARMS}
        n = {a: draw(r[a]) for a in ARMS}
        row = {"seed": s, **{a: n[a] for a in ARMS}, "same": bool(n["sv"]) and n["sv"] == n[ARM],
               "nodes": {a: (r[a].get("main_pdd_nodes") if r[a] else None) for a in ARMS}}
        if ARM in TWO:
            # the records' first noise hash is the full-size draw (the small pass resizes it), so it equals served's
            # on the same seed; the seed is judged when it does and the two two-pass arms drew the same noise
            other = record("b41" if ARM == "a31" else "a31", s)
            if ARM == "a31t":  # arm D draws twice like arm A: both hashes must equal arm A's of the seed
                twin, mine = (other or {}).get("noise_sha256"), (r[ARM] or {}).get("noise_sha256")
            else:
                twin, mine = draw(other), n[ARM]
            row["twin"] = None if not twin else twin == mine
            row["eq_sv"] = bool(n["sv"]) and n["sv"] == n[ARM]
            row["same"] = row["eq_sv"] and row["twin"] is not False
            row["refine_nodes"] = (r[ARM] or {}).get("refine_pdd_nodes_ran")
        if ARM in LOW:
            # arms F and G draw once, at full size: the hash must be served's; the full-size forward runs the file's
            # own last step
            row["draws"] = len((r[ARM] or {}).get("noise_sha256") or [])
            row["last_nodes"] = (r[ARM] or {}).get("pdd_nodes_last_stage")
            row["same"] = row["same"] and row["draws"] == 1
        h = record("sv", s, here=True)
        if ARM in ONE3:
            # one draw at full size, served's of the seed; svr is served rendered again in the cut's own job: its latent
            # and frames must equal job 179's served clip of the seed for the quality rows to stand against that clip
            v = record("svr", s)
            row["draws"] = len((r[ARM] or {}).get("noise_sha256") or [])
            row["same"] = row["same"] and row["draws"] == 1
            row["sigmas"] = (r[ARM] or {}).get("video_sigmas")
            row["svr"] = None if not (v and h) else {
                **{k: v.get(k) == h.get(k) for k in ("latent_sha256", "crc32", "weights")}, "noise": draw(v) == draw(h),
                "latents": [v.get("latent_sha256"), h.get("latent_sha256")]}
        if h and r["sv"]:
            row["sv_here"] = {k: h.get(k) == r["sv"].get(k) for k in ("latent_sha256", "crc32", "weights")}
            row["sv_here"]["noise"] = draw(h) == n["sv"]
            row["sv_here"]["latent_sha256"] = [h.get("latent_sha256"), r["sv"].get("latent_sha256")]
        if s in JOB759 and n["sv"]:
            row["job759"] = (n["sv"]["video"], n["sv"]["audio"]) == JOB759[s]
        out[str(s)] = row
        print("noise", row, flush=True)
    (G / "rows").mkdir(parents=True, exist_ok=True)
    (G / "rows" / f"noise-{ARM}.json").write_text(json.dumps(out, indent=1) + "\n")


# ---- perframe -------------------------------------------------------------------------------------------------------
def cmd_pf(view, clips):
    d = G / "pf" / view
    d.mkdir(parents=True, exist_ok=True)
    for c in clips:
        dst = d / (Path(c).stem + ".txt")
        if dst.exists() or not Path(c).exists():
            continue
        text = tool(CHAT / "perframe.py", [PIC, c], {"MARGIN": "16", "BOX": FUR_BOX if view == "fur" else ""})
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.rename(dst)
        print("pf", view, text.splitlines()[0] if text else "(empty)", flush=True)


def pf(view, name):
    """{'flicker', 'still', 'frames', 'detail': {frame: v}, 'luma': {frame: v}} of one kept perframe text, or None."""
    p = G / "pf" / view / (name + ".txt")
    if not p.exists():
        return None
    t = p.read_text().splitlines()
    m = re.match(r"^(\S+) frames (\d+) still (\d+)% flicker ([\d.]+)", t[0])
    if not m:
        return None
    got = {"frames": int(m.group(2)), "still": int(m.group(3)), "flicker": float(m.group(4))}
    cols = {}
    for line in t[1:4]:
        k, v = line.split(":", 1)
        cols[k.strip()] = v.split()
    fr = [int(x) for x in cols["frame"]]
    got["detail"] = dict(zip(fr, map(float, cols["detail"])))
    got["luma"] = dict(zip(fr, map(float, cols["luma"])))
    return got


# ---- head and pose --------------------------------------------------------------------------------------------------
def cmd_head(paths):
    sys.path.insert(0, str(HERE.parent / "t1324"))
    import measure1324 as m

    done = {r["name"] for r in rows("head.jsonl")}
    for p in map(Path, paths):
        name = p.stem + ("-lossless" if p.suffix == ".yuv" else "")
        if name in done or not p.exists():
            continue
        if p.suffix == ".yuv":
            with p.open("rb") as f:
                raw = f.read(m.KEEP * W * H * 3 // 2)
        else:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(p), "-map", "0:v:0", "-frames:v",
                                  str(m.KEEP), "-vf", f"scale=flags={m.ACC}", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                                  "-"], capture_output=True, check=True).stdout
        r = m.reading(m.planes(raw, W, H))
        append("head.jsonl", {"name": name, **r})
        print("head", name, "D", r["r24"]["D"], "T", r["r48"]["T"], "edge", r["r24"]["edge"], r["r48"]["edge"],
              flush=True)


POSE = re.compile(r"^(\S+) X ([\d.]+) at (\S+) d08 ([\d.]+) Q ([\d.]+) (JUMP|clean)")


def cmd_pose(paths):
    done = {r["name"] for r in rows("pose.jsonl")}
    for p in map(Path, paths):
        if p.stem in done or not p.exists():
            continue
        text = tool(HERE.parent / "t1324" / "pose1324.py", ["one", p])
        m = next((POSE.match(x) for x in text.splitlines() if POSE.match(x)), None)
        if not m:
            print("pose: no row for", p, text[-300:], flush=True)
            continue
        append("pose.jsonl", {"name": p.stem, "X": float(m.group(2)), "at": m.group(3), "d08": float(m.group(4)),
                              "Q": float(m.group(5)), "jump": m.group(6) == "JUMP", "line": m.group(0)})
        print("pose", m.group(0), flush=True)


FIRST = re.compile(r"^(\S+)\s+\d+x\d+ \d+f \|.*static text ([\d.]+) leaves ([\d.]+)")


def cmd_first(clips):
    done = {r["name"] for r in rows("first.jsonl")}
    for c in map(Path, clips):
        if c.stem in done or not c.exists():
            continue
        text = tool(CHAT / "first.py", [c])
        m = next((FIRST.match(x) for x in text.splitlines() if FIRST.match(x)), None)
        if not m:
            print("first: no row for", c, text[-300:], flush=True)
            continue
        append("first.jsonl", {"name": c.stem, "text": float(m.group(2)), "leaves": float(m.group(3)),
                               "line": m.group(0)})
        print("first", m.group(0), flush=True)


LASTROW = "last.jsonl"


def cmd_last(clips):
    from PIL import Image

    done = {r["name"] for r in rows(LASTROW)}
    pic = np.asarray(Image.open(LAST).convert("L").resize((W, H), Image.LANCZOS), np.float32)
    for c in map(Path, clips):
        if c.stem in done or not c.exists():
            continue
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-sseof", "-1", "-i", str(c), "-map", "0:v:0",
                              "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True,
                             check=True).stdout
        y = np.frombuffer(raw, np.uint8).reshape(-1, H, W)[-1].astype(np.float32)
        mse = float(np.mean((y - pic) ** 2))
        row = {"name": c.stem, "psnr": round(10 * float(np.log10(255.0 ** 2 / max(mse, 1e-9))), 2),
               "luma": round(float(y.mean() - pic.mean()), 2)}
        append(LASTROW, row)
        print("last", row, flush=True)


# ---- pairs ----------------------------------------------------------------------------------------------------------
def read_y(path):
    raw = ff("-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-", capture=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)
    return np.ascontiguousarray(a[:, :H])


def label(text):
    return (f"drawtext=fontfile={FONT}:text='{text}':x=8:y=8:fontsize=17:fontcolor=white:box=1:"
            "boxcolor=black@0.65:boxborderw=4")


def cmd_pair(seeds):
    done = {r["seed"] for r in rows(f"pairs-{ARM}.jsonl")}
    (G / "pairs").mkdir(parents=True, exist_ok=True)
    for s in map(int, seeds):
        a_, b_ = clip("sv", s), clip(ARM, s)
        if not (a_.exists() and b_.exists()):
            continue
        if s not in done:
            a, b = read_y(a_), read_y(b_)
            n = min(len(a), len(b))
            se = 0.0
            for t in range(n):
                se += float(np.mean((a[t].astype(np.float32) - b[t].astype(np.float32)) ** 2))
            idx = list(range(0, n, 8))
            pcc = float(np.corrcoef(a[idx].reshape(-1).astype(np.float32), b[idx].reshape(-1).astype(np.float32))[0, 1])
            row = {"seed": s, "frames": n, "psnr": round(10 * float(np.log10(255.0 ** 2 / max(se / n, 1e-9))), 2),
                   "pcc": round(pcc, 5)}
            del a, b
            append(f"pairs-{ARM}.jsonl", row)
            print("pair", row, flush=True)
        for exp, what in (("raw", "raw export"), ("as8", "as served")):
            x, y = clip("sv", s, exp), clip(ARM, s, exp)
            dst = G / "pairs" / f"q7a-ex4fl-10-s{s}-served-left-{ARM}-right-{exp}.mp4"
            if dst.exists() or not (x.exists() and y.exists()):
                continue
            tmp = dst.with_name("." + dst.name)
            ff("-i", x, "-i", y, "-filter_complex",
               f"[0:v]scale=640:366,{label(f'served  one pass, 4 forwards  seed {s}  {what}')}[a];"
               f"[1:v]scale=640:366,{label(f'{ARM}  {NODES[ARM]}  seed {s}  {what}')}[b];[a][b]hstack=inputs=2",
               "-an", *ENC, "-f", "mp4", tmp)
            tmp.rename(dst)
            print("pair clip", dst, flush=True)


# ---- sheets ---------------------------------------------------------------------------------------------------------
def cmd_sheets(seeds):
    sys.path.insert(0, str(HERE.parent / "t1332"))
    import sheet1332 as sh
    from PIL import Image, ImageDraw

    for d in ("crops", "first", "stills"):
        (G / d).mkdir(parents=True, exist_ok=True)
    for s in map(int, seeds):
        if not (clip("sv", s).exists() and clip(ARM, s).exists()):
            continue
        dst = G / "crops" / f"q7a-{ARM}-s{s}-fur-2x.jpg"
        if not dst.exists():
            cols = [("served", clip("sv", s)), (ARM, clip(ARM, s))]
            if s in CONSOLE:
                cols.append(("TT Console", CONSOLE[s]))
            cell, pad = (sh.FUR[2] * 2, sh.FUR[3] * 2), 4
            sheet = Image.new("RGB", (len(cols) * (cell[0] + pad), len(FR) * (cell[1] + pad)), "white")
            d = ImageDraw.Draw(sheet)
            for i, (name, c) in enumerate(cols):
                for j, im in enumerate(sh.frames(c, sh.FUR, FR)):
                    at = (i * (cell[0] + pad), j * (cell[1] + pad))
                    sheet.paste(im.resize(cell, Image.NEAREST), at)
                    sh.tag(d, (at[0] + 6, at[1] + 6), f"{name}  seed {s}  frame {FR[j]}  2x  raw export")
            sheet.save(dst, quality=93)
            print("fur sheet", dst, sheet.size, flush=True)
        dst = G / "crops" / f"q7a-{ARM}-s{s}-face-f4-7-2x.jpg"
        if not dst.exists():
            pick = (4, 5, 6, 7)
            cols = [("served", clip("sv", s)), (ARM, clip(ARM, s))]
            cell, pad = (FACE[2] * 2, FACE[3] * 2), 4
            sheet = Image.new("RGB", (len(pick) * (cell[0] + pad), len(cols) * (cell[1] + pad)), "white")
            d = ImageDraw.Draw(sheet)
            for i, (name, c) in enumerate(cols):
                for j, im in enumerate(sh.frames(c, FACE, pick)):
                    at = (j * (cell[0] + pad), i * (cell[1] + pad))
                    sheet.paste(im.resize(cell, Image.NEAREST), at)
                    sh.tag(d, (at[0] + 6, at[1] + 6), f"{name}  seed {s}  frame {pick[j]}  2x  raw export")
            sheet.save(dst, quality=93)
            print("face sheet", dst, sheet.size, flush=True)
        dst = G / "first" / f"q7a-{ARM}-s{s}-frames0-11.jpg"
        if not dst.exists():
            sh.cmd_first(dst, clip("sv", s), clip(ARM, s))
        pair = G / "pairs" / f"q7a-ex4fl-10-s{s}-served-left-{ARM}-right-raw.mp4"
        dst = G / "stills" / f"q7a-{ARM}-s{s}-pair-stills.jpg"
        if pair.exists() and not dst.exists():
            pick = (2, 48, 120, 200, 240)
            ims = sh.frames(pair, (0, 0, 1344, 768), pick)
            w, h = ims[0].size
            sheet = Image.new("RGB", (w, len(ims) * (h + 4)), "white")
            d = ImageDraw.Draw(sheet)
            for j, im in enumerate(ims):
                sheet.paste(im, (0, j * (h + 4)))
                sh.tag(d, (w // 2 - 40, j * (h + 4) + h - 20), f"frame {pick[j]}")
            sheet.save(dst, quality=90)
            print("stills", dst, sheet.size, flush=True)


# ---- table ----------------------------------------------------------------------------------------------------------
def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def fmt(v, spec="%.2f"):
    return "  n/a" if v is None else spec % v


def word(holds):
    """A rule line's state: None = rows still missing (open), never printed as a miss."""
    return "OPEN (rows missing)" if holds is None else ("HOLDS" if holds else "MISSES")


def vb_rows():
    """{clip stem: {dimension: score}} from the scoring logs under vb/."""
    got = {}
    for p in sorted((G / "vb").glob("*.log")) if (G / "vb").exists() else []:
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                r = json.loads(line[3:])
                got.setdefault(r["tag"], {}).update({k: v for k, v in r.items() if k != "tag"})
    return got


def seconds(arm, here=True):
    """Mean stage split over the arm's timed clips: small forwards + full forwards + set-up (the denoise stage's rest:
    schedule tables, the upscale, the refine noise) + text + picture + sound + decode + residue = clip."""
    seeds = SVR_SEEDS if arm == "svr" else SEC_SEEDS if arm == ARM else SEEDS
    if arm == "sv" and here:  # a served record that is a link to svr's (seeds 45-51 of the 10-seed job) is svr's row
        seeds = [s for s in seeds if not (OUT / f"{stem('sv', s)}.json").is_symlink()]
    recs = [r for r in (record(arm, s, here=here) for s in seeds) if r and r.get("timed")]
    if not recs:
        return None
    low = int(recs[0].get("lowres_forwards") or 0)
    t = {"n": len(recs), "fwd": len(recs[0]["step_s"]), "low": low, "here": here}
    sec = lambda r, k: r["sections_s"].get(k) or 0.0  # noqa: E731
    for k, f in (("clip", lambda r: r["render_s"]), ("forwards", lambda r: sum(r["step_s"])),
                 ("small", lambda r: sum(r["step_s"][:low])), ("full", lambda r: sum(r["step_s"][low:])),
                 ("denoise", lambda r: sec(r, "denoising")), ("text", lambda r: sec(r, "encoder")),
                 ("picture", lambda r: sec(r, "vae_encode")), ("sound", lambda r: sec(r, "audio")),
                 ("decode", lambda r: sec(r, "vae")), ("to_denoise", lambda r: r.get("to_denoise_s") or 0.0),
                 ("dec_device", lambda r: (r.get("decode_profile") or {}).get("device") or 0.0),
                 ("load1", lambda r: (r.get("host") or {}).get("load1") or 0.0)):
        t[k] = mean([f(r) for r in recs])
    t["setup"] = t["denoise"] - t["forwards"]
    t["residue"] = t["clip"] - (t["denoise"] + t["text"] + t["picture"] + t["sound"] + t["decode"])
    t["dn_dec"] = t["denoise"] + t["decode"]
    t["clips"] = {r["seed"]: r["render_s"] for r in recs}
    t["sections"] = sorted(recs[0]["sections_s"])
    return t


def cmd_table():
    out, verdict = [], {}
    def w(line):
        out.append(line.replace("g31", ARM))

    seeds_ok = []
    noise = json.loads((G / "rows" / f"noise-{ARM}.json").read_text()) if (G / "rows" / f"noise-{ARM}.json").exists() else {}
    for s in SEEDS:
        if noise.get(str(s), {}).get("same"):
            seeds_ok.append(s)
    r0 = record(ARM, SEEDS[0]) or {}
    what = {"a31": "two passes, 3 small forwards (896x512) + learned upscale + 1 full-size forward",
            "b41": "two passes, 4 small forwards (896x512) + learned upscale + 1 full-size forward",
            "tx": "one pass as served (4 Euler forwards) with the text-only prompt (MINIMAX_H3_PROMPT_KEYFRAMES=0)",
            "a31t": "arm D: two passes, 3 small forwards (896x512) + learned upscale + 1 full-size forward, text-only prompt",
            "f24": "arm F: 3 small forwards (896x512) on nodes 0 8 16 + learned upscale + re-noise to node 24 + the file's own last "
                   "step at full size",
            "f24t": "arm G: arm F with the text-only prompt (MINIMAX_H3_PROMPT_KEYFRAMES=0)",
            "h3t": "cut arm: one pass at full size, 3 Euler forwards, the tree's own plan for 3 forwards (nodes 0 10 21 32)",
            "h3a": "cut arm: one pass at full size, 3 Euler forwards on nodes 0 12 24 32 (set by the driver in the request)",
            "h3b": "cut arm: one pass at full size, 3 Euler forwards on nodes 0 14 28 32 (set by the driver in the request)",
            "h3c": "cut arm: one pass at full size, 3 Euler forwards on nodes 0 8 24 32 (set by the driver in the request)",
            "h3o": "arm h3t (nodes 0 10 21 32) with the decode's 32 px tile overlap (H3_VAE_TILE_OVERLAP=32 for the clip)",
            "h3tt": "arm h3t (nodes 0 10 21 32) with the text-only prompt (MINIMAX_H3_PROMPT_KEYFRAMES=0)",
            "h3co": "arm h3c (nodes 0 8 24 32, set by the driver in the request) with the decode's 32 px tile overlap "
                    "(H3_VAE_TILE_OVERLAP=32 for the clip)"}[ARM]
    w(f"Task 1388 (orders o496, o497): old Eros (h3-10eros, file q7a), arm {ARM} against served.")
    w(f"Hedgehog ex4, first+last frame, 10 s (243 frames), 1344x768, seeds {' '.join(map(str, SEEDS))}; one blx04 job,")
    w("one model load, every arm with the tree's own request (one thing changes per arm).")
    w("sv = served, one pass, 4 Euler forwards on nodes 0 8 16 24 32: the clips this same job rendered (same tree, same")
    w("decode as the arms), exported and measured here. Task 1357's kept served exports are not used: same latents on")
    w("hash (below), but their frames differ (about 46 dB on seed 43), since the decode of this job on ltx-rt changed")
    w("after task 1357's tree (97b1dfc1ca7c: 32 px tile overlap on old Eros 10 s 1344x768 first+last-frame jobs).")
    w(f"{ARM} = {what}.")
    if ARM in ("a31t", "f24", "f24t"):
        w("Served's side for this arm on seeds 42 43 44 is job 179's own served clips (same tree commit, same weights file),")
        w("reused by the coordinator's order of 21:55 PST 12-05; the arm's seconds come from another process and host load.")
    if ARM in ONE3:
        if JOB:
            w("Served's quality side for this arm: on seeds 42 43 44 job 179's own served clips; on seeds 45-51 svr of the")
            w(f"10-seed job ({JOB}), linked under served's name (same tree commit 8f7435b42188, same")
            w("weights file). svr = served rendered again beside the arm. The arm's seconds are read against that job's svr")
            w("(timed clips of seeds %s; the arm's of seeds %s). svr's latents and frames against the served clip of the"
              % (" ".join(map(str, SVR_SEEDS)), " ".join(map(str, SEC_SEEDS))))
            w("seed (job 227's svr on seeds 42 43 44; on seeds 45-51 svr is that clip, and the check against task 1357's")
            w("record is below):")
        else:
            w("Served's quality side for this arm is job 179's own served clips (same tree commit 8f7435b42188, same weights")
            w("file). svr = served rendered again in the cut's own job (blx04 job 227, one load with the three cut arms): the")
            w("arm's seconds are read against svr; svr's latents and frames against job 179's served clip:")
        for s in SEEDS:
            v = (noise.get(str(s)) or {}).get("svr")
            w(f"  seed {s}: " + ("no svr clip" if not v else "latent %s / %s %s, frames (crc32) %s, start noise %s, weights digest %s" % (
                v["latents"][0], v["latents"][1], "EQUAL" if v["latent_sha256"] else "DIFFER", "equal" if v["crc32"] else "differ",
                "equal" if v["noise"] else "differs", "equal" if v["weights"] else "differs")))
        verdict["svr_equal"] = [s for s in SEEDS if all(((noise.get(str(s)) or {}).get("svr") or {"x": False}).get(k) for k in ("latent_sha256", "crc32", "noise"))]
    wn = {s: (record(ARM, s) or {}).get("warnings") for s in SEEDS}
    w("  the driver's warnings on the arm's records: " + ("; ".join(f"seed {s}: {', '.join(v)}" for s, v in wn.items() if v) or "none"))
    if ARM in ONE3:
        if ARM in ("h3o", "h3co"):
            w("Decode: served's request gets the tree's 32 px tile overlap (97b1dfc1ca7c); the 3-forward request is not on that")
            w("list (64 px). This arm's clips ran with H3_VAE_TILE_OVERLAP=32 set for the clip (the record's request_env: %s),"
              % json.dumps(r0.get("request_env")))
            w("the setting the tree reads at every job: it is a process setting, not a request key, so serving gets it for")
            w("this request only from a cell on the tree's list.")
        else:
            w("Decode: served's request gets the tree's 32 px tile overlap (97b1dfc1ca7c); the 3-forward request is not on that")
            w("list (64 px), so the arm's decode is longer and differs from served's by that too (seconds table below).")
        w(f"  its record of seed {SEEDS[0]}: nodes {r0.get('main_pdd_nodes') or r0.get('pdd_main_nodes')}, video sigma "
          f"{' '.join('%.3f' % x for x in (r0.get('video_sigmas') or []))}, {len(r0.get('step_s') or [])} forwards, "
          f"{len(r0.get('noise_sha256') or [])} noise draw(s), small forwards {r0.get('lowres_forwards')}")
        w("  request: served's with num_inference_steps 4 (3 forwards) and no other key" + (
            "." if ARM == "h3t" else "; plus the decode setting above." if ARM == "h3o" else
            "; plus the decode setting above; the nodes are set by the driver in the request (main_pdd_nodes)." if ARM == "h3co" else
            "; plus MINIMAX_H3_PROMPT_KEYFRAMES=0." if ARM == "h3tt" else
            "; the nodes are set by the driver in the request (main_pdd_nodes): serving has no key for"))
        if ARM not in ("h3t", "h3o", "h3tt", "h3co"):
            w("  them, so this arm on serving would need a tree change (a plan for 3 forwards on these nodes).")
    elif ARM in SPEED:
        w("Decode: served's request gets the tree's 32 px tile overlap (97b1dfc1ca7c); the two-pass request does not (64 px),")
        w("so the arm's decode is about 0.17 s longer and differs from served's by that too (seconds table below).")
    if ARM in TWO:
        w(f"  its record of seed {SEEDS[0]}: small-pass nodes {r0.get('main_pdd_nodes') or r0.get('pdd_main_nodes')}, refine forward on nodes "
          f"{(r0.get('refine_pdd_nodes_ran') or {}).get('video')} (video sigma "
          f"{' '.join('%.3f' % x for x in (r0.get('refine_video_sigmas') or []))}), small size {r0.get('lowres_latent')}")
        w("  request keys: MINIMAX_H3_LOWRES_STEPS=%s MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned" % ARM[1])
        w("  MINIMAX_H3_REFINE_STEPS=1 MINIMAX_H3_REFINE_DENOISE=0.1 (0.1 picks node 31, sigma 0.28; the default 0.3 picks")
        w("  node 26, sigma 0.73); load key MINIMAX_H3_LOWRES_UPSCALER=<upscaler file>. Euler steps (LCM is refused for this file).")
        if ARM == "a31t":
            w("  and MINIMAX_H3_PROMPT_KEYFRAMES=0 (the prompt as text alone).")
    if ARM in LOW:
        w(f"  its record of seed {SEEDS[0]}: small-stage nodes {r0.get('main_pdd_nodes') or r0.get('pdd_main_nodes')}, the full-size forward on nodes "
          f"{(r0.get('pdd_nodes_last_stage') or {}).get('video')}, small size {r0.get('lowres_latent')}, "
          f"{len(r0.get('step_s') or [])} forwards, {len(r0.get('noise_sha256') or [])} noise draw(s)")
        w("  request keys: served's 4-forward request with MINIMAX_H3_LOWRES_STEPS=3 MINIMAX_H3_LOWRES_SCALE=2/3")
        w("  MINIMAX_H3_LOWRES_UPSCALE=learned and no refine key%s; load key MINIMAX_H3_LOWRES_UPSCALER=<upscaler file>."
          % ("; MINIMAX_H3_PROMPT_KEYFRAMES=0 (the prompt as text alone)" if ARM == "f24t" else ""))
        w("  Euler steps. The third small forward ends clean; the upscaled latent is re-noised to node 24 (video sigma 0.799)")
        w("  with the request's own full-size noise, then steps 24 -> 32.")
    w(f"Rules: {RULE} sha256 {sha(RULE)} (unchanged)")
    w(f"       {RULE2} sha256 {sha(RULE2)} (written 12-05 20:48 PST, before any clip; dated addition 21:27 PST on served's side)")
    w(f"perframe.py sha256 {sha(CHAT / 'perframe.py')}  (BOX={FUR_BOX} MARGIN=16 for the head-window fur row)")
    w(f"first.py    sha256 {sha(CHAT / 'first.py')}")
    w("Exports (task 1345's measure1345.py, x264 veryfast crf 17 mbtree=0 from the lossless frames): raw; as8 = as")
    w("served (serving's tone lift, pinned first frame, 8-frame fade); sharp = raw with unsharp=5:5:0.5:5:5:0.")
    w("")
    w("Weights: serving's q7 folder is gone since 12-05 18:02 PST; this job loaded our verified copy of the same file")
    w("(10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors, equal size and header digest) under the name q7a. Proof: the")
    w("served clip this job rendered against task 1357's kept served clip:")
    for s in SEEDS:
        h = (noise.get(str(s)) or {}).get("sv_here")
        w(f"  seed {s}: " + ("no served clip from this job" if not h else "latent %s / %s %s, frames (crc32) %s, start noise %s, weights digest %s" % (
            h["latent_sha256"][0], h["latent_sha256"][1], "EQUAL" if h["latent_sha256"][0] == h["latent_sha256"][1] else "DIFFER",
            "equal" if h["crc32"] else "differs", "equal" if h["noise"] else "differs", "equal" if h["weights"] else "differs")))
    verdict["sv_here_equal"] = [s for s in SEEDS if ((noise.get(str(s)) or {}).get("sv_here") or {}).get("crc32")]
    w("")
    if ARM in TWO:
        w("Start noise (records' noise_sha256, video/audio; the first hash is the full-size draw, which the small pass")
        w("resizes), served against g31, and " + ("both of arm D's draws against arm A's (a31, job 179):" if ARM == "a31t" else
                                                    "the two two-pass arms (a31, b41) against each other:"))
    elif ARM in LOW or ARM in ONE3:
        w("Start noise (records' noise_sha256, video/audio; one draw, at full size), served against g31:")
    else:
        w("Start noise (records' noise_sha256, video/audio), served against g31:")
    for s in SEEDS:
        n = noise.get(str(s))
        if not n or not n.get("sv") or not n.get(ARM):
            w(f"  seed {s}: a clip is missing; the seed is not judged")
            continue
        if ARM in TWO:
            w(f"  seed {s}: {n[ARM]['video']}/{n[ARM]['audio']}  {'same as served' if n.get('eq_sv') else 'DIFFERS from served: not judged'}; " + {None: "the other two-pass arm has no clip", True: "both draws same as a31's" if ARM == "a31t" else "same in a31 and b41",
                                                                 False: "DIFFERS from a31's draws: not judged" if ARM == "a31t" else "DIFFERS between a31 and b41: not judged"}[n.get("twin")]
              + f"; refine nodes {n.get('refine_nodes')}")
        elif ARM in ONE3:
            w(f"  seed {s}: {n[ARM]['video']}/{n[ARM]['audio']}  {'same as served' if n['sv'] == n[ARM] else 'DIFFERS from served: not judged'}; "
              f"{n.get('draws')} draw(s){'' if n.get('draws') == 1 else ': not judged'}; video sigma {' '.join('%.3f' % x for x in (n.get('sigmas') or []))}")
        elif ARM in LOW:
            w(f"  seed {s}: {n[ARM]['video']}/{n[ARM]['audio']}  {'same as served' if n['sv'] == n[ARM] else 'DIFFERS from served: not judged'}; "
              f"{n.get('draws')} draw(s){'' if n.get('draws') == 1 else ': not judged'}; full-size forward's nodes {n.get('last_nodes')}")
        else:
            w(f"  seed {s}: {n['sv']['video']}/{n['sv']['audio']}  {'same in both arms' if n['same'] else 'DIFFERS: not judged'}"
              + ("" if "job759" not in n else ("; as job 759" if n["job759"] else "; NOT job 759's")))
    w(f"Judged seeds: {len(seeds_ok)} of {len(SEEDS)}: {' '.join(map(str, seeds_ok))}")
    w("")

    def col(view, arm, exp, key, fr=None, seeds=None):
        got = []
        for s in (seeds or seeds_ok):
            r = pf(view, f"{stem(arm, s)}-{exp}")
            got.append(None if r is None else (r[key] if fr is None else r[key].get(fr)))
        return got

    con = {s: pf("fur", f"ttc-s{s}") for s in CONSOLE}
    conw = {s: pf("whole", f"ttc-s{s}") for s in CONSOLE}
    cmean = [mean([con[s]["detail"][f] for s in con if con[s]]) for f in FR]
    cflick = mean([con[s]["flicker"] for s in con if con[s]])

    # (d) fur detail
    w("(d) Fur detail (perframe 'detail', fur window, against the start picture = 1.00 scale of the tool), frames 8 / 24 / 120")
    w("  seed   served raw         g31 raw            g31 - served")
    for s in seeds_ok:
        a = [col("fur", "sv", "raw", "detail", f, [s])[0] for f in FR]
        b = [col("fur", ARM, "raw", "detail", f, [s])[0] for f in FR]
        w("  %-5d  %s   %s   %s" % (s, " / ".join(fmt(x) for x in a), " / ".join(fmt(x) for x in b),
                                  " / ".join(fmt(None if None in (x, y) else y - x, "%+.2f") for x, y in zip(a, b))))
        if s in con and con[s]:
            w("         TT Console seed %d: %s" % (s, " / ".join(fmt(con[s]["detail"][f]) for f in FR)))
    fur = {(a, e): [mean(col("fur", a, e, "detail", f)) for f in FR] for a in ARMS for e in ("raw", "as8", "raw-sharp")}
    for a in ARMS:
        w("  mean %-4s raw    %s" % (a, " / ".join(fmt(x) for x in fur[a, "raw"])))
        w("       %-4s as8    %s   (as served)" % (a, " / ".join(fmt(x) for x in fur[a, "as8"])))
        w("       %-4s sharp  %s   (raw with the sharpen; printed, the sharpen is not the fix)" % (
            a, " / ".join(fmt(x) for x in fur[a, "raw-sharp"])))
    w("  TT Console (its own clips, seeds 44 42 43): %s; blur line (Console - 0.30): %s" % (
        " / ".join(fmt(x) for x in cmean), " / ".join(fmt(None if x is None else x - 0.30) for x in cmean)))
    full = bool(seeds_ok) and all(None not in col("fur", a, "raw", "detail", f) for a in ARMS for f in FR)
    ok = all(y >= x for x, y in zip(fur["sv", "raw"], fur[ARM, "raw"])) if full else None
    verdict["d"] = {"holds": ok, "served": fur["sv", "raw"], ARM: fur[ARM, "raw"], "console": cmean}
    below = [None if None in (x, c) else x - (c - 0.30) for x, c in zip(fur[ARM, "raw"], cmean)]
    w("  (d) %s: g31 mean >= served mean at each frame. Against Console's line g31 is %s: %s." % (
        word(ok), " / ".join(fmt(x, "%+.2f") for x in below),
        "the blur rule is NOT passed" if any(x is None or x < 0 for x in below) else "at or over the line at each frame"))
    if ARM in ONE3:  # the order's own frames (message id 3131), from the same kept perframe texts
        f2 = (6, 12, 24)
        w("  the order's frames 6 / 12 / 24 (reported, not judged; same tool, window and exports):")
        for s in seeds_ok:
            w("    seed %d   served raw %s   %s raw %s" % (
                s, " / ".join(fmt(col("fur", "sv", "raw", "detail", f, [s])[0]) for f in f2),
                ARM, " / ".join(fmt(col("fur", ARM, "raw", "detail", f, [s])[0]) for f in f2)))
        for a in ARMS:
            for e, tag in (("raw", "raw"), ("as8", "as served")):
                w("    mean %-4s %-9s %s" % (a, tag, " / ".join(fmt(mean(col("fur", a, e, "detail", f))) for f in f2)))
        w("    TT Console (its own clips): %s" % " / ".join(
            fmt(mean([con[s]["detail"].get(f) for s in con if con[s]])) for f in f2))
        w("    brightness, whole frame, grey levels against the start picture, raw: " + "; ".join(
            "%s %s" % (a, " / ".join(fmt(mean(col("whole", a, "raw", "luma", f)), "%+.1f") for f in f2)) for a in ARMS))
    w("")

    # (c) flicker
    ff_ = {(v, a): mean(col(v, a, "raw", "flicker")) for v in ("fur", "whole") for a in ARMS}
    w("(c) Flicker (perframe 'flicker', raw export), means over the judged seeds")
    w("  seed   fur served  fur g31   whole served  whole g31")
    for s in seeds_ok:
        w("  %-5d  %s        %s      %s          %s" % (s, fmt(col("fur", "sv", "raw", "flicker", None, [s])[0]),
                                                      fmt(col("fur", ARM, "raw", "flicker", None, [s])[0]),
                                                      fmt(col("whole", "sv", "raw", "flicker", None, [s])[0]),
                                                      fmt(col("whole", ARM, "raw", "flicker", None, [s])[0])))
    for v, k in (("fur", "c1"), ("whole", "c2")):
        a, b = ff_[v, "sv"], ff_[v, ARM]
        r = None if not a or b is None else b / a
        full = bool(seeds_ok) and r is not None and None not in col(v, "sv", "raw", "flicker") + col(v, ARM, "raw", "flicker")
        verdict[k] = {"holds": r < 1.03 if full else None, "served": a, ARM: b, "ratio": r}
        w("  %s %s window: served %s, g31 %s, ratio %s (rule: under 1.03): %s" % (
            k, v, fmt(a, "%.3f"), fmt(b, "%.3f"), fmt(r, "%.3f"), word(verdict[k]["holds"])))
    for a in ARMS:
        w("     as8 %-4s: fur %s, whole %s" % (a, fmt(mean(col("fur", a, "as8", "flicker")), "%.3f"),
                                              fmt(mean(col("whole", a, "as8", "flicker")), "%.3f")))
    w("  TT Console: fur %s, whole %s (seeds 44 42 43)" % (
        fmt(cflick, "%.3f"), fmt(mean([conw[s]["flicker"] for s in conw if conw[s]]), "%.3f")))
    w("  second view (not judged), fur flicker / mean fur detail at frames 8, 24, 120: " + ", ".join(
        "%s %s" % (a, fmt(None if not ff_["fur", a] or None in fur[a, "raw"] else ff_["fur", a] / mean(fur[a, "raw"]), "%.3f"))
        for a in ARMS) + ", Console %s" % fmt(None if not cflick or None in cmean else cflick / mean(cmean), "%.3f"))
    w("")

    # (e) brightness
    w("(e) Brightness (perframe 'luma', whole frame, grey levels against the start picture), frames 8 / 24 / 120, means")
    lum = {(a, e): [mean(col("whole", a, e, "luma", f)) for f in FR] for a in ARMS for e in ("raw", "as8")}
    for e in ("raw", "as8"):
        for a in ARMS:
            w("  %-4s %-3s  %s" % (a, e, " / ".join(fmt(x, "%+.1f") for x in lum[a, e])))
    w("  TT Console: %s (seeds 44 42 43)" % " / ".join(
        fmt(mean([conw[s]["luma"][f] for s in conw if conw[s]]), "%+.1f") for f in FR))
    for e in ("raw", "as8"):
        full = bool(seeds_ok) and all(None not in col("whole", a, e, "luma", f) for a in ARMS for f in FR)
        e1 = all(abs(y) <= abs(x) + 1.0 for x, y in zip(lum["sv", e], lum[ARM, e])) if full else None
        e2 = all(abs(y - x) <= 1.0 for x, y in zip(lum["sv", e], lum[ARM, e])) if full else None
        verdict[f"e1_{e}"] = {"holds": e1, "served": lum["sv", e], ARM: lum[ARM, e]}
        verdict[f"e2_{e}"] = {"holds": e2, "diff": [None if None in (x, y) else y - x for x, y in zip(lum["sv", e], lum[ARM, e])]}
        w("  e1 %s (judged: |g31| <= |served| + 1.0): %s;  e2 %s (printed: |g31 - served| <= 1.0): %s, g31 - served %s" % (
            e, word(e1), e, word(e2).lower(),
            " / ".join(fmt(x, "%+.1f") for x in verdict[f"e2_{e}"]["diff"])))
    w("  per seed, raw, g31 - served: " + "; ".join("%d %s" % (s, "/".join(
        fmt(None if None in (x, y) else y - x, "%+.1f") for x, y in zip(
            [col("whole", "sv", "raw", "luma", f, [s])[0] for f in FR],
            [col("whole", ARM, "raw", "luma", f, [s])[0] for f in FR]))) for s in seeds_ok))
    w("")

    # (a) head
    head = {r["name"]: r for r in rows("head.jsonl")}
    w("(a) Head, frames 0-12 (task 1324's reading; D = largest down-shift over frames 1-8 in the 24 px search, T = largest")
    w("    travel over frames 1-8 in the 48 px search; * = the search hit its edge). Judged on the raw export.")
    w("  seed   export: D sv  D g31   T sv   T g31  further |  lossless: D sv  D g31   T sv   T g31")
    cnt = {"sv": 0, ARM: 0}
    further, missing = [], 0
    for s in seeds_ok:
        e = {a: head.get(f"{stem(a, s)}-raw") for a in ARMS}
        ll = {a: head.get(f"{stem(a, s)}-lossless") for a in ARMS}
        if not (e["sv"] and e[ARM]):
            missing += 1
            w(f"  {s}: no head reading")
            continue
        for a in ARMS:
            cnt[a] += e[a]["r24"]["D"] >= 3
        far = e[ARM]["r48"]["T"] - e["sv"]["r48"]["T"] > 1.0
        if far:
            further.append(s)

        def cell(r, k, kk):
            return "  n/a " if not r else "%5.1f%s" % (r[k][kk], "*" if r[k]["edge"] else " ")
        w("  %-5d  %s %s  %s %s  %-7s |  %s %s  %s %s" % (
            s, cell(e["sv"], "r24", "D"), cell(e[ARM], "r24", "D"), cell(e["sv"], "r48", "T"), cell(e[ARM], "r48", "T"),
            "further" if far else "-", cell(ll["sv"], "r24", "D"), cell(ll[ARM], "r24", "D"), cell(ll["sv"], "r48", "T"),
            cell(ll[ARM], "r48", "T")))
    full = bool(seeds_ok) and missing == 0
    verdict["a1"] = {"holds": cnt[ARM] <= cnt["sv"] if full else None, "ducks_served": cnt["sv"], f"ducks_{ARM}": cnt[ARM]}
    verdict["a2"] = {"holds": 2 * len(further) <= len(SEEDS) if full or 2 * len(further) > len(SEEDS) else None,
                     "further": further}
    w("  a1 seeds ducking (D >= 3 px): served %d, g31 %d of %d (rule: g31 <= served): %s" % (
        cnt["sv"], cnt[ARM], len(seeds_ok), word(verdict["a1"]["holds"])))
    w("  a2 seeds where g31 travels more than 1.0 px further: %d (%s) (rule: at most 5 of 10; here at most %d of %d): %s" % (
        len(further), " ".join(map(str, further)) or "none", len(SEEDS) // 2, len(SEEDS), word(verdict["a2"]["holds"])))
    w("")

    # (b) pose
    pose = {r["name"]: r for r in rows("pose.jsonl")}
    w("(b) Pose jump, lossless frames 0-12 (task 1324's pose1324.py: jump when Q >= 0.40 and X >= 3.0)")
    j = {"sv": [], ARM: []}
    miss_b = 0
    for s in seeds_ok:
        p = {a: pose.get(stem(a, s)) for a in ARMS}
        if not (p["sv"] and p[ARM]):
            miss_b += 1
            continue
        for a in ARMS:
            if p[a]["jump"]:
                j[a].append(s)
        w("  %-5d served X %5.2f Q %.2f %-5s | g31 X %5.2f Q %.2f %-5s" % (
            s, p["sv"]["X"], p["sv"]["Q"], "JUMP" if p["sv"]["jump"] else "clean", p[ARM]["X"], p[ARM]["Q"],
            "JUMP" if p[ARM]["jump"] else "clean"))
    look = json.loads((G / f"look-{ARM}.json").read_text()) if (G / f"look-{ARM}.json").exists() else {}
    seen = look.get("pose_seen", [])
    if not seeds_ok or miss_b:
        hb = None
    elif len(j[ARM]) > len(j["sv"]):
        hb = False  # the measure alone misses; the sheets cannot undo it
    else:
        hb = len(set(j[ARM]) | set(seen)) <= len(j["sv"]) if look else None  # open until the sheets are read
    verdict["b"] = {"holds": hb, "served": j["sv"], ARM: j[ARM], "seen_on_sheets": seen}
    w("  seeds jumping: served %d (%s), g31 %d (%s); seen on the frames 0-11 sheets and missed by the measure: %s: %s" % (
        len(j["sv"]), " ".join(map(str, j["sv"])) or "none", len(j[ARM]), " ".join(map(str, j[ARM])) or "none",
        " ".join(map(str, seen)) or ("none" if look else "sheets not read yet"), word(verdict["b"]["holds"])))
    w("")

    # (f) background
    first = {r["name"]: r for r in rows("first.jsonl")}
    w("(f) Background (first.py still-pixel flicker, raw export), means over the judged seeds")
    bg = {(a, k): mean([first.get(f"{stem(a, s)}-raw", {}).get(k) for s in seeds_ok]) for a in ARMS for k in ("leaves", "text")}
    nf = sum(1 for s in seeds_ok for a in ARMS if f"{stem(a, s)}-raw" in first)
    r = None if not bg["sv", "leaves"] or bg[ARM, "leaves"] is None else bg[ARM, "leaves"] / bg["sv", "leaves"]
    full = bool(seeds_ok) and nf == 2 * len(seeds_ok) and r is not None
    verdict["f"] = {"holds": r < 1.03 if full else None, "served": bg["sv", "leaves"],
                    ARM: bg[ARM, "leaves"], "ratio": r}
    w("  per seed leaves served/g31: " + "; ".join("%d %s/%s" % (
        s, fmt(first.get(f"{stem('sv', s)}-raw", {}).get("leaves")), fmt(first.get(f"{stem(ARM, s)}-raw", {}).get("leaves")))
        for s in seeds_ok))
    w("  leaves: served %s, g31 %s, ratio %s (rule: under 1.03): %s" % (
        fmt(bg["sv", "leaves"], "%.3f"), fmt(bg[ARM, "leaves"], "%.3f"), fmt(r, "%.3f"), word(verdict["f"]["holds"])))
    rt = None if not bg["sv", "text"] or bg[ARM, "text"] is None else bg[ARM, "text"] / bg["sv", "text"]
    w("  text window (printed): served %s, g31 %s, ratio %s" % (fmt(bg["sv", "text"], "%.3f"), fmt(bg[ARM, "text"], "%.3f"),
                                                             fmt(rt, "%.3f")))
    w("")

    # (g) VBench
    vb = vb_rows()
    w("(g) VBench (fasth3-score, raw exports, clips an arm in brackets)")
    g_ok, g_done = True, True
    verdict["g"] = {"dims": {}}
    for d in VB_ALL:
        m = {}
        for a in ARMS:
            v = [vb.get(f"{stem(a, s)}-raw", {}).get(d) for s in seeds_ok]
            m[a] = (mean(v), sum(x is not None for x in v))
        if m["sv"][1] < len(seeds_ok) or m[ARM][1] < len(seeds_ok) or not seeds_ok:
            g_done = False
        lim = 0.10 if d == "dynamic_degree" else (1.0 if (m["sv"][0] or 0) > 1.5 else 0.01)
        diff = None if None in (m["sv"][0], m[ARM][0]) else m[ARM][0] - m["sv"][0]
        ok = diff is not None and diff >= -lim
        g_ok = g_ok and ok
        verdict["g"]["dims"][d] = {"served": m["sv"][0], ARM: m[ARM][0], "diff": diff, "limit": -lim, "holds": ok}
        w("  %-24s served %s [%d]  g31 %s [%d]  g31 - served %s (rule: not under %+.2f): %s" % (
            d, fmt(m["sv"][0], "%.4f"), m["sv"][1], fmt(m[ARM][0], "%.4f"), m[ARM][1], fmt(diff, "%+.4f"), -lim,
            "holds" if ok else ("misses" if diff is not None else "not scored yet")))
    verdict["g"]["holds"] = g_ok if g_done else None  # a mean over part of the clips is not judged
    verdict["g"]["complete"] = g_done
    w("  (g) %s" % ("OPEN: scores not all in (a mean over part of the clips is not judged)" if not g_done else word(g_ok)))
    w("")

    # (h) look
    verdict["h"] = {"holds": look.get("h"), "notes": look.get("notes", [])}
    w("(h) Look (an AI look at the 2x fur crops, the frames 0-11 sheets and stills of the pairs; not a person's): %s" % (
        "not read yet" if "h" not in look else ("HOLDS" if look["h"] else "MISSES")))
    for n in look.get("notes", []):
        w("  - " + n)
    w("")

    # background stability (task 990's bgstab.py), the arm against served's dense full-size steps on the same seed
    bg = {r["label"]: r for r in rows(f"bgstab-{ARM}.jsonl")}
    w("Background stability (task 990's bgstab.py, raw export; swim of the still background, mean / 95th percentile; served =")
    w("the dense arm, 4 full-size forwards, same seed; ratio = g31's mean over served's; printed, the judged background line is (f))")
    if not bg:
        w("  not measured yet")
    for s_ in seeds_ok:
        r = bg.get("s%d" % s_)
        if r and r.get("valid"):
            w("  %d    served %.3f / %.3f | g31 %.3f / %.3f | ratio %.3f (inside the arm's own mask %.3f)" % (
                s_, r["dense"]["swim_mean"], r["dense"]["swim_p95"], r["arm"]["swim_mean"], r["arm"]["swim_p95"],
                r["ratio_mean"], r.get("ratio_own", float("nan"))))
        elif r:
            w("  %d    not valid" % s_)
    rb = [bg["s%d" % s_]["ratio_mean"] for s_ in seeds_ok if bg.get("s%d" % s_, {}).get("valid")]
    if rb:
        verdict["bgstab"] = {"ratio_mean": mean(rb), "ratio_max": max(rb)}
        w("  mean ratio %.3f, highest %.3f: g31's background %s" % (
            mean(rb), max(rb), "swims no more than served's" if max(rb) <= 1.03 else "swims more than served's on a seed"))
    w("")

    # first pass
    pr = {r["seed"]: r for r in rows(f"pairs-{ARM}.jsonl")}
    w("First pass (reported, not judged): g31 against served on the raw export, PSNR >= 30 dB and PCC >= 0.99")
    w("  " + "; ".join("%d %.1f dB %.3f" % (s, pr[s]["psnr"], pr[s]["pcc"]) for s in seeds_ok if s in pr))
    ps, pc = [pr[s]["psnr"] for s in seeds_ok if s in pr], [pr[s]["pcc"] for s in seeds_ok if s in pr]
    if ps:
        fp = min(ps) >= 30 and min(pc) >= 0.99
        verdict["first_pass"] = {"pass": fp, "psnr_min": min(ps), "psnr_mean": mean(ps), "pcc_min": min(pc), "pcc_mean": mean(pc)}
        w("  mean %.1f dB (lowest %.1f), PCC mean %.3f (lowest %.3f): %s" % (
            mean(ps), min(ps), mean(pc), min(pc),
            "pass" if fp else "a first-pass MISS, as expected of %s (two different samples from one noise); " % (
                {"tx": "another prompt", "a31t": "another step grid and prompt", "f24": "another size for 3 forwards",
                 "f24t": "another size for 3 forwards and another prompt", "h3t": "3 forwards instead of 4",
                 "h3a": "3 forwards instead of 4", "h3b": "3 forwards instead of 4", "h3c": "3 forwards instead of 4",
                 "h3o": "3 forwards instead of 4", "h3co": "3 forwards instead of 4", "h3tt": "3 forwards instead of 4 and another prompt"}.get(ARM, "another step grid")) +
                              "reported, not a drop"))
    w("")

    # the blur line and Console's row (RULE-2P line j) and the last frame
    w("(j) Blur line (RULE-2P): mean raw head-window fur detail at frames 8 / 24 / 120 against %s; TT Console %s" % (
        " / ".join("%.2f" % x for x in BLUR), " / ".join("%.2f" % x for x in TTC)))
    for a in ARMS:
        w("  %-4s raw %s   as served %s" % (a, " / ".join(fmt(x) for x in fur[a, "raw"]), " / ".join(fmt(x) for x in fur[a, "as8"])))
    j = None if None in fur[ARM, "raw"] or not seeds_ok else all(x >= y for x, y in zip(fur[ARM, "raw"], BLUR))
    verdict["j"] = {"holds": j, ARM: fur[ARM, "raw"], "line": BLUR, "console": TTC}
    w("  j: %s%s" % (word(j), "" if j is None else " (g31 - line: %s)" % " / ".join("%+.2f" % (x - y) for x, y in zip(fur[ARM, "raw"], BLUR))))
    w("")
    la = {r["name"]: r for r in rows(LASTROW)}
    w("Last frame against the last picture (raw export; PSNR in dB and luma difference in grey levels; not judged)")
    for a in ARMS:
        got = [la.get(f"{stem(a, s)}-raw") for s in seeds_ok]
        w("  %-4s %s" % (a, "; ".join("%d %s" % (s, "n/a" if not r else "%.1f dB %+.1f" % (r["psnr"], r["luma"])) for s, r in zip(seeds_ok, got))
                         + "; mean %s dB %s" % (fmt(mean([r and r["psnr"] for r in got]), "%.1f"), fmt(mean([r and r["luma"] for r in got]), "%+.1f"))))
    verdict["last"] = {a: mean([(la.get(f"{stem(a, s)}-raw") or {}).get("psnr") for s in seeds_ok]) for a in ARMS}
    w("")

    # seconds
    w("Seconds per 10 s clip on the device (the record's whole pipeline call; timed clips: the first clip of each arm's")
    w("block is left out, so %d clips an arm at most). Served's row is this task's own job (the same job as the arm);" % (len(SEC_SEEDS) - 1))
    w("task 1357's job beside it. small forwards + full forwards + set-up + text + picture + sound + decode + residue = clip")
    w("(set-up = the denoise stage's rest: schedule tables, and for two passes the learned upscale and the refine noise)")
    sec = {a: seconds(a) for a in ARMS}
    sec["sv57"] = seconds("sv", here=False)
    if ARM in ONE3:
        sec["svr"] = seconds("svr")
        w("svr = served rendered again in the arm's own job (%s): the arm's seconds are read against it; sv = job"
          % (JOB or "blx04 job 227"))
        w("179's served clips (another process and host load).")
    for a in (*(("svr",) if ARM in ONE3 else ()), *ARMS, "sv57"):
        t = sec[a]
        if not t:
            w(f"  {a}: no timed clip")
            continue
        parts = t["small"] + t["full"] + t["setup"] + t["text"] + t["picture"] + t["sound"] + t["decode"] + t["residue"]
        fwd = ("%d x %.3f + %d x %.3f" % (t["low"], t["small"] / t["low"], t["fwd"] - t["low"], t["full"] / (t["fwd"] - t["low"]))
               if t["low"] else "%d x %.3f" % (t["fwd"], t["forwards"] / t["fwd"]))
        w("  %-4s n=%d  %s = %.2f + %.2f + %.2f + %.2f + %.2f + %.2f + %.2f = %.2f (clip %.2f); gap to 8.0 s %+.2f"
          % ({"sv57": "sv (task 1357's job)"}.get(a, a), t["n"], fwd, t["forwards"], t["setup"], t["text"], t["picture"], t["sound"],
             t["decode"], t["residue"], parts, t["clip"], t["clip"] - 8.0))
        w("       per clip %s; decode device part %.2f s; host load (1 min) mean %.0f; to-denoise %.2f s; sections %s" % (
            " ".join("%d: %.2f" % kv for kv in sorted(t["clips"].items())), t["dec_device"], t["load1"], t["to_denoise"],
            " ".join(t["sections"])))
    verdict["seconds"] = {a: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sec[a].items()}
                          for a in sec if sec[a]}
    served = sec.get("svr") or sec["sv"] or sec["sv57"]
    if ARM in SPEED:
        i = None if not sec[ARM] else sec[ARM]["clip"] <= 8.0
        verdict["i"] = {"holds": i, "clip_s": sec[ARM] and sec[ARM]["clip"]}
        w("  (i) RULE-2P: g31 at or under 8.0 s a clip: %s%s" % (word(i), "" if not sec[ARM] else " (%.2f s; served %s s)" % (
            sec[ARM]["clip"], fmt(served and served["clip"]))))
    else:
        cs = None if not (sec[ARM] and served) else sec[ARM]["clip"] < served["clip"]
        verdict["cs"] = {"holds": cs, "clip_s": sec[ARM] and sec[ARM]["clip"], "served_s": served and served["clip"]}
        w("  (C) RULE-2P: g31's seconds lower than served's: %s%s" % (word(cs), "" if cs is None else " (%.2f s against %.2f s, %+.2f s; gap to 8.0 s %+.2f)" % (
            sec[ARM]["clip"], served["clip"], sec[ARM]["clip"] - served["clip"], sec[ARM]["clip"] - 8.0)))
    w("")
    if ARM in SPEED:
        # the coordinator's six conditions (RULE-2P's addition of 12-05 22:08 PST): whether the arm goes on to the 10-seed job
        six, b_ = {}, verdict["b"]
        jumps = sorted(set(b_[ARM]) | set(b_["seen_on_sheets"]))
        six["i"] = None if not seeds_ok or miss_b else not jumps
        r_fur, r_leaf = verdict["c1"]["ratio"], verdict["f"]["ratio"]
        unit = {a: None if not ff_["fur", a] or None in fur[a, "raw"] else ff_["fur", a] / mean(fur[a, "raw"]) for a in ARMS}
        fur_ok = None if r_fur is None else (r_fur < 1.03 or (None not in unit.values() and unit[ARM] <= unit["sv"]))
        six["ii"] = None if None in (fur_ok, r_leaf, rt) or verdict["c1"]["holds"] is None or verdict["f"]["holds"] is None else (
            fur_ok and r_leaf < 1.03 and rt < 1.03)
        lim = max(1, 3 * len(SEEDS) // 10)
        six["iii"] = None if verdict["a1"]["holds"] is None else (cnt[ARM] <= cnt["sv"] + 1 and len(further) <= lim)
        six["iv"] = None if len(rb) < len(SEEDS) else max(rb) <= 1.03
        six["v"] = verdict["i"]["holds"]
        low_ = [None if None in (x, y) else y - x for x, y in zip(fur["sv", "raw"], fur[ARM, "raw"])]
        six["vi"] = None if None in low_ or not seeds_ok else min(low_) >= -0.3
        fl = [r_fur, r_leaf, rt]
        verdict["six"] = {"holds": six, "all": len(seeds_ok) == len(SEEDS) and all(v is True for v in six.values()),
                          "open": [k for k, v in six.items() if v is None], "misses": [k for k, v in six.items() if v is False],
                          "pose_jumps": jumps, "flicker_ratios": {"fur": r_fur, "leaves": r_leaf, "text": rt},
                          "flicker_mean": None if None in fl else mean(fl), "fur_flicker_per_unit": unit,
                          "ducks": {"served": cnt["sv"], ARM: cnt[ARM]}, "further": further, "further_limit": lim,
                          "bgstab_max": max(rb) if rb else None, "clip_s": verdict["i"]["clip_s"], "head_fur_minus_served": low_}
        w("Six conditions for the 10-seed job (RULE-2P, addition of 12-05 22:08 PST; the blur line (j) does not hold an arm back)")
        w("  (i) no pose jump on any seed: %s (measure: %s; seen on the sheets: %s)" % (
            word(six["i"]), " ".join(map(str, b_[ARM])) or "none", " ".join(map(str, b_["seen_on_sheets"])) or ("none" if look else "sheets not read yet")))
        w("  (ii) flicker ratios against served under 1.03: fur %s, leaves %s, sign text %s; fur flicker per unit of fur detail g31 %s"
          " against served's %s (1.096 in job 179's table; accepted for fur when not above it): %s" % (
              fmt(r_fur, "%.3f"), fmt(r_leaf, "%.3f"), fmt(rt, "%.3f"), fmt(unit[ARM], "%.3f"), fmt(unit["sv"], "%.3f"), word(six["ii"])))
        w("  (iii) head ducks on %d seeds against served's %d (at most one more), travels further on %d (at most %d of %d): %s" % (
            cnt[ARM], cnt["sv"], len(further), lim, len(SEEDS), word(six["iii"])))
        w("  (iv) background swim, g31 / served, at most 1.03 on every seed: highest %s: %s" % (fmt(max(rb) if rb else None, "%.3f"), word(six["iv"])))
        w("  (v) seconds a clip at or under 8.0: %s: %s" % (fmt(verdict["i"]["clip_s"]), word(six["v"])))
        w("  (vi) head fur not lower than served's by more than 0.3 at frames 8 / 24 / 120: g31 - served %s: %s" % (
            " / ".join(fmt(x, "%+.2f") for x in low_), word(six["vi"])))
        w("  all six: %s; mean of the three flicker ratios (the tie-break) %s" % (
            "HOLD" if verdict["six"]["all"] else ("open: " + " ".join(verdict["six"]["open"]) if not verdict["six"]["misses"]
                                                  else "MISS " + " ".join(verdict["six"]["misses"])), fmt(verdict["six"]["flicker_mean"], "%.3f")))
        w("")
    lines = ["a1", "a2", "b", "c1", "c2", "d", "e1_raw", "e1_as8", "f", "g", "h"] + (["i", "j"] if ARM in SPEED else ["cs"])
    state = {k: verdict[k]["holds"] for k in lines}
    verdict["judged_seeds"] = seeds_ok
    verdict["all_hold"] = len(seeds_ok) == len(SEEDS) and all(v is True for v in state.values())
    verdict["open"] = [k for k, v in state.items() if v is None]
    verdict["misses"] = [k for k, v in state.items() if v is False]
    w("Rule lines: " + ", ".join("%s %s" % (k, "holds" if v is True else ("open" if k in verdict["open"] else "MISSES"))
                                 for k, v in state.items()))
    w("Outcome on %d seeds: " % len(SEEDS) + (
        "every line holds" if verdict["all_hold"] else ("open lines: " + " ".join(verdict["open"]) if verdict["open"] and not verdict["misses"]
                                                         else "misses " + " ".join(verdict["misses"]) + ": rows and pairs to the coordinator")))
    out = [x.replace(OLD, ARM) for x in out]
    verdict["arm"], verdict["what"], verdict["seeds"] = ARM, NODES[ARM], SEEDS
    (G / f"TABLE-{ARM}.txt").write_text("\n".join(out) + "\n")
    (G / f"verdict-{ARM}.json").write_text(json.dumps(verdict, indent=1, default=str) + "\n")
    print("\n".join(out))


def main(a):
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd == "noise":
        cmd_noise()
    elif cmd == "pf":
        cmd_pf(rest[0], rest[1:])
    elif cmd == "head":
        cmd_head(rest)
    elif cmd == "pose":
        cmd_pose(rest)
    elif cmd == "first":
        cmd_first(rest)
    elif cmd == "pair":
        cmd_pair(rest)
    elif cmd == "last":
        cmd_last(rest)
    elif cmd == "sheets":
        cmd_sheets(rest)
    elif cmd == "table":
        cmd_table()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
