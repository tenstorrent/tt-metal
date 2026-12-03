"""post1191.py: task #1191's copy of task #1168's post1168.py (made by patch_post1191.py). It keeps the clips, pairs,
table rows and page blocks of tasks #1150 and #1168 and adds this task's (pairs1191.json = pairs1168.json plus ours):
the second seed (42) of ErosMax 8, its block that sets seed 44 beside seed 42, and RULE-SEED42.txt's pass line by
script. POST1191_DRY=<folder> makes `table` write TABLE.txt and index.html there instead (a check before the real one).
What follows is task #1168's text, with the names changed:
post1168.py: task #1168's copy of task #1150's post1150.py. It keeps #1150's clips, pairs, table rows and page blocks
and adds this task's (pairs1168.json = pairs1150.json plus ours). CPU only; run through harness/bin/fasth3-cpu with
`python -I` from /home/smarton/fasth3/data/t1168/tmp. Changed against post1168.py: the folders, records of both tasks
count as ours, a clip's "off_only" list names a several-off arm, the proof also checks the model's first block, the
weights, prompt, step schedule, seed and tree of the two arms, a pair's text names its render date, box and tree and
RULE.txt's addendum 3, the config's "looks" give an arm's share of the four-off change, and tellsplit is gone (task
#1150's tell-split.txt is not rewritten).

  post1191.py <label>                  export of the label's kept clips (lossless frames -> clips/<label>-<token>.mp4, x264
                                       veryfast crf 17, no sharpening); the frames are removed once the export is checked
  post1191.py pairs [<pair name>...]   pair video (A left, B right, each clip's difference video below it), strips, temporal
                                       crops, frame-difference images, detail crops, face crops, PSNR between the arms
  post1191.py method                   /home/smarton/chat-run/method.py on every hedgehog clip not measured yet (one start picture)
  post1191.py index                    clips/index.jsonl: one row a clip, every field copied from its job record or lane log
  post1191.py tell <pair> ...          pairs/tell-<pair>.txt: the chat text of a pair (numbers by script; no still read)
  post1191.py proof                    pairs/proof.json: each pair of our own clips, its arms proved from the job logs' load_switches= lines
  post1191.py table                    TABLE.txt and pages/index.html (verdicts by RULE.txt's margins; reads from reads.json)

Clips and pairs are listed in pairs1191.json beside this file. Nothing here opens a device or writes outside
/home/smarton/fasth3/private/four-defaults and /home/smarton/fasth3/data/t1191/tmp (job records are read from
/home/smarton/fasth3/data/t1191/out, the start picture in place from task #1168's data folder).
"""
import datetime
import html
import json
import os
import re
import subprocess
import sys
import wave
import zlib
import zoneinfo
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/private/four-defaults")
TMP = Path("/home/smarton/fasth3/data/t1191/tmp")
PIC = "/home/smarton/fasth3/data/t1168/frames/ex4-first.png"  # the same file as task #1150's (sha256 checked by prep1168.sh)
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
W, H = 1344, 768
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params", X264]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DIFF = "format=gbrp,tblend=all_mode=difference,lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)',tpad=start=1"
STRIP = (0, 60, 121, 181, 242)  # 0, 25, 50, 75, 100% of 243 frames
TEMPORAL = tuple(range(120, 128))
FACE = (150, 151, 152, 153, 154)
FACE_BOX = (752, 388, 128, 128)  # the seated woman's head (at about 795-830, 422-455 on the front-door clips), the same box in both arms
STEPS = (24, 60, 120, 180)  # frame n+1 minus frame n
# 256 px regions (x, y): the same in both arms. Hedgehog scene: picked on the start picture; alley: on the A clip's frame 121.
REGIONS = {"ex4": {"sign": (1088, 300), "flowers": (0, 270)}, "alley": {"stone": (330, 180), "door": (560, 150)}}
DETAIL = {"hedgehog": (240, 330), "sign": (1088, 300)}  # 256 px, frame 120, 4x
STATIC = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}  # method.py's windows
NEED = sorted(set(STRIP) | set(TEMPORAL) | set(FACE) | {120} | {n for s in STEPS for n in (s, s + 1)})


def run(cmd, **kw):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, **kw)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} rc {p.returncode}: {p.stderr[-600:]!r}")
    return p


def export_label(label):
    """Every kept clip of the label (its .json record is written last) as clips/<label>-<token>.mp4."""
    src = TMP.parent / "out" / label
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    for marker in sorted(src.glob("*.json")):
        rec = json.loads(marker.read_text())
        name, token = marker.stem, rec["token"]
        clip, tmp = OUT / "clips" / f"{label}-{token}.mp4", OUT / "clips" / f".{label}-{token}.tmp.mp4"
        raw, npy, wav = src / f"{name}.yuv", src / f"{name}.aud.npy", src / f"{name}.wav"
        if clip.exists() or not raw.exists():
            continue
        n = int(rec["raw"]["shape"][0])
        assert rec["raw"]["shape"] == [n, H * 3 // 2, W] and rec["raw"]["dtype"] == "uint8", rec["raw"]
        assert raw.stat().st_size == n * H * 3 // 2 * W, raw.stat().st_size
        crc = 0
        with open(raw, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                crc = zlib.crc32(block, crc)
        assert f"{crc:08x}" == rec["crc32"], "the lossless frames do not match the job's crc32"
        x = np.load(npy, allow_pickle=False).astype(np.float32)
        x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(x.shape[1])
            f.setsampwidth(2)
            f.setframerate(int(rec["sampling_rate"]))
            f.writeframes((np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
        run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", raw, "-i", wav,
             "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT, "-threads", "4", tmp])
        got = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
                   "-of", "csv=p=0", tmp], text=True).stdout.strip()
        assert got.startswith(f"{W},{H},24/1,{n}"), got
        os.replace(tmp, clip)
        raw.unlink()
        wav.unlink()
        print(f"exported {clip} ({n} frames, crc32 {rec['crc32']}, job {rec.get('job')})")


def cfg():
    return json.loads((HERE / "pairs1191.json").read_text())


def grab(clip):
    """The frames NEED of a clip as RGB arrays (decoded as stored, bt709 limited range)."""
    sel = "+".join(f"eq(n\\,{n})" for n in NEED)
    raw = run([FF, "-v", "error", "-threads", "4", "-i", clip, "-vf", f"select={sel}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
    a = np.frombuffer(raw, np.uint8)
    n = len(a) // (W * H * 3)
    assert n == len(NEED), f"{clip}: {n} of {len(NEED)} frames"
    return dict(zip(NEED, a[: n * W * H * 3].reshape(n, H, W, 3)))


def font(size):
    return ImageFont.truetype(FONT, size)


def bar(text, width, size=28, height=None):
    height = height or size + 16
    im = Image.new("RGB", (width, height), (24, 24, 24))
    ImageDraw.Draw(im).text((10, 6), text, fill=(235, 235, 235), font=font(size))
    return im


def stack(rows):
    """Images one under another, left aligned."""
    w, h = max(r.width for r in rows), sum(r.height for r in rows)
    im = Image.new("RGB", (w, h), (0, 0, 0))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    return im


def side(tiles, across):
    w, h = tiles[0].size
    im = Image.new("RGB", (w * across, h * ((len(tiles) + across - 1) // across)), (0, 0, 0))
    for i, t in enumerate(tiles):
        im.paste(t, ((i % across) * w, (i // across) * h))
    return im


def crop(frame, x, y, w, h, k):
    return Image.fromarray(frame[y : y + h, x : x + w]).resize((w * k, h * k), Image.NEAREST)


def luma(frame):
    return frame.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def save(im, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("." + dst.name)
    im.save(tmp, format="PNG")
    os.replace(tmp, dst)
    print(f"POST1191 wrote {dst}", flush=True)


def pair_video(name, a, b, la, lb):
    dst = OUT / "pairs" / f"{name}.mp4"
    if dst.exists():
        return dst
    ta, tb, td = TMP / f"{name}.a.txt", TMP / f"{name}.b.txt", TMP / f"{name}.d.txt"
    ta.write_text(la), tb.write_text(lb), td.write_text("difference video of the clip above: each frame minus the one before, x8")
    dt = f"drawtext=fontfile={FONT}:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6:x=12:y=12:textfile="
    g = (f"[0:v]split=2[a0][a1];[1:v]split=2[b0][b1];[a0]{dt}{ta}[at];[b0]{dt}{tb}[bt];"
         f"[a1]{DIFF},format=yuv420p,{dt}{td}[ad];[b1]{DIFF},format=yuv420p,{dt}{td}[bd];"
         "[at][bt]hstack[top];[ad][bd]hstack[bot];[top][bot]vstack=shortest=1[v]")
    tmp = dst.with_name("." + dst.name)
    run([FF, "-v", "error", "-y", "-threads", "4", "-i", a, "-i", b, "-filter_complex", g, "-map", "[v]", "-an", *EXPORT, "-f", "mp4", tmp])
    os.replace(tmp, dst)
    n = int(run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", dst]).stdout.split()[0])
    print(f"POST1191 wrote {dst} ({n} frames)", flush=True)
    return dst


def psnr(a, b):
    log = TMP / f"psnr-{os.getpid()}.log"
    run([FF, "-v", "error", "-threads", "4", "-i", a, "-i", b, "-lavfi", f"[0:v][1:v]psnr=stats_file={log}", "-f", "null", "-"])
    rows = [dict(kv.split(":") for kv in line.split()) for line in log.read_text().splitlines() if line.strip()]
    log.unlink()
    by = {int(r["n"]) - 1: float(r["psnr_y"]) if r["psnr_y"] != "inf" else 99.0 for r in rows}
    return {str(n): round(by[n], 2) for n in (0, 8, 24, 120, 240) if n in by}


def pairs(only):
    c = cfg()
    got_p = OUT / "pairs" / "pairs.json"
    got = json.loads(got_p.read_text()) if got_p.exists() else {}
    for p in c["pairs"]:
        name = p["name"]
        if only and name not in only:
            continue
        A, B = c["clips"][p["a"]], c["clips"][p["b"]]
        if not (Path(A["path"]).exists() and Path(B["path"]).exists()):
            print(f"POST1191 skip {name}: a clip is missing", flush=True)
            continue
        la, lb = f"A  {A['label']}", f"B  {B['label']}"
        try:
            video = pair_video(name, A["path"], B["path"], la, lb)
            rec = got.get(name) or {}
            if "psnr" not in rec:
                rec["psnr"] = psnr(A["path"], B["path"])
            marker = OUT / "crops" / f"{name}-strip.png"
            if not marker.exists():
                fa, fb = grab(A["path"]), grab(B["path"])
                files = {}
                for arm, f, lab in (("A", fa, la), ("B", fb, lb)):
                    files.setdefault("strip", []).extend([bar(f"{lab}   frames {', '.join(map(str, STRIP))}", 448 * 5, 20),
                                                          side([Image.fromarray(f[n]).resize((448, 256), Image.LANCZOS) for n in STRIP], 5)])
                    for reg, (x, y) in REGIONS[p["scene"]].items():
                        files.setdefault(f"temporal-{reg}", []).extend(
                            [bar(f"{lab}   region {reg} ({x},{y}) 256 px, frames {TEMPORAL[0]}-{TEMPORAL[-1]}, 4x", 4096),
                             side([crop(f[n], x, y, 256, 256, 4) for n in TEMPORAL], 4)])
                    if p["scene"] == "ex4":
                        for reg, (x, y) in DETAIL.items():
                            files.setdefault("detail", []).append(stack([bar(f"{lab}   {reg} ({x},{y}) 256 px, frame 120, 4x", 1024, 20), crop(f[120], x, y, 256, 256, 4)]))
                        for reg, (x, y, s) in STATIC.items():
                            tiles = [Image.fromarray(np.clip(np.abs(luma(f[n + 1]) - luma(f[n]))[y : y + s, x : x + s] * 8, 0, 255).astype(np.uint8)).convert("RGB")
                                     .resize((s * 3, s * 3), Image.NEAREST) for n in STEPS]
                            files.setdefault(f"framediff-{reg}", []).extend(
                                [bar(f"{lab}   window {reg} ({x},{y},{s}): |frame n+1 - frame n| of luma x8, n = {', '.join(map(str, STEPS))}, 3x", s * 3 * len(STEPS), 18),
                                 side(tiles, len(STEPS))])
                    if p["scene"] == "alley":
                        x, y, w, h = p.get("face_box", {}).get(arm) or FACE_BOX
                        files.setdefault("face", []).extend([bar(f"{lab}   face box ({x},{y}) {w}x{h}, frames {FACE[0]}-{FACE[-1]}, 4x", w * 4 * 5),
                                                             side([crop(f[n], x, y, w, h, 4) for n in FACE], 5)])
                for kind, ims in files.items():
                    if kind == "detail":
                        save(side(ims, 4) if len(ims) == 4 else stack(ims), OUT / "crops" / f"{name}-detail.png")
                    elif kind != "strip":
                        save(stack(ims), OUT / "crops" / f"{name}-{kind}.png")
                save(stack(files["strip"]), marker)
            rec.update({"video": str(video), "a": p["a"], "b": p["b"]})
            got[name] = rec
            tmp = got_p.with_suffix(".tmp")
            tmp.write_text(json.dumps(got, indent=1))
            os.replace(tmp, got_p)
            print(f"POST1191 pair {name}: psnr {rec['psnr']}", flush=True)
        except Exception as e:
            print(f"POST1191 FAILED pair {name}: {type(e).__name__}: {e}", flush=True)


FILTER = "hqdn3d=0.0001:0.0001:6:4.5"  # f301's filter on its streamed encode (sulphur ltx_server/h3.py TEMPORAL_VF)


def derive():
    """Clips with "filter_of": the named clip decoded, f301's temporal filter applied, encoded again at crf 17 (reconcile1150.sh's command)."""
    c = cfg()
    for key, v in c["clips"].items():
        src, dst = v.get("filter_of"), Path(v["path"])
        if not src or dst.exists() or not Path(c["clips"][src]["path"]).exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name("." + dst.name)
        run([FF, "-v", "error", "-y", "-threads", "4", "-i", c["clips"][src]["path"], "-vf", FILTER, "-an", *EXPORT, "-f", "mp4", tmp])
        os.replace(tmp, dst)
        print(f"POST1191 wrote {dst} (filter {FILTER} on {src})", flush=True)


def method_rows():
    p = OUT / "pairs" / "method.json"
    return json.loads(p.read_text()) if p.exists() else {}


def method():
    """method.py on the hedgehog clips not measured yet, all with the start picture PIC; rows kept by clip path."""
    derive()
    c = cfg()
    got = method_rows()
    want = [v["path"] for v in c["clips"].values() if v["scene"] == "ex4" and v["path"] not in got and Path(v["path"]).exists()]
    if want:
        out = TMP / f"method-{os.getpid()}.json"
        p = subprocess.run([sys.executable, "-I", "/home/smarton/chat-run/method.py", PIC, str(out), *want], capture_output=True, text=True)
        print(p.stdout[-3000:], p.stderr[-800:], flush=True)
        new = json.loads(out.read_text())
        assert len(new) == len(want) and all(Path(w).name == r["clip"] for w, r in zip(want, new)), "method.py rows do not match the clips asked"
        for w, r in zip(want, new):  # method.py names a row by the file name only: keep it by the path
            got[w] = r
        out.unlink()
        dst = OUT / "pairs" / "method.json"
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(got, indent=1))
        os.replace(tmp, dst)
    print(f"POST1191 method rows {len(got)} (new {len(want)})", flush=True)


def lane_facts():
    """Front-door clips: mode, steps, seed, video id, device seconds and box from the chat agent's lane logs."""
    out, cur = {}, None
    for log in sorted(Path("/home/smarton/chat-run/hf").glob("lane-*.log")):
        for line in log.read_text(errors="replace").splitlines():
            m = re.match(r"(\S+) START (\S+) (\S+) steps=(\d+) seed=(\d+)", line)
            if m:
                cur = {"lane_log": str(log), "utc": m.group(1), "file": m.group(2), "served_mode": m.group(3), "steps": int(m.group(4)), "seed": int(m.group(5))}
                continue
            m = re.match(r"(video_\d+) status (\S+) render_s (\S+) queued_s (\S+) box (\S+)", line)
            if m and cur:
                cur.update({"video_id": m.group(1), "status": m.group(2), "render_s": float(m.group(3)), "box_host": m.group(5)})
                continue
            m = re.match(r"saved (\S+) (\d+)", line)
            if m and cur:
                out[m.group(1)] = {**cur, "bytes": int(m.group(2))}
                cur = None
    return out


RECORDS = ("/home/smarton/fasth3/data/t1150/out/", "/home/smarton/fasth3/data/t1168/out/", "/home/smarton/fasth3/data/t1191/out/")  # job records of tasks #1150, #1168 and #1191


def rendered(record):
    """When the job wrote the clip's record (the file's time), in the project's zone."""
    return datetime.datetime.fromtimestamp(Path(record).stat().st_mtime, zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M PST")


def record_of(v):
    """Our clips: the fields of the job record that say what ran."""
    r = json.loads(Path(v["record"]).read_text())
    setup = [json.loads(x) for x in (Path(v["record"]).parent / "setup.jsonl").read_text().splitlines() if x.strip()]
    load = next((x for x in reversed(setup) if x.get("kind") == "load" and str(x.get("job")) == str(r.get("job"))), {})
    sw = load.get("switches") or {}
    if isinstance(sw, str):  # task #1140's records keep the switches as text
        sw = dict(re.findall(r"'([A-Z0-9_]+)': '([^']*)'", sw))
    sw = {k: val for k, val in sw.items() if re.search(r"FIDELITY|AGMM|SOL|LOWRES_STEPS|STEP_CACHE|DYNAMIC_LENGTH|TRANSFORMER", k)}
    steps = r.get("step_s") or []
    ours = {}
    if str(v["record"]).startswith(RECORDS):  # the tree is the SHA= line of the job's own broker log
        ours = {"rendered": rendered(v["record"]), "box": "blx04 (g15blx04) through its broker", "tree": job_log(r.get("job"), r.get("label"))[1].get("SHA")}
    return {**ours, "job": f"blx04 {r.get('job')}", "label": r.get("label"), "arm_env": r.get("arm_env"), "load_switches": sw,
            "first_block": load.get("applied") or load.get("block0") or r.get("applied"), "transformer_file": load.get("transformer_file"), "commit": load.get("commit"),
            "weights_sha256": r.get("weights"), "noise_sha256": r.get("noise_sha256"), "sampler": r.get("sampler"), "pattern_ran": r.get("pattern_ran"),
            "lowres_forwards": r.get("lowres_forwards"), "sol_schedule": r.get("sol_schedule"), "ring_matmul_lofi": r.get("ring_matmul_lofi"),
            "forwards": r.get("forwards"), "num_inference_steps": r.get("num_inference_steps"), "video_sigmas": r.get("video_sigmas"),
            "render_s": r.get("render_s"), "to_denoise_s": r.get("to_denoise_s"), "step_s": steps, "sections_s": r.get("sections_s"),
            "prompt_sha256": r.get("prompt_sha256"), "latent_sha256": r.get("latent_sha256"), "crc32": r.get("crc32")}


def index():
    c, lanes, rows = cfg(), lane_facts(), []
    for key, v in c["clips"].items():
        row = {"key": key, "clip": v["path"], "exists": Path(v["path"]).exists(), **{k: v[k] for k in ("label", "scene", "model", "forwards", "four", "source")}}
        try:
            if v.get("record"):
                row.update(record_of(v))
            elif v["path"] in lanes:
                row.update(lanes[v["path"]])
                row["device_s"] = row.get("render_s")
        except Exception as e:
            row["record_error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    dst = OUT / "clips" / "index.jsonl"
    if os.environ.get("POST1191_DRY"):
        dst = Path(os.environ["POST1191_DRY"]) / dst.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, dst)
    print(f"POST1191 index {dst}: {len(rows)} clips, {sum(1 for r in rows if 'record_error' in r)} record errors", flush=True)
    return rows


BROKER = Path("/var/log/tt-device-broker")
FOUR = {"MINIMAX_H3_AGMM_MODE": "accurate", "MINIMAX_H3_QKV_MM_FIDELITY": "hifi2", "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi2", "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi2"}
SHORT = {"MINIMAX_H3_AGMM_MODE": "matmul mode", "MINIMAX_H3_QKV_MM_FIDELITY": "to_qkv", "MINIMAX_H3_FF_UP_MM_FIDELITY": "FF-up", "MINIMAX_H3_SDPA_MM_FIDELITY": "SDPA"}
ON = {"MINIMAX_H3_AGMM_MODE": "balanced", "MINIMAX_H3_QKV_MM_FIDELITY": "lofi", "MINIMAX_H3_FF_UP_MM_FIDELITY": "lofi", "MINIMAX_H3_SDPA_MM_FIDELITY": "lofi"}  # the speed values, when an arm names them
# What the model's first block holds when one of the four is off (it held this in every arm of task #1150: pairs/proof.json).
BLOCK = {"matmul mode": ("agmm_mode_resolved", "accurate"), "to_qkv": ("qkv_fidelity", "MathFidelity.HiFi2"), "FF-up": ("ff1_fidelity", "MathFidelity.HiFi2"),
         "SDPA": ("sdpa_fidelity", "MathFidelity.HiFi2")}


def job_log(job, label):
    """The broker's log of the job a record names (job ids repeat over the weeks: the newest log whose LABEL= line is the
    record's label) and the header lines run1150.sh or run1168.sh printed into it before the model was built."""
    logs = sorted(BROKER.glob(f"*_{job}.log"), key=lambda q: q.stat().st_mtime, reverse=True) if job else []
    for log in logs:
        head = dict(re.findall(r"\[stdout\] (LABEL|SHA|job|plan|opt|load_switches)=(.*)", log.read_text(errors="replace")[:20000]))
        if head.get("LABEL") == label:
            return str(log), head
    return None, {}


def proof():
    """Every pair whose two clips are task #1150's or #1168's: each arm's switches from its job log's load_switches= line,
    which of the four that line turns off (and that the model's first block held the same), and the start noise, weights,
    prompt, step schedule, seed and tree of the two records compared. Nothing here is typed in by hand."""
    c, out = cfg(), {}
    mine = RECORDS
    for p in c["pairs"]:
        A, B = c["clips"][p["a"]], c["clips"][p["b"]]
        if not all(str(v.get("record", "")).startswith(mine) and Path(v["record"]).exists() for v in (A, B)):
            continue
        arms, why = {}, []
        for arm, v in (("A", A), ("B", B)):
            r = json.loads(Path(v["record"]).read_text())
            log, head = job_log(r.get("job"), r.get("label"))
            sw = dict(x.split("=", 1) for x in head.get("load_switches", "").split() if "=" in x)
            off = sorted(SHORT[k] for k, val in FOUR.items() if sw.get(k) == val)
            want = {"on": [], "off": sorted(SHORT.values())}.get(v["four"])
            if want is None:  # a split arm: "<name> off only", or the names in the clip's "off_only" list
                want = sorted(v["off_only"]) if v.get("off_only") else sorted(n for n in SHORT.values() if v["four"].startswith(n + " off only"))
            odd = sorted(k for k in FOUR if sw.get(k) not in (None, FOUR[k], ON[k]))
            steps = r.get("step_s") or []
            first = {}  # what the model's first block held after the load, as the driver read it (information beside the log line)
            try:
                loads = [json.loads(x) for x in (Path(v["record"]).parent / "setup.jsonl").read_text().splitlines() if x.strip()]
                loads = [x for x in loads if x.get("kind") == "load" and str(x.get("job")) == str(r.get("job"))]
                first = {k: str(val) for k, val in ((loads[-1].get("applied") or {}) if loads else {}).items()
                         if k in ("qkv_fidelity", "ff1_fidelity", "ff1_pin_fidelity", "sdpa_fidelity", "agmm_mode_resolved", "use_fused_agmm")}
            except Exception as e:
                first = {"error": f"{type(e).__name__}: {e}"[:160]}
            held = sorted(n for n, (k, val) in BLOCK.items() if first.get(k) == val) if first and "error" not in first else None
            arms[arm] = {"rendered": rendered(v["record"]), "first_block_off": held, "weights": r.get("weights"), "prompt_sha256": r.get("prompt_sha256"),
                         "video_sigmas": r.get("video_sigmas"), "seed": r.get("seed"),
                         "job": r.get("job"), "label": r.get("label"), "log": log, "load_switches": head.get("load_switches", "").strip(),
                         "plan": head.get("plan"), "opt": head.get("opt"), "commit": head.get("SHA"), "off": off,
                         "four": "the four on" if not off else "the four off" if len(off) == 4 else "only " + ", ".join(off) + " off",
                         "noise_sha256": r.get("noise_sha256"), "forwards": r.get("forwards"), "render_s": r.get("render_s"),
                         "forward_median_s": round(float(np.median(steps)), 3) if steps else None, "warnings": r.get("warnings") or [], "first_block": first}
            for ok, text in ((log is not None, f"{arm}: no broker log of job {r.get('job')} names label {r.get('label')}"),
                             (off == want, f"{arm}: the log turns off {off or 'none'}, the pair expects {want or 'none'}"),
                             (not odd, f"{arm}: the log sets {odd} to a value that is neither the speed value nor the off value"),
                             (held is None or held == off, f"{arm}: the model's first block holds {held or 'none'} off, the log line turns off {off or 'none'}"),
                             (sw.get("H3_SOL_ATTN") == "0" and sw.get("MINIMAX_H3_LOWRES_STEPS") == "0", f"{arm}: not full attention without a low-res stage in the log"),
                             (r.get("token") in (head.get("plan", "") + "," + head.get("opt", "")).split(","), f"{arm}: the clip {r.get('token')} is not in the job's plan"),
                             (r.get("forwards") == v["forwards"], f"{arm}: {r.get('forwards')} forwards ran, {v['forwards']} expected"),
                             (not r.get("warnings"), f"{arm}: record warnings {r.get('warnings')}")):
                if not ok:
                    why.append(text)
        same = bool(arms["A"]["noise_sha256"]) and arms["A"]["noise_sha256"] == arms["B"]["noise_sha256"]
        if not same:
            why.append(f"start noise differs: A {arms['A']['noise_sha256']}, B {arms['B']['noise_sha256']}")
        for k, what in (("weights", "weights file"), ("prompt_sha256", "prompt"), ("video_sigmas", "step schedule"), ("seed", "seed"), ("commit", "tree")) if p.get("task") else ():
            if arms["A"].get(k) != arms["B"].get(k) or arms["A"].get(k) is None:
                why.append(f"{what} differs or is not recorded: A {arms['A'].get(k)}, B {arms['B'].get(k)}")
        out[p["name"]] = {"ok": not why, "why": why, "same_noise": same, **arms}
        print(f"POST1191 proof {p['name']}: {'ok' if not why else 'FAILED ' + '; '.join(why)}", flush=True)
    dst = OUT / "pairs" / "proof.json"
    if os.environ.get("POST1191_DRY"):
        dst = Path(os.environ["POST1191_DRY"]) / dst.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, dst)
    return out


def short_tell(t, name, full, limit=1950):
    """The chat text of a pair when the whole text is over what ttp notify sends (it cuts at 2,000 characters): the verdict,
    the numbers, the cost, the proof and where the rest is. Lines are the whole text's own, less brackets and paths; the
    least needed are left out, in the order of the numbers below, until it fits."""
    first = lambda pre: next((x for x in t if x.startswith(pre)), None)
    arms, secs, also, cost, video = first("Arms by script"), first("Device seconds"), first("Also pair"), first("Cost of"), first("Pair video")
    against = next((x for x in t if " against the four on: " in x), None)
    lines = [  # (0 = always kept; else the highest number is left out first), line
        (0, t[0].split(". Both clips")[0] + "."),
        (0, first("By the numbers of RULE.txt")),
        (3 if against else 0, first("method.py")),
        (4, first("PSNR of luma")),
        (6, first("The ends")),
        (0, first("Second seed")),
        (0, first("Two seeds")),
        (8, first("First seed")),
        (9, first("Seed 44")),
        (1, next((x for x in t if x.startswith("Seed ") and not x.startswith("Seed 44")), None)),
        (0, against),
        *((5 if "for information" in x else 0, x) for x in t if x.startswith("Measure ")),
        (0, cost),
        (0, None if cost or not secs else "A forward" + secs.split("; a forward", 1)[-1].split(". No timing run")[0] + ", from the job records (no timing run)."),
        (0, (arms if "PROOF FAILED" in arms else re.sub(r" \([^()]*\)", "", arms)) if arms else first("PROOF NOT MADE")),
        (7, re.sub(r"\): /\S+\.mp4; PSNR at frames \S+ \{[^}]*\} dB; ", "): ", also) if also else None),
        (0, "Pair video: " + video.rsplit(": ", 1)[-1] if video else None),
        (0, "By script, numbers only: the stills are not read yet, the read follows. Nobody watched motion."),
        (0, f"Whole text {full}; page {OUT}/pages/index.html#{name}"),
    ]
    lines = [(k, x) for k, x in lines if x]
    while len("\n".join(x for _, x in lines)) > limit and any(k for k, _ in lines):
        worst = max(k for k, _ in lines)
        lines = [(k, x) for k, x in lines if k != worst]
    return [x for _, x in lines]


def tell(names):
    """pairs/tell-<name>.txt: the chat text of each named pair from the files the other steps wrote. Numbers and verdicts by
    script only: no still is read here, and the text says so."""
    c, rows = cfg(), {r["key"]: r for r in index()}
    meth = method_rows()
    got = json.loads((OUT / "pairs" / "pairs.json").read_text()) if (OUT / "pairs" / "pairs.json").exists() else {}
    proved = proof()
    for p in c["pairs"]:
        name = p["name"]
        if name not in names:
            continue
        A, B, g, q = c["clips"][p["a"]], c["clips"][p["b"]], got.get(name) or {}, proved.get(name)
        if not g:
            print(f"POST1191 tell {name}: the pair is not made", flush=True)
            continue
        t = [f"task #{p.get('task', 1150)} pair {name}: {p['title']}. Both clips ours (blx04 through the broker, served tree 9cf21b09f31b, full attention, no low-res stage).",
             f"A {A['path']}", f"B {B['path']}", f"Pair video, each clip's difference video directly under it (one encode): {g['video']}"]
        ra, rb = rows.get(p["a"], {}), rows.get(p["b"], {})
        if ra.get("rendered") and rb.get("rendered"):
            t.append(f"Rendered: A {ra['rendered']} (job {ra.get('job')}, tree {str(ra.get('tree'))[:12]}), B {rb['rendered']} (job {rb.get('job')}, tree {str(rb.get('tree'))[:12]}); box {rb.get('box')}.")
        if q:
            t.append("Arms by script from the job logs' load_switches= lines: " + "; ".join(
                f"{arm} = job {q[arm]['job']}, {q[arm]['four']}" + (f" ({' '.join(x for x in q[arm]['load_switches'].split() if x.split('=')[0] in FOUR)})" if q[arm]["off"] else
                                                                  " (the line names none of the four, so the tree's defaults ran)")
                for arm in ("A", "B")) + f". Same start noise: {'yes' if q['same_noise'] else 'NO'} ({', '.join(d.get('video', '?') for d in (q['A']['noise_sha256'] or []))}). "
                     + ("Proof ok." if q["ok"] else "PROOF FAILED: " + "; ".join(q["why"]) + "."))
            t.append(f"Device seconds a clip from the job records: A {q['A']['render_s']}, B {q['B']['render_s']}; a forward (median of {q['A']['forwards']}): "
                     f"A {q['A']['forward_median_s']} s, B {q['B']['forward_median_s']} s"
                     + (f" (times 8: A {8 * q['A']['forward_median_s']:.2f} s, B {8 * q['B']['forward_median_s']:.2f} s for the clip's 8 forwards)" if q["A"]["forward_median_s"] and q["B"]["forward_median_s"] else "")
                     + ". No timing run: a job's first clip holds its set-up.")
        else:
            t.append("PROOF NOT MADE: no job record of ours for one of the clips.")
        t.append(f"PSNR of luma between A and B at frames 0/8/24/120/240: {g['psnr']} dB.")
        if p["scene"] == "ex4" and A["path"] in meth and B["path"] in meth:
            v = verdicts(meth[A["path"]], meth[B["path"]])
            pc = lambda xs: "/".join("%+.0f%%" % (100 * x) for x in xs)
            t.append(f"method.py, by the numbers of RULE.txt: detail at frames 24/120 A {v['detail']['a']}, B {v['detail']['b']} ({pc(v['detail']['rel'])}): {v['detail']['by_numbers']}; "
                     f"brightness (luma mean against the start picture) A {v['brightness']['a_mean']}, B {v['brightness']['b_mean']}: {v['brightness']['by_numbers']}; "
                     f"static text/leaves A {v['static']['a']}, B {v['static']['b']} ({pc(v['static']['rel'])}): {v['static']['by_numbers']}.")
            t.append(overall(v, g.get("psnr") or {}))
            for look in c.get("looks", []):
                if p["b"] in look["arms"] and p["a"] == look["on"]:
                    t += [x for x in look_lines(c, rows, meth, look, only=p["b"])[1:] if " | " not in x]
            if p.get("task") == 1191:
                t += [x for x in seeds_lines(c, rows, meth, got)[1:] if " | " not in x]
            for other in p.get("also", []):  # a second pair of the same new clip: its numbers in the same text
                o = next(x for x in c["pairs"] if x["name"] == other)
                go, pa, pb = got.get(other) or {}, c["clips"][o["a"]]["path"], c["clips"][o["b"]]["path"]
                if go and pa in meth and pb in meth:
                    vo = verdicts(meth[pa], meth[pb])
                    t.append(f"Also pair {other} ({o['title'].split(': ', 1)[-1]}): {go['video']}; PSNR at frames 0/8/24/120/240 {go['psnr']} dB; detail {vo['detail']['by_numbers']} "
                             f"({pc(vo['detail']['rel'])}), brightness {vo['brightness']['by_numbers']}, static {vo['static']['by_numbers']} ({pc(vo['static']['rel'])}). "
                             + overall(vo, go.get("psnr") or {}))
        elif p["scene"] == "ex4":
            t.append("method.py numbers: not made (see TABLE.txt).")
        kinds = [k for k in ("detail", "temporal-sign", "temporal-flowers", "framediff-text", "framediff-leaves", "face", "temporal-stone", "temporal-door", "strip")
                 if (OUT / "crops" / f"{name}-{k}.png").exists()]
        t.append(f"Stills: {OUT}/crops/{name}-<kind>.png, kinds: {', '.join(kinds)}" + (" (face = 4x crops of frames 150-154, the same box in A and B)" if "face" in kinds else "") + ".")
        t.append("This text is by script: numbers only. The by-eye half of RULE.txt (the 4x crops, her face) is not read yet; the read follows. Nobody watched motion.")
        if p.get("task"):
            t[-1] = "This text is by script: numbers only. The by-eye half of RULE.txt (the 4x crops) is not read yet; the read follows. Nobody watched motion."
        t.append(f"Page {OUT}/pages/index.html#{name}; table {OUT}/TABLE.txt")
        dst = OUT / "pairs" / f"tell-{name}.txt"
        if p.get("task") and len("\n".join(t)) > 1950:
            full = OUT / "pairs" / f"tell-{name}.full.txt"
            tmp = full.with_suffix(".tmp")
            tmp.write_text("\n".join(t) + "\n")
            os.replace(tmp, full)
            try:
                t = short_tell(t, name, full)
            except Exception as e:  # then the whole text is sent (and cut) rather than none
                print(f"POST1191 tell {name}: short text failed ({e!r}); the whole text stays", flush=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_text("\n".join(t) + "\n")
        os.replace(tmp, dst)
        print(f"POST1191 tell {name}: {dst} ({len(' '.join(t))} characters)", flush=True)


def rel(a, b):
    return (b - a) / a if a else 0.0


def verdicts(ma, mb):
    """RULE.txt's margins on a hedgehog pair's method.py rows (measures 1 to 3). The by-eye half of a GAIN is in reads.json."""
    out = {}
    d = [rel(ma["sharp"][f], mb["sharp"][f]) for f in ("24", "120")]
    out["detail"] = {"a": [ma["sharp"]["24"], ma["sharp"]["120"]], "b": [mb["sharp"]["24"], mb["sharp"]["120"]], "rel": [round(x, 3) for x in d],
                     "by_numbers": "GAIN" if min(d) >= 0.10 else "SMALL" if min(d) >= 0.03 else "NO DIFFERENCE" if max(abs(x) for x in d) < 0.03
                     else "WORSE" if max(d) <= -0.10 else "MIXED"}
    closer, within = {}, True
    for k in ("mean", "dark40", "bright200"):
        closer[k] = [round(abs(ma["luma"][f][k]) - abs(mb["luma"][f][k]), 2) for f in ("24", "120")]
        within = within and all(abs(x) < 1 for x in closer[k])
    gain = any(min(closer[k]) >= 2 for k in ("mean", "bright200"))
    worse = any(max(closer[k]) <= -2 for k in ("mean", "bright200"))
    out["brightness"] = {"a_mean": [ma["luma"]["24"]["mean"], ma["luma"]["120"]["mean"]], "b_mean": [mb["luma"]["24"]["mean"], mb["luma"]["120"]["mean"]],
                         "closer_by": closer, "by_numbers": "GAIN" if gain else "WORSE" if worse else "NO DIFFERENCE" if within else "SMALL"}
    s = [rel(ma[k], mb[k]) for k in ("static_text", "static_leaves")]
    out["static"] = {"a": [ma["static_text"], ma["static_leaves"]], "b": [mb["static_text"], mb["static_leaves"]], "rel": [round(x, 3) for x in s],
                     "by_numbers": "GAIN" if max(s) <= -0.20 else "NO DIFFERENCE" if max(abs(x) for x in s) < 0.10 else "WORSE" if min(s) >= 0.20 else "SMALL"}
    return out


def overall(v, psnr):
    """One line by the numbers of RULE.txt for a hedgehog pair: its addendum 3 first (under 20 dB at frame 8 = different
    pictures, no verdict), then a gain (GAIN on measure 1 or 3 and no measure worse by its own GAIN margin), a harm (a
    measure worse by that margin) or neither. The by-eye half of a GAIN is a read of the crops, not made here."""
    p8 = psnr.get("8")
    if p8 is not None and p8 < 20:
        return f"RULE.txt addendum 3: PSNR at frame 8 is {p8} dB (under 20), so the pair is 'different pictures': numbers only, no verdict."
    names = {"detail": "detail", "brightness": "brightness", "static": "static regions"}
    worse = [names[k] for k in names if v[k]["by_numbers"] == "WORSE"]
    gain = [names[k] for k in ("detail", "static") if v[k]["by_numbers"] == "GAIN"]
    same = f"(PSNR at frame 8 is {p8} dB: the same picture by addendum 3)"
    if worse:
        return f"By the numbers of RULE.txt: B is WORSE than A on {', '.join(worse)} by the rule's own margin" + (f", and shows GAIN on {', '.join(gain)}" if gain else "") + f" {same}."
    if gain:
        return f"By the numbers of RULE.txt: B shows the GAIN on {', '.join(gain)} and is worse on no measure by its margin; this line is by script, the by-eye half is the read of the 4x crops under the pair, once made {same}."
    return (f"By the numbers of RULE.txt: no gain and no harm in B (detail {v['detail']['by_numbers']}, brightness {v['brightness']['by_numbers']}, "
            f"static {v['static']['by_numbers']}) {same}.")


def look_lines(c, rows, meth, look, only=None):
    """A look of pairs1168.json ({"title", "on", "off", "arms"}): the four on and the four off of one model and seed as the
    two ends, and each arm between them: its numbers on measures 1 to 3, its share of the four-off change on measures 1
    and 3 (RULE.txt's split: an arm reaches the gain at two thirds of it at both points of a measure the ends show a
    GAIN on), its verdicts against both ends, and a forward's time from its job record, times 8 for the clip."""
    keys = [look["on"], *[k for k in look["arms"] if only in (None, k)], look["off"]]
    m = {k: meth.get(c["clips"][k]["path"]) for k in keys}
    out = [look["title"]]
    if not (m[look["on"]] and m[look["off"]]):
        return out + ["The two ends (the four on, the four off) are not both made yet."]

    def vals(r):
        return [r["sharp"]["24"], r["sharp"]["120"], r["static_text"], r["static_leaves"]]

    def fwd(k):
        st = rows.get(k, {}).get("step_s")
        return round(float(np.median(st)), 3) if st else None

    pc = lambda xs: "/".join("%+.0f%%" % (100 * x) for x in xs)
    a, b = vals(m[look["on"]]), vals(m[look["off"]])
    ends = verdicts(m[look["on"]], m[look["off"]])
    out.append(f"The ends (the four off against the four on): detail {ends['detail']['by_numbers']} ({pc(ends['detail']['rel'])}), brightness {ends['brightness']['by_numbers']}, "
               f"static {ends['static']['by_numbers']} ({pc(ends['static']['rel'])}).")
    out.append("arm | detail f24, f120 | static text, leaves | luma mean f24, f120 | share of the four-off change: detail f24, f120, static text, leaves | "
               "a forward (median s), times 8, clip s, job")
    for k in keys:
        lab = "the four on" if k == look["on"] else "the four off" if k == look["off"] else c["clips"][k]["four"]
        if not m[k]:
            out.append(f"{k} ({lab}) | not made yet")
            continue
        v, r, f = vals(m[k]), rows.get(k, {}), fwd(k)
        share = ["-" if abs(x1 - x0) < 1e-9 else "%.0f%%" % (100 * (x - x0) / (x1 - x0)) for x, x0, x1 in zip(v, a, b)]
        out.append(f"{k} ({lab}) | {v[0]:.3f}, {v[1]:.3f} | {v[2]:.3f}, {v[3]:.3f} | {m[k]['luma']['24']['mean']:.1f}, {m[k]['luma']['120']['mean']:.1f} | "
                   + ("-" if k in (look["on"], look["off"]) else ", ".join(share)) + f" | {f}, {'-' if f is None else '%.2f' % (8 * f)}, {r.get('render_s')}, {r.get('job')}")
    for k in keys[1:-1]:
        if not m[k]:
            continue
        v, lab = vals(m[k]), c["clips"][k]["four"]
        va, vb = verdicts(m[look["on"]], m[k]), verdicts(m[k], m[look["off"]])
        out.append(f"{k} ({lab}) against the four on: detail {va['detail']['by_numbers']} ({pc(va['detail']['rel'])}), brightness {va['brightness']['by_numbers']}, "
                   f"static {va['static']['by_numbers']} ({pc(va['static']['rel'])}). The four off against {k}: detail {vb['detail']['by_numbers']} ({pc(vb['detail']['rel'])}), "
                   f"brightness {vb['brightness']['by_numbers']}, static {vb['static']['by_numbers']} ({pc(vb['static']['rel'])}).")
        for meas, idx in (("detail", (0, 1)), ("static", (2, 3))):
            if ends[meas]["by_numbers"] != "GAIN":
                out.append(f"Measure {meas}: the ends show no GAIN by the numbers, so there is no four-off gain for {k} to reach (its shares are for information).")
            else:
                sh = [(v[i] - a[i]) / (b[i] - a[i]) for i in idx]
                out.append(f"Measure {meas}: {k} reaches {' and '.join('%.0f%%' % (100 * x) for x in sh)} of the four-off gain: "
                           + ("two thirds or more at both points" if min(sh) >= 2 / 3 else "under two thirds at one point or both") + ".")
        fo, fk, fe = fwd(look["on"]), fwd(k), fwd(look["off"])
        if fo and fk and fe:
            out.append(f"Cost of {k} from the job records' forwards (no timing run): {fk} s a forward against {fo} on and {fe} off; times 8: {8 * fk:.2f} s against "
                       f"{8 * fo:.2f} and {8 * fe:.2f}; {k} costs {8 * (fk - fo):+.2f} s a clip over the four on, the four off {8 * (fe - fo):+.2f} s.")
    return out


def split_lines(c, rows, meth):
    """RULE.txt's split: each one-off arm's share of the four-off change (the four off against the four on, both on the
    served tree) on measures 1 and 3, a by-the-numbers 'carries' line for each measure the ends show a GAIN on, and each
    arm's forward time from its job record."""
    keys = ("e0", "e1", "ox", "og", "of", "oq")
    if not all(k in c["clips"] for k in keys):
        return []
    m = {k: meth.get(c["clips"][k]["path"]) for k in keys}
    if not (m["e0"] and m["e1"]):
        return ["The split's two ends (the four on, the four off on the served tree) are not made yet."]
    names = ("detail f24", "detail f120", "static text", "static leaves")

    def vals(r):
        return [r["sharp"]["24"], r["sharp"]["120"], r["static_text"], r["static_leaves"]]

    a, b = vals(m["e0"]), vals(m["e1"])
    ends = verdicts(m["e0"], m["e1"])
    out = [f"The ends on the served tree (the four off against the four on): detail {ends['detail']['by_numbers']} "
           f"{['%+.0f%%' % (100 * x) for x in ends['detail']['rel']]}, brightness {ends['brightness']['by_numbers']}, "
           f"static {ends['static']['by_numbers']} {['%+.0f%%' % (100 * x) for x in ends['static']['rel']]}.",
           "arm | " + ", ".join(names) + " | share of the four-off change on each | a forward (median s), clip s, job"]
    share = {}
    for k in keys:
        if not m[k]:
            out.append(f"{k} ({c['clips'][k]['label']}) | not made yet")
            continue
        v, r = vals(m[k]), rows.get(k, {})
        share[k] = [(x - x0) / (x1 - x0) if abs(x1 - x0) > 1e-9 else None for x, x0, x1 in zip(v, a, b)]
        fwd = round(float(np.median(r["step_s"])), 3) if r.get("step_s") else None
        out.append(f"{k} ({c['clips'][k]['label']}) | " + ", ".join("%.3f" % x for x in v) + " | "
                   + ", ".join("-" if x is None else "%.0f%%" % (100 * x) for x in share[k]) + f" | {fwd}, {r.get('render_s')}, {r.get('job')}")
    one = [k for k in ("ox", "og", "of", "oq") if k in share]
    for meas, idx in (("detail", (0, 1)), ("static", (2, 3))):
        if ends[meas]["by_numbers"] != "GAIN":
            out.append(f"Measure {meas}: the ends show no GAIN on the served tree, so no switch carries one there.")
        elif len(one) < 4:
            out.append(f"Measure {meas}: GAIN at the ends; {4 - len(one)} one-off arm(s) not made yet.")
        else:
            carry = [k for k in one if all(share[k][i] is not None and share[k][i] >= 2 / 3 for i in idx)]
            out.append(f"Measure {meas}: by the numbers " + ("carried by " + ", ".join(c["clips"][k]["label"] for k in carry) if carry else
                       "shared (no single arm reaches two thirds of the four-off gain at both points)") + ".")
    return out


def seed42_rule(ma, mb, p8):
    """RULE-SEED42.txt's pass line on the method.py rows of a to_qkv-alone pair (A the four on, B to_qkv at hifi2 alone)
    and its PSNR at frame 8: (word, numbers). Addendum 3 first, then HARM, HOLDS, SMALLER, and NO GAIN for the rest. The
    by-eye half of HOLDS (the frame-difference images and temporal crops) is a read of the crops, not made here."""
    v = verdicts(ma, mb)
    s = [rel(ma[k], mb[k]) for k in ("static_text", "static_leaves")]
    d = [rel(ma["sharp"][f], mb["sharp"][f]) for f in ("24", "120")]
    pc = lambda xs: "/".join("%+.0f%%" % (100 * x) for x in xs)
    nums = (f"static text/leaves {pc(s)} (A {ma['static_text']:.3f}/{ma['static_leaves']:.3f}, B {mb['static_text']:.3f}/{mb['static_leaves']:.3f}), "
            f"detail f24/f120 {pc(d)}, brightness {v['brightness']['by_numbers']}")
    if p8 is not None and p8 < 20:
        return "NOT DECIDED", f"PSNR at frame 8 is {p8} dB (under 20): 'different pictures' by RULE.txt's addendum 3, numbers only; {nums}"
    high = [n for n, x in zip(("the sign text", "the leaves"), s) if x >= 0.20]
    if high or max(d) <= -0.10:
        why = ([f"static regions 20% or more higher on {' and '.join(high)}" + (" only" if len(high) == 1 else "")] if high else []) \
            + (["detail 10% or more lower at both frames"] if max(d) <= -0.10 else [])
        return "HARM", f"{'; '.join(why)}; {nums}"
    if max(s) <= -0.20:
        if v["brightness"]["by_numbers"] == "WORSE":
            return "HOLDS NOT MET", f"static regions 20% or more lower on both windows, but brightness is worse by its own margin; {nums}"
        return "HOLDS", f"static regions 20% or more lower on both windows, no measure worse by its margin (PSNR at frame 8 {p8} dB); {nums}"
    if max(s) < 0 and min(s) <= -0.10:
        return "SMALLER", f"lower on both windows but not by 20% on both: does not hold by the margin; {nums}"
    return "NO GAIN", nums


def seeds_lines(c, rows, meth, got):
    """The config's "seeds" block ({"title", "rows": [{"seed", "on", "qkv", "off", "pair"}]}): one model's three arms (the
    four on, to_qkv at hifi2 alone, the four off) at each seed side by side, to_qkv alone against the four on, the four
    off against the four on, the share of the four-off static change to_qkv alone reaches, a forward's seconds from the
    job records, and RULE-SEED42.txt's word for each seed's to_qkv-alone pair. Clips not made yet are said as such."""
    sd = c.get("seeds")
    if not sd:
        return []
    pc = lambda xs: "/".join("%+.0f%%" % (100 * x) for x in xs)

    def fwd(k):
        st = rows.get(k, {}).get("step_s")
        return round(float(np.median(st)), 3) if st else None

    out = [sd["title"], "seed | arm | static text, leaves | detail f24, f120 | luma mean f24, f120 | a forward (median s) | clip s | job"]
    names, words = (("on", "the four on"), ("qkv", "to_qkv at hifi2 alone"), ("off", "the four off")), {}
    for row in sd["rows"]:
        for k, lab in names:
            x, r = meth.get(c["clips"][row[k]]["path"]), rows.get(row[k], {})
            out.append(f"{row['seed']} | {lab} ({row[k]}) | " + ("not made yet" if not x else
                       f"{x['static_text']:.3f}, {x['static_leaves']:.3f} | {x['sharp']['24']:.3f}, {x['sharp']['120']:.3f} | "
                       f"{x['luma']['24']['mean']:.1f}, {x['luma']['120']['mean']:.1f} | {fwd(row[k])} | {r.get('render_s')} | {r.get('job')}"))
    for row in sd["rows"]:
        m = {k: meth.get(c["clips"][row[k]]["path"]) for k, _ in names}
        f = {k: fwd(row[k]) for k, _ in names}
        line = f"Seed {row['seed']}: to_qkv alone compared with the four on: "
        if m["on"] and m["qkv"]:
            vq = verdicts(m["on"], m["qkv"])
            line += f"static text/leaves {pc(vq['static']['rel'])}, detail f24/f120 {pc(vq['detail']['rel'])}"
            line += f", {f['qkv'] - f['on']:+.3f} s a forward ({f['qkv']} against {f['on']}). " if f["on"] and f["qkv"] else ". "
        else:
            line += "not made yet. "
        line += "The four off compared with the four on: "
        if m["on"] and m["off"]:
            ve = verdicts(m["on"], m["off"])
            line += f"static {pc(ve['static']['rel'])} ({ve['static']['by_numbers']}), detail {pc(ve['detail']['rel'])} ({ve['detail']['by_numbers']})"
            line += f", {f['off'] - f['on']:+.3f} s a forward. " if f["on"] and f["off"] else ". "
            if m["qkv"] and ve["static"]["by_numbers"] == "GAIN":
                sh = [(m["qkv"][k] - m["on"][k]) / (m["off"][k] - m["on"][k]) for k in ("static_text", "static_leaves")]
                line += (f"to_qkv alone reaches {' / '.join('%.0f%%' % (100 * x) for x in sh)} of the four-off static gain ("
                         + ("two thirds or more on both windows" if min(sh) >= 2 / 3 else "under two thirds on one window or both") + ").")
            elif m["qkv"]:
                line += "The four off show no static GAIN at this seed, so there is no four-off static gain for to_qkv alone to reach."
        else:
            line += "not made yet."
        out.append(line.rstrip())
        if m["on"] and m["qkv"]:
            p8 = ((got.get(row["pair"]) or {}).get("psnr") or {}).get("8")
            words[row["seed"]] = seed42_rule(m["on"], m["qkv"], p8)
    second = sd["rows"][-1]["seed"]
    for seed, (word, nums) in words.items():
        out.append((f"Second seed ({seed}), by the numbers of RULE-SEED42.txt: {word}: {nums}." if seed == second else
                    f"First seed ({seed}) by the same line, for comparison: {word}: {nums}."))
    if second in words and len(words) == len(sd["rows"]):
        ws = [w for w, _ in words.values()]
        out.append("Two seeds: " + ("they agree by the numbers: to_qkv at hifi2 alone holds its static-region gain at both (the crops' read decides the by-eye half)."
                                    if all(w == "HOLDS" for w in ws) else
                                    "they do not agree by the numbers: " + ", ".join(f"seed {k} {w}" for k, (w, _) in words.items()) + "."))
    elif second not in words:
        out.append(f"Second seed ({second}), by RULE-SEED42.txt: the to_qkv-alone pair is not made yet.")
    return out


def table():
    c, rows = cfg(), {r["key"]: r for r in index()}
    meth, got = method_rows(), json.loads((OUT / "pairs" / "pairs.json").read_text()) if (OUT / "pairs" / "pairs.json").exists() else {}
    reads = json.loads((HERE / "reads1191.json").read_text()) if (HERE / "reads1191.json").exists() else {}
    proved = proof()
    txt = ["TABLE.txt of FastH3 tasks 1150, 1168 and 1191 (order 2483): the four ComfyUI-layout speed defaults off (B) against on (A).",
           "Every number is from method.py on the clip files (one start picture), every verdict by RULE.txt beside this file.",
           "Reads of stills and crops are an AI's. Nobody watched motion. tt-metal main and the CPU reference are out of these tasks' scope.",
           "Task 1168's pairs (the second look, names m8-* and v1t-qx-*) say in their titles which arm is A and which is B.",
           "Task 1191's pairs (the second seed of ErosMax 8, names v1t-*-s42) do too; its to_qkv-alone pair is also judged by RULE-SEED42.txt",
           "beside this file, and the block 'Second seed (task 1191)' sets seed 44's numbers beside seed 42's.", ""]
    page = ["<!doctype html><meta charset=utf-8><title>The four speed defaults off against as served (tasks 1150, 1168 and 1191)</title>",
            "<style>body{font:14px sans-serif;background:#111;color:#ddd;margin:16px;max-width:1700px}video,img{max-width:100%;display:block;margin:4px 0}"
            "small,td small{color:#aaa}h2{margin-top:36px;border-top:1px solid #444;padding-top:12px}pre{background:#1b1b1b;padding:8px;overflow-x:auto}"
            "table{border-collapse:collapse}td,th{border:1px solid #444;padding:3px 8px;text-align:left}a{color:#8cf}</style>",
            "<h1>The four ComfyUI-layout speed defaults off against as served</h1>",
            "<p>A (left) = the four on, as served. B (right) = the four off: <code>MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi2 "
            "MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2</code>, read when the model is built (worker start), never per request. "
            "Under each clip is its difference video (each frame minus the one before, x8). All reads of stills and crops are an AI's; nobody watched motion. "
            "The checks against tt-metal main and against a CPU reference are out of these tasks' scope. The rule was written before any clip was opened: "
            "<a href='../RULE.txt'>RULE.txt</a>. Table: <a href='../TABLE.txt'>TABLE.txt</a>.</p>"]
    for extra in c.get("page_notes", []):
        page.append(f"<p>{html.escape(extra)}</p>")
    for p in c["pairs"]:
        name, A, B = p["name"], c["clips"][p["a"]], c["clips"][p["b"]]
        ra, rb, g = rows[p["a"]], rows[p["b"]], got.get(name) or {}
        txt += [f"== {name}: {p['title']} ({p['counts']})", f"   A {A['path']}", f"     {A['label']}", f"   B {B['path']}", f"     {B['label']}"]
        page += [f"<h2 id='{name}'>{html.escape(p['title'])}</h2>", f"<p><b>{html.escape(p['counts'])}</b>. A: <code>{A['path']}</code><br>B: <code>{B['path']}</code></p>"]
        if not g:
            txt += ["   not made yet", ""]
            page.append("<p>Not made yet.</p>")
            continue
        txt.append(f"   pair video {g['video']}; PSNR of luma between A and B at frames 0/8/24/120/240: {g['psnr']}")
        page += [f"<video controls loop muted preload=metadata src='../pairs/{name}.mp4'></video>",
                 f"<p><small>{g['video']}. PSNR of luma between A and B at frames 0, 8, 24, 120, 240: {g['psnr']} dB.</small></p>"]
        dev = [r.get("device_s") or r.get("render_s") for r in (ra, rb)]
        fwd = [round(float(np.median(r["step_s"])), 3) if r.get("step_s") else None for r in (ra, rb)]
        line = f"device seconds a clip: A {dev[0]} ({ra.get('job') or ra.get('video_id')}), B {dev[1]} ({rb.get('job') or rb.get('video_id')})"
        if any(fwd):
            line += f"; a forward (median of the record's step times): A {fwd[0]}, B {fwd[1]} (a blx04 job's clip time holds its first-clip set-up, so compare the forwards)"
        txt.append("   " + line)
        page.append(f"<p>{html.escape(line)}</p>")
        if ra.get("rendered") and rb.get("rendered"):
            line = (f"rendered: A {ra['rendered']} ({ra.get('job')}, tree {str(ra.get('tree'))[:12]}), B {rb['rendered']} ({rb.get('job')}, tree {str(rb.get('tree'))[:12]}); "
                    f"box {rb.get('box')}; one encode for both clips, the pair video and the difference videos (x264 veryfast crf 17, no sharpening)")
            txt.append("   " + line)
            page.append(f"<p>{html.escape(line)}</p>")
        if name in proved:
            q = proved[name]
            line = ("arms from the job logs' load_switches= lines (by script): " + "; ".join(
                f"{arm} blx04 job {q[arm]['job']} ({q[arm]['log']}): {q[arm]['four']} [{q[arm]['load_switches']}]" for arm in ("A", "B"))
                + f"; the same start noise: {'yes' if q['same_noise'] else 'NO'} ({q['A']['noise_sha256']}); proof "
                + ("ok" if q["ok"] else "FAILED: " + "; ".join(q["why"])))
            txt.append("   " + line)
            page.append(f"<p>{html.escape(line)}</p>")
        page.append("<table><tr><th></th><th>A</th><th>B</th></tr>" + "".join(
            f"<tr><td>{k}</td><td>{html.escape(str(ra.get(k)))}</td><td>{html.escape(str(rb.get(k)))}</td></tr>"
            for k in ("job", "rendered", "box", "tree", "video_id", "box_host", "served_mode", "steps", "label", "commit", "arm_env", "load_switches", "first_block", "noise_sha256", "sampler",
                      "pattern_ran", "lowres_forwards", "render_s", "to_denoise_s") if ra.get(k) is not None or rb.get(k) is not None) + "</table>")
        if p["scene"] == "ex4" and A["path"] in meth and B["path"] in meth:
            v = verdicts(meth[A["path"]], meth[B["path"]])
            for k, lab in (("detail", "1 detail against the start picture (sharp at frames 24, 120)"), ("brightness", "2 brightness against it (luma mean at 24, 120)"),
                           ("static", "3 static regions (text, leaves; grey levels a frame)")):
                a, b = v[k].get("a", v[k].get("a_mean")), v[k].get("b", v[k].get("b_mean"))
                more = f"B against A {['%+.0f%%' % (100 * x) for x in v[k]['rel']]}" if "rel" in v[k] else f"B closer by {v[k]['closer_by']}"
                line = f"{lab}: A {a}, B {b}, {more}: by the numbers {v[k]['by_numbers']}"
                if k == "static" and p.get("static_verdict") is False:
                    line = f"{lab}: A {a}, B {b}, {more}: no verdict (RULE.txt addendum 1: only A's encode ran f301's temporal filter)"
                    bf = c["clips"].get(p.get("b_filtered") or "", {}).get("path")
                    if bf in meth:
                        s2 = [meth[bf]["static_text"], meth[bf]["static_leaves"]]
                        line += f". B with the same filter applied afterwards: {s2}, against A {['%+.0f%%' % (100 * rel(x, y)) for x, y in zip(a, s2)]} (for information)"
                txt.append("   " + line)
                page.append(f"<p>{html.escape(line)}</p>")
            if p.get("task"):
                line = overall(v, g.get("psnr") or {})
                txt.append("   " + line)
                page.append(f"<p>{html.escape(line)}</p>")
        for kind in ("detail", "strip", "temporal-sign", "temporal-flowers", "framediff-text", "framediff-leaves", "face", "temporal-stone", "temporal-door"):
            f = OUT / "crops" / f"{name}-{kind}.png"
            if f.exists():
                page.append(f"<p><small>{f}</small></p><a href='../crops/{f.name}'><img loading=lazy src='../crops/{f.name}'></a>")
                txt.append(f"   {kind}: {f}")
        for line in reads.get(name, []):
            txt.append("   " + line)
            page.append(f"<p><b>{html.escape(line)}</b></p>")
        txt.append("")
    lines = ["clip | four | static text, leaves, still | detail f8, f24, f120 | luma mean, dark40, bright200 at f24 | at f120"]
    for key, v in c["clips"].items():
        m = meth.get(v["path"])
        if m:
            lu = ["%.1f, %.1f, %.1f" % (m["luma"][f]["mean"], m["luma"][f]["dark40"], m["luma"][f]["bright200"]) for f in ("24", "120")]
            lines.append(f"{key} ({v['label']}) | {v['four']} | {m['static_text']:.3f}, {m['static_leaves']:.3f}, {m['static_still']:.3f} | "
                         f"{m['sharp']['8']:.3f}, {m['sharp']['24']:.3f}, {m['sharp']['120']:.3f} | {lu[0]} | {lu[1]}")
    txt += ["== method.py numbers of every hedgehog clip (one start picture)", *("   " + x for x in lines), ""]
    page += ["<h2>method.py numbers of every hedgehog clip</h2>", "<pre>" + html.escape("\n".join(lines)) + "</pre>"]
    sp = split_lines(c, rows, meth)
    if sp:
        txt += ["== The split by the numbers (served tree 9cf21b09f31b, ErosMax 8 forwards, hedgehog start frame, seed 44)", *("   " + x for x in sp), ""]
        page += ["<h2 id='split-numbers'>The split by the numbers</h2>", "<pre>" + html.escape("\n".join(sp)) + "</pre>"]
    for n, look in enumerate(c.get("looks", [])):
        lines = look_lines(c, rows, meth, look)
        head = look.get("head", "Second look (task 1168)")
        txt += [f"== {head}: {lines[0]}", *("   " + x for x in lines[1:]), ""]
        page += [f"<h2 id='look-{n + 1}'>{html.escape(head)}: {html.escape(lines[0])}</h2>", "<pre>" + html.escape("\n".join(lines[1:])) + "</pre>"]
    lines = seeds_lines(c, rows, meth, got)
    if lines:
        txt += [f"== Second seed (task 1191): {lines[0]}", *("   " + x for x in lines[1:]), ""]
        page += [f"<h2 id='seeds'>Second seed (task 1191): {html.escape(lines[0])}</h2>", "<pre>" + html.escape("\n".join(lines[1:])) + "</pre>"]
    for head, lines in (c.get("sections") or {}).items():
        txt += [f"== {head}", *("   " + x for x in lines), ""]
        page += [f"<h2>{html.escape(head)}</h2>", "<pre>" + html.escape("\n".join(lines)) + "</pre>"]
    (OUT / "pages").mkdir(parents=True, exist_ok=True)
    dry = os.environ.get("POST1191_DRY")
    for dst, body in ((OUT / "TABLE.txt", "\n".join(txt) + "\n"), (OUT / "pages" / "index.html", "\n".join(page) + "\n")):
        if dry:
            dst = Path(dry) / dst.name
        tmp = dst.with_name("." + dst.name)
        tmp.write_text(body)
        os.replace(tmp, dst)
        print(f"POST1191 wrote {dst}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    {"pairs": lambda: pairs(sys.argv[2:]), "method": method, "index": index, "proof": proof, "table": table, "tell": lambda: tell(sys.argv[2:])}.get(what, lambda: export_label(what))()
