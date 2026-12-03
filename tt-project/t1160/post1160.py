#!/usr/bin/env python3
"""post1160.py <out folder> <pair>=<HyperFlow record json>,<LightX2V record json> ...: the reads of task 1160's pairs.

CPU only: start it through fasth3-cpu, with -I, from a folder that holds no downloaded tree. A record is a device
twin's <name>.json (drive_t1160.py or drive_main1160.py) with its lossless yuv420p frames beside it as <name>.yuv.
Per clip, with task 1124's look1124.py unchanged (soft rows, first.py, dark.py, the method forms):
  clips/<name>.lossless.mkv, clips/<name>.mp4 (the served stream recipe: x264 veryfast crf 17, no sharpen)
  look/<name>.txt                 look1124.py's printed text
  diff/<name>.mp4                 the difference video: each frame minus the one before, absolute value per colour
                                  channel, times 8, from the decoded export; on the page under its colour video
Per pair (RULE-SIZE-LENGTH.txt, written before any clip):
  the start noise check           the two records' noise sha256 must be equal: a pair that differs is void
  numbers.json, rows.txt          whole-frame Laplacian sharpness at frames 0, 24, 120 (lossless row and served row),
                                  R = LightX2V / HyperFlow at frame 120 and its mean over frames 100-123, the same
                                  ratio inside the three fixed windows, every value as a share of the start picture's
                                  own (the picture through the same codec and the same gray read), frames 0-24 as that
                                  share, the static windows' mean change a frame, the luma fits of frames 0, 8, 24, 120
  stills/<pair>.f<NNN>.<hf|lx>.png   full frames 0, 24, 120 of the decoded export
  crops/<pair>.<window>.f<NNN>.png   start picture | HyperFlow | LightX2V, the 192-pixel window 4x nearest-neighbour
  diffstills/<pair>.f<NNN>.png       the difference video's frames 24 and 120, HyperFlow | LightX2V
  sheets/<pair>.sheet.png            one sheet a pair: stills and 4x crops at frames 0, 24, 120
  pairs/<pair>.mp4                   HyperFlow left, LightX2V right
  index.html                         the page
Each row's tree, commit, attention pattern, speed defaults, seconds and job id are copied from the job record and the
job log here, never typed. Every number is an aid beside the stills and crops, never a verdict on its own.
"""
import hashlib
import html
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

T1124 = Path(__file__).resolve().parent.parent / "t1124"
sys.path.insert(0, str(T1124))
from method1124 import X264, cover, difference_video, lap, picture_gray, read  # noqa: E402

EXACT = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "0", "-pix_fmt", "yuv420p"]
FFMPEG = "/usr/bin/ffmpeg"
WINDOWS = {"sign text": (1150, 300, 192), "leaves": (0, 270, 192), "centre": (576, 288, 192)}  # the rule's, on 1344x768
FRAMES = (0, 24, 120)
PST = ZoneInfo("America/Los_Angeles")
GAP, LEVEL = 1.25, 1.10  # RULE-SIZE-LENGTH.txt
out = Path(sys.argv[1])
for sub in ("clips", "look", "diff", "stills", "crops", "diffstills", "sheets", "pairs", "main-records"):
    (out / sub).mkdir(parents=True, exist_ok=True)


def run_look(name, record, picture):
    text = out / "look" / f"{name}.txt"
    if text.exists() and (out / "clips" / f"{name}.mp4").exists() and (out / "clips" / f"{name}.lossless.mkv").exists():
        return
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, "-I", "-B", str(T1124 / "look1124.py"), "--picture", str(picture), "--out",
                            str(out / "clips"), f"{name}={record}"], capture_output=True, text=True, cwd=tmp)
    if r.returncode:
        raise RuntimeError(f"look1124.py failed on {name}: {r.stderr[-800:]}")
    text.write_text(r.stdout)


def look_row(name):
    row = None
    for line in (out / "clips" / "look1124.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["name"] == name:
            row = r
    return row


def rgb(clip, w, h):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def window(a, w, name):
    x0, y0, side = WINDOWS[name]
    s = w / 1344
    x, y, q = int(x0 * s), int(y0 * s), int(side * s)
    return a[y : y + q, x : x + q]


def normalise(record):
    """A tt-metal main record (drive_main1160.py) as a twin in the ltx-rt record's layout under main-records/, its
    lossless frames linked beside it. Every value is copied from the main record; an ltx-rt record is returned as is."""
    src = Path(record)
    rec = json.loads(src.read_text())
    if "name" in rec:
        return str(src)
    req, n, pic = rec["request"], rec.get("noise_sha256") or {}, rec["start_picture"]
    twin = {"job": rec.get("job"), "label": "main", "tree": "tt-metal main", "commit": rec.get("tree"), "name": rec["clip"],
            "case": rec.get("case"), "kind": "start frame", "seed": rec.get("seed"), "forwards": rec.get("forwards"),
            "frames": req["num_frames"], "size": f"{req['width']}x{req['height']}", "num_inference_steps": rec.get("steps_passed"),
            "start_picture": {"file": pic, "sha256": hashlib.sha256(Path(pic).read_bytes()).hexdigest()},
            "noise_sha256": [{"video": n.get("video", "")[:16], "audio": n.get("audio", "")[:16]}],
            "noise_same_as_ltx_rt": rec.get("noise_same_as_ltx_rt"), "noise_ltx_rt": rec.get("noise_ltx_rt"),
            "render_s": rec.get("call_s"), "host": rec.get("host"), "video_sigmas": rec.get("sigmas"),
            "main_record": str(src), "setup_file": str(src.parent / "setup.jsonl")}
    d = out / "main-records"
    (d / f"{rec['clip']}.json").write_text(json.dumps(twin, indent=1) + "\n")
    link = d / f"{rec['clip']}.yuv"
    if not link.is_symlink() and not link.exists():
        link.symlink_to(src.parent / "frames" / f"{rec['clip']}.yuv")
    return str(d / f"{rec['clip']}.json")


def job_facts(rec):
    """Device seconds and the end time of the clip, read from the broker's job log; never typed."""
    facts = {"job": rec.get("job"), "log": None, "kept_line": None, "seconds_from_log": None}
    logs = sorted(Path("/var/log/tt-device-broker").glob(f"*_{rec.get('job')}.log")) if rec.get("job") else []
    if logs:
        facts["log"] = str(logs[-1])
        for line in logs[-1].read_text(errors="replace").splitlines():
            if f"kept {rec['name']}:" in line:
                facts["kept_line"] = line.strip()[-400:]
                m = re.search(rf"kept {re.escape(rec['name'])}: ([0-9.]+) s", line)
                facts["seconds_from_log"] = float(m.group(1)) if m else None
            elif f"main clip {rec['name']}:" in line:  # drive_main1160.py: the whole pipeline call
                facts["kept_line"] = line.strip()[:400]
                m = re.search(r'"call_s": ([0-9.]+)', line)
                facts["seconds_from_log"] = float(m.group(1)) if m else None
    return facts


def setup_of(record):
    """The load record of the job that rendered the clip (setup.jsonl beside it): the load switches and what was applied."""
    rec = json.loads(Path(record).read_text())
    last = {}
    f = Path(rec.get("setup_file") or Path(record).parent / "setup.jsonl")
    if f.exists():
        for line in f.read_text().splitlines():
            s = json.loads(line)
            if str(s.get("job")) == str(rec.get("job")) and s.get("kind") == "load":
                last = s
    return last


def clip_numbers(name, record, picture):
    rec = json.loads(Path(record).read_text())
    w, h = map(int, rec["size"].split("x"))
    pic = cover(Image.open(picture).convert("RGB"), w, h)
    res = {"name": name, "record": str(record), "size": rec["size"]}
    for kind, clip, codec in (("lossless", out / "clips" / f"{name}.lossless.mkv", EXACT), ("served", out / "clips" / f"{name}.mp4", X264)):
        g = read(clip, w, h, "gray")
        p = picture_gray(pic, codec)
        whole = [lap(f) for f in g]
        own = lap(p)
        k = {"frames": len(g), "picture_own": round(own, 1), "lap": {f"f{i}": round(whole[i], 1) for i in FRAMES},
             "share_of_picture": {f"f{i}": round(whole[i] / own, 3) for i in FRAMES},
             "share_of_picture_f0_24": [round(v / own, 3) for v in whole[:25]],
             "lap_f100_123": [round(v, 1) for v in whole[100:124]], "windows": {}}
        for wn in WINDOWS:
            wo = lap(window(p, w, wn))
            k["windows"][wn] = {"picture_own": round(wo, 1),
                                **{f"f{i}": round(lap(window(g[i], w, wn)), 1) for i in FRAMES},
                                **{f"share_f{i}": round(lap(window(g[i], w, wn)) / wo, 3) for i in FRAMES}}
        res[kind] = k
        del g
    row = look_row(name)
    for kind, key in (("lossless", "lossless"), ("served", "served recipe")):
        m = row[key]["method"]
        res[kind]["look1124"] = {x: row[key].get(x) for x in ("lap_f0", "lap_f24", "lap_f120")}
        res[kind]["static"] = {"sign text": m.get("static_text"), "leaves": m.get("static_leaves")}
        res[kind]["luma_fit_against_picture"] = m.get("luma_fit_against_picture")
        res[kind]["still_pixels_share"] = m.get("still_pixels_share")
    text = (out / "look" / f"{name}.txt").read_text().splitlines()
    res["first_py"] = [line.strip() for line in text if line.strip().startswith("first.py:")]
    res["facts"] = {k: rec.get(k) for k in (
        "job", "label", "commit", "tree", "kind", "seconds", "frames", "seed", "forwards", "num_inference_steps", "weights",
        "adapter", "pattern_ran", "lowres_forwards", "sol_schedule", "sol_asked", "step_cache_default", "step_cache_log",
        "applied", "vae_encoder_dtype", "noise_sha256", "start_picture", "render_s", "step_s", "sections_s", "host",
        "warnings", "video_sigmas", "noise_same_as_ltx_rt", "noise_ltx_rt", "main_record")}
    s = setup_of(record)
    res["load"] = {k: s.get(k) for k in ("switches", "applied", "adaln_curve", "step_cache_serves", "dynamic_length",
                                         "video_shift", "audio_shift", "commit", "build", "tree", "pipeline", "dit_weight_mode",
                                         "trace_denoise", "coresident", "vae_residency_mode", "arm") if k in s}
    res["job_log"] = job_facts(rec)
    # a main clip's twin record is rewritten at each read: its render time is the main record's own
    res["rendered"] = datetime.fromtimestamp(Path(rec.get("main_record") or record).stat().st_mtime, PST).strftime("%Y-%m-%d %H:%M PST")
    return res, rec


def verdict(r):
    return "the number says gap" if r >= GAP else ("level" if r < LEVEL else "no verdict from the number")


def against_picture(share):
    return ("sharpened beyond the start picture" if share >= 1.10 else
            "softer than the start picture" if share <= 0.90 else "holds the start picture")


def band(text, width, high=28):
    b = Image.new("RGB", (width, high), (0, 0, 0))
    ImageDraw.Draw(b).text((6, 8), text, fill=(255, 255, 255))
    return np.asarray(b)


def tile(a, text, scale=1):
    if scale != 1:
        a = np.asarray(Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST))
    return np.concatenate([band(text, a.shape[1]), a], axis=0)


def pair_video(left, left_name, right, right_name, clip, width=640):
    def lab(frame, text):
        high = round(frame.shape[0] * width / frame.shape[1] / 2) * 2
        return np.concatenate([band(text, width), np.asarray(Image.fromarray(frame).resize((width, high), Image.LANCZOS))], axis=0)

    n = min(len(left), len(right))
    first = np.concatenate([lab(left[0], left_name), lab(right[0], right_name)], axis=1)
    proc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{first.shape[1]}x{first.shape[0]}", "-framerate", "24", "-i", "pipe:0", *X264, str(clip)],
                            stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(np.concatenate([lab(left[i], left_name), lab(right[i], right_name)], axis=1).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"pair export failed: {clip}")


def pictures(pair, hf, lx, picture):
    """Stills, crops, difference stills, the sheet and the pair video, all from the decoded served export."""
    w, h = map(int, hf["size"].split("x"))
    pic = np.asarray(cover(Image.open(picture).convert("RGB"), w, h))
    frames = {}
    for tag, c in (("hf", hf), ("lx", lx)):
        f = rgb(out / "clips" / f"{c['name']}.mp4", w, h)
        frames[tag] = f
        if not (out / "diff" / f"{c['name']}.mp4").exists():
            difference_video(f, out / "diff" / f"{c['name']}.mp4")
    names = {"hf": f"HyperFlow {hf['facts']['forwards']} forwards", "lx": f"LightX2V {lx['facts']['forwards']} forwards"}
    blank_still, blank_crop = np.zeros((h + 28, w, 3), np.uint8), np.zeros((768 + 28, 768, 3), np.uint8)
    top = [tile(pic, "start picture (cover-cropped to the clip size)"), blank_still]
    for wn in WINDOWS:
        top += [tile(window(pic, w, wn), f"start picture, {wn} 4x", 4), blank_crop]
    rows = [np.concatenate(top, axis=1)]
    for i in FRAMES:
        line = []
        for tag in ("hf", "lx"):
            Image.fromarray(frames[tag][i]).save(out / "stills" / f"{pair}.f{i:03d}.{tag}.png")
            line.append(tile(frames[tag][i], f"{names[tag]}, frame {i}"))
        for wn in WINDOWS:
            key = wn.replace(" ", "-")
            trio = [tile(window(pic, w, wn), f"start picture, {wn}", 4)]
            for tag in ("hf", "lx"):
                t = tile(window(frames[tag][i], w, wn), f"{names[tag]}, frame {i}, {wn} 4x", 4)
                trio.append(t)
                line.append(t)
            Image.fromarray(np.concatenate(trio, axis=1)).save(out / "crops" / f"{pair}.{key}.f{i:03d}.png")
        rows.append(np.concatenate(line, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(out / "sheets" / f"{pair}.sheet.png")
    for i in (24, 120):
        d = [tile((np.abs(frames[tag][i].astype(np.int16) - frames[tag][i - 1].astype(np.int16)) * 8).clip(0, 255).astype(np.uint8),
                  f"{names[tag]}: |frame {i} - frame {i - 1}| x 8") for tag in ("hf", "lx")]
        Image.fromarray(np.concatenate(d, axis=1)).save(out / "diffstills" / f"{pair}.f{i:03d}.png")
    if not (out / "pairs" / f"{pair}.mp4").exists():
        pair_video(frames["hf"], names["hf"], frames["lx"], names["lx"], out / "pairs" / f"{pair}.mp4")


def pair_numbers(pair, hf, lx):
    p = {"pair": pair, "hf": hf["name"], "lx": lx["name"]}
    a, b = hf["facts"], lx["facts"]
    same = {k: a.get(k) == b.get(k) and a.get(k) is not None for k in ("commit", "noise_sha256", "seed", "frames", "kind")}
    same["start_picture"] = (a.get("start_picture") or {}).get("sha256") == (b.get("start_picture") or {}).get("sha256") is not None
    same["size"] = hf["size"] == lx["size"]
    p["same"] = same
    p["void"] = not all(same.values())
    for kind in ("lossless", "served"):
        h, l = hf[kind], lx[kind]
        r = {f"R{i}": round(l["lap"][f"f{i}"] / h["lap"][f"f{i}"], 3) for i in FRAMES}
        tail = [y / x for x, y in zip(h["lap_f100_123"], l["lap_f100_123"])]
        r["R_mean_f100_123"] = round(float(np.mean(tail)), 3)
        r["windows_f120"] = {wn: round(l["windows"][wn]["f120"] / h["windows"][wn]["f120"], 3) for wn in WINDOWS}
        r["windows_f24"] = {wn: round(l["windows"][wn]["f24"] / h["windows"][wn]["f24"], 3) for wn in WINDOWS}
        r["number_verdict"] = verdict(r["R120"])
        p[kind] = r
    p["against_picture_f120"] = {tag: {wn: [c["lossless"]["windows"][wn]["share_f120"], against_picture(c["lossless"]["windows"][wn]["share_f120"])]
                                       for wn in ("sign text", "leaves")} for tag, c in (("hf", hf), ("lx", lx))}
    return p


def fmt_defaults(c):
    """As the clip ran, copied from the job record and the load record of its job. The driver's own T1160_* inputs
    (paths, labels, the job id) are left out of the load switches; everything else in them is printed."""
    f, load = c["facts"], c["load"]
    sw = load.get("switches")
    shown = {k: v for k, v in sw.items() if not k.startswith("T1160_")} if isinstance(sw, dict) else sw
    left = sum(1 for k in sw if k.startswith("T1160_")) if isinstance(sw, dict) else 0
    switches = f"load switches {json.dumps(shown)} (set by the run script; {left} T1160_* driver inputs left out)"
    if f.get("tree") == "tt-metal main":
        parts = [f"tt-metal main ({load.get('pipeline')}): this tree has no Sol default, no low-res first forwards and no step cache",
                 f"dit weight mode {load.get('dit_weight_mode')}", f"trace_denoise {load.get('trace_denoise')}",
                 f"shifts video {load.get('video_shift')} audio {load.get('audio_shift')}",
                 f"start noise the ltx-rt clip's ({f.get('noise_ltx_rt')}): {f.get('noise_same_as_ltx_rt')}", switches]
        return "; ".join(parts)
    parts = [f"attention pattern ran {f.get('pattern_ran')}", f"Sol schedule {f.get('sol_schedule')} (asked {f.get('sol_asked')})",
             f"low-res first forwards {f.get('lowres_forwards')}", f"step cache default {f.get('step_cache_default')}",
             f"VAE encoder {f.get('vae_encoder_dtype')}", f"applied {json.dumps(f.get('applied') or load.get('applied'))}", switches]
    for k in ("adaln_curve", "step_cache_serves", "dynamic_length"):
        if k in load:
            parts.append(f"{k} {load[k]}")
    return "; ".join(parts)


def rows_text(pair, hf, lx, p):
    t = [f"-- {pair}: {hf['size']}, {hf['lossless']['frames']} frames, start frame ex4, seed {hf['facts']['seed']}"]
    t.append(f"   like-for-like: {', '.join(k + (' same' if v else ' DIFFERS') for k, v in p['same'].items())}"
             + ("   => PAIR VOID by the rule" if p["void"] else ""))
    for tag, c in (("HyperFlow", hf), ("LightX2V", lx)):
        f, lo, se, j = c["facts"], c["lossless"], c["served"], c["job_log"]
        t.append(f"   {tag} {f['forwards']} forwards: {c['name']}")
        t.append(f"     numbers: sharpness (variance of the Laplacian, whole frame) lossless f0 {lo['lap']['f0']:.0f}, f24 {lo['lap']['f24']:.0f}, "
                 f"f120 {lo['lap']['f120']:.0f}; served recipe f0 {se['lap']['f0']:.0f}, f24 {se['lap']['f24']:.0f}, f120 {se['lap']['f120']:.0f}; "
                 f"the start picture's own {lo['picture_own']:.0f} (lossless), {se['picture_own']:.0f} (served)")
        t.append(f"     share of the start picture's own (lossless): f0 {lo['share_of_picture']['f0']:.2f}, f24 {lo['share_of_picture']['f24']:.2f}, "
                 f"f120 {lo['share_of_picture']['f120']:.2f}; frames 0-24: " + " ".join(f"{v:.2f}" for v in lo["share_of_picture_f0_24"]))
        t.append("     windows at frame 120, share of the start picture's own (lossless): "
                 + "; ".join(f"{wn} {lo['windows'][wn]['share_f120']:.2f}" for wn in WINDOWS))
        t.append(f"     static windows, mean change a frame (grey levels, frames 24 to the last; served recipe): sign text {se['static']['sign text']}, "
                 f"leaves {se['static']['leaves']}; lossless: sign text {lo['static']['sign text']}, leaves {lo['static']['leaves']}")
        fit = se.get("luma_fit_against_picture") or {}
        t.append("     luma against the start picture on still pixels (served recipe; faithful 0.859 x + 16): "
                 + "; ".join(f"{k} {v['gain']:.3f} x {v['offset']:+.1f}" for k, v in fit.items()))
        for line in c["first_py"]:
            t.append(f"     {line}")
        t.append(f"     rendered {c['rendered']}; box blx04, device job {j['job']}; tree {f.get('tree') or 'ltx-rt'} commit {f.get('commit')}; prompt kind: {f.get('kind')}; "
                 f"device seconds a clip, from the job log: {j['seconds_from_log']} (record {f.get('render_s')})")
        t.append(f"     as it ran (copied from the job record): {fmt_defaults(c)}")
        t.append(f"     start noise sha256 {json.dumps(f.get('noise_sha256'))}; adapter {f.get('adapter')} (sha256 {str(f.get('weights'))[:12]})")
    for kind in ("lossless", "served"):
        r = p[kind]
        t.append(f"   LightX2V / HyperFlow ({kind}): frame 0 {r['R0']:.3f}, frame 24 {r['R24']:.3f}, frame 120 R120 {r['R120']:.3f}, "
                 f"mean of frames 100-123 {r['R_mean_f100_123']:.3f}; windows at frame 120: "
                 + ", ".join(f"{wn} {v:.3f}" for wn, v in r["windows_f120"].items())
                 + (f"   => by the number: {r['number_verdict']}" if kind == "lossless" else ""))
    t.append("   static windows at frame 120 against the start picture's own (lossless): "
             + "; ".join(f"{tag} {wn} {v[0]:.2f} ({v[1]})" for tag, d in p["against_picture_f120"].items() for wn, v in d.items()))
    return t


def page(result):
    h = ["<!doctype html><meta charset=utf-8><title>LightX2V and HyperFlow on base H3: clip length or picture size</title>",
         "<style>body{font-family:sans-serif;max-width:1500px;margin:1em auto}td{vertical-align:top;padding:4px}pre{white-space:pre-wrap;"
         "font-size:12px}img{max-width:100%}</style>",
         "<h1>LightX2V (4 forwards) and HyperFlow (8 forwards) on base H3, 1344x768: clip length or picture size</h1>",
         "<p>Start frame ex4 (hedgehog), seed 44, the same start noise within a pair. Each colour video has its difference video "
         "under it (each frame minus the one before, absolute value per colour channel, times 8). Numbers are aids beside the "
         "stills and crops. The rule was written before any clip: <a href='../RULE-SIZE-LENGTH.txt'>RULE-SIZE-LENGTH.txt</a>.</p>"]
    for pair, r in result.items():
        hf, lx = r["hf"], r["lx"]
        h.append(f"<h2>{html.escape(pair)}</h2><table><tr>")
        for c in (hf, lx):
            n = c["name"]
            h.append(f"<td><b>{html.escape(n)}</b><br><video src='clips/{n}.mp4' controls loop muted playsinline width=700></video><br>"
                     f"<video src='diff/{n}.mp4' controls loop muted playsinline width=700></video><br>"
                     f"rendered {c['rendered']}, blx04 job {c['job_log']['job']}, commit {str(c['facts'].get('commit'))[:12]}</td>")
        h.append(f"</tr></table><p>Pair video: <a href='pairs/{pair}.mp4'>pairs/{pair}.mp4</a>. Sheet (stills and 4x crops at frames 0, 24, 120): "
                 f"<a href='sheets/{pair}.sheet.png'>sheets/{pair}.sheet.png</a></p><a href='sheets/{pair}.sheet.png'><img src='sheets/{pair}.sheet.png'></a>")
        h.append("<pre>" + html.escape("\n".join(r["rows"])) + "</pre>")
    (out / "index.html").write_text("\n".join(h))


def main():
    result = json.loads((out / "numbers.json").read_text()) if (out / "numbers.json").exists() else {}
    for item in sys.argv[2:]:
        pair, recs = item.split("=", 1)
        hf_rec, lx_rec = recs.split(",")
        clips = []
        hf_rec, lx_rec = normalise(hf_rec), normalise(lx_rec)
        for record in (hf_rec, lx_rec):
            rec = json.loads(Path(record).read_text())
            picture = rec["start_picture"]["file"]
            run_look(rec["name"], record, picture)
            clips.append(clip_numbers(rec["name"], record, picture)[0])
        hf, lx = clips
        p = pair_numbers(pair, hf, lx)
        pictures(pair, hf, lx, json.loads(Path(hf_rec).read_text())["start_picture"]["file"])
        rows = rows_text(pair, hf, lx, p)
        result[pair] = {"hf": hf, "lx": lx, "pair": p, "rows": rows}
        print("\n".join(rows), flush=True)
        (out / "numbers.json.tmp").write_text(json.dumps(result, indent=1))
        (out / "numbers.json.tmp").replace(out / "numbers.json")
    (out / "rows.txt").write_text("\n".join(line for r in result.values() for line in r["rows"]) + "\n")
    page(result)
    print(f"POST1160 ok: {', '.join(result)} in {out}")


main()
