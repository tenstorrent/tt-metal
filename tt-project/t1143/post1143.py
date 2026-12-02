#!/usr/bin/env python3
"""post1143.py <label> | --served | --s3 | --measure | --page: exports, difference videos, measures and the page of task #1143
(host CPU, through fasth3-cpu; run with `python -I` from another directory than the clips).

<label>    for each <name>.json in /home/smarton/fasth3/data/t1143/out/<label>/ without clips/<name>.mp4 in the result
           folder: the lossless frames are checked against the job's crc32 and encoded with the one export line (x264
           veryfast crf 17, 24 fps, AAC 192k stereo, no sharpen: the served stream's recipe); the clip's row, with every
           switch copied from the job's records, goes to clips/index.jsonl; the lossless frames are deleted.
--served   the chat agent's front-door clips of the same prompt and seed (read only, never rendered again) are copied to
           clips/served/ as they are, with the render facts of its lane logs.
--s3       task 1140's Sulphur 3 clips of our two scenes at 50 steps (its renders and exports, read only, by reference) get
           a row in the index with the switches of its own job records.
--measure  for every clip of the index without them: its difference video (each frame minus the one before, absolute
           value per colour channel, x8; same export line) under diff/, and the numbers of measures.json:
           mean |frame n+1 - frame n| of the luma (grey levels, frames 24..end, each frame's mean step removed) in the
           scene's two fixed windows (windows.json), and the mean U and V of frames 24 and 120.
--page     pages/index.html: per scene, each clip with its difference video directly below it, its render date, box
           and release, and its switches."""
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import wave
import zlib
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

R = Path("/home/smarton/fasth3/data/t1143/out")
OUT = Path("/home/smarton/fasth3/private/full-steps")
CHAT = Path("/home/smarton/chat-run/hf")
S3 = Path("/home/smarton/fasth3/private/sulphur3/clips/index.jsonl")
JOBS = ("ours", "task 1140")  # rows whose switches come from a job record of this project's driver
W, H, FPS = 1344, 768, 24
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264}"
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
NAME = re.compile(r"^([a-z0-9]+)-(alley|ex4s|ex4)-(6|10)-f(\d+)-([a-z][a-z0-9]*)-s(\d+)$")
PST = ZoneInfo("America/Los_Angeles")
KEEP = ("name", "label", "job", "case", "kind", "seconds", "seed", "forwards", "num_inference_steps", "mode", "variant", "arm_env", "load_env",
        "size", "frames", "prompt_sha256", "prompt_chars", "text_sha256", "weights", "video_shift", "audio_shift", "pattern_ran",
        "lowres_forwards", "sol_schedule", "ring_matmul_lofi", "step_cache_default", "step_cache_env", "step_cache_log", "noise_sha256",
        "latent_sha256", "crc32", "audio_sha256", "render_s", "to_denoise_s", "step_s", "sections_s", "warnings", "attention_log")
# the chat agent's front-door clips that share a prompt and seed with our arms: (file, scene, serving mode)
SERVED = (("alley/mysticfull-alley-s6.mp4", "alley", "h3-10eros-max-mystic-nt"), ("alley/erosmaxfull-alley-s6.mp4", "alley", "h3-10eros-max-nt"),
          ("alley/h3full-alley-s6.mp4", "alley", "base H3 full"), ("alley/erosmax8-alley-s6.mp4", "alley", "ErosMax low-step file, 8 steps"),
          ("row44/mysticfull-ex4-i2v-s44.mp4", "ex4s", "h3-10eros-max-mystic-nt"), ("row44/erosmaxfull-ex4-i2v-s44.mp4", "ex4s", "h3-10eros-max-nt"),
          ("row44/h3full-ex4-i2v-s44.mp4", "ex4s", "base H3 full"))


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, **kw)


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def rows():
    p = OUT / "clips" / "index.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def add_row(row):
    with open(OUT / "clips" / "index.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def export(src, name, rec):
    raw, npy = src / f"{name}.yuv", src / f"{name}.aud.npy"
    n = int(rec["raw"]["shape"][0])
    assert rec["raw"]["shape"] == [n, H * 3 // 2, W] and rec["raw"]["dtype"] == "uint8", rec["raw"]
    assert raw.stat().st_size == n * H * 3 // 2 * W, raw.stat().st_size
    assert crc_file(raw) == rec["crc32"], "the lossless frames do not match the job's crc32"
    x = np.load(npy, allow_pickle=False).astype(np.float32)
    x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    wav = src / f"{name}.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(int(rec["sampling_rate"]))
        f.writeframes(pcm.tobytes())
    clip, tmp = OUT / "clips" / f"{name}.mp4", OUT / "clips" / f".{name}.tmp.mp4"
    run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw), "-i", str(wav),
         "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT.split(), "-threads", "4", str(tmp)])
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
             "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)
    assert p.stdout.strip().startswith(f"{W},{H},{FPS}/1,{n}"), p.stdout
    os.replace(tmp, clip)
    return clip, [raw, npy, wav]


def setup_of(src, job):
    """The job's load record (setup.jsonl): what the first transformer block holds, the load switches, the tree."""
    p, last = src / "setup.jsonl", {}
    for line in p.read_text().splitlines() if p.exists() else []:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("kind") == "load":
            last = d  # one load a job, appended in job order: the last one before this clip's record is its job's
    sw = last.get("switches", {})
    commit = Path(sw["T1143_TREE"]).joinpath("COMMIT").read_text().strip() if sw.get("T1143_TREE") else None
    return {"applied": last.get("applied"), "adaln_curve": last.get("adaln_curve"), "step_cache_serves": last.get("step_cache_serves"),
            "trace_denoise": last.get("trace_denoise"), "dynamic_length": last.get("dynamic_length"), "load_s": last.get("load_s"),
            "transformer_file": last.get("transformer_file"), "load_switches": {k: v for k, v in sw.items() if not k.startswith("T1143_")},
            "release": commit}


def export_label(label):
    src = R / label
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    for marker in sorted(src.glob("*.json"), key=lambda p: p.stat().st_mtime):
        name = marker.stem
        if not NAME.match(name):
            continue
        clip = OUT / "clips" / f"{name}.mp4"
        rec = json.loads(marker.read_text())
        try:
            if not clip.exists():
                clip, scratch = export(src, name, rec)
                row = {k: rec.get(k) for k in KEEP}
                row.update(setup_of(src, rec.get("job")))
                row.update(scene=NAME.match(name).group(2), source="ours", box="blx04", clip=str(clip),
                           rendered=datetime.fromtimestamp(marker.stat().st_mtime, timezone.utc).astimezone(PST).strftime("%Y-%m-%d %H:%M PST"),
                           clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest()[:16], export=EXPORT + ", 24 fps, AAC 192k stereo")
                add_row(row)
                for f in scratch:
                    f.unlink(missing_ok=True)
            print(f"POST1143 {name}: {clip}", flush=True)
        except Exception as e:  # one bad clip does not hold the others; its lossless frames stay
            print(f"POST1143 FAILED {name}: {type(e).__name__}: {e}", flush=True)


def lane_facts():
    """clip file name -> the chat agent's own record of its render (lane-*.log: START, the box's answer, saved)."""
    out = {}
    for log in sorted(CHAT.glob("lane-*.log")):
        start = done = None
        for line in log.read_text(errors="replace").splitlines():
            if m := re.match(r"(\d\d:\d\d:\d\d) START (\S+) (\S+) steps=(\S+) seed=(\d+)", line):
                start, done = {"start_utc": m.group(1), "mode_id": m.group(3), "steps": m.group(4), "seed": int(m.group(5))}, None
            elif m := re.match(r"(video_\d+) status (\S+) render_s ([\d.]+) queued_s ([\d.]+) box (\S+)", line):
                done = {"video": m.group(1), "status": m.group(2), "render_s": float(m.group(3)), "box": m.group(5)}
            elif (m := re.match(r"saved (\S+) (\d+)", line)) and start and done:
                out[Path(m.group(1)).name] = {**start, **done, "bytes": int(m.group(2)), "log": log.name}
    return out


def served():
    dst, have, facts = OUT / "clips" / "served", {r["name"] for r in rows()}, lane_facts()
    dst.mkdir(parents=True, exist_ok=True)
    for rel, scene, mode in SERVED:
        src, name = CHAT / rel, "served-" + Path(rel).stem
        if name in have or not src.exists():
            continue
        clip = dst / f"{name}.mp4"
        shutil.copyfile(src, clip)
        f = facts.get(src.name, {})
        st = src.stat()
        add_row({"name": name, "scene": scene, "source": "front door (chat agent's render, as served)", "mode": mode, "clip": str(clip), "from": str(src),
                 "seed": f.get("seed"), "box": f.get("box"), "job": f.get("video"), "render_s": f.get("render_s"), "served_mode_id": f.get("mode_id"),
                 "served_steps": f.get("steps"), "lane_log": f.get("log"),
                 "rendered": datetime.fromtimestamp(st.st_mtime, timezone.utc).astimezone(PST).strftime("%Y-%m-%d %H:%M PST"),
                 "release": "serving's own tree (not ours to read out of the clip)", "clip_sha256": hashlib.sha256(clip.read_bytes()).hexdigest()[:16],
                 "export": "the served stream as delivered (not re-encoded)"})
        print(f"POST1143 served {name}", flush=True)


def sulphur3():
    have = {r["name"] for r in rows()}
    for line in S3.read_text().splitlines() if S3.exists() else []:
        r = json.loads(line)
        m = NAME.match(r.get("name") or "")
        if not m or r["name"] in have or not Path(r.get("clip") or "").exists():
            continue
        if (m.group(2), int(m.group(6))) not in (("alley", 6), ("ex4s", 44)) or r.get("forwards") != 49 or r.get("seconds") != 10:
            continue
        add_row({**r, "scene": m.group(2), "source": "task 1140", "box": "blx04", "release": r.get("commit") or r.get("release"),
                 "rendered": r.get("rendered") or datetime.fromtimestamp(Path(r["clip"]).stat().st_mtime, timezone.utc).astimezone(PST).strftime("%Y-%m-%d %H:%M PST")})
        print(f"POST1143 s3 {r['name']}", flush=True)


def windows(scene):
    p = OUT / "windows.json"
    return (json.loads(p.read_text()) if p.exists() else {}).get("ex4" if scene.startswith("ex4") else scene)


def frames_of(clip):
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(clip)], capture_output=True, text=True)
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    raw = run([FF, "-v", "error", "-i", str(clip), "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout  # the frames as stored
    fs = w * h * 3 // 2
    n = len(raw) // fs
    buf = np.frombuffer(raw, np.uint8)[: n * fs].reshape(n, fs)
    return w, h, buf


def measure_clip(row):
    clip = Path(row["clip"])
    w, h, buf = frames_of(clip)
    n = len(buf)
    Y = buf[:, : w * h].reshape(n, h, w).astype(np.float32)
    U, V = buf[:, w * h : w * h * 5 // 4].astype(np.float32).mean(1), buf[:, w * h * 5 // 4 :].astype(np.float32).mean(1)
    d = Y[25:] - Y[24:-1]
    d = np.abs(d - d.mean((1, 2), keepdims=True))  # the chat agent's method.py: the frame's own mean step removed
    sx, sy = w / 1344.0, h / 768.0
    out = {"frames": n, "size": [w, h], "static": {}, "whole_frame": round(float(d.mean()), 3),
           "chroma": {str(i): [round(float(U[i]), 1), round(float(V[i]), 1)] for i in (24, 120) if i < n},
           "luma_mean": {str(i): round(float(Y[i].mean()), 1) for i in (0, 24, 120, n - 1) if i < n}}
    for label, (x0, y0, s) in (windows(row["scene"]) or {}).items():
        a, b, q = int(x0 * sx), int(y0 * sy), int(s * sx)
        out["static"][label] = round(float(d[:, b : b + q, a : a + q].mean()), 3)
    return out


def diff_video(clip, dst):
    vf = "format=gbrp,tblend=all_mode=difference,lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)',format=yuv420p"
    tmp = dst.with_name("." + dst.name)
    run([FF, "-v", "error", "-y", "-i", str(clip), "-an", "-vf", vf, *EXPORT.split(), "-threads", "4", str(tmp)])
    os.replace(tmp, dst)


def measure():
    (OUT / "diff").mkdir(parents=True, exist_ok=True)
    p = OUT / "measures.json"
    got = json.loads(p.read_text()) if p.exists() else {}
    for row in rows():
        name, dst = row["name"], OUT / "diff" / f"diff-{row['name']}.mp4"
        try:
            if not dst.exists():
                diff_video(Path(row["clip"]), dst)
            want = sorted((windows(row["scene"]) or {}).keys())
            if name not in got or sorted(got[name]["static"].keys()) != want:
                got[name] = measure_clip(row)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(got, indent=1))
                os.replace(tmp, p)
            print(f"POST1143 measured {name}: {json.dumps(got[name]['static'])}", flush=True)
        except Exception as e:
            print(f"POST1143 FAILED measure {name}: {type(e).__name__}: {e}", flush=True)


def switches(row):
    """One line of the speed defaults of a clip, every part from its job's records."""
    if row.get("source") not in JOBS:
        return f"as served: mode {row.get('served_mode_id')} (steps {row.get('served_steps')}), no switch of ours; box {row.get('box')}, {row.get('job')}"
    ap, load, arm = row.get("applied") or {}, row.get("load_env") or {}, row.get("arm_env") or {}
    sw, swfrom = row.get("load_switches") or {}, ""
    if row.get("source") == "task 1140":  # its record's load_env lists only T1140_LOAD_KEYS: the whole list is the variant's export line
        sh = Path(__file__).resolve().parent.parent / "t1140" / "run1140.sh"
        m = re.search(r"^%s\) export (.*?)^\s*T1140_LOAD_KEYS=" % re.escape(row.get("variant") or "-"), sh.read_text() if sh.exists() else "", re.S | re.M)
        sw = dict(x.split("=", 1) for x in m.group(1).replace("\\\n", " ").split()) if m else load
        swfrom = f" (variant {row.get('variant')} of tt-project/t1140/run1140.sh; its record lists {len(load)} of them)" if m else " (its record's load_env)"
    reused = next((re.search(r"reused (\d+) of (\d+)", x) for x in row.get("step_cache_log") or [] if "reused" in x), None)
    cache = "off (MINIMAX_H3_STEP_CACHE=0)" if row.get("step_cache_env") == "0" else (
        f"default {row.get('step_cache_default')}" + (f", reused {reused.group(1)} of {reused.group(2)} steps" if reused else ", no step reused")
        if row.get("step_cache_default") else "no default for this job (off)")
    fid = ", ".join(f"{k} {v}" for k, v in sorted(ap.items()) if k != "error") or (
        "not read by that task" if row.get("source") == "task 1140" else "not read")
    return (f"Sol-Attn {'off (H3_SOL_ATTN=0)' if arm.get('H3_SOL_ATTN') == '0' else 'tree default'}: schedule {row.get('sol_schedule')}, ran {(row.get('pattern_ran') or '')[:6]}..; "
            f"low-res first steps {row.get('lowres_forwards')}{' (MINIMAX_H3_LOWRES_STEPS=0)' if arm.get('MINIMAX_H3_LOWRES_STEPS') == '0' else ''}; step cache {cache}; "
            f"first block: {fid}; ring attention matmul LoFi for this job: {row.get('ring_matmul_lofi')}; "
            f"load switches: {', '.join(f'{k}={v}' for k, v in sorted(sw.items()) if 'FIDELITY' in k or 'AGMM' in k or 'ADALN_PRECOMPUTE' in k or 'STEP_CACHE' in k) or 'none'}{swfrom}; "
            f"shift {row.get('video_shift')}/{row.get('audio_shift')}, {row.get('num_inference_steps')} steps ({row.get('forwards')} forwards)")


TITLE = {"v1nm025": "Mystic full (v1nm025)", "v1n": "ErosMax full (v1n)", "h3": "base H3 full", "s3": "Sulphur 3 (task 1140's render)"}
ARM = {"a": "tree defaults", "n": "tree defaults, step cache off", "d": "speed defaults disabled", "dg": "disabled but the matmul mode (balanced)",
       "dq": "disabled but to_qkv LoFi", "df": "disabled but FF-up LoFi", "dx": "disabled but ring attention LoFi",
       "og": "defaults on but the matmul mode (accurate)", "oq": "defaults on but to_qkv HiFi2", "of": "defaults on but FF-up HiFi2",
       "ox": "defaults on but ring attention HiFi2"}


def title(row):
    if row.get("source") not in JOBS:
        return f"{row.get('mode')} as served (front door)"
    m = NAME.match(row["name"])
    return f"{TITLE.get(m.group(1), m.group(1))}, {ARM.get(row.get('mode'), row.get('mode'))}, {m.group(3)} s"


def crops():
    """Crops named in crops.json ({clip name: {label: [x, y, w, h]}}) at frames 120 and 216, x3 with no smoothing."""
    p = OUT / "crops.json"
    boxes = json.loads(p.read_text()) if p.exists() else {}
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    clips = {r["name"]: r["clip"] for r in rows()}
    for name, per in boxes.items():
        for label, (x, y, w, h) in per.items():
            for n in (120, 216):
                dst = OUT / "crops" / f"{name}-{label}-f{n}-{x}-{y}-{w}-{h}.png"
                if name in clips and not dst.exists():
                    run(["ffmpeg", "-v", "error", "-y", "-i", clips[name], "-vf",
                         f"select=eq(n\\,{n}),crop={w}:{h}:{x}:{y},scale=iw*3:ih*3:flags=neighbor", "-frames:v", "1", str(dst)])
                    print(f"POST1143 crop {dst}", flush=True)


def method():
    """The chat agent's method.py on the start-frame clips (sharpness and luma fit against the start picture)."""
    mine = [r["clip"] for r in rows() if r["scene"] == "ex4s"]
    if mine:
        run([sys.executable, "-I", "/home/smarton/chat-run/method.py", "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg",
             str(OUT / "method-ex4s.json"), *mine])
        print(f"POST1143 method {OUT / 'method-ex4s.json'}", flush=True)


def page():
    (OUT / "pages").mkdir(parents=True, exist_ok=True)
    p = OUT / "measures.json"
    got = json.loads(p.read_text()) if p.exists() else {}
    out = ["<!doctype html><meta charset=utf-8><title>Full steps as the quality baseline (task 1143)</title>",
           "<style>body{font:14px sans-serif;background:#111;color:#ddd;margin:16px}video{width:640px;display:block;margin:2px 0}"
           ".c{display:inline-block;vertical-align:top;width:650px;margin:0 10px 24px 0}small{color:#aaa}h2{margin-top:28px}</style>",
           "<h1>Full steps as the quality baseline</h1>",
           "<p>Each clip has its difference video directly below it: each frame minus the one before, absolute value per colour channel, x8. "
           f"Our clips: lossless frames encoded with <code>{html.escape(EXPORT)}</code>, 24 fps, no sharpen. Front-door clips: the served stream as delivered. "
           "The difference videos are all made the same way from those files.</p>"]
    for scene, head in (("alley", "Alley, text only, seed 6, 10 s, 1344x768"), ("ex4s", "Hedgehog start frame (case ex4), seed 44, 10 s, 1344x768"),
                        ("ex4", "Case ex4 text only")):
        mine = [r for r in rows() if r["scene"] == scene]
        if not mine:
            continue
        out.append(f"<h2>{head}</h2>")
        for r in mine:
            m, clip = got.get(r["name"], {}), Path(r["clip"])
            noise = (r.get("noise_sha256") or [{}])[0].get("video") if r.get("source") in JOBS else "not ours to read"
            out.append(
                f"<div class=c><b>{html.escape(title(r))}</b><br><small>{html.escape(r['name'])}</small>"
                f"<video controls loop muted preload=metadata src='{os.path.relpath(clip, OUT / 'pages')}'></video>"
                f"<video controls loop muted preload=metadata src='../diff/diff-{r['name']}.mp4'></video>"
                f"<small>rendered {r.get('rendered')} on {r.get('box')}, job {r.get('job')}, release {str(r.get('release'))[:12]}; "
                f"device time {r.get('render_s')} s; start noise {noise}<br>"
                f"change per frame, static windows: {html.escape(json.dumps(m.get('static', {})))}; mean U/V at frames 24, 120: {html.escape(json.dumps(m.get('chroma', {})))}<br>"
                f"{html.escape(switches(r))}</small>"
                + "".join(f"<br><small>{html.escape(c.name)}</small><br><img src='../crops/{c.name}' style='max-width:640px'>"
                          for c in sorted((OUT / "crops").glob(f"{r['name']}-*.png"))) + "</div>")
    w = OUT / "windows.json"
    out.append(f"<p><small>Static windows (x, y, size at 1344x768): {html.escape(w.read_text() if w.exists() else 'none yet')}</small></p>")
    tmp = OUT / "pages" / ".index.html"
    tmp.write_text("\n".join(out))
    os.replace(tmp, OUT / "pages" / "index.html")
    print(f"POST1143 page {OUT / 'pages' / 'index.html'}", flush=True)


BY_CODE = ("Its speed defaults, by our tree's code and not from a job record: matmul mode balanced, to_qkv, FF-up and ring attention "
           "matmuls LoFi (on for every ComfyUI-layout file at any length); no Sol-Attn, low-res steps or step cache at 10 s.")


def pair_text(mine, front, by, got):
    """One of our clips beside the front-door clip of the same seed: paths, crops, what was seen, each clip's speed defaults."""
    r, f = by[mine], by[front]
    same = {k: (a, b) for k, a, b in (("seed", r.get("seed"), f.get("seed")), ("size", got.get(mine, {}).get("size"), got.get(front, {}).get("size")),
                                      ("frames", got.get(mine, {}).get("frames"), got.get(front, {}).get("frames")))}
    differ = {k: v for k, v in same.items() if v[0] is None or v[0] != v[1]}
    noise = (r.get("noise_sha256") or [{}])[0].get("video", "")[:16]
    out = [f"{title(r)} beside the front-door clip, {r['scene']}, seed {r.get('seed')} (ours first):",
           r["clip"], f["from"] if f.get("from") else f["clip"],
           f"Difference videos (x8): {OUT / 'diff'}/diff-{mine}.mp4 and diff-{front}.mp4. Crops x3 at frames 120 and 216: {OUT / 'crops'}/{mine}-*.png and {front}-*.png. Page: {OUT / 'pages' / 'index.html'}"]
    if os.environ.get("POST1143_SEEN"):
        out.append("What I see: " + os.environ["POST1143_SEEN"])
    if differ:
        out.append("NOT the same start: " + ", ".join(f"{k} {v[0]} against {v[1]}" for k, v in differ.items()) + ".")
    else:
        size = same["size"][0]
        out.append(f"Seed {same['seed'][0]}, {size[0]}x{size[1]} and {same['frames'][0]} frames in both: the same start noise if serving passes the seed on unchanged (task #1123's check; ours {noise}).")
    out.append(f"Ours: blx04 job {r.get('job')}, device time {r.get('render_s')} s, rendered {r.get('rendered')}, release {(r.get('release') or r.get('commit') or '')[:12]}. {switches(r)}")
    out.append(f"Front door: mode {f.get('served_mode_id')}, rendered {f.get('rendered')} on {f.get('box')} ({f.get('job')}), {f.get('render_s')} s, serving's own release, the stream as delivered. "
               + (BY_CODE if "10eros" in (f.get("served_mode_id") or "") else "Its speed defaults are serving's: not read."))
    return out


def text(names):
    """The notify text for the named clips: paths first, then each clip's switches from its job's records."""
    by = {r["name"]: r for r in rows()}
    got = json.loads((OUT / "measures.json").read_text()) if (OUT / "measures.json").exists() else {}
    mine, front = [n for n in names if by[n].get("source") in JOBS], [n for n in names if by[n].get("source") not in JOBS]
    if len(names) == 2 and len(mine) == 1 and len(front) == 1:
        print("\n".join(pair_text(mine[0], front[0], by, got)))
        return
    out = [f"Full-steps clips ({', '.join(names)}), colour clip then its difference video (x8):"]
    for n in names:
        out.append(f"{title(by[n])}: {by[n]['clip']} | {OUT / 'diff' / ('diff-' + n + '.mp4')}")
    out.append(f"Page with each difference video below its clip: {OUT / 'pages' / 'index.html'}")
    for n in names:
        r = by[n]
        if r.get("source") in JOBS:
            out.append(f"{n}: blx04 job {r.get('job')}, device time {r.get('render_s')} s, start noise {(r.get('noise_sha256') or [{}])[0].get('video', '')[:16]}. {switches(r)}")
        else:
            out.append(f"{n}: {switches(r)}, {r.get('render_s')} s")
    out.append("Readings follow once I have looked at the clips and their difference videos.")
    print("\n".join(out))


def pair(a, b):
    """First pass on two clips of one start noise: PSNR and PCC of the luma over frames 24.., and at frames 24, 120, 216."""
    by = {r["name"]: r for r in rows()}
    wa, ha, A = frames_of(Path(by[a]["clip"]))
    wb, hb, B = frames_of(Path(by[b]["clip"]))
    n = min(len(A), len(B))
    assert (wa, ha) == (wb, hb), f"sizes differ: {wa}x{ha} against {wb}x{hb}"
    Ya, Yb = (x[:n, : wa * ha].astype(np.float32) for x in (A, B))
    psnr = lambda x, y: round(float(10 * np.log10(255.0**2 / max(float(((x - y) ** 2).mean()), 1e-9))), 2)
    pcc = lambda x, y: round(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 4)
    out = {"a": a, "b": b, "frames": n, "psnr_from_24": psnr(Ya[24:], Yb[24:]),
           "at": {str(i): {"psnr": psnr(Ya[i], Yb[i]), "pcc": pcc(Ya[i], Yb[i])} for i in (0, 24, 120, 216) if i < n}}
    p = OUT / "pairs.jsonl"
    with open(p, "a") as f:
        f.write(json.dumps(out) + "\n")
    print(f"POST1143 pair {json.dumps(out)}", flush=True)


def table():
    """TABLE.txt: arm x scene, every number and switch from measures.json and the job records; what was seen from seen.json."""
    got = json.loads((OUT / "measures.json").read_text()) if (OUT / "measures.json").exists() else {}
    seen = json.loads((OUT / "seen.json").read_text()) if (OUT / "seen.json").exists() else {}
    out = ["Full steps as the quality baseline (task 1143). Change per frame on the fixed windows is in grey levels (frame minus",
           "previous, the frame's own mean step removed, frames 24 on). On the alley the camera pushes in, so its windows are",
           "not still: they are no stillness measure there. 'Seen' is what frames 24/120/216, the difference video and the crops show.", ""]
    for scene, head in (("alley", "Alley, text only, seed 6, 10 s, 1344x768"), ("ex4s", "Hedgehog start frame (case ex4), seed 44, 10 s, 1344x768")):
        out.append(head)
        for r in rows():
            if r["scene"] != scene or r.get("seconds") not in (10, None):
                continue
            m = got.get(r["name"], {})
            out += [f"  {title(r)}  [{r['name']}]", f"    clip: {r['clip']}",
                    f"    change per frame: {json.dumps(m.get('static', {}))}; device seconds: {r.get('render_s')}; rendered {r.get('rendered')} on {r.get('box')}, job {r.get('job')}",
                    f"    defaults: {switches(r)}", f"    seen: {seen.get(r['name'], 'not looked at yet')}", ""]
    six = [r for r in rows() if r.get("seconds") == 6]
    if six:
        out.append("6 s step-cache pairs")
        for r in six:
            m = got.get(r["name"], {})
            out += [f"  {title(r)}  [{r['name']}]", f"    clip: {r['clip']}", f"    change per frame: {json.dumps(m.get('static', {}))}; device seconds: {r.get('render_s')}",
                    f"    defaults: {switches(r)}", f"    seen: {seen.get(r['name'], 'not looked at yet')}", ""]
    tmp = OUT / ".TABLE.txt"
    tmp.write_text("\n".join(out))
    os.replace(tmp, OUT / "TABLE.txt")
    print(f"POST1143 table {OUT / 'TABLE.txt'}", flush=True)


if __name__ == "__main__":
    import fcntl

    arg = sys.argv[1]
    if arg == "--text":
        text(sys.argv[2:])
        sys.exit(0)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = open(OUT / ".post.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # the chain's export and the early notify's never run at once
    if arg == "--served":
        served()
    elif arg == "--s3":
        sulphur3()
        measure()
        page()
    elif arg == "--measure":
        measure()
    elif arg == "--page":
        page()
    elif arg == "--crops":
        crops()
        page()
    elif arg == "--method":
        method()
    elif arg == "--pair":
        pair(sys.argv[2], sys.argv[3])
    elif arg == "--table":
        table()
    else:
        export_label(arg)
        measure()
        crops()
        page()
