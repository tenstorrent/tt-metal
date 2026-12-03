#!/usr/bin/env python3
"""Task 1183: post steps for ErosMax full (v1n) at 20 and 30 steps on the hedgehog start frame.

Run from an empty folder, CPU only, through fasth3-cpu:
  (cd /home/smarton/fasth3/data/t1183/tmp && fasth3-cpu python_env/bin/python -I post1183.py STAGE [STAGE...])
Stages, in order:
  refs     copy task 1143's two clips (C50 ErosMax full 50 steps, E base H3 full) beside ours; their hashes are checked
  export   each kept arm: crc of the lossless frames against the job record, x264 veryfast crf 17 (no sharpen), the
           lossless frames and record copied to lossless/, one notify per new clip
  proof    the checks RULE.txt asks of each arm, from the job record, the load record and the broker's job log
  measure  method.py, dark.py and first.py (the chat agent's tools, read only) on the four clips, and the sharpness
           shares of RULE.txt (whole frame and windows W1 to W3), checked against method.py's whole-frame numbers
  diff     the difference video (x8) of each clip, same encode
  crops    RULE.txt's crops (4x nearest) and smaller sheets to read
  tcrops   RULE.txt's temporal crops (4x nearest, 8 consecutive frames) and smaller sheets to read
  table    TABLE.txt
  page     index.html (each difference video directly below its colour video)
Nothing here judges: the verdict is read from the crops and written by hand into BYEYE.txt and CONCLUSION.txt."""
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import wave
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PST = timezone(timedelta(hours=-8), "PST")
ROOT = Path("/home/smarton/fasth3/tt-metal")
DATA = Path("/home/smarton/fasth3/data/t1183")
SRC = DATA / "out/v1n.d"
OUT = Path("/home/smarton/fasth3/private/erosmax-full-ref/steps-20-30")
REF = Path("/home/smarton/fasth3/private/full-steps/clips")
PIC = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
TOOLS = Path("/home/smarton/chat-run")
PY = str(ROOT / "python_env/bin/python")
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
W, H, FPS = 1344, 768, 24
EXPORT = "-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
V1N = "/home/sulphur/models/v1/v1n.safetensors"
V1N_SHA = "df4ddb87d1a361f31120bfb7533671245380722c9bf2663ebcdcb19af3b4d1d4"
TREE = "4e1ea29b1714b0c15ccbcf8f19fb4981a3c03b08"
ARMS = {
    "S20": {"name": "v1n-ex4s-10-f19-d-s44", "steps": 20, "what": "ErosMax full (v1n), 20 steps (19 forwards)"},
    "S30": {"name": "v1n-ex4s-10-f29-d-s44", "steps": 30, "what": "ErosMax full (v1n), 30 steps (29 forwards)"},
    "C50": {"name": "v1n-ex4s-10-f49-d-s44", "steps": 50, "what": "ErosMax full (v1n), 50 steps (49 forwards), task 1143's clip",
            "record": "/home/smarton/fasth3/data/t1143/out/v1n.d/v1n-ex4s-10-f49-d-s44.json",
            "log": "/var/log/tt-device-broker/2026-12-02_125758_159.log"},
    "E": {"name": "h3-ex4s-10-f49-d-s44", "steps": 50, "what": "base H3 full, 50 steps (49 forwards), task 1143's clip: the yardstick",
          "record": "/home/smarton/fasth3/data/t1143/out/h3.d/h3-ex4s-10-f49-d-s44.json",
          "log": "/var/log/tt-device-broker/2026-12-02_180359_231.log"},
}
OURS = ("S20", "S30")
WINDOWS = {"W1": ("store sign text", 252, 48, 480, 216), "W2": ("hedgehog face/spines", 168, 312, 312, 312),
           "W3": ("rabbit and price sign", 888, 108, 456, 360)}
FRAMES = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 120)
RULE_FRAMES = (0, 8, 16, 24)
TCROPS = {"T1": ("hedgehog face", 196, 340), "T2": ("sign text of the static window", 1088, 268)}
TSTARTS = (24, 120)
FOUR = {"MINIMAX_H3_AGMM_MODE": "accurate", "MINIMAX_H3_FF_UP_MM_FIDELITY": "HiFi2", "MINIMAX_H3_QKV_MM_FIDELITY": "HiFi2",
        "MINIMAX_H3_SDPA_MM_FIDELITY": "HiFi2"}


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def now():
    return datetime.now(PST).strftime("%Y-%m-%d %H:%M PST")


def pst(ts):
    return datetime.fromtimestamp(ts, timezone.utc).astimezone(PST).strftime("%Y-%m-%d %H:%M PST")


def clip_of(arm):
    return OUT / "clips" / f"{ARMS[arm]['name']}.mp4"


def have():
    return [a for a in ARMS if clip_of(a).exists()]


def record(arm):
    p = OUT / "lossless" / f"{ARMS[arm]['name']}.json" if arm in OURS else Path(ARMS[arm]["record"])
    if not p.exists() and arm in OURS:
        p = SRC / f"{ARMS[arm]['name']}.json"
    if p.exists():
        return json.loads(p.read_text())
    for line in (REF / "index.jsonl").read_text().splitlines():  # task 1143's index row holds the same fields
        r = json.loads(line)
        if r.get("name") == ARMS[arm]["name"]:
            return r
    raise SystemExit(f"no record for {arm}")


def job_log(arm):
    if arm not in OURS:
        return Path(ARMS[arm]["log"])
    logs = sorted(Path("/var/log/tt-device-broker").glob(f"2026-12-0[3-5]_*_{record(arm)['job']}.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def log_lines(arm):
    """The run script's own key=value lines at the head of the broker's job log."""
    p, got = job_log(arm), {}
    if p is None or not p.exists():
        return got
    for line in p.read_text(errors="replace").splitlines()[:80]:
        m = re.match(r"\[[0-9:]+\] \[stdout\] (LABEL|SHA|left|job|cache|plan|opt|adapter|load_switches)=(.*)$", line)
        if m and m.group(1) not in got:
            got[m.group(1)] = m.group(2).strip()
    got["log"] = str(p)
    return got


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- refs, export

def refs():
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    index = {json.loads(l)["name"]: json.loads(l) for l in (REF / "index.jsonl").read_text().splitlines() if l.strip()}
    for arm in ("C50", "E"):
        name = ARMS[arm]["name"]
        dst = clip_of(arm)
        if not dst.exists():
            run(["cp", "--reflink=auto", REF / f"{name}.mp4", dst.with_name("." + dst.name)])
            os.replace(dst.with_name("." + dst.name), dst)
        got, want = sha_file(dst)[:16], index[name]["clip_sha256"]
        assert got == want, f"{arm}: the copy's sha256 {got} is not the index's {want}"
        print(f"{arm}: {dst} (sha256 {got}, as in task 1143's index; rendered {index[name]['rendered']}, job {index[name]['job']})")


def export():
    for d in ("clips", "lossless"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    (DATA / "sent").mkdir(exist_ok=True)
    for arm in OURS:
        name = ARMS[arm]["name"]
        rj, raw, npy = SRC / f"{name}.json", SRC / f"{name}.yuv", SRC / f"{name}.aud.npy"
        clip = clip_of(arm)
        if not rj.exists():
            print(f"{arm}: no record yet ({rj})")
            continue
        rec = json.loads(rj.read_text())
        if not clip.exists():
            n = int(rec["raw"]["shape"][0])
            assert rec["raw"]["shape"] == [n, H * 3 // 2, W] and rec["raw"]["dtype"] == "uint8", rec["raw"]
            assert raw.stat().st_size == n * H * 3 // 2 * W, raw.stat().st_size
            assert crc_file(raw) == rec["crc32"], "the lossless frames do not match the job's crc32"
            x = np.load(npy, allow_pickle=False).astype(np.float32)
            x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
            pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
            wav = DATA / "tmp" / f"{name}.wav"
            with wave.open(str(wav), "wb") as f:
                f.setnchannels(pcm.shape[1])
                f.setsampwidth(2)
                f.setframerate(int(rec["sampling_rate"]))
                f.writeframes(pcm.tobytes())
            tmp = clip.with_name("." + clip.name)
            run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", FPS, "-i", raw, "-i", wav,
                 "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT.split(), "-threads", "4", "-f", "mp4", tmp])
            probe = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                         "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", tmp], capture_output=True, text=True).stdout.strip()
            assert probe == f"{W},{H},{FPS}/1,{n}", probe
            os.replace(tmp, clip)
            wav.unlink()
            for src in (raw, npy, rj):  # the frames stay with the result
                dst = OUT / "lossless" / src.name
                run(["cp", "--reflink=auto", src, dst.with_name("." + dst.name)])
                os.replace(dst.with_name("." + dst.name), dst)
            assert crc_file(OUT / "lossless" / raw.name) == rec["crc32"]
            row = {"arm": arm, **{k: rec.get(k) for k in ("name", "job", "forwards", "num_inference_steps", "seed", "size", "frames", "render_s",
                                                         "pattern_ran", "noise_sha256", "weights", "crc32", "latent_sha256")},
                   "clip": str(clip), "clip_sha256": sha_file(clip)[:16], "rendered": pst(rj.stat().st_mtime), "box": "blx04", "release": TREE,
                   "export": EXPORT + ", 24 fps, AAC 192k stereo", "exported": now()}
            with open(OUT / "clips" / "index.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{arm}: exported {clip} ({n} frames, crc32 {rec['crc32']} checked)")
        sent = DATA / "sent" / name
        if not sent.exists():
            sent.write_text(now() + "\n")
            text = (f"{ARMS[arm]['what']} on the hedgehog start frame, seed 44, 10 s 1344x768: {clip} (blx04 job {rec['job']}, rendered "
                    f"{pst(rj.stat().st_mtime)}, device time {rec['render_s']} s, ltx-rt {TREE[:12]}; Euler, shifts 12/3, full attention, "
                    f"the four matmul switches off, step cache off; x264 veryfast crf 17, no sharpen). Not yet measured or read: the table "
                    f"beside the 50-step clip and base H3 full, and the verdict by the rule written first, follow from task #1183.")
            r = subprocess.run(["ttp", "notify", "--severity", "low", text], capture_output=True, text=True)
            print(f"{arm}: notify rc {r.returncode} {r.stdout.strip()[-200:]} {r.stderr.strip()[-200:]}")
            line = f"task #1183 clip: {ARMS[arm]['what']}, blx04 job {rec['job']}, device time {rec['render_s']} s: {clip} (not yet measured or read)"
            for cmd in (["ttp", "note", line], ["ttp", "progress", "report", "result", "--key", f"t1183-{arm}", line]):
                r = subprocess.run(cmd, capture_output=True, text=True)
                print(f"{arm}: {' '.join(cmd[:3])} rc {r.returncode} {r.stderr.strip()[-200:]}")


# ---------------------------------------------------------------- proof

def shifted(n, shift):
    s = np.linspace(1.0, 0.0, n)
    return shift * s / (1.0 + (shift - 1.0) * s)


def proof():
    res = {}
    c50, e = record("C50"), record("E")
    guide_src = DATA / f"tree-{TREE[:12]}" / "models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py"
    guide = [l.strip() for l in guide_src.read_text().splitlines()[:40] if "no guider" in l]
    for arm in OURS:
        name = ARMS[arm]["name"]
        if not (SRC / f"{name}.json").exists() and not (OUT / "lossless" / f"{name}.json").exists():
            res[arm] = {"missing": "no job record"}
            continue
        r, steps = record(arm), ARMS[arm]["steps"]
        lg = log_lines(arm)
        loads = [json.loads(l) for l in (SRC / "setup.jsonl").read_text().splitlines() if l.strip()] if (SRC / "setup.jsonl").exists() else []
        loads = [l for l in loads if l.get("kind") == "load" and str(l.get("job", r["job"])) == str(r["job"])] or [l for l in loads if l.get("kind") == "load"]
        load = loads[-1] if loads else {}
        applied = load.get("applied") or {}
        sw = dict(kv.split("=", 1) for kv in lg.get("load_switches", "").split() if "=" in kv)
        vs, aus = np.asarray(r["video_sigmas"], dtype=np.float64), np.asarray(r["audio_sigmas"], dtype=np.float64)
        dv = float(np.abs(vs - shifted(steps, 12.0)).max()) if len(vs) == steps else None
        da = float(np.abs(aus - shifted(steps, 3.0)).max()) if len(aus) == steps else None
        checks = [
            ("model file v1n", r.get("weights") == V1N_SHA and load.get("transformer_file") == V1N,
             f"record weights sha256 {str(r.get('weights'))[:16]}, load record transformer_file {load.get('transformer_file')}"),
            ("start noise of task 1143's hedgehog clips", r.get("noise_sha256") == c50.get("noise_sha256") == e.get("noise_sha256"),
             f"{r.get('noise_sha256')}; C50 {c50.get('noise_sha256')}; E {e.get('noise_sha256')}"),
            (f"{steps - 1} forwards asked and run, every one dense",
             r.get("forwards") == steps - 1 and r.get("num_inference_steps") == steps and len(r.get("step_s") or []) == steps - 1
             and r.get("pattern_ran") == "d" * (steps - 1),
             f"asked {r.get('forwards')} (num_inference_steps {r.get('num_inference_steps')}), timed {len(r.get('step_s') or [])}, pattern {r.get('pattern_ran')}"),
            ("the sigma list is shift 12 (video) and 3 (audio) on linspace(1, 0, steps)", dv is not None and da is not None and dv < 1e-5 and da < 1e-5,
             f"{len(vs)} video values, largest difference {dv}; {len(aus)} audio values, largest difference {da}; shifts in the record "
             f"{r.get('video_shift')}/{r.get('audio_shift')}; video list {[round(float(v), 5) for v in vs]}"),
            ("no guidance", bool(guide) and len(r.get("step_s") or []) == steps - 1,
             f"one forward a step ({len(r.get('step_s') or [])} timed for {steps} steps); the tree's pipeline has no guider: \"{guide[0] if guide else '?'}\""),
            ("the load_switches line: the four switches off, step cache off",
             all(sw.get(k) == v for k, v in FOUR.items()) and sw.get("MINIMAX_H3_STEP_CACHE") == "0" and lg.get("SHA") == TREE,
             f"job log {lg.get('log')}: SHA={lg.get('SHA')} plan={lg.get('plan')} opt={lg.get('opt')} adapter='{lg.get('adapter')}' load_switches={lg.get('load_switches')}"),
            ("the four as applied at load", str(applied.get("agmm_pins")) == "False" and all("HiFi2" in str(applied.get(k)) for k in ("ff1_fidelity", "qkv_fidelity", "sdpa_fidelity")),
             f"load record applied {json.dumps(applied)}"),
            ("step cache off in the record", r.get("step_cache_env") == "0" and not r.get("step_cache_log"),
             f"step_cache_env {r.get('step_cache_env')!r}, step_cache_log {r.get('step_cache_log')}"),
            ("no low-res step, full attention", r.get("lowres_forwards") == 0 and (r.get("arm_env") or {}).get("MINIMAX_H3_LOWRES_STEPS") == "0"
             and (r.get("arm_env") or {}).get("H3_SOL_ATTN") == "0" and str(r.get("sol_schedule")) == "None" and not r.get("attention_log"),
             f"lowres_forwards {r.get('lowres_forwards')}, arm_env {json.dumps(r.get('arm_env'))}, sol_schedule {r.get('sol_schedule')}, attention_log {r.get('attention_log')}"),
            ("no driver warning", r.get("warnings") == [], f"warnings {r.get('warnings')}"),
            ("size, length and seed of task 1143's hedgehog clips", r.get("size") == c50.get("size") and r.get("frames") == c50.get("frames")
             and r.get("seed") == c50.get("seed") and r.get("prompt_sha256") == c50.get("prompt_sha256"),
             f"{r.get('size')}, {r.get('frames')} frames, seed {r.get('seed')}, prompt sha256 {r.get('prompt_sha256')}"),
        ]
        res[arm] = {"job": r.get("job"), "render_s": r.get("render_s"), "sections_s": r.get("sections_s"), "load_s": load.get("load_s"),
                    "all": all(ok for _, ok, _ in checks), "checks": [{"check": c, "ok": bool(ok), "evidence": ev} for c, ok, ev in checks]}
        for c, ok, ev in checks:
            print(f"{arm} {'ok  ' if ok else 'FAIL'} {c}: {ev}")
    (OUT / "proof.json").write_text(json.dumps(res, indent=1))
    if any(not v.get("all") for v in res.values()):
        print("proof: NOT all pass")


# ---------------------------------------------------------------- measure

def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def pic_rgb():
    return np.asarray(cover(Image.open(PIC).convert("RGB"), W, H), dtype=np.uint8)


def pic_luma():
    rgb = pic_rgb().astype(np.float32)
    return 16 + (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 219 / 255  # the exports are tv range


def yframes(clip, want):
    want, out, size, i = sorted(set(want)), {}, W * H * 3 // 2, 0
    p = subprocess.Popen([FF, "-v", "error", "-i", str(clip), "-frames:v", str(want[-1] + 1), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
    while i <= want[-1]:
        b = p.stdout.read(size)
        if len(b) < size:
            break
        if i in want:
            out[i] = np.frombuffer(b, np.uint8, W * H).reshape(H, W).astype(np.float32)
        i += 1
    p.stdout.close()
    p.wait()
    assert sorted(out) == want, (clip, sorted(out))
    return out


def tool(script, args, save):
    r = subprocess.run([PY, "-I", str(TOOLS / script), *[str(a) for a in args]], capture_output=True, text=True, cwd=str(DATA / "tmp"))
    (OUT / "measure" / save).write_text(r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr.strip() else ""))
    print(f"{script}: rc {r.returncode}, {len(r.stdout.splitlines())} lines -> measure/{save}")
    assert r.returncode == 0, r.stderr[-2000:]


def measure():
    (OUT / "measure").mkdir(parents=True, exist_ok=True)
    arms = have()
    clips = [clip_of(a) for a in arms]
    for c in clips:
        rng = run([FP, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_range", "-of", "csv=p=0", c], capture_output=True, text=True).stdout.strip()
        assert rng == "tv", (c, rng)
    tool("method.py", [PIC, OUT / "measure/method.json", *clips], "method.txt")
    tool("dark.py", [PIC, *clips], "dark.txt")
    tool("first.py", clips, "first.txt")
    method = {m["clip"]: m for m in json.loads((OUT / "measure/method.json").read_text())}
    yp = pic_luma()
    base = {"whole": lap(yp), **{k: lap(yp[y:y + h, x:x + w]) for k, (_, x, y, w, h) in WINDOWS.items()}}
    shares, worst = {}, 0.0
    for a, c in zip(arms, clips):
        ys = yframes(c, FRAMES)
        shares[a] = {"whole": {f: round(lap(ys[f]) / base["whole"], 4) for f in FRAMES},
                     **{k: {f: round(lap(ys[f][y:y + h, x:x + w]) / base[k], 4) for f in FRAMES} for k, (_, x, y, w, h) in WINDOWS.items()}}
        for f in FRAMES:
            worst = max(worst, abs(shares[a]["whole"][f] - float(method[c.name]["sharp"][str(f)])))
    out = {"arms": arms, "frames": FRAMES, "windows": WINDOWS, "picture_laplacian_variance": base, "shares": shares,
           "largest_difference_from_method_py_whole_frame": round(worst, 4), "measured": now()}
    (OUT / "measure/shares.json").write_text(json.dumps(out, indent=1))
    print(f"shares: {arms}; largest difference from method.py's whole-frame numbers {worst:.4f}")
    assert worst <= 0.002, "own whole-frame shares differ from method.py's"


# ---------------------------------------------------------------- difference videos, crops

def diff():
    (OUT / "diff").mkdir(parents=True, exist_ok=True)
    vf = "format=gbrp,tblend=all_mode=difference,lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)',format=yuv420p"
    for a in have():
        dst = OUT / "diff" / f"diff-{ARMS[a]['name']}.mp4"
        if dst.exists() and dst.stat().st_mtime >= clip_of(a).stat().st_mtime:
            continue
        tmp = dst.with_name("." + dst.name)
        run([FF, "-v", "error", "-y", "-i", clip_of(a), "-an", "-vf", vf, *EXPORT.split(), "-threads", "4", "-f", "mp4", tmp])
        os.replace(tmp, dst)
        print(f"{a}: {dst}")


def rgbframes(clip, frames):
    frames = sorted(set(frames))
    sel = "+".join(f"eq(n\\,{f})" for f in frames)
    raw = run([FF, "-v", "error", "-i", clip, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(len(frames), H, W, 3)
    return dict(zip(frames, a))


def up(a, k):
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1) if k > 1 else a


FONT = {}


def bar(text, width, size=18):
    font = FONT.setdefault(size, ImageFont.load_default(size))
    img = Image.new("RGB", (width, size + 10), (24, 24, 24))
    ImageDraw.Draw(img).text((6, 3), text, fill=(240, 240, 240), font=font)
    return np.asarray(img)


def panel(a, label, size=18):
    return np.concatenate([bar(label, a.shape[1], size), a], axis=0)


def grid(panels, cols):
    rows = []
    for i in range(0, len(panels), cols):
        row = panels[i:i + cols]
        hh = max(p.shape[0] for p in row)
        row = [np.pad(p, ((0, hh - p.shape[0]), (0, 0), (0, 0))) for p in row]
        rows.append(np.concatenate(row, axis=1))
    ww = max(r.shape[1] for r in rows)
    return np.concatenate([np.pad(r, ((0, 0), (0, ww - r.shape[1]), (0, 0))) for r in rows], axis=0)


def short(arm):
    return {"S20": "S20 ErosMax full 20 steps", "S30": "S30 ErosMax full 30 steps", "C50": "C50 ErosMax full 50 steps", "E": "E base H3 full"}[arm]


def crops():
    for d in ("crops", "read"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    arms, pic = have(), pic_rgb()
    fr = {a: rgbframes(clip_of(a), (8, 24)) for a in arms}
    for k, (what, x, y, w, h) in WINDOWS.items():
        if k == "W3":
            continue
        for f in (8, 24):
            src = [(short(a) + f", frame {f}", fr[a][f][y:y + h, x:x + w]) for a in arms] + [("the start picture", pic[y:y + h, x:x + w])]
            Image.fromarray(grid([panel(up(c, 4), f"{k} {what}: {t} (4x)", 28) for t, c in src], len(src))).save(OUT / "crops" / f"{k}-f{f}.png")
            Image.fromarray(grid([panel(c, t, 14) for t, c in src], 1 if w > 400 else len(src))).save(OUT / "read" / f"{k}-f{f}-native.png")
            tiles = [(i * 160, 0, 160, h) for i in range(3)] if k == "W1" else [(i % 2 * 156, i // 2 * 156, 156, 156) for i in range(4)]
            for n, (tx, ty, tw, th) in enumerate(tiles):
                Image.fromarray(grid([panel(up(c[ty:ty + th, tx:tx + tw], 3), t, 14) for t, c in src], 3)).save(OUT / "read" / f"{k}-f{f}-zoom{n}.png")
            print(f"crops {k} frame {f}: {[t for t, _ in src]}")


def tcrops():
    for d in ("tcrop", "read"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    arms = have()
    want = [f for s in TSTARTS for f in range(s, s + 8)]
    fr = {a: rgbframes(clip_of(a), want) for a in arms}
    for k, (what, x, y) in TCROPS.items():
        for s in TSTARTS:
            full, native, change, zoom = [], [], [], []
            for a in arms:
                c = [fr[a][f][y:y + 256, x:x + 256] for f in range(s, s + 8)]
                d8 = [np.clip(np.abs(c[i + 1].astype(np.int16) - c[i].astype(np.int16)) * 8, 0, 255).astype(np.uint8) for i in range(7)]
                full.append(panel(np.concatenate([up(v, 4) for v in c], axis=1), f"{k} {what}: {short(a)}, frames {s} to {s + 7} (4x)", 28))
                full.append(panel(np.concatenate([up(v, 4) for v in d8], axis=1), f"{k}: {short(a)}, change to the next frame, x8", 28))
                native.append(panel(np.concatenate(c[:6], axis=1), f"{k} {short(a)}, frames {s} to {s + 5}", 14))
                change.append(panel(np.concatenate(d8[:6], axis=1), f"{k} {short(a)}, change to the next frame x8, from frame {s}", 14))
                zoom.append(panel(np.concatenate([up(c[i][64:192, 64:192], 4) for i in (0, 4)], axis=1), f"{k} {short(a)}, middle 128 px, frames {s} and {s + 4}", 14))
            Image.fromarray(grid(full, 1)).save(OUT / "tcrop" / f"{k}-f{s}.jpg", quality=92)
            Image.fromarray(grid(native, 1)).save(OUT / "read" / f"{k}-f{s}-native.jpg", quality=95)
            Image.fromarray(grid(change, 1)).save(OUT / "read" / f"{k}-f{s}-change.jpg", quality=95)
            Image.fromarray(grid(zoom, 2)).save(OUT / "read" / f"{k}-f{s}-zoom.jpg", quality=95)
            print(f"tcrops {k} from frame {s}: {arms}")


# ---------------------------------------------------------------- table, page

def clip_line(arm):
    r, lg = record(arm), log_lines(arm)
    if arm in OURS:
        p = OUT / "lossless" / f"{ARMS[arm]['name']}.json"
        rendered = pst((p if p.exists() else SRC / p.name).stat().st_mtime)
    else:  # task 1143's index row carries the render time
        rows = [json.loads(l) for l in (REF / "index.jsonl").read_text().splitlines() if l.strip()]
        rendered = [x["rendered"] for x in rows if x.get("name") == ARMS[arm]["name"]][-1]
    return (f"{arm}: {ARMS[arm]['what']}; code our tree, ltx-rt {str(lg.get('SHA'))[:12]}; attention full, pattern {'d' * 6}... ({r.get('forwards')} forwards), "
            f"schedule {r.get('sol_schedule')}; load switches: {lg.get('load_switches')}; step cache env {r.get('step_cache_env')!r}; low-res forwards "
            f"{r.get('lowres_forwards')}; rendered {rendered} on blx04, job {r.get('job')}; device time {r.get('render_s')} s (from the job record; "
            f"denoising {(r.get('sections_s') or {}).get('denoising')} s)")


def numbers():
    sh = json.loads((OUT / "measure/shares.json").read_text())
    method = {m["clip"]: m for m in json.loads((OUT / "measure/method.json").read_text())}
    return sh, {a: method[clip_of(a).name] for a in sh["arms"]}


def table():
    sh, me = numbers()
    arms, S = sh["arms"], sh["shares"]
    proofs = json.loads((OUT / "proof.json").read_text()) if (OUT / "proof.json").exists() else {}
    L = ["Task 1183: ErosMax full (v1n) at 20 and 30 steps on the hedgehog start frame, beside its 50-step clip and base H3 full",
         "start frame ex4 (hedgehog), seed 44, 1344x768, 243 frames (10 s), the start noise of task 1143's hedgehog clips, Euler, shifts 12/3,",
         "no guidance, full attention, the four matmul switches off, step cache off, no low-res step; all measured on the served-recipe export",
         "(x264 veryfast crf 17, no sharpen) by the same code in the same run",
         f"rule: {OUT}/RULE.txt (written before any clip of this task existed)", "",
         "sharpness as a share of the start picture's own (variance of the Laplacian; 1.00 = as sharp as the picture)",
         " " * 28 + "".join(f"{a:>8}" for a in arms)]
    for k in ("whole", "W1", "W2", "W3"):
        name = "whole frame" if k == "whole" else f"{k} {WINDOWS[k][0]}"
        for f in FRAMES:
            mark = "  rule frame" if f in RULE_FRAMES and k in ("whole", "W1") else ""
            L.append(f"{name[:22]:<22} f{f:<4}" + "".join(f"{S[a][k][str(f)]:>8.2f}" for a in arms) + mark)
    L += ["", "the rule's number lines (line c, the crops, is read by eye and stands in CONCLUSION.txt)"]
    for a in [x for x in arms if x in OURS]:
        for line, k in (("a", "whole"), ("b", "W1")):
            d = {f: S[a][k][str(f)] - S["E"][k][str(f)] for f in RULE_FRAMES}
            L.append(f"  {a} line {line} ({'whole frame' if k == 'whole' else 'inside W1'}: S_{a}(f) >= S_E(f) - 0.15 at frames 0, 8, 16, 24): "
                     + ", ".join(f"f{f} {v:+.2f}" for f, v in d.items()) + f": {'holds' if all(v >= -0.15 for v in d.values()) else 'does not hold'}"
                     + (f" (fails at frames 8 and 24: the SOFT line's number part)" if line == "a" and d[8] < -0.15 and d[24] < -0.15 else ""))
        d = {f: S[a]["whole"][str(f)] - S["C50"]["whole"][str(f)] for f in RULE_FRAMES}
        L.append(f"  {a} against C50 (reported, not a rule line), whole frame: " + ", ".join(f"f{f} {v:+.2f}" for f, v in d.items()))
    L += ["", "named apart (never changing the verdict)",
          "static regions, change per frame in grey levels (method.py: frames 24..end, the frame's mean step removed):"]
    for a in arms:
        m = me[a]
        rel = "" if a == "E" else f"; against E's: sign text x{m['static_text'] / me['E']['static_text']:.2f}, leaves x{m['static_leaves'] / me['E']['static_leaves']:.2f}" + \
            (" (over 1.5 times E's)" if max(m["static_text"] / me["E"]["static_text"], m["static_leaves"] / me["E"]["static_leaves"]) > 1.5 else "")
        L.append(f"  {a}: sign text (1150,300,192) {m['static_text']:.3f}, leaves (0,270,192) {m['static_leaves']:.3f}, all still pixels {m['static_still']:.3f}, "
                 f"still share {m['still_share']:.2f}{rel}")
    L.append("luma fit Y = a*Ypic + b on still pixels (method.py), and the mean level against the picture's:")
    for a in arms:
        lu = me[a]["luma"]
        far = [f for f in (8, 24, 120) if a != "E" and (abs(lu[str(f)]["a"] - me["E"]["luma"][str(f)]["a"]) > 0.05 or abs(lu[str(f)]["b"] - me["E"]["luma"][str(f)]["b"]) > 5)]
        L.append(f"  {a}: " + "; ".join(f"f{f} a {lu[str(f)]['a']:.3f} b {lu[str(f)]['b']:+.1f} (mean {lu[str(f)]['mean']:+.1f})" for f in (0, 8, 24, 120))
                 + ("" if a == "E" else (f": more than 0.05 or 5 levels from E's at frames {far}" if far else ": within 0.05 and 5 levels of E's at frames 8, 24, 120")))
    L.append("sharpness at frame 120, whole frame: " + ", ".join(f"{a} {S[a]['whole']['120']:.2f}" for a in arms))
    L += ["", "the clips"] + [clip_line(a) for a in arms]
    for a in OURS:
        p = proofs.get(a)
        if not p or "checks" not in p:
            L += ["", f"{a} validity: no record"]
            continue
        L += ["", f"{a} validity: {'all pass' if p['all'] else 'NOT all pass'} (job {p['job']})"]
        L += [f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['evidence']}" for c in p["checks"]]
    L += ["", "tools: /home/smarton/chat-run/method.py, dark.py, first.py (their full output: measure/method.json, measure/dark.txt, measure/first.txt);",
          f"own window shares: measure/shares.json (largest difference from method.py's whole-frame numbers {sh['largest_difference_from_method_py_whole_frame']})",
          "first pass (PSNR, PCC): none, by the rule", "",
          "missing: " + (", ".join(a for a in ARMS if a not in arms) or "nothing")]
    (OUT / "TABLE.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def page():
    arms = have()
    esc = html.escape
    txt = lambda n: esc((OUT / n).read_text()) if (OUT / n).exists() else f"({n} is not written yet)"
    cells = []
    for a in arms:
        name = ARMS[a]["name"]
        cells.append(f"<td><b>{esc(short(a))}</b><br><video src='clips/{name}.mp4' controls loop muted width='660'></video><br>"
                     f"<video src='diff/diff-{name}.mp4' controls loop muted width='660'></video><br>"
                     f"<small>above: the clip; below: its difference video (each frame minus the one before, x8), same encode<br>{esc(clip_line(a))}</small></td>")
    rows = "".join("<tr>" + "".join(cells[i:i + 2]) + "</tr>" for i in range(0, len(cells), 2))
    imgs = "".join(f"<h3>{esc(p.name)}</h3><a href='crops/{p.name}'><img src='crops/{p.name}' style='max-width:100%'></a>" for p in sorted((OUT / "crops").glob("*.png")))
    timgs = "".join(f"<h3>{esc(p.name)}</h3><a href='tcrop/{p.name}'><img src='tcrop/{p.name}' style='max-width:100%'></a>" for p in sorted((OUT / "tcrop").glob("*.jpg")))
    body = f"""<!doctype html><meta charset='utf-8'><title>ErosMax full at 20 and 30 steps (task 1183)</title>
<style>body{{font-family:sans-serif;background:#111;color:#ddd;margin:16px}}pre{{white-space:pre-wrap;background:#1b1b1b;padding:8px}}td{{vertical-align:top;padding:6px}}a{{color:#8cf}}</style>
<h1>ErosMax full (v1n) at 20 and 30 steps on the hedgehog start frame</h1>
<p>Task 1183, page made {now()}. Box blx04, our tree at ltx-rt {TREE[:12]} for the two new arms. The stills and crops were read by an AI; no person
watched the motion. One seed, one scene.</p>
<h2>Conclusion</h2><pre>{txt('CONCLUSION.txt')}</pre>
<h2>What the stills and crops show (read by an AI)</h2><pre>{txt('BYEYE.txt')}</pre>
<h2>Clips, each with its difference video directly below</h2><table>{rows}</table>
<h2>Table</h2><pre>{txt('TABLE.txt')}</pre>
<h2>Crops (4x nearest; windows W1 store sign text and W2 hedgehog face/spines at frames 8 and 24)</h2>{imgs}
<h2>Temporal crops (4x nearest, 8 consecutive frames, and the change to the next frame x8)</h2>{timgs}
<h2>The rule, written first</h2><pre>{txt('RULE.txt')}</pre>
"""
    (OUT / "index.html").write_text(body)
    print(f"page: {OUT}/index.html ({arms})")


STAGES = {"refs": refs, "export": export, "proof": proof, "measure": measure, "diff": diff, "crops": crops, "tcrops": tcrops, "table": table, "page": page}

if __name__ == "__main__":
    todo = sys.argv[1:] or list(STAGES)
    assert all(s in STAGES for s in todo), f"stages: {list(STAGES)}"
    assert shutil.which("ttp") or "export" not in todo, "ttp is not on PATH: the notify of a new clip would be lost"
    for s in todo:
        print(f"== {s} ({now()})")
        STAGES[s]()
