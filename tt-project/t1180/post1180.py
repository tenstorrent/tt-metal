"""post1180.py: task #1180's exports, proof, stills, measure, crops and page (CPU only; run as
tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I post1180.py <stage>).

  export     the kept clips of the pair job (lossless frames, crc-checked) -> clips/<name>.mp4 (x264 veryfast crf 17, no
             sharpening) and clips/<name>.diff.mp4 (its difference video, the same encode); the frames are removed once
             the export is checked
  proof      proof.json: each arm's forward pattern, switches, start-noise hashes and forward seconds, from the job's
             records and its broker log
  grid       stills/s<seed>-<arm>-f<frame>-grid.png: colour stills at RULE.txt's five frames with its windows drawn
  measure    measure.json: first.py's "static" number per window and arm, and RULE.txt's numbers per seed (needs
             static-windows.json, written from arm B's grid stills before this stage is run)
  eye        difference stills, change maps, temporal crops and colour stills side by side
  firstpass  firstpass.json: PSNR, PCC and audio cosine between the arms, and the audio of each clip alone
  page       index.html

The rule is /home/smarton/fasth3/private/v1t-ref-sol/RULE.txt (written before any clip existed). Nothing here opens a
device or writes outside /home/smarton/fasth3/private/v1t-ref-sol and /home/smarton/fasth3/data/t1180.
"""
import html
import json
import os
import re
import statistics
import subprocess
import sys
import wave
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = Path("/home/smarton/fasth3/data/t1180")
SMOKE = os.environ.get("POST1180_SMOKE")  # a scratch folder of made-up clips, to try the stages before the job is over
OUT = Path(SMOKE) / "page" if SMOKE else Path("/home/smarton/fasth3/private/v1t-ref-sol")
SRC = Path(SMOKE) / "out-pair" if SMOKE else DATA / "out-pair"
TMP = Path(SMOKE) / "tmp" if SMOKE else DATA / "tmp"
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
W, H = 1344, 768
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params", X264]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DIFF = "format=gbrp,tblend=all_mode=difference,lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)',tpad=start=1"
SEEDS, ARMS = (42, 44), ("a", "b")
WANT = {"a": "ddds", "b": "dddd"}
STILLS = (24, 78, 132, 186, 240)
DSTILLS = (48, 120, 200)
STARTS = (48, 120, 200)
WINDOWS = {f"G({c},{r})": (192 * c, 192 * r, 192) for r in range(4) for c in range(7)}
WINDOWS.update({"first.py text": (1150, 300, 192), "first.py leaves": (0, 270, 192)})


def name(arm, seed):
    return f"v1t-ex2-f4-{arm}-s{seed}"


def clip(arm, seed):
    return OUT / "clips" / f"{name(arm, seed)}.mp4"


def run(cmd, **kw):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, **kw)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} rc {p.returncode}: {p.stderr[-600:]!r}")
    return p


def put(path, obj):
    tmp = path.with_name("." + path.name)
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)
    print(f"POST1180 wrote {path}", flush=True)


def export():
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    for marker in sorted(SRC.glob("v1t-*.json")):
        rec = json.loads(marker.read_text())
        n0 = marker.stem
        dst, tmp, dd = OUT / "clips" / f"{n0}.mp4", OUT / "clips" / f".{n0}.tmp.mp4", OUT / "clips" / f"{n0}.diff.mp4"
        raw, npy, wav = SRC / f"{n0}.yuv", SRC / f"{n0}.aud.npy", OUT / "clips" / f"{n0}.wav"
        if not dst.exists():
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
            over = float((np.abs(x) >= 1.0).mean())
            with wave.open(str(wav), "wb") as f:
                f.setnchannels(x.shape[1])
                f.setsampwidth(2)
                f.setframerate(int(rec["sampling_rate"]))
                f.writeframes((np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
            put(OUT / "clips" / f"{n0}.json", {**rec, "float_samples_at_or_over_full_scale": over})
            run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", raw, "-i", wav,
                 "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT, "-threads", "4", tmp])
            got = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                       "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", tmp], text=True).stdout.strip()
            assert got.startswith(f"{W},{H},24/1,{n}"), got
            os.replace(tmp, dst)
            raw.unlink()
            print(f"POST1180 exported {dst} ({n} frames, crc32 {rec['crc32']})", flush=True)
        if not dd.exists():
            tmp = OUT / "clips" / f".{n0}.tmp.diff.mp4"
            run([FF, "-v", "error", "-y", "-threads", "4", "-i", dst, "-vf", f"{DIFF},format=yuv420p", "-an", *EXPORT, "-f", "mp4", tmp])
            os.replace(tmp, dd)
            print(f"POST1180 wrote {dd}", flush=True)


def proof():
    """Each arm from the job's own records and log lines; nothing typed in by hand."""
    logs = sorted(SRC.glob("run.log"))
    text = logs[0].read_text(errors="replace") if logs else ""
    lines = [ln for ln in text.splitlines() if re.search(r"T1180 (load_switches|load |kept|check|job over)|load_switches|attention: ", ln)]
    out = {"job_log_lines": [ln[-420:] for ln in lines], "clips": {}, "pairs": {}}
    for seed in SEEDS:
        recs = {}
        for arm in ARMS:
            r = json.loads((OUT / "clips" / f"{name(arm, seed)}.json").read_text())
            # Job 304's driver labelled a clip with no Sol schedule in force "ssss": `_is_sol_dense_step` answers False
            # when Sol is off, and the driver read that as sparse. Such a clip ran the dense ring on every forward: its
            # record says `sol_schedule` None and carries the pipeline's own line "attention: dense ring".
            # The pipeline prints its "attention:" line only when the attention in force changes, so the one in force
            # for a clip is the last such line of the job log above the clip's "kept" line.
            above = text.split(f"T1180 kept {name(arm, seed)}:")[0]
            r["attention_in_force"] = re.findall(r"attention: [^\n]*", above)[-1]
            if r.get("sol_schedule") == "None":
                assert r["attention_in_force"] == "attention: dense ring", r["attention_in_force"]
                r = {**r, "driver_label": r["pattern_ran"], "pattern_ran": "d" * int(r["forwards"])}
            else:
                assert r["attention_in_force"].startswith("attention: Sol-Attn"), r["attention_in_force"]
            recs[arm] = r
            out["clips"][name(arm, seed)] = {k: r.get(k) for k in (
                "arm", "arm_env", "load_switches", "requested_sol", "sol_schedule", "pattern_ran", "driver_label", "attention_in_force", "dense_calls", "log",
                "noise_sha256",
                "step_s", "render_s", "crc32", "audio_sha256", "luma_mean", "luma_std", "sampling_rate", "fps")}
        why = [f"arm {arm}: pattern {recs[arm].get('pattern_ran')}, wanted {WANT[arm]}" for arm in ARMS if recs[arm].get("pattern_ran") != WANT[arm]]
        same = bool(recs["a"].get("noise_sha256")) and recs["a"]["noise_sha256"] == recs["b"]["noise_sha256"]
        if not same:
            why.append(f"start noise differs: a {recs['a'].get('noise_sha256')}, b {recs['b'].get('noise_sha256')}")
        out["pairs"][f"s{seed}"] = {"counts": not why, "why": why, "same_noise": same, "noise_sha256": recs["a"].get("noise_sha256")}
    put(OUT / "proof.json", out)
    for k, v in out["pairs"].items():
        print(f"POST1180 pair {k}: counts {v['counts']} {v['why']} noise {v['noise_sha256']}")
    for k, v in out["clips"].items():
        print(f"POST1180 {k}: pattern {v['pattern_ran']} ({v['attention_in_force']}), arm env {v['arm_env']}, steps {v['step_s']}, requested {v['requested_sol']}")


def font(size):
    return ImageFont.truetype(FONT, size)


def bar(text, width, size=26, height=None):
    height = height or size + 16
    im = Image.new("RGB", (width, height), (24, 24, 24))
    ImageDraw.Draw(im).text((10, 6), text, fill=(235, 235, 235), font=font(size))
    return im


def stack(rows):
    w, h = max(r.width for r in rows), sum(r.height for r in rows)
    im = Image.new("RGB", (w, h), (0, 0, 0))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    return im


def side(tiles):
    w, h = sum(t.width for t in tiles), max(t.height for t in tiles)
    im = Image.new("RGB", (w, h), (0, 0, 0))
    x = 0
    for t in tiles:
        im.paste(t, (x, 0))
        x += t.width
    return im


def save(im, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("." + dst.name)
    im.save(tmp, format="PNG")
    os.replace(tmp, dst)
    print(f"POST1180 wrote {dst} {im.size}", flush=True)


def rgb(path, frames):
    """The frames asked for as RGB arrays, decoded from the export."""
    frames = sorted(set(frames))
    sel = "+".join(f"eq(n\\,{n})" for n in frames)
    raw = run([FF, "-v", "error", "-threads", "4", "-i", path, "-vf", f"select={sel}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
    a = np.frombuffer(raw, np.uint8)
    assert len(a) == len(frames) * W * H * 3, f"{path}: {len(a) // (W * H * 3)} of {len(frames)} frames"
    return dict(zip(frames, a.reshape(len(frames), H, W, 3)))


def grey(path):
    """Every frame as first.py reads it: ffmpeg's gray."""
    raw = run([FF, "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def draw_grid(frame, static=None):
    im = Image.fromarray(frame).copy()
    d = ImageDraw.Draw(im)
    for k, (x, y, s) in WINDOWS.items():
        g = k.startswith("G(")
        col = (255, 255, 0) if g else (0, 255, 255)
        if static is not None and k in static:
            col = (0, 255, 0)
        d.rectangle((x, y, min(x + s, W) - 1, min(y + s, H) - 1), outline=col, width=1 if g else 2)
        d.text((x + 4, y + (4 if g else s - 22)), k.replace("G", "") if g else k, fill=col, font=font(16))
    return im


def grid():
    for seed in SEEDS:
        for arm in ARMS:
            fr = rgb(clip(arm, seed), STILLS)
            for n in STILLS:
                save(stack([bar(f"seed {seed}, arm {arm.upper()} ({WANT[arm]}), frame {n}; yellow: RULE.txt's grid windows, cyan: first.py's two", W, 20),
                            draw_grid(fr[n])]), OUT / "stills" / f"s{seed}-{arm}-f{n}-grid.png")


def window_curves(y):
    """first.py's static measure per window: per-frame mean |d - mean(d)| over frames 24..last, and its mean."""
    out = {}
    for k, (x0, y0, s) in WINDOWS.items():
        win = y[24:, y0 : y0 + s, x0 : x0 + s].astype(np.float32)
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        out[k] = np.abs(d).mean((1, 2))
    return out


def first_py(paths):
    """first.py's own two numbers for each clip (read only, run with -I)."""
    p = run([sys.executable, "-I", "/home/smarton/chat-run/first.py", *paths], text=True)
    out = {}
    for line, path in zip(p.stdout.strip().splitlines(), paths):
        m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", line)
        out[Path(path).stem] = {"text": float(m.group(1)), "leaves": float(m.group(2)), "line": line}
    return out


def measure():
    static = json.loads((OUT / "static-windows.json").read_text())
    fp = first_py([str(clip(a, s)) for s in SEEDS for a in ARMS])
    out = {"first_py": fp, "seeds": {}}
    for seed in SEEDS:
        cur = {arm: window_curves(grey(clip(arm, seed))) for arm in ARMS}
        for arm in ARMS:  # my copy of the formula must give first.py's own numbers
            for k, f in (("first.py text", "text"), ("first.py leaves", "leaves")):
                mine, theirs = float(cur[arm][k].mean()), fp[name(arm, seed)][f]
                assert abs(mine - theirs) < 0.006, (seed, arm, k, mine, theirs)
        np.savez(TMP / f"curves-s{seed}.npz", **{f"{arm}|{k}": v for arm in ARMS for k, v in cur[arm].items()})
        rows = {}
        for k in WINDOWS:
            a, b = float(cur["a"][k].mean()), float(cur["b"][k].mean())
            rows[k] = {"A": round(a, 4), "B": round(b, 4), "r": round(a / b, 4) if b > 0 else None, "A-B": round(a - b, 4)}
        listed = [k for k in static[f"s{seed}"]["static"] if k in WINDOWS]
        moving = [k for k in listed if rows[k]["B"] > 1.5]
        use = [k for k in listed if k not in moving]
        rs = sorted(rows[k]["r"] for k in use)
        med = statistics.median(rs) if rs else None
        big = [k for k in use if rows[k]["r"] >= 1.30 and rows[k]["A-B"] >= 0.05]
        if len(use) < 4:
            numbers = "undecided"
        elif med >= 1.20 or len(big) >= 2:
            numbers = "Sol adds flicker"
        elif med <= 1.10 and not big:
            numbers = "no added flicker"
        else:
            numbers = "undecided"
        top = max(use, key=lambda k: rows[k]["r"]) if use else None
        mid = min(use, key=lambda k: (abs(rows[k]["r"] - med), k)) if use else None
        da = np.mean([cur["a"][k] for k in use], 0) - np.mean([cur["b"][k] for k in use], 0) if use else np.zeros(1)
        worst = [int(i) + 25 for i in np.argsort(-da)[:3]]  # curve index i is frame 25 + i minus frame 24 + i
        out["seeds"][f"s{seed}"] = {
            "windows": rows, "static_listed": listed, "dropped_as_moving_B_over_1.5": moving, "static_used": use, "median_r": None if med is None else round(med, 4),
            "windows_r>=1.30_and_A-B>=0.05": big, "numbers": numbers, "largest_r_window": top, "median_r_window": mid,
            "frames_A_furthest_above_B": worst, "curve_A_minus_B_at_those": [round(float(da[n - 25]), 4) for n in worst],
            "mean_A_static": round(float(np.mean([rows[k]["A"] for k in use])), 4) if use else None,
            "mean_B_static": round(float(np.mean([rows[k]["B"] for k in use])), 4) if use else None}
        print(f"POST1180 s{seed}: {numbers}; median r {med}, static {len(use)} of {len(listed)} listed, big {big}, top {top}, mid {mid}, frames {worst}")
    put(OUT / "measure.json", out)


def dstill(fr, n):
    return np.clip(np.abs(fr[n].astype(np.int16) - fr[n - 1].astype(np.int16)) * 8, 0, 255).astype(np.uint8)


def region(k):
    x, y, s = WINDOWS[k]
    cx, cy = x + s // 2, y + s // 2
    return min(max(cx - 128, 0), W - 256), min(max(cy - 128, 0), H - 256)


def eye():
    m = json.loads((OUT / "measure.json").read_text())["seeds"]
    static = json.loads((OUT / "static-windows.json").read_text())
    for seed in SEEDS:
        ms = m[f"s{seed}"]
        use = set(ms["static_used"])
        dfr = sorted(set(DSTILLS) | set(ms["frames_A_furthest_above_B"]))
        tfr = sorted({n + i for n in STARTS for i in range(-1, 8)})
        need = sorted(set(STILLS) | set(dfr) | {n - 1 for n in dfr} | set(tfr))
        fr = {arm: rgb(clip(arm, seed), need) for arm in ARMS}
        for n in STILLS:  # colour stills side by side, the windows drawn (green: the static windows used)
            save(stack([bar(f"seed {seed}, frame {n}: arm A (ddds, tree default) left, arm B (dddd, H3_SOL_ATTN=0) right; green: static windows", 2 * W, 22),
                        side([draw_grid(fr[arm][n], use) for arm in ARMS])]), OUT / "stills" / f"s{seed}-ab-f{n}.png")
        for n in dfr:  # difference stills, arm A beside arm B's same frame
            save(stack([bar(f"seed {seed}: |frame {n} - frame {n - 1}| x8 per colour channel: arm A (ddds) left, arm B (dddd) right", 2 * W, 22),
                        side([Image.fromarray(dstill(fr[arm], n)) for arm in ARMS])]), OUT / "diff-stills" / f"s{seed}-ab-d{n}.png")
        maps = {}
        for arm in ARMS:  # per-pixel change maps over frames 24..last
            y = grey(clip(arm, seed))[24:]
            acc, mx = np.zeros((H, W), np.float64), np.zeros((H, W), np.float32)
            for i in range(1, len(y)):
                d = np.abs(y[i].astype(np.float32) - y[i - 1].astype(np.float32))
                acc += d
                mx = np.maximum(mx, d)
            maps[arm] = (acc / (len(y) - 1), mx)
        g = lambda a, k: Image.fromarray(np.clip(a * k, 0, 255).astype(np.uint8)).convert("RGB")
        save(stack([bar(f"seed {seed}: mean over frames 24..242 of |frame n - frame n-1| (grey levels x48): arm A left, arm B right", 2 * W, 22),
                    side([g(maps[arm][0], 48) for arm in ARMS])]), OUT / "maps" / f"s{seed}-mean.png")
        save(stack([bar(f"seed {seed}: max over frames 24..242 of |frame n - frame n-1| (grey levels x4): arm A left, arm B right", 2 * W, 22),
                    side([g(maps[arm][1], 4) for arm in ARMS])]), OUT / "maps" / f"s{seed}-max.png")
        dm = (maps["a"][0] - maps["b"][0]) * 96
        sign = np.zeros((H, W, 3), np.uint8)
        sign[..., 0] = np.clip(dm, 0, 255)
        sign[..., 2] = np.clip(-dm, 0, 255)
        save(stack([bar(f"seed {seed}: mean change of arm A minus arm B (x96): red where A changes more, blue where B does; green: static windows", W, 20),
                    draw_grid(sign, use)]), OUT / "maps" / f"s{seed}-a-minus-b.png")
        np.savez_compressed(TMP / f"maps-s{seed}.npz", a_mean=maps["a"][0], b_mean=maps["b"][0], a_max=maps["a"][1], b_max=maps["b"][1])
        for which in ("largest_r_window", "median_r_window"):  # temporal crops
            k = ms[which]
            if not k:
                continue
            x, y0 = region(k)
            tag = "top" if which.startswith("largest") else "mid"
            for n in STARTS:
                rows, read = [], []
                for arm in ARMS:
                    col = [Image.fromarray(fr[arm][n + i][y0 : y0 + 256, x : x + 256]) for i in range(8)]
                    dif = [Image.fromarray(dstill(fr[arm], n + i)[y0 : y0 + 256, x : x + 256]) for i in range(8)]
                    rows.append(side([c.resize((1024, 1024), Image.NEAREST) for c in col]))
                    read.append((arm, col, dif))
                save(stack([bar(f"seed {seed}, frames {n}..{n + 7}, 256 px at ({x},{y0}) around {k} (r {ms['windows'][k]['r']}), 4x: arm A (ddds) above, arm B (dddd) below", 8192, 40),
                            *rows]), OUT / "crops" / f"s{seed}-{tag}-f{n}.png")
                for half in (0, 4):  # the same crops at 2x with their difference rows, in two halves, for the read
                    rr = []
                    for arm, col, dif in read:
                        rr.append(side([c.resize((512, 512), Image.NEAREST) for c in col[half : half + 4]]))
                        rr.append(side([c.resize((512, 512), Image.NEAREST) for c in dif[half : half + 4]]))
                    save(stack([bar(f"s{seed} {k} frames {n + half}..{n + half + 3}, 2x: rows A colour, A |d| x8, B colour, B |d| x8", 2048, 24), *rr]),
                         OUT / "crops" / f"s{seed}-{tag}-f{n}-read{half}.png")
    print(f"POST1180 eye done; static windows file {static.get('written')}")


def pcm(path):
    raw = run([FF, "-v", "error", "-threads", "1", "-i", path, "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-"]).stdout
    return np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16)


def sound(wav, rate):
    """Loudness and true peak (ffmpeg ebur128), samples at full scale, the quiet floor and a speech-band activity proxy."""
    p = subprocess.run([FF, "-v", "info", "-nostats", "-threads", "1", "-i", str(wav), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    tail = p.stderr[p.stderr.rfind("Summary:") :]
    i, pk, lra = re.search(r"I:\s+(-?[\d.]+) LUFS", tail), re.search(r"Peak:\s+(-?[\d.]+|-?inf) dBFS", tail), re.search(r"LRA:\s+(-?[\d.]+) LU", tail)
    with wave.open(str(wav), "rb") as f:
        ch = f.getnchannels()
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, ch).astype(np.float32) / 32768.0
    mono = x.mean(1)
    hop = int(rate * 0.05)
    fr = mono[: len(mono) // hop * hop].reshape(-1, hop)
    rms = 20 * np.log10(np.sqrt((fr**2).mean(1)) + 1e-9)
    spec = np.abs(np.fft.rfft(fr * np.hanning(hop), axis=1)) ** 2
    f = np.fft.rfftfreq(hop, 1 / rate)
    band = spec[:, (f >= 300) & (f <= 3400)].sum(1) / (spec.sum(1) + 1e-20)
    env = np.sqrt((fr**2).mean(1))
    e = np.abs(np.fft.rfft(env - env.mean())) ** 2
    ef = np.fft.rfftfreq(len(env), 0.05)
    return {"lufs": float(i.group(1)) if i else None, "lra_lu": float(lra.group(1)) if lra else None,
            "true_peak_dbfs": float(pk.group(1)) if pk and "inf" not in pk.group(1) else None,
            "full_scale_pct": round(100 * float((np.abs(x) >= 32767 / 32768.0).mean()), 4),
            "rms_dbfs": round(float(20 * np.log10(np.sqrt((mono**2).mean()) + 1e-9)), 2),
            "quiet_floor_dbfs_p10_of_50ms_rms": round(float(np.percentile(rms, 10)), 2),
            "loud_frames_dbfs_p90": round(float(np.percentile(rms, 90)), 2),
            "speech_band_share_300_3400Hz": round(float((band * env).sum() / (env.sum() + 1e-20)), 3),
            "active_50ms_frames_pct_over_-40dBFS": round(100 * float((rms > -40).mean()), 1),
            "envelope_share_2_8Hz": round(float(e[(ef >= 2) & (ef <= 8)].sum() / (e[1:].sum() + 1e-20)), 3),
            "seconds": round(len(mono) / rate, 3), "channels": ch, "rate": rate}


def firstpass():
    out = {}
    for seed in SEEDS:
        ya, yb = grey(clip("a", seed)), grey(clip("b", seed))
        ps, sa, sb, sab, saa, sbb, n = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for i in range(len(ya)):
            a, b = ya[i].astype(np.float64), yb[i].astype(np.float64)
            mse = float(((a - b) ** 2).mean())
            ps.append(99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse))
            sa, sb, sab, saa, sbb, n = sa + a.sum(), sb + b.sum(), sab + (a * b).sum(), saa + (a * a).sum(), sbb + (b * b).sum(), n + a.size
        pcc = (sab / n - sa / n * sb / n) / np.sqrt((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2))
        ra = json.loads((OUT / "clips" / f"{name('a', seed)}.json").read_text())
        wa, wb = (pcm(OUT / "clips" / f"{name(arm, seed)}.wav").astype(np.float64) for arm in ARMS)
        k = min(len(wa), len(wb))
        cos = float((wa[:k] * wb[:k]).sum() / (np.linalg.norm(wa[:k]) * np.linalg.norm(wb[:k]) + 1e-20))
        out[f"s{seed}"] = {
            "psnr_luma_db": {"mean": round(float(np.mean(ps)), 2), "min": round(float(np.min(ps)), 2), "frame_of_min": int(np.argmin(ps)),
                             "at": {str(i): round(ps[i], 2) for i in (0, 8, 24, 120, 240)}},
            "pcc_luma_all_frames": round(float(pcc), 5), "audio_cosine_waveform": round(cos, 4),
            "audio": {arm: sound(OUT / "clips" / f"{name(arm, seed)}.wav", int(ra["sampling_rate"])) for arm in ARMS},
            "audio_same_bytes": json.loads((OUT / "clips" / f"{name('b', seed)}.json").read_text())["audio_sha256"] == ra["audio_sha256"]}
        print(f"POST1180 s{seed}: {json.dumps(out[f's{seed}'])}")
    put(OUT / "firstpass.json", out)


def page():
    pr = json.loads((OUT / "proof.json").read_text())
    ms = json.loads((OUT / "measure.json").read_text()) if (OUT / "measure.json").exists() else None
    fp = json.loads((OUT / "firstpass.json").read_text()) if (OUT / "firstpass.json").exists() else None
    notes = json.loads((OUT / "reads.json").read_text()) if (OUT / "reads.json").exists() else {}
    e = html.escape
    b = ["<!doctype html><meta charset='utf-8'><title>v1t reference jobs at 4 forwards: Sol on the last forward against all dense</title>",
         "<style>body{font:15px sans-serif;margin:24px;background:#111;color:#ddd}video,img{max-width:100%;display:block}"
         "table{border-collapse:collapse}td,th{border:1px solid #444;padding:3px 8px;text-align:right}h2{margin-top:36px}"
         ".p{display:grid;grid-template-columns:1fr 1fr;gap:10px}pre{white-space:pre-wrap}a{color:#8cf}</style>",
         "<h1>ErosMax low-step file (v1t), reference job at 4 forwards: Sol on the last forward (ddds) against all dense (dddd)</h1>",
         f"<p>{e(notes.get('head', ''))}</p>",
         f"<p>Rendered {e(notes.get('rendered', ''))} on blx04 (Blackhole Galaxy, 4x8), tree ltx-rt {e(notes.get('tree', ''))}, broker job {e(str(notes.get('job', '')))}, "
         "one model load, case ex2 (reference pictures, no start picture; a still medium shot), 1344x768, 10 s (243 frames), 4 forwards. "
         "Arm A: no switch set (the tree default). Arm B: H3_SOL_ATTN=0. Same start noise per seed. "
         "Every clip is the x264 veryfast crf 17 export of the lossless frames, no sharpening; each difference video "
         "(|frame n - frame n-1| per colour channel, x8) has the same encode and sits directly below its colour video. "
         "Rule: <a href='RULE.txt'>RULE.txt</a> (written before any clip existed). Stills, difference stills and crops were read by an AI; nobody watched the clips in motion.</p>"]
    if notes.get("verdict"):
        b.append(f"<h2>Verdict</h2><pre>{e(notes['verdict'])}</pre>")
    for seed in SEEDS:
        q = pr["pairs"][f"s{seed}"]
        b.append(f"<h2>Seed {seed}</h2><p>Start noise {e(json.dumps(q['noise_sha256']))}: the same in both arms: {'yes' if q['same_noise'] else 'NO'}.</p><div class='p'>")
        for arm in ARMS:
            c = pr["clips"][name(arm, seed)]
            b.append(f"<div><p>Arm {arm.upper()}: pattern run {e(str(c['pattern_ran']))}, switch {e(json.dumps(c['arm_env']))}, forward seconds {e(str(c['step_s']))}</p>"
                     f"<video controls loop muted src='clips/{name(arm, seed)}.mp4'></video>"
                     f"<p>its difference video (x8)</p><video controls loop muted src='clips/{name(arm, seed)}.diff.mp4'></video></div>")
        b.append("</div>")
        if notes.get(f"s{seed}"):
            b.append(f"<pre>{e(notes[f's{seed}'])}</pre>")
        if ms:
            s = ms["seeds"][f"s{seed}"]
            b.append(f"<p>Numbers by the rule: <b>{e(s['numbers'])}</b>; median r {s['median_r']}, static windows used {len(s['static_used'])} "
                     f"(dropped as moving: {e(str(s['dropped_as_moving_B_over_1.5']))}), windows with r &ge; 1.30 and A-B &ge; 0.05: {e(str(s['windows_r>=1.30_and_A-B>=0.05']))}.</p>")
            b.append("<table><tr><th>window</th><th>A (ddds)</th><th>B (dddd)</th><th>r = A/B</th><th>A-B</th><th>static</th></tr>" + "".join(
                f"<tr><td>{e(k)}</td><td>{v['A']}</td><td>{v['B']}</td><td>{v['r']}</td><td>{v['A-B']}</td><td>{'yes' if k in s['static_used'] else ''}</td></tr>"
                for k, v in s["windows"].items()) + "</table>")
        if fp:
            b.append(f"<p>First pass between the arms (reported, not a verdict): {e(json.dumps(fp[f's{seed}']))}</p>")
        for sub, pat in (("stills", f"s{seed}-ab-f*.png"), ("diff-stills", f"s{seed}-ab-d*.png"), ("maps", f"s{seed}-*.png"), ("crops", f"s{seed}-*-f[0-9]*[0-9].png")):
            for p in sorted((OUT / sub).glob(pat), key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]):
                b.append(f"<p>{e(sub)}/{e(p.name)}</p><a href='{sub}/{p.name}'><img loading='lazy' src='{sub}/{p.name}'></a>")
    b.append(f"<h2>Proof from the job log</h2><pre>{e(chr(10).join(pr['job_log_lines']))}</pre>")
    if notes.get("not_checked"):
        b.append(f"<h2>Not checked</h2><pre>{e(notes['not_checked'])}</pre>")
    tmp = OUT / ".index.html"
    tmp.write_text("\n".join(b))
    os.replace(tmp, OUT / "index.html")
    print(f"POST1180 wrote {OUT / 'index.html'}")


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    for stage in sys.argv[1:]:
        {"export": export, "proof": proof, "grid": grid, "measure": measure, "eye": eye, "firstpass": firstpass, "page": page}[stage]()
