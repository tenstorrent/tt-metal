#!/usr/bin/env python3
"""post1122.py <label>|--look|--export <label>: export, strips, temporal crops and pairs of task #1122 (host CPU, through fasth3-cpu).

Written before any clip of the task existed (RULE.txt in the result folder names what is looked at; this script is it).
<label>: for each <name>.json in /home/smarton/fasth3/data/t1122/out/<label>/ without clips/<name>.mp4 in the result
folder: the lossless frames are checked against the job's crc32, encoded with the one export line (x264 veryfast crf 17,
24 fps, AAC 192k stereo, no sharpen), the strip (0/25/50/75/100%) is cut from the export and the lossless frames are
deleted. Then, as --look alone does, for every clip set (<model>-<case>-<seconds>-f<forwards>-s<seed>) whose arms changed:
  crops/regions.json        the three 256 px windows of the set (still-1, still-2, moving), picked once, by the rule,
                            on the densest arm the set had at that time, and kept for arms that come later
  crops/<set>-<region>.png  one row an arm: the 8 frames from 50% of the clip, the window shown 4x (exact pixels)
  crops/look/<set>-<region>.png  one row an arm: frame 1, frame 2 (2x), |frame 2 - frame 1| x 8, and the per-pixel
                            spread (standard deviation of the luma over the 8 frames) x 8
  crops/look/<set>.json     listed numbers of each arm and window (mean |frame difference|, mean spread, mean
                            |Laplacian| of the luma, 0-255 scale): listed only, no verdict is drawn from them
  pairs/<set>-<x>-vs-<y>.mp4  playable, the denser arm left, labelled, 1280 px wide, the right clip's sound
All of it is cut from the crf 17 exports. Run with `python -I` from another directory than the clips."""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's own folder off the path
import facts1122  # noqa: E402

R = Path("/home/smarton/fasth3/data/t1122/out")
OUT = Path("/home/smarton/fasth3/private/served-vs-dense")
D = Path(__file__).resolve().parent
W, H, FPS = 1344, 768, 24
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264}"
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
NAME = re.compile(r"^([a-z0-9]+)-(ex1|ex4s|ex4|c4)-(6|10)-f(\d+)-([a-z][a-z0-9]*)-s(\d+)$")
RANK = {"a": 0, "b": 5, "c": 6, "cp": 6.5, "d": 7, "dp": 7.2, "d12": 7.5, "e": 8}  # sparse to dense; any other arm (a ladder step) sits between a and b
DESC = {"a": "tree defaults of 9cf21b09f31b", "cp": "c, official prompt format", "dp": "d, official prompt format", "b": "all dense", "c": "all dense, no low-res", "d": "c + main fidelity, no AdaLN precompute", "d12": "d at video shift 12 (not the vendor's setting)", "e": "tt-metal main"}
WIN, GRID, EDGE, NF = 256, 64, 32, 8
KEEP = ("name", "label", "job", "case", "kind", "seconds", "seed", "forwards", "mode", "arm_env", "arm_sinks", "size", "frames", "prompt_sha256", "prompt_format", "prompt_chars", "text_sha256",
        "weights", "pattern_ran", "lowres_forwards", "lowres_latent", "sol_schedule", "sol_asked", "ring_matmul_lofi", "noise_sha256",
        "latent_sha256", "crc32", "audio_sha256", "render_s", "to_denoise_s", "step_s", "sections_s", "warnings", "attention_log", "tree", "speed_defaults", "variant")


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, **kw)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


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


def export_label(label):
    src = R / label
    for marker in sorted(src.glob("*.json"), key=lambda p: p.stat().st_mtime):
        name = marker.stem
        if not NAME.match(name):
            continue
        clip, strip = OUT / "clips" / f"{name}.mp4", OUT / "strips" / f"{name}.jpg"
        rec = json.loads(marker.read_text())
        try:
            scratch = []
            if not clip.exists():
                clip, scratch = export(src, name, rec)
                row = {k: rec.get(k) for k in KEEP}
                row.update(facts1122.facts(row))
                row.update(clip=str(clip), clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest()[:16], export=EXPORT + ", 24 fps, AAC 192k stereo")
                with open(OUT / "clips" / "index.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            if not strip.exists():
                run([sys.executable, "-I", str(D / "strip1122.py"), str(OUT / "strips"), str(clip)], stdout=subprocess.DEVNULL)
            assert clip.exists() and strip.exists(), (clip, strip)
            for f in scratch:
                f.unlink(missing_ok=True)
            print(f"POST1122 {name}: {clip}", flush=True)
        except Exception as e:  # one bad clip does not hold the others; its lossless frames stay
            print(f"POST1122 FAILED {name}: {type(e).__name__}: {e}", flush=True)


def reindex():  # every row's shift, tree, load switches and speed defaults, copied again from the job records (facts1122.py)
    p = OUT / "clips" / "index.jsonl"
    if not p.exists():
        return
    old = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    new = []
    for r in old:
        f = facts1122.facts(r)
        new.append({**r, **{k: v for k, v in f.items() if v is not None or r.get(k) is None}})
    if new != old:
        p.with_name(".index.tmp").write_text("".join(json.dumps(r) + "\n" for r in new))
        os.replace(p.with_name(".index.tmp"), p)
        print(f"REINDEX1122 {sum(a != b for a, b in zip(old, new))} of {len(new)} rows filled from the job records", flush=True)


def index():
    rows, p = {}, OUT / "clips" / "index.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["name"]] = r
    return rows


def sets():
    out = {}
    for clip in sorted((OUT / "clips").glob("*.mp4")):
        m = NAME.match(clip.stem)
        if m:
            model, case, dur, fw, arm, seed = m.groups()
            out.setdefault(f"{model}-{case}-{dur}-f{fw}-s{seed}", {})[arm] = clip
    return {k: dict(sorted(v.items(), key=lambda kv: (RANK.get(kv[0], 2), kv[0]))) for k, v in out.items()}


def window_frames(clip):  # the 8 frames from 50% of the clip, RGB uint8 [8, H, W, 3]
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(clip)],
            capture_output=True, text=True)
    n = int(p.stdout.strip().split(",")[0])
    a = min(int(n * 0.5), n - NF)
    raw = run([FF, "-v", "error", "-i", str(clip), "-vf", f"select='between(n\\,{a}\\,{a + NF - 1})'", "-vsync", "0", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "pipe:1"], capture_output=True).stdout
    x = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(x) == NF, (clip, len(x))
    return x, a


def luma(x):
    return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114


def laplacian(y):
    return np.abs(4 * y[..., 1:-1, 1:-1] - y[..., :-2, 1:-1] - y[..., 2:, 1:-1] - y[..., 1:-1, :-2] - y[..., 1:-1, 2:])


def pick_regions(frames):  # RULE.txt: still-1, still-2 (least-moving half, most textured), moving (most-moving quarter, most textured)
    y = luma(frames.astype(np.float32))
    lap = np.zeros((H, W), np.float32)
    lap[1:-1, 1:-1] = laplacian(y).mean(0)
    small = y.reshape(NF, H // 8, 8, W // 8, 8).mean((2, 4))
    mot = np.kron(np.abs(np.diff(small, axis=0)).mean(0), np.ones((8, 8), np.float32))
    wins = [(x, yy) for yy in range(EDGE, H - EDGE - WIN + 1, GRID) for x in range(EDGE, W - EDGE - WIN + 1, GRID)]
    tex = np.array([lap[yy:yy + WIN, x:x + WIN].mean() for x, yy in wins])
    mov = np.array([mot[yy:yy + WIN, x:x + WIN].mean() for x, yy in wins])
    order = np.argsort(mov, kind="stable")
    still, moving = order[: len(wins) // 2], order[-(len(wins) // 4):]
    by_tex = sorted(still, key=lambda i: -tex[i])
    s1 = by_tex[0]
    s2 = next(i for i in by_tex[1:] if abs(wins[i][0] - wins[s1][0]) >= WIN or abs(wins[i][1] - wins[s1][1]) >= WIN)
    mv = max(moving, key=lambda i: tex[i])
    return {k: {"x": int(wins[i][0]), "y": int(wins[i][1]), "texture": round(float(tex[i]), 3), "motion": round(float(mov[i]), 3)}
            for k, i in (("still-1", s1), ("still-2", s2), ("moving", mv))}


def up(a, k):  # exact pixels
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def gray3(a):
    return np.repeat(np.clip(a, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def sheet(rows, labels, path, fmt):
    f = font(22)
    bar = 30
    w, h = rows[0].shape[1], rows[0].shape[0]
    im = Image.new("RGB", (w, (h + bar) * len(rows)), (16, 16, 16))
    d = ImageDraw.Draw(im)
    for j, (row, lab) in enumerate(zip(rows, labels)):
        im.paste(Image.fromarray(row), (0, j * (h + bar) + bar))
        d.text((8, j * (h + bar) + 3), lab, fill=(255, 255, 0), font=f)
    tmp = path.with_name("." + path.name)
    im.save(tmp, format=fmt, **({"optimize": False, "compress_level": 6} if fmt == "PNG" else {"quality": 95}))
    os.replace(tmp, path)


def arm_label(arm, rec, legend=False):
    rec = rec or {}
    pat = rec.get("pattern_ran") or "?"
    vs = f"  video shift {rec['video_shift']:g}" if rec.get("video_shift") is not None else ""
    return f"{arm}  {DESC.get(arm, 'ladder arm')}  [{pat}]{vs}" + ("  L low-res  d dense  s sparse" if legend else "")


def pair(left, right, text_l, text_r, out, tmpdir):
    fontfile = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    tl, tr = Path(tmpdir) / "l.txt", Path(tmpdir) / "r.txt"
    tl.write_text(text_l)
    tr.write_text(text_r)
    draw = "drawtext=fontfile={f}:textfile={t}:x=8:y=8:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.6"
    tmp = out.with_name("." + out.name)
    run([FF, "-hide_banner", "-loglevel", "error", "-y", "-i", str(left), "-i", str(right), "-filter_complex",
         f"[0:v]scale=640:-2,{draw.format(f=fontfile, t=tl)}[l];[1:v]scale=640:-2,{draw.format(f=fontfile, t=tr)}[r];[l][r]hstack=shortest=1[v]",
         "-map", "[v]", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy",
         "-threads", "4", "-f", "mp4", str(tmp)])
    os.replace(tmp, out)


def look():
    for d in ("crops", "crops/look", "pairs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    rp = OUT / "crops" / "regions.json"
    regions = json.loads(rp.read_text()) if rp.exists() else {}
    idx = index()
    for key, arms in sets().items():
        try:
            head, seed = key.rsplit("-", 1)
            note = OUT / "crops" / "look" / f"{key}.json"
            done = json.loads(note.read_text()) if note.exists() else {}
            if done.get("arms") != list(arms):
                frames = {arm: window_frames(clip) for arm, clip in arms.items()}
                if key not in regions:
                    ref = list(arms)[-1]
                    regions[key] = {"picked_on": ref, "first_frame": frames[ref][1], "windows": pick_regions(frames[ref][0])}
                    rp.with_name(".regions.tmp").write_text(json.dumps(regions, indent=1))
                    os.replace(rp.with_name(".regions.tmp"), rp)
                numbers = {}
                for region, win in regions[key]["windows"].items():
                    x, y = win["x"], win["y"]
                    crops, looks, labels = [], [], []
                    for arm, (fr, first) in frames.items():
                        c = fr[:, y:y + WIN, x:x + WIN]
                        ly = luma(c.astype(np.float32))
                        diff, spread = np.abs(ly[1] - ly[0]), ly.std(0)
                        nums = {"tdiff": round(float(np.abs(np.diff(ly, axis=0)).mean()), 3), "spread": round(float(spread.mean()), 3),
                                "lap": round(float(laplacian(ly).mean()), 3)}
                        numbers.setdefault(arm, {})[region] = nums
                        crops.append(np.concatenate([up(c[i], 4) for i in range(NF)], axis=1))
                        looks.append(np.concatenate([up(c[0], 2), up(c[1], 2), up(gray3(diff * 8), 2), up(gray3(spread * 8), 2)], axis=1))
                        labels.append(f"{key} {region} x{x} y{y} fr {first}-{first + NF - 1}  arm {arm_label(arm, idx.get(f'{head}-{arm}-{seed}'))}"
                                      f"  listed: tdiff {nums['tdiff']} spread {nums['spread']} lap {nums['lap']}")
                    sheet(crops, labels, OUT / "crops" / f"{key}-{region}.png", "PNG")
                    sheet(looks, [lab + "  | fr 1 | fr 2 | diff x8 | spread x8" for lab in labels], OUT / "crops" / "look" / f"{key}-{region}.png", "PNG")
                note.write_text(json.dumps({"arms": list(arms), "regions": regions[key], "listed_numbers_no_verdict": numbers}, indent=1))
                print(f"LOOK1122 {key}: arms {list(arms)} windows { {k: (v['x'], v['y']) for k, v in regions[key]['windows'].items()} }", flush=True)
            names = list(arms)
            dense = [a for a in names if a in "bcde"]
            wanted = [(x, "a") for x in names if x not in ("a", "d12", "cp", "dp") and "a" in arms] + list(zip(dense[1:], dense[:-1]))
            wanted += [("d12", "d")] if "d12" in arms and "d" in arms else []  # the shift pair: one start noise, shift 12 left, shift 6 right
            # the prompt-format pairs: one start noise and one text, official format left, plain right
            wanted += [(x + "p", x) for x in "cd" if x + "p" in arms and x in arms]
            for left, right in wanted:
                out = OUT / "pairs" / f"{key}-{left}-vs-{right}.mp4"
                if out.exists():
                    continue
                rl, rr = idx.get(f"{head}-{left}-{seed}"), idx.get(f"{head}-{right}-{seed}")
                with tempfile.TemporaryDirectory() as tmpdir:
                    pair(arms[left], arms[right], f"{key}  arm {arm_label(left, rl, True)}", f"{key}  arm {arm_label(right, rr, True)}", out, tmpdir)
                print(f"PAIR1122 {out}", flush=True)
        except Exception as e:
            print(f"LOOK1122 FAILED {key}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    for d in ("clips", "strips"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "--reindex":
        reindex()
        sys.exit(0)
    if sys.argv[1] == "--export":  # the playable clips only: no crops, no pairs (the early notify of the update of 23:00 PST 12-01)
        export_label(sys.argv[2])
        reindex()
        sys.exit(0)
    if sys.argv[1] != "--look":
        export_label(sys.argv[1])
    reindex()
    look()
