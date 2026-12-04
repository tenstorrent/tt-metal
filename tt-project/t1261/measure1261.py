#!/usr/bin/env python3
"""measure1261.py export | rows | look | all     (CPU only: fasth3-cpu <python> -I measure1261.py <step>)

Task 1261: ErosMax full + Mystic 0.25 on LightX2V (row v1nm025lx), hedgehog start picture, seed 44, 10 s, 1344x768:
one pass of 4 forwards against small forwards + the learned latent upscale + a short full-size refine pass, from the
same start noise.
  export  the job's lossless frames as the served stream recipe (x264 veryfast crf 17, no sharpen; the export of task
          1123's post1123s.py, which made job 450's clip) into <out>/clips, with clips/index.jsonl
  rows    the measures on that export: task 1140's method, task 1249's hair and edge bands against the start picture
          at frames 0, 8, 24, 120 (whole frame, the fur window = RULE.txt's region A, the belly-fur window of task
          1249), RULE.txt's crop numbers by crop1123.py's formulas, /home/smarton/chat-run/first.py's line; the bands
          again on the lossless frames where they still exist
  look    RULE.txt's crops (crop1123.py) and strips, comparison sheets, a difference video for each clip and the pairs
          (one pass left, the arm right, each one's difference video under it)
The clean end's clip (LightX2V on base H3, the user's) is read beside the arms; no other model's clip is opened.
No time figure is read, kept or printed here.
MEASURE1261_OUT / MEASURE1261_SRC: other folders for the results and for the job's frames (self-test).
"""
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
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "t1123"), str(HERE.parent / "t1140")]
import crop1123 as C  # noqa: E402
import look1123m as L  # noqa: E402
import method1140 as M  # noqa: E402

T = Path("/home/smarton/fasth3/data/t1261")
OLD = Path("/home/smarton/fasth3/private/lightx2v-10eros")
SRC = Path(os.environ.get("MEASURE1261_SRC") or T / "out" / "v1nm025lx.d")
OUT = Path(os.environ.get("MEASURE1261_OUT") or OLD / "refine")
PIC = "/home/smarton/fasth3/data/t1123/frames/ex4-first.png"  # the start picture as the model got it, 1344x768
PICTURE = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
REGIONS, CELL = str(OLD / "regions-adapters.json"), "ex4-i-s44"
CLEAN = "/home/smarton/chat-run/hf/live/lx-ex4-i2v-10s-s44.mp4"
JOB450 = str(OLD / "clips" / "v1nm025lx-ex4s-10-f4-d-s44.mp4")
ARMS = [
    ("a", "v1nm025lx-ex4s-10-f4-d-s44", "one pass, 4 forwards"),
    ("b", "v1nm025lx-ex4s-10-f4-b-s44", "4 small + 2 full"),
    ("c", "v1nm025lx-ex4s-10-f8-c-s44", "8 small + 3 full"),
]
W, H, FPS = 1344, 768, 24
FRAMES = (0, 8, 24, 120)
WIN = {"whole": (0, 0, W, H), "fur": (256, 320, 256, 256), "belly": (256, 464, 176, 176)}
SIGN = (1088, 320, 256, 256)  # RULE.txt's region B
X264P = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264P}"
KEEP = (
    "name label plan token seed arm arm_env crc32 latent_sha256 audio_sha256 noise_sha256 video_sigmas audio_sigmas "
    "refine_video_sigmas refine_forwards forwards_ran two_pass_log raw fps sampling_rate commit build"
).split()


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, **kw)


def scrub(x):  # no time figure leaves the job's folder
    if isinstance(x, str):
        return re.sub(r"(:\s*)?\b[0-9.]+ ?(ms|s|sec|seconds)\b", "", x)
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    return x


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def export():
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    (T / "tmp").mkdir(parents=True, exist_ok=True)
    index = []
    for arm, name, what in ARMS:
        if not (SRC / f"{name}.json").exists():
            print(f"MEASURE1261 export: no record of {name} ({what})")
            continue
        rec = json.load(open(SRC / f"{name}.json"))
        raw, npy = SRC / f"{name}.yuv", SRC / f"{name}.aud.npy"
        n = int(rec["raw"]["shape"][0])
        assert rec["raw"]["shape"] == [n, H * 3 // 2, W] and rec["raw"]["dtype"] == "uint8", rec["raw"]
        assert raw.stat().st_size == n * H * 3 // 2 * W, raw.stat().st_size
        assert crc_file(raw) == rec["crc32"], "the lossless frames do not match the job's crc32"
        x = np.load(npy, allow_pickle=False).astype(np.float32)
        x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
        pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
        wav = T / "tmp" / f"{name}.wav"
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(pcm.shape[1])
            f.setsampwidth(2)
            f.setframerate(int(rec["sampling_rate"]))
            f.writeframes(pcm.tobytes())
        clip, tmp = OUT / "clips" / f"{name}.mp4", OUT / "clips" / f".{name}.tmp.mp4"
        run([M.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", str(raw), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
             *EXPORT.split(), "-threads", "4", str(tmp)])  # fmt: skip
        p = run([M.FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                 "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", str(tmp)],
                capture_output=True, text=True)  # fmt: skip
        assert p.stdout.strip().startswith(f"{W},{H},{FPS}/1,{n}"), p.stdout
        os.replace(tmp, clip)
        wav.unlink()
        row = {"arm": arm, "what": what, "clip": f"clips/{name}.mp4", "export": "x264 veryfast crf 17, no sharpen, aac 192k"}
        row.update({k: scrub(rec[k]) for k in KEEP if k in rec})
        row["record_keys_left_out"] = sorted(k for k in rec if k not in KEEP)
        index.append(row)
        print(f"MEASURE1261 export: {clip} ({n} frames, crc32 {rec['crc32']})")
    if index:
        with open(OUT / "clips" / "index.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in index)
    return len(index)


def clips():
    out = [("clean", "clean end: LightX2V on base H3, 4 forwards, every forward dense", CLEAN, None),
           ("job450", "one pass, 4 forwards: job 450's export (row v1nm025lx)", JOB450, None)]  # fmt: skip
    for arm, name, what in ARMS:
        p = OUT / "clips" / f"{name}.mp4"
        if p.exists():
            out.append((arm, what, str(p), name))
    return out


def luma(y8):  # the Y plane as stored (TV range) as 0..255
    return np.clip((np.asarray(y8, np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)


def bands(y):  # task 1249's hair band and edge band, squared
    b1 = gaussian_filter(y, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(y, 3.0, mode="reflect", truncate=4.0)
    return (y - b1) ** 2, (b1 - b3) ** 2


def picture_luma():
    return np.asarray(Image.open(PIC).convert("RGB"), np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def band_rows(ys, pic):  # ys: the Y plane of each frame; shares of the start picture's band energy, luma offset
    ph, pe = bands(pic)
    out = {}
    for k in FRAMES:
        y = luma(ys[k])
        h, e = bands(y)
        out[f"f{k}"] = {}
        for w, (x0, y0, sw, sh) in WIN.items():
            s = np.s_[y0 : y0 + sh, x0 : x0 + sw]
            out[f"f{k}"][w] = {"hair": round(float(h[s].mean() / ph[s].mean()), 3),
                               "edge": round(float(e[s].mean() / pe[s].mean()), 3),
                               "luma": round(float(y[s].mean() - pic[s].mean()), 2)}  # fmt: skip
    return out


def rule_numbers(clip):  # crop1123.py's numbers of RULE.txt's regions, frames 120-127
    reg = json.load(open(REGIONS))[CELL]
    mid = C.frames(clip, range(C.FIRST, C.FIRST + C.COUNT))
    out = {}
    for r in ("A", "B"):
        x, y = reg[r]["xy"]
        ys = [C.luma(f[y : y + C.SIDE, x : x + C.SIDE]) for f in mid]
        ml = [float(v.mean()) for v in ys]
        out[r] = {"change": round(float(np.mean([np.abs(b - a).mean() for a, b in zip(ys, ys[1:])])), 2),
                  "detail": round(float(np.mean([(C.laplacian(v) ** 2).mean() for v in ys])), 1),
                  "mean_luma": [round(ml[0], 1), round(ml[-1], 1)],
                  "largest_luma_step": round(max(abs(b - a) for a, b in zip(ml, ml[1:])), 2)}  # fmt: skip
    return out


def first_pass(y, ref):  # the first-pass numbers: PSNR and PCC of each frame's luma against the one-pass clip's
    n = min(len(y), len(ref))
    ps, pc = [], []
    for k in range(n):
        a, b = luma(y[k]), luma(ref[k])
        mse = float(((a - b) ** 2).mean())
        ps.append(99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse)))
        a, b = a - a.mean(), b - b.mean()
        pc.append(float((a * b).sum() / max(np.sqrt(float((a * a).sum()) * float((b * b).sum())), 1e-9)))
    return {"frames": n, "psnr_db": {"mean": round(float(np.mean(ps)), 2), "min": round(min(ps), 2), "f0": round(ps[0], 2), "f120": round(ps[min(120, n - 1)], 2)},
            "pcc": {"mean": round(float(np.mean(pc)), 4), "min": round(min(pc), 4)}}  # fmt: skip


def db(x):
    return round(float(20 * np.log10(max(float(x), 1e-9))), 1)


def audio(clip):  # the clip's own sound: level, clipping, noise floor, loudness; and the samples (mono) for the cosine
    p = run([M.FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0", clip],
            capture_output=True, text=True)  # fmt: skip
    if not p.stdout.strip():
        return {"stream": None}, None
    rate, ch = (int(v) for v in p.stdout.strip().split(",")[:2])
    raw = run([M.FFMPEG, "-v", "error", "-i", clip, "-map", "0:a:0", "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"], capture_output=True).stdout
    x = np.frombuffer(raw, "<i2").reshape(-1, ch)
    f = x.astype(np.float32) / 32768.0
    mono = f.mean(1)
    win = max(1, rate // 20)  # 50 ms
    w = mono[: len(mono) // win * win].reshape(-1, win)
    wr = np.sqrt((w**2).mean(1))
    e = subprocess.run([M.FFMPEG, "-hide_banner", "-nostats", "-i", clip, "-map", "0:a:0", "-af", "ebur128", "-f", "null", "-"],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True).stderr  # fmt: skip
    lufs = re.findall(r"\bI:\s+(-?[0-9.]+) LUFS", e)
    lra = re.findall(r"\bLRA:\s+(-?[0-9.]+) LU", e)
    out = {"stream": f"{rate} Hz, {ch} channels", "samples": int(len(x)), "rms_dbfs": db(np.sqrt((f**2).mean())), "peak_dbfs": db(np.abs(f).max()),
           "clipped_share": round(float((np.abs(x.astype(np.int32)) >= 32760).mean()), 6),
           "noise_floor_dbfs_p10_of_50ms_rms": db(np.percentile(wr, 10)), "loudest_50ms_rms_dbfs": db(wr.max()),
           "silent_50ms_windows_share": round(float((wr < 1e-4).mean()), 4),
           "dc_offset": round(float(mono.mean()), 5),
           "integrated_loudness_lufs": float(lufs[-1]) if lufs else None, "loudness_range_lu": float(lra[-1]) if lra else None}  # fmt: skip
    return out, mono


def cosine(a, b):
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    return round(float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12)), 4)


def band_text(rows):
    out = ["    frame | whole: hair edge luma | fur (256,320,256): hair edge luma | belly (256,464,176): hair edge luma"]
    for k, row in rows.items():
        out.append(f"    {k:5s} | " + " | ".join(f"{row[w]['hair']:.3f} {row[w]['edge']:.3f} {row[w]['luma']:+.2f}" for w in WIN))
    return out


def rows():
    pic = picture_luma()
    numbers, text = {}, []
    have = clips()
    one = next((c for c in have if c[0] == "a"), None) or next(c for c in have if c[0] == "job450")  # the one-pass clip
    ref_y = M.read(one[2], W, H, "yuv420p")
    ref_audio = audio(one[2])[1]
    for arm, what, clip, name in have:
        assert M.size(clip) == (W, H), (clip, M.size(clip))
        m = M.method(clip, picture=PICTURE, still_camera=True)
        got = M.lines(m)
        y = M.read(clip, W, H, "yuv420p")
        n = {"what": what, "clip": clip, "frames": len(y), "bands_export": band_rows(y, pic), "rule": rule_numbers(clip),
             "static_text": m.get("static_text"), "static_leaves": m.get("static_leaves"),
             "mean_luma_f0": round(float(m["mean_luma"][0]), 2),
             "mean_luma_against_f0": {f"f{k}": round(float(m["mean_luma"][k] - m["mean_luma"][0]), 2) for k in (8, 24, 48, 120, 242) if k < len(y)},
             "luma_fit_against_picture": m.get("luma_fit_against_picture"),
             "sharpness_f0_share_of_picture": (m.get("sharpness_f0_24_share_of_picture") or [None])[0],
             "first_py": L.tool("first.py", clip)}  # fmt: skip
        n["audio"], mono = audio(clip)
        if arm not in ("clean", one[0]):  # first pass against the one-pass clip of this stack (the clean end is another model)
            n["first_pass_against_one_pass"] = dict(first_pass(y, ref_y), against=one[0],
                                                    audio_cosine=cosine(mono, ref_audio) if mono is not None and ref_audio is not None else None)  # fmt: skip
        del y
        raw = SRC / f"{name}.yuv" if name else None
        if raw and raw.exists():
            n["bands_lossless"] = band_rows(np.memmap(raw, np.uint8, "r").reshape(-1, H * 3 // 2, W)[:, :H], pic)
        numbers[arm] = n
        text += [f"== {arm}: {what}", f"   {clip}", *(got if isinstance(got, list) else str(got).splitlines())]
        text += ["  hair-scale and edge-scale detail as a share of the start picture's, luma offset in grey levels (clip minus picture); the export:"]
        text += band_text(n["bands_export"])
        if "bands_lossless" in n:
            text += ["  the same on the lossless frames:"] + band_text(n["bands_lossless"])
        for r, v in n["rule"].items():
            text.append(f"  RULE region {r}, frames 120-127: change {v['change']} detail {v['detail']} mean luma {v['mean_luma'][0]} to {v['mean_luma'][1]} (largest step {v['largest_luma_step']})")
        text += [f"  first.py: {x}" for x in n["first_py"]]
        if "first_pass_against_one_pass" in n:
            fp = n["first_pass_against_one_pass"]
            text.append(f"  first pass against the one-pass clip ({fp['against']}), the export's luma: PSNR mean {fp['psnr_db']['mean']} dB, min {fp['psnr_db']['min']}, "
                        f"f0 {fp['psnr_db']['f0']}, f120 {fp['psnr_db']['f120']}; PCC mean {fp['pcc']['mean']}, min {fp['pcc']['min']}; audio cosine {fp['audio_cosine']}")
        au = n["audio"]
        if au.get("stream"):
            text.append(f"  sound ({au['stream']}): loudness {au['integrated_loudness_lufs']} LUFS (range {au['loudness_range_lu']} LU), RMS {au['rms_dbfs']} dBFS, "
                        f"peak {au['peak_dbfs']} dBFS, clipped samples {au['clipped_share']:.6f}, noise floor (10th percentile of 50 ms RMS) "
                        f"{au['noise_floor_dbfs_p10_of_50ms_rms']} dBFS, silent windows {au['silent_50ms_windows_share']}")
        else:
            text.append("  sound: the clip has no audio stream")
        text.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(numbers, open(OUT / "numbers-refine.json", "w"), indent=1)
    (OUT / "rows-refine.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def sheet(tiles, heads, cols, out, k=1):  # tiles: rows of uint8 tiles of one size; a caption a row and a column
    t = [[L.tile(a, k) for a in r] for r in tiles]
    th, tw = t[0][0].shape[:2]
    font = ImageFont.truetype(L.FONT, 14)
    im = Image.new("RGB", (len(cols) * (tw + 4), 22 + len(t) * (th + 24)), (24, 24, 24))
    d = ImageDraw.Draw(im)
    for j, c in enumerate(cols):
        d.text((j * (tw + 4) + 4, 3), c, fill=(255, 255, 255), font=font)
    for i, r in enumerate(t):
        y = 22 + i * (th + 24)
        d.text((4, y + 3), heads[i], fill=(255, 220, 120), font=font)
        for j, a in enumerate(r):
            im.paste(Image.fromarray(a), (j * (tw + 4), y + 22))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return str(out)


def difference_video(frames, clip):  # method1140's, with the thread cap
    d = np.abs(np.diff(frames.astype(np.int16), axis=0)) * 8
    d = np.concatenate([np.zeros_like(d[:1]), d]).clip(0, 255).astype(np.uint8)
    part = clip.with_name("." + clip.name)
    subprocess.run([M.FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-framerate", str(FPS),
                    "-i", "pipe:0", *M.X264, "-threads", "4", "-f", "mp4", str(part)], input=d.tobytes(), check=True)  # fmt: skip
    part.replace(clip)


def quad(left, right, dl, dr, tl, tr, out):  # the two colour clips labelled, each one's difference video under it
    with tempfile.TemporaryDirectory(dir=T / "tmp") as tmp:
        a, b = Path(tmp) / "l.txt", Path(tmp) / "r.txt"
        a.write_text(tl)
        b.write_text(tr)
        draw = "drawtext=fontfile={f}:textfile={t}:x=8:y=8:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.6"
        fc = (f"[0:v]scale=640:-2,{draw.format(f=L.FONT, t=a)}[a];[1:v]scale=640:-2,{draw.format(f=L.FONT, t=b)}[b];"
              "[2:v]scale=640:-2[c];[3:v]scale=640:-2[d];[a][b]hstack[t];[c][d]hstack[u];[t][u]vstack[v]")  # fmt: skip
        part = out.with_name("." + out.name)
        run([M.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(left), "-i", str(right), "-i", str(dl), "-i", str(dr),
             "-filter_complex", fc, "-map", "[v]", "-map", "1:a?", *M.X264, "-c:a", "copy", "-threads", "4", "-f", "mp4", str(part)])  # fmt: skip
        part.replace(out)


def crop(f, win):
    x0, y0, sw, sh = win
    return f[y0 : y0 + sh, x0 : x0 + sw]


def look():
    for d in ("crops", "crops/read", "pairs", "clips"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    (T / "tmp").mkdir(parents=True, exist_ok=True)
    have = clips()
    arms = {c[0] for c in have}
    use = [c for c in have if c[0] != "job450" or "a" not in arms]  # job 450's export stands in for arm a only when a is missing
    pic = np.asarray(Image.open(PIC).convert("RGB"))
    picks = (0, 8, 24, 60, 120, 121, 124, 125, 181, 242)
    fr, diff = {}, {}
    for arm, what, clip, name in use:
        out_name = name or ("clean-end-lx-ex4-i2v-10s-s44" if arm == "clean" else "job450-v1nm025lx-ex4s-10-f4-d-s44")
        C.cut(clip, out_name, CELL, REGIONS, str(OUT))  # RULE.txt's read (1): crops/<name>.A.png and .B.png
        v = L.rgb(clip)
        fr[arm] = {k: v[min(k, len(v) - 1)].copy() for k in picks}
        diff[arm] = OUT / "clips" / f"{out_name}-diff.mp4"
        difference_video(v, diff[arm])
        del v
        print(f"MEASURE1261 look: crops and difference video of {arm}")
    heads = [f"{c[0]}: {c[1]}" for c in use]
    made = []
    for w, k in (("fur", 2), ("belly", 3)):
        made.append(sheet([[crop(pic, WIN[w])] + [crop(fr[c[0]][f], WIN[w]) for f in FRAMES] for c in use], heads,
                          ["start picture"] + [f"frame {f}" for f in FRAMES], OUT / "crops" / f"{w}-frames.png", k))  # fmt: skip
    for r, win in (("A", WIN["fur"]), ("B", SIGN)):
        tiles = []
        for c in use:
            f = {q: crop(fr[c[0]][q], win).astype(np.int16) for q in (120, 121, 124, 125)}
            d1 = (np.abs(f[121] - f[120]).mean(-1) * 8).clip(0, 255)
            d2 = (np.abs(f[125] - f[124]).mean(-1) * 8).clip(0, 255)
            tiles.append([f[120].astype(np.uint8), f[121].astype(np.uint8), d1, d2])
        made.append(sheet(tiles, heads, ["frame 120", "frame 121", "|f121 - f120| x8", "|f125 - f124| x8"], OUT / "crops" / f"rule{r}-pairs.png", 2))
    strip = [[np.asarray(Image.fromarray(fr[c[0]][f]).resize((448, 256), Image.LANCZOS)) for f in (0, 60, 121, 181, 242)] for c in use]
    made.append(sheet(strip, heads, [f"frame {f}" for f in (0, 60, 121, 181, 242)], OUT / "crops" / "strip.png"))
    # reading sheets: one frame and window, the clips side by side, small enough to be read at full size
    by = {c[0]: c for c in use}
    one = "a" if "a" in by else "job450"
    groups = [g for g in (["clean", one, "b"], [one, "b", "c"]) if all(x in by for x in g)] or [[c[0] for c in use]]
    for g in groups:
        for w, win, k in (("fur", WIN["fur"], 2), ("belly", WIN["belly"], 3), ("sign", SIGN, 2)):
            for f in (8, 24, 120):
                made.append(sheet([[crop(fr[x][f], win) for x in g]], [f"{w} window, frame {f}"], [f"{x}: {by[x][1]}"[:60] for x in g],
                                  OUT / "crops" / "read" / f"{w}-f{f}-{'-'.join(g)}.png", k))  # fmt: skip
    for arm in ("b", "c"):
        if arm in by and one in by:
            name = by[arm][3]
            quad(by[one][2], by[arm][2], diff[one], diff[arm], f"{by[one][1]} (below: its frame-to-frame difference x8)",
                 f"{by[arm][1]} (below: its difference x8)", OUT / "pairs" / f"{name}-vs-onepass.mp4")  # fmt: skip
            L.pair(CLEAN, by[arm][2], "clean end: LightX2V on base H3, 4 forwards", f"ErosMax full + Mystic 0.25 + LightX2V, {by[arm][1]}",
                   OUT / "pairs" / f"{name}-vs-clean-end.mp4")  # fmt: skip
            made += [str(OUT / "pairs" / f"{name}-vs-onepass.mp4"), str(OUT / "pairs" / f"{name}-vs-clean-end.mp4")]
    print("MEASURE1261 look: " + " ".join(made))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    assert step in ("export", "rows", "look", "all"), __doc__
    if step in ("export", "all"):
        export()
    if step in ("rows", "all"):
        rows()
    if step in ("look", "all"):
        look()
    print(f"MEASURE1261 {step} done: {OUT}")
