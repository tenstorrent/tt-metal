#!/usr/bin/env python3
"""t1124: the reference sheet RULE.txt asks for: reference | main | ours full attention | ours tree defaults.

  sheet1124.py <out folder> [<row> ...]          (CPU only; start it through fasth3-cpu)

Reads the CPU references (ref1124.py: <ref>/frames/NNNN.png, forwardNN.pt) and the device twins (drive_t1124.py:
out/<label>/<label>-<clip>.yuv, .json, .fwd.pt) under /home/smarton/fasth3/data/t1124 and writes, per clip that exists:
  clips/<row>.<column>.mp4        x264 veryfast crf 17 from the lossless frames, no sharpening, no sound
  pairs/<row>.<column>-vs-<left>.mp4   left: the reference (or main), right: the column; each 640 px wide, labelled
  strips/<row>.<column>.strip.jpg full frames 0 / 31 / 62 / 92 / 123
  crops/<row>.<column>.<L|R>.png  frames 58-65 of the 256x256 region (L x 0, R x 192), cut from the decoded export
                                  without scaling, 4x nearest-neighbour, 4 across and 2 down
  static/<row>.<column>.png       ex4 only: |frame 63 - frame 62| of luma in the 128x128 window at x 0 y 0, gain 8, 4x
  diff/<row>.<column>.mp4         the difference video: each frame minus the one before, absolute value per colour
                                  channel, times 8, encoded as the colour clip; on the page directly below it
  look/<row>.<start|mid|change>.png   half the work of reading: every column of a row in one picture (for the AI's read)
  TABLE.txt, numbers.json, index.html
The numbers of the standing model accuracy method (method1124.py) go into numbers.json and TABLE.txt per clip; each
clip on the page carries its render date, box and release.
Every number is an aid beside the pictures, never a verdict. Each clip's attention pattern, matmul fidelity, switches,
seconds and job id are copied from its record json here, not typed.
"""
import html
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from method1124 import difference_video, lines, method  # noqa: E402

D = Path("/home/smarton/fasth3/data/t1124")
PICTURE = {"ex4": D / "ex4-first-448x256.png"}  # the start picture of a start-frame case; ex4 is the still-camera clip
FFMPEG = "/usr/bin/ffmpeg"
W, H, N = 448, 256, 124
ROWS = {  # row: (model, case, reference folder, clip token)
    "r1-hyperflow-c4": ("hf", "c4", "ref-r1", "c4-s42"),
    "r3-lightx2v-c4": ("lx", "c4", "ref-r3", "c4-s42"),
    "r1b-hyperflow-ex4": ("hf", "ex4", "ref-ex4-hf", "ex4-s44"),
    "r3b-lightx2v-ex4": ("lx", "ex4", "ref-ex4-lx", "ex4-s44"),
}
# "ours-tree-defaults": ltx-rt 3159993419c8 with its own defaults, as it was served before sulphur's switch (its serving
# config now sets H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 for LightX2V and HyperFlow).
COLS = [("reference", None, ""), ("main", "e", ""), ("ours-full-attention", "d", ""), ("ours-tree-defaults", "s", "")]
# HyperFlow c4 only: the same job with H3_SOL_ATTN=0 on the request: the ltx-rt tip's default since 81d383b479ef.
EXTRA = {"r1-hyperflow-c4": [("ours-tree-defaults-sol-attn-off", "s", "-sol0")]}
STRIP, CROP, REGIONS = (0, 31, 62, 92, 123), range(58, 66), {"L": 0, "R": 192}
FACTS = ("job", "tree", "pattern_ran", "dense_calls", "sol_asked", "sol_schedule", "ring_matmul_lofi", "video_shift",
         "audio_shift", "noise", "render_s", "step_s", "step_s_from", "sections_s", "switches", "request_env", "warnings")


def source(row, col):
    model, _, ref, token = ROWS[row]
    _, variant, suffix = col
    if variant is None:
        return ("png", D / ref) if ref and (D / ref / "DONE").exists() else None
    base = D / "out" / f"{model}.{variant}" / f"{model}.{variant}-{token}{suffix}"
    return ("yuv", base) if Path(f"{base}.json").exists() and Path(f"{base}.yuv").exists() else None


def export(kind, src, clip):
    if kind == "png":
        inp = ["-framerate", "24", "-i", str(src / "frames" / "%04d.png")]
    else:
        inp = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-framerate", "24", "-i", f"{src}.yuv"]
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *inp, "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)


def decode(clip):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def luma(rgb):
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def sharpness(y):  # variance of the Laplacian
    return float((-4 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]).var())


def psnr(a, b):
    mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(axis=(1, 2, 3))
    by_frame = 10 * np.log10(255.0**2 / np.maximum(mse, 1e-9))
    return {"mean": round(float(by_frame.mean()), 2), "frames_0_8": round(float(by_frame[:9].mean()), 2),
            "min": round(float(by_frame.min()), 2)}


def numbers(frames, case, clip):
    y = luma(frames)
    sharp = [sharpness(v) for v in y[:25]]
    shares = [round(s / sharp[24], 3) for s in sharp[:9]]
    out = {"frames": len(frames), "luma_frame24_over_frame0": round(float(y[24].mean() / y[0].mean()), 3),
           "sharpness_share_frames_0_8": shares, "start_mean_share_frames_1_8": round(float(np.mean(shares[1:])), 3)}
    out["darkens"] = out["luma_frame24_over_frame0"] < 0.95
    out["starts_soft"] = out["start_mean_share_frames_1_8"] < 0.80
    out["method"] = method(clip, PICTURE.get(case), still_camera=case == "ex4")
    try:
        line = subprocess.run([sys.executable, "/home/smarton/chat-run/shimmer.py", str(clip)], capture_output=True,
                              text=True, timeout=600).stdout.strip().splitlines()[-1]
        out["shimmer_p90"] = json.loads(line).get("shimmer_p90")
    except Exception as error:  # an aid only
        out["shimmer_p90"] = f"not computed: {type(error).__name__}"
    return out


def label(kind, src, rec):
    """Render date, box and release of a clip, from its files."""
    done = (src / "DONE") if kind == "png" else Path(f"{src}.json")
    os_tz = datetime.fromtimestamp(done.stat().st_mtime, ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M %Z")
    if kind == "png":
        return f"rendered {os_tz}; box blx04, CPU fp32; release: the authors' code, diffusers facc812ea3c6 ({rec.get('diffusers')})"
    return f"rendered {os_tz}; box blx04, device job {rec.get('job')}; release: tt-metal {str(rec.get('tree'))[:12]}"


def latents(ref, base):
    """State and update of each forward: ours against the reference's (the input its next forward saved).

    Ours is the device's state buffer after each forward: its first rows are the video rows, the rest is padding, and
    it holds no condition rows. The reference's input holds the condition rows first (they do not change between
    forwards), then the video rows. `bf16_alone` is what the update would differ by if only the state's precision
    differed: the reference's own fp32 updates added to a state held in bf16, as the device holds it.
    """
    import torch
    if not ref or not Path(f"{base}.fwd.pt").exists():
        return None
    theirs = {}
    for i in range(33):
        saved = ref / f"forward{i:02d}.pt"
        if not saved.exists():
            break
        theirs[i] = torch.load(saved, map_location="cpu")["x"].float().reshape(-1, 96)
    rec = json.loads(Path(f"{base}.json").read_text()) if Path(f"{base}.json").exists() else {}
    ours = [x.float().reshape(-1, 96) for x in torch.load(f"{base}.fwd.pt", map_location="cpu")]
    if 1 not in theirs:
        return None
    # the reference's rows that never change are its condition rows: they must be the first ones
    still = (theirs[0] == theirs[1]).all(-1).nonzero().flatten().tolist()
    cond = len(still)
    if still != list(range(cond)):
        return [{"layout": "the reference's unchanged rows are not its first rows", "rows": still[:8]}]
    video = theirs[0].shape[0] - cond
    if ours[0].shape[0] < video:
        return [{"layout": "our state has fewer rows than the reference", "shapes": [list(ours[0].shape), list(theirs[0].shape)]}]

    def both(a, b):
        a, b = a.flatten().double(), b.flatten().double()
        return round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 5), round(float((a - b).norm() / b.norm()), 4)

    rows = [{"layout": f"{video} video rows compared; the reference's first {cond} rows are condition rows; "
                       f"our buffer's other {ours[0].shape[0] - video} rows are padding",
             "forwards_ours": len(ours), "forwards_reference_saved": len(theirs), "sigmas_ours": rec.get("sigmas")}]
    held = theirs[0][cond:].to(torch.bfloat16)
    for i, state in enumerate(ours):
        if i + 1 not in theirs:
            break
        before_t, after_t = theirs[i][cond:], theirs[i + 1][cond:]
        before_o = ours[i - 1][:video] if i else before_t
        step_t = after_t - before_t
        held_next = (held.float() + step_t.to(torch.bfloat16).float()).to(torch.bfloat16)
        pcc, rel = both(state[:video], after_t)
        step_pcc, step_rel = both(state[:video] - before_o, step_t)
        alone_pcc, alone_rel = both(held_next.float() - (held.float() if i else before_t), step_t)
        rows.append({"after_forward": i + 1, "state_pcc": pcc, "state_rel_rms": rel, "update_pcc": step_pcc,
                     "update_rel_rms": step_rel, "bf16_alone_update_pcc": alone_pcc, "bf16_alone_update_rel_rms": alone_rel,
                     "bf16_alone_state_rel_rms": both(held_next.float(), after_t)[1],
                     # below zero: our values are smaller in size than theirs (a truncating update would show here)
                     "size_bias": round(float((after_t.sign() * (state[:video] - after_t)).mean()), 5)})
        held = held_next
    return rows


def tiles(images, across, scale=1):
    images = [np.asarray(Image.fromarray(t).resize((t.shape[1] * scale, t.shape[0] * scale), Image.NEAREST)) for t in images]
    rows = [np.concatenate(images[i : i + across], axis=1) for i in range(0, len(images), across)]
    return Image.fromarray(np.concatenate(rows, axis=0))


def labelled(frame, text, width=640):
    high = round(frame.shape[0] * width / frame.shape[1] / 2) * 2
    band = Image.new("RGB", (width, 28), (0, 0, 0))
    ImageDraw.Draw(band).text((6, 8), text, fill=(255, 255, 255))
    body = np.asarray(Image.fromarray(frame).resize((width, high), Image.LANCZOS))
    return np.concatenate([np.asarray(band), body], axis=0)


def pair(left, left_name, right, right_name, clip):
    n = min(len(left), len(right))
    first = np.concatenate([labelled(left[0], left_name), labelled(right[0], right_name)], axis=1)
    proc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{first.shape[1]}x{first.shape[0]}", "-framerate", "24", "-i", "pipe:0", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", str(clip)], stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(np.concatenate([labelled(left[i], left_name), labelled(right[i], right_name)], axis=1).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"pair export failed: {clip}")


def gray(y, gain=1.0):
    return np.clip(y * gain, 0, 255).astype(np.uint8)[..., None].repeat(3, -1)


def tag(frame, text):
    image = Image.fromarray(frame.copy())
    ImageDraw.Draw(image).text((4, 4), text, fill=(255, 255, 0))
    return np.asarray(image)


def main():
    out = Path(sys.argv[1])
    wanted = sys.argv[2:] or list(ROWS)
    for sub in ("clips", "pairs", "strips", "crops", "static", "look", "diff"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    store = out / "numbers.json"
    result = json.loads(store.read_text()) if store.exists() else {}
    for row in wanted:
        _, case, ref, _ = ROWS[row]
        got = {}
        for col in COLS + EXTRA.get(row, []):
            src = source(row, col)
            if src:
                clip = out / "clips" / f"{row}.{col[0]}.mp4"
                export(*src, clip)
                got[col[0]] = (src, clip, decode(clip))
        entry = result[row] = {}
        for name, ((kind, src), clip, frames) in got.items():
            cell = entry[name] = {"clip": f"clips/{clip.name}", **numbers(frames, case, clip)}
            if kind == "yuv":
                rec = json.loads(Path(f"{src}.json").read_text())
                cell["record"] = {k: rec[k] for k in FACTS if k in rec}
                if rec.get("sol_schedule") == "None" and "d" not in rec.get("pattern_ran", "d"):
                    # job 114's driver wrote "s" per forward for a clip with no Sol schedule (the dense-step hook answers
                    # False there); the dense ring ran every forward, as the record's own log line says
                    cell["record"]["pattern_ran"] = "d" * len(rec["pattern_ran"])
                    cell["record"].pop("dense_calls", None)
                    cell["record"]["pattern_note"] = "no Sol schedule: dense ring every forward (the record's own field is a driver label fault)"
                cell["latents_against_reference"] = latents(D / ref if ref else None, src)
            else:
                rec = json.loads((src / "record.json").read_text())
                cell["record"] = {k: v for k, v in rec.items() if not isinstance(v, (list, dict)) or k in ("recipe",)}
            cell["label"] = label(kind, src, rec)
            difference_video(frames, out / "diff" / f"{row}.{name}.mp4")
            for left in ("reference", "main"):
                if left in got and left != name and not (left == "main" and "reference" in got and name == "reference"):
                    cell[f"psnr_against_{left}"] = psnr(frames, got[left][2])
                    pair(got[left][2], left, frames, name, out / "pairs" / f"{row}.{name}-vs-{left}.mp4")
            tiles([frames[i] for i in STRIP], 5).save(out / "strips" / f"{row}.{name}.strip.jpg", quality=92)
            for region, x in REGIONS.items():
                tiles([frames[i][:, x : x + 256] for i in CROP], 4, 4).save(out / "crops" / f"{row}.{name}.{region}.png")
            if case == "ex4":
                y = luma(frames[62:64, :128, :128])
                tiles([gray(np.abs(y[1] - y[0]), 8)], 1, 4).save(out / "static" / f"{row}.{name}.png")
        if got:
            ys = {name: luma(v[2]) for name, v in got.items()}
            for sheet, picks in (("start", (0, 2, 8, 24)), ("mid", (58, 60, 62, 64))):
                tiles([tag(v[2][i], f"{name} f{i}") for name, v in got.items() for i in picks], 4).save(out / "look" / f"{row}.{sheet}.png")
            tiles([tag(gray(np.abs(y[i + 1] - y[i]), 8), f"{name} |f{i + 1}-f{i}| x8") for name, y in ys.items() for i in (58, 60, 62, 64)], 4).save(out / "look" / f"{row}.change.png")
        print(f"SHEET {row}: {', '.join(got) or 'nothing yet'}", flush=True)
    store.write_text(json.dumps(result, indent=1) + "\n")
    write_table(out, result)
    write_page(out, result)


def write_table(out, result):
    out_lines = []
    for row, cells in result.items():
        out_lines.append(f"== {row}")
        for name, c in cells.items():
            r = c.get("record", {})
            out_lines.append(f"  {name}")
            out_lines.append(f"    numbers: luma f24/f0 {c['luma_frame24_over_frame0']} (darkens: {c['darkens']}); start share f1-8 "
                         f"{c['start_mean_share_frames_1_8']} (starts soft: {c['starts_soft']}); shares f0-8 {c['sharpness_share_frames_0_8']}"
                         + f"; shimmer_p90 {c.get('shimmer_p90')}"
                         + "".join(f"; PSNR against {k[13:]} {v}" for k, v in c.items() if k.startswith("psnr_against_")))
            out_lines.append(f"    {c['label']}")
            out_lines += [f"    method: {text}" for text in lines(c["method"])]
            if c.get("latents_against_reference"):
                out_lines.append(f"    state after each forward against the reference's: {json.dumps(c['latents_against_reference'])}")
            out_lines.append(f"    record: {json.dumps(r, default=str)}")
    (out / "TABLE.txt").write_text("\n".join(out_lines) + "\n")


def curve(cells):
    """The mean luma (Y as stored) of every frame, one line a clip."""
    colours = ("#000", "#c00", "#07c", "#080", "#a0a")
    low = min(min(c["method"]["mean_luma"]) for c in cells.values()) - 2
    high = max(max(c["method"]["mean_luma"]) for c in cells.values()) + 2
    parts = [f'<svg width=640 height=160 style="border:1px solid #ccc"><text x=4 y=12 font-size=11>mean luma {high:.0f}</text>'
             f'<text x=4 y=156 font-size=11>{low:.0f}; frames 0 to last</text>']
    for colour, (name, c) in zip(colours, cells.items()):
        v = c["method"]["mean_luma"]
        points = " ".join(f"{640 * i / (len(v) - 1):.1f},{160 - 160 * (y - low) / (high - low):.1f}" for i, y in enumerate(v))
        parts.append(f'<polyline fill=none stroke="{colour}" points="{points}"/>')
    key = " ".join(f'<span style="color:{colour}">{html.escape(name)}</span>' for colour, name in zip(colours, cells))
    return "".join(parts) + f"</svg><br>{key}"


def write_page(out, result):
    reading = out / "READING.txt"
    page = ["<!doctype html><meta charset=utf-8><title>t1124 reference sheet</title>",
            "<style>body{font:13px sans-serif}td{vertical-align:top;padding:4px;border:1px solid #ccc}pre{white-space:pre-wrap}</style>",
            "<h2>HyperFlow and LightX2V at 448x256, 124 frames: the authors' code on CPU beside our device clips, one start noise</h2>",
            f"<pre>{html.escape(reading.read_text()) if reading.exists() else 'READING.txt: not written yet'}</pre>"]
    for row, cells in result.items():
        page.append(f"<h3>{row}</h3><button onclick=\"for(const v of this.nextElementSibling.querySelectorAll('video'))"
                    "{v.currentTime=0;v.play()}\">play all from the start</button>"
                    "<table><tr>" + "".join(f"<th>{name}</th>" for name in cells) + "</tr><tr>")
        for name, c in cells.items():
            r = c.get("record", {})
            facts = {k: r[k] for k in ("job", "pattern_ran", "ring_matmul_lofi", "video_shift", "render_s", "step_s") if k in r}
            pairs = "".join(f' <a href="pairs/{row}.{name}-vs-{k[13:]}.mp4">pair against {k[13:]}</a>' for k in c if k.startswith("psnr_against_"))
            page.append(f'<td><video src="{c["clip"]}" controls loop muted playsinline width=448></video><br>'
                        f'<a href="strips/{row}.{name}.strip.jpg">strip</a> <a href="crops/{row}.{name}.L.png">crops L</a> '
                        f'<a href="crops/{row}.{name}.R.png">crops R</a>{pairs}<br>'
                        f"{html.escape(c['label'])}<br>"
                        f"luma f24/f0 {c['luma_frame24_over_frame0']}; start share {c['start_mean_share_frames_1_8']}"
                        f"<pre>{html.escape(json.dumps(facts, default=str))}</pre></td>")
        page.append("</tr><tr>" + "".join(
            f'<td><video src="diff/{row}.{name}.mp4" controls loop muted playsinline width=448></video><br>'
            f"difference: |frame - the one before| per colour channel, times 8<pre>{html.escape(chr(10).join(lines(c['method'])))}</pre></td>"
            for name, c in cells.items()) + "</tr></table>" + curve(cells))
    page.append('<p>Every switch and the full record of each clip: <a href="TABLE.txt">TABLE.txt</a>. Numbers: <a href="numbers.json">numbers.json</a>.</p>')
    (out / "index.html").write_text("\n".join(page) + "\n")


if __name__ == "__main__":
    main()
