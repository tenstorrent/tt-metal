"""Task 1534: the rows of NOTES.md's step-2 lines for each arm against as served (arm S), clips 4 and 5.

Frames are read as sulphur's st/an.py reads them (672x384, rgb24, luma BT.601, grey levels, mean abs difference).
Usage: measure1534.py OUT_DIR ARMS [pairs]   (e.g. .../out/v1tl S,C,B,D,E)
Writes OUT_DIR/rows.json, OUT_DIR/sheet-<clip>.png (last 8 frames, one row per arm) and, with `pairs`,
OUT_DIR/pairs/<clip>-S-vs-<arm>.mp4 (as served left, arm right, their difference x3 below).
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 672, 384
FULL_W, FULL_H = 1344, 768
IN = Path(__file__).parent / "in"
PACKING = Path(__file__).parents[2] / "models/tt_dit/pipelines/minimax_h3/packing.py"
CLIPS = {"clip4": ("mid", "last"), "clip5": ("last", "last")}


def video(path):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"scale={W}:{H}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def luma(x):
    x = x.astype(np.float32)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def picture(name, stretch):
    """The picture as the pipeline pins it: the first one stretched to the canvas, a later one cover-cropped."""
    spec = importlib.util.spec_from_file_location("h3_packing", PACKING)
    packing = importlib.util.module_from_spec(spec)
    sys.modules["h3_packing"] = packing
    spec.loader.exec_module(packing)
    image = packing.prepare_keyframe_image(Image.open(IN / f"{name}.jpg").convert("RGB"), FULL_H, FULL_W, stretch)
    return luma(np.asarray(image.resize((W, H))))


def clip_rows(y, start, end):
    change = np.abs(np.diff(y, axis=0))
    step = change.mean((1, 2))
    body, last8 = step[:-8], step[-8:]
    p50, p90 = (float(v) for v in np.percentile(body, [50, 90]))
    from_start = np.abs(y - start).mean((1, 2))
    twice = next((i for i, v in enumerate(from_start) if v > 2 * from_start[0]), None)
    gain, offset = np.polyfit(end.ravel(), y[-1].ravel(), 1)
    return {
        "frames": int(y.shape[0]),
        "body_p50": p50,
        "body_p90": p90,
        "last8": [float(v) for v in last8],
        "start_0_8": [float(v) for v in from_start[:9]],
        "start_twice_frame": twice,
        "end_vs_pic": float(np.abs(y[-1] - end).mean()),
        "end_gain": float(gain),
        "end_offset": float(offset),
    }, change[:-8]


def rounded(value, digits=3):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v, 4 if k == "still_flicker" else digits) for k, v in value.items()}
    return value


def verdicts(row, served):
    last8, p90 = row["last8"], row["body_p90"]
    rise = all(a < b for a, b in zip(last8[-4:], last8[-3:]))
    line1 = max(last8) <= 1.25 * p90 and not rise
    return {
        "1_last8": "pass" if line1 else ("miss: hard cut" if max(last8) > 3 * p90 else "miss"),
        "1_max_over_p90": max(last8) / p90,
        "1_rise_last4": rise,
        "3_end": "pass"
        if row["end_vs_pic"] <= served["end_vs_pic"] + 0.5 and 0.90 <= row["end_gain"] <= 1.05
        else "miss",
        "4_start": "pass" if all(a <= s + 0.5 for a, s in zip(row["start_0_8"], served["start_0_8"])) else "miss",
        "5_flicker": "pass" if row["still_flicker"] <= served["still_flicker"] * 1.10 else "miss",
    }


def render_seconds(out):
    kept = {}
    records = out / "records.jsonl"
    for line in records.read_text().splitlines() if records.exists() else ():
        rec = json.loads(line)
        name = rec.get("name") or rec.get("clip") or ""
        if "render_s" in rec:
            kept[name] = {k: rec[k] for k in ("render_s", "to_denoise_s", "step_s") if k in rec}
    return kept


def main():
    out, arms = Path(sys.argv[1]), sys.argv[2].split(",")
    assert arms[0] == "S", "arm S (as served) first: every row is read against it"
    rows = {"seconds": render_seconds(out)}
    for clip, (start_name, end_name) in CLIPS.items():
        start, end = picture(start_name, True), picture(end_name, False)
        sheet = Image.new("RGB", (8 * 336 + 40, len(arms) * 192))
        still = None
        for index, arm in enumerate(arms):
            path = out / f"{arm}-{clip}.mp4"
            if not path.exists():
                continue
            frames = video(path)
            row, body_change = clip_rows(luma(frames), start, end)
            if still is None:  # the 10% of pixels that move least in the as-served clip's body
                mean_change = body_change.mean(0)
                still = mean_change <= np.percentile(mean_change, 10)
            assert row["frames"] == 243, f"{path}: {row['frames']} frames decoded, 243 expected"
            row["still_flicker"] = float(body_change[:, still].mean())
            rows[f"{arm}-{clip}"] = row
            row.update(verdicts(row, rows[f"S-{clip}"]))
            for col, frame in enumerate(frames[-8:]):
                sheet.paste(Image.fromarray(frame).resize((336, 192)), (40 + col * 336, index * 192))
            ImageDraw.Draw(sheet).text((12, index * 192 + 90), arm, fill=(255, 255, 0))
            print(f"{arm}-{clip}", json.dumps(rounded(row)))
        sheet.save(out / f"sheet-{clip}.png")
    (out / "rows.json").write_text(json.dumps(rounded(rows), indent=1))
    if "pairs" in sys.argv[3:]:
        (out / "pairs").mkdir(exist_ok=True)
        for clip in CLIPS:
            for arm in arms[1:]:
                a, b = out / f"S-{clip}.mp4", out / f"{arm}-{clip}.mp4"
                if not (a.exists() and b.exists()):
                    continue
                label = "drawtext=fontsize=28:fontcolor=yellow:box=1:boxcolor=black@0.6:x=12:y=12:text="
                graph = (
                    f"[0:v]scale=960:-2,{label}'S as served'[a];[1:v]scale=960:-2,{label}'arm {arm}'[b];"
                    "[a][b]hstack[top];[0:v][1:v]blend=all_mode=difference,lutyuv=y=val*3:u=128:v=128,"
                    f"scale=960:-2,{label}'difference x3',pad=1920:ih:480:0[d];[top][d]vstack"
                )
                cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(a), "-i", str(b), "-filter_complex", graph]
                cmd += [
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    str(out / "pairs" / f"{clip}-S-vs-{arm}.mp4"),
                ]
                subprocess.run(cmd, check=True)
    print("seconds", json.dumps(rows["seconds"]))


if __name__ == "__main__":
    main()
