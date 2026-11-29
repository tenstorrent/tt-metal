"""t1020: per-clip sharpness and audio level of the clips in an out folder (user msg 1613: "how much softer?"); the
measure of t1013/measure1013.py on drive_t1020.py's clips.

  tt-project/harness/bin/fasth3-cpu <python> -I tt-project/t1020/measure1020.py <out folder> [<out folder> ...]

Per clip <arm>_s<seed>.mp4 that has no <out>/m/<arm>_s<seed>.json yet:
  sharp_mean, sharp_p10, sharp_min: sharpness = variance of the 4-neighbour Laplacian of the luma at 672x384, per
      frame; the clip's mean, 10th percentile and minimum over its frames (the number the step-cache checks print);
  lufs, true_peak_db: integrated loudness and true peak of the clip's own audio track (ffmpeg ebur128);
  clipped: share of audio samples at or above 0.999 of full scale; audio_s: the track's length.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H = 672, 384


def sharp(path):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(path), "-vf", f"scale={W}:{H}",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
    lap = 4 * y[:, 1:-1, 1:-1] - y[:, :-2, 1:-1] - y[:, 2:, 1:-1] - y[:, 1:-1, :-2] - y[:, 1:-1, 2:]
    return lap.reshape(len(y), -1).var(axis=1)


def audio(path):
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-threads", "4", "-i", str(path), "-map", "0:a:0",
           "-af", "ebur128=peak=true", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    tail = err[err.rfind("Summary:"):] if "Summary:" in err else ""
    lufs = re.search(r"I:\s*(-?[0-9.]+|-inf) LUFS", tail)
    peak = re.search(r"Peak:\s*(-?[0-9.]+|-inf) dBFS", tail)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(path), "-map", "0:a:0", "-f", "f32le",
           "-ac", "1", "-ar", "48000", "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.float32)
    return {
        "lufs": float(lufs.group(1)) if lufs else None,
        "true_peak_db": float(peak.group(1)) if peak else None,
        "clipped": float((np.abs(x) >= 0.999).mean()) if len(x) else None,
        "audio_rms_db": float(10 * np.log10(max(float((x.astype(np.float64) ** 2).mean()), 1e-12))) if len(x) else None,
        "audio_s": round(len(x) / 48000, 3),
    }


def main(folders):
    for out in map(Path, folders):
        (out / "m").mkdir(exist_ok=True)
        for clip in sorted(out.glob("*_s*.mp4")):
            tag = clip.stem
            dst = out / "m" / f"{tag}.json"
            if not re.fullmatch(r"[A-Za-z]+_s\d+", tag) or dst.exists():
                continue
            s = sharp(clip)
            rec = {"tag": tag, "frames": len(s), "sharp_mean": float(s.mean()), "sharp_p10": float(np.percentile(s, 10)),
                   "sharp_min": float(s.min()), "sharp_argmin": int(s.argmin()),
                   "sharp_frames": [round(float(v), 1) for v in s], **audio(clip)}
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            tmp.rename(dst)
            print(f"M {tag}: sharp {rec['sharp_mean']:.0f} (p10 {rec['sharp_p10']:.0f}), {rec['lufs']} LUFS, "
                  f"peak {rec['true_peak_db']} dB, clipped {rec['clipped']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
