"""audio1801.py OUT.json TOKEN=CLIP...   (task 1801; task 1781's audio1781b.sh and clip1781b.py in one file, resumable)
The sound track of each clip read by its own quality, for the audio line of RULE-1801.txt (silent, clipped, cut short):
- ffmpeg ebur128=peak=true: integrated loudness I (LUFS), range LRA (LU), true peak (dBFS)       (audio1781b.sh's read)
- ffmpeg astats=measure_perchannel=none: RMS level, noise floor, peak level (dB), peak count      (audio1781b.sh's read)
- the decoded track as float samples: samples at or over full scale (|x| >= 1.0), near it (|x| >= 0.98), the longest
  run at or over full scale, the peak (clip1781b.py's read); and its length in seconds, the video's length (frames /
  frame rate) and the seconds of digital silence (|x| < 0.0001) at the end of the track.
A token already in OUT.json is skipped. OUT.json: {token: {"has_audio", "i_lufs", "lra_lu", "true_peak_dbfs",
"rms_db", "noise_floor_db", "peak_db", "peak_count", "over", "near", "run", "peak", "samples", "channels", "rate",
"audio_s", "video_s", "tail_silence_s"}}; a figure that could not be read is null. Nothing is judged here:
rows1801.py reads the file. Run with python -I under fasth3-cpu (one ffmpeg at a time)."""
import json
import os
import re
import subprocess
import sys

import numpy as np

out_path = sys.argv[1]
out = {}
if os.path.exists(out_path):
    try:
        out = json.load(open(out_path))
    except Exception:
        out = {}


def num(pat, text):
    m = re.search(pat, text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def probe(c):
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,sample_rate,channels,nb_frames,r_frame_rate,duration", "-of", "json", c,
        ],
        capture_output=True,
        text=True,
    )  # fmt: skip
    a = v = None
    for s in json.loads(r.stdout or "{}").get("streams", []):
        if s.get("codec_type") == "audio" and a is None:
            a = s
        if s.get("codec_type") == "video" and v is None:
            v = s
    return a, v


def plain(d):
    """json has no inf: a level of -inf dB is written as null and its key is named in the list d["inf"]."""
    for k, val in list(d.items()):
        if isinstance(val, float) and (val != val or val in (float("inf"), float("-inf"))):
            d[k] = None
            d.setdefault("inf", []).append(k)
    return d


def read(c):
    a, v = probe(c)
    d = {"has_audio": a is not None, "video_s": None}
    if v:
        try:
            n, q = v["r_frame_rate"].split("/")
            d["video_s"] = round(int(v["nb_frames"]) * float(q) / float(n), 4)
        except Exception:
            try:
                d["video_s"] = round(float(v["duration"]), 4)
            except Exception:
                pass
    if not a:
        return d
    rate, ch = int(a["sample_rate"]), int(a["channels"])
    e = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", c, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        errors="replace",
    ).stderr
    e = e[e.rfind("Summary:") :] if "Summary:" in e else ""
    d["i_lufs"] = num(r"I:\s+(-?[0-9.]+|-?inf)\s+LUFS", e)
    d["lra_lu"] = num(r"LRA:\s+(-?[0-9.]+)\s+LU", e)
    d["true_peak_dbfs"] = num(r"Peak:\s+(-?[0-9.]+|-?inf)\s+dBFS", e)
    s = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            c,
            "-vn",
            "-af",
            "astats=measure_perchannel=none",
            "-f",
            "null",
            "-",
        ],  # fmt: skip
        capture_output=True,
        text=True,
        errors="replace",
    ).stderr
    d["rms_db"] = num(r"RMS level dB:\s+(-?[0-9.]+|-?inf)", s)
    d["noise_floor_db"] = num(r"Noise floor dB:\s+(-?[0-9.]+|-?inf)", s)
    d["peak_db"] = num(r"Peak level dB:\s+(-?[0-9.]+|-?inf)", s)
    d["peak_count"] = num(r"Peak count:\s+([0-9.]+)", s)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", c, "-vn", "-f", "f32le", "-acodec", "pcm_f32le", "-"], capture_output=True
    ).stdout
    x = np.abs(np.frombuffer(raw[: len(raw) // 4 * 4], dtype=np.float32))
    d.update(samples=int(x.size), channels=ch, rate=rate, audio_s=round(x.size / ch / rate, 4) if ch and rate else None)
    if not x.size:
        d.update(over=0, near=0, run=0, peak=0.0, tail_silence_s=None)
        return d
    over = x >= 1.0
    run = 0
    if over.any():  # the longest run of samples at or over full scale (interleaved channels, as clip1781b.py counts)
        edge = np.diff(np.concatenate(([0], over.astype(np.int8), [0])))
        run = int((np.flatnonzero(edge == -1) - np.flatnonzero(edge == 1)).max())
    loud = np.flatnonzero(x >= 1e-4)
    tail = (x.size - 1 - int(loud[-1])) / ch / rate if loud.size else x.size / ch / rate
    d.update(over=int(over.sum()), near=int((x >= 0.98).sum()), run=run, peak=round(float(x.max()), 4), tail_silence_s=round(tail, 4))  # fmt: skip
    return d


bad = 0
for arg in sys.argv[2:]:
    tok, clip = arg.split("=", 1)
    if tok in out:
        continue
    try:
        if not os.path.isfile(clip):
            raise RuntimeError("no clip")
        out[tok] = plain(read(clip))
        print("AUDIO %s %s" % (tok, json.dumps(out[tok])), flush=True)
    except Exception as ex:
        bad += 1
        print("FAILED %s: %s: %s" % (tok, type(ex).__name__, ex), flush=True)
        continue
    with open(out_path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
print("AUDIO1801 DONE rows %d, failed %d" % (len(out), bad))
sys.exit(1 if bad else 0)
