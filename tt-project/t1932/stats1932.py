# stats1932.py (task 1932): level rows of a decoded track: samples, peak, clipped samples (at int16 full scale and
# at 0.999 of it), RMS in dB of full scale over the clip, integrated loudness (ffmpeg ebur128). No model.
# Use: python3 -I stats1932.py NAME=track.wav ...   (prints one STAT json line a track)
import json, re, subprocess, sys, wave
import numpy as np

for it in sys.argv[1:]:
    name, path = it.split("=", 1)
    w = wave.open(path, "rb")
    assert w.getsampwidth() == 2, path
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int32)
    row = {"name": name, "rate": w.getframerate(), "channels": w.getnchannels(), "samples": int(x.size),
           "seconds": round(w.getnframes() / w.getframerate(), 3), "peak": round(float(np.abs(x).max()) / 32768, 4),
           "clipped_full": int((np.abs(x) >= 32767).sum()), "clipped_999": int((np.abs(x) >= 0.999 * 32768).sum())}
    row["clipped_share_pct"] = round(100.0 * row["clipped_full"] / max(1, x.size), 4)
    v = x.astype(np.float64) / 32768
    row["db_rms"] = round(float(20 * np.log10(np.sqrt(np.mean(v * v)) + 1e-9)), 1)
    try:
        e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128", "-f", "null", "-"],
                           capture_output=True, text=True, timeout=120).stderr
        m = re.findall(r"I:\s+(-?[0-9.]+) LUFS", e)
        row["lufs"] = float(m[-1]) if m else None
    except Exception as ex:
        row["lufs"] = None
        row["lufs_error"] = repr(ex)[:80]
    print("STAT", json.dumps(row), flush=True)
