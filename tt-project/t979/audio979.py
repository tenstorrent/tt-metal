"""t979: every clip's audio through sulphur's served H3 export, then each clip measured by its own quality (from t893's audio893.py).

The export is sulphur's code, read from its checkout with `git show` (nothing is written there) and copied to this
task's data folder: ltx_server/audio_limit.py lift() then limit(), called as ltx_server/h3.py _pcm does: lift to the
mode's level (10Eros-Max V1 files, Mystic among them: h3.AUDIO_LEVEL_DB, -15 dB) by at most +15 dB, limit peaks to -2 dBFS, clip, s16le, AAC 192k stereo. The
exported track is muxed with the clip's own picture (stream copy) into the sheet's mp4 folder and measured from the
decoded AAC.

Per clip, raw and exported: integrated loudness, loudness range and true peak (ffmpeg ebur128), clipped share
(samples at or above 0.999 of full scale), noise floor (10th percentile of 50 ms frame levels), range (99th minus 10th
percentile), crest, voiced share (frames with a clear pitch at 80-400 Hz: an upper bound for speech). The export also
gives the lift applied and whether it hit its +15 dB bound. First pass per Sol clip: cosine of its raw waveform and
the dense clip's of the same seed (reported, never a verdict).

Writes <root>/audio979.json (root: /home/smarton/fasth3/data/t979) and prints the table, each arm beside dense; a
rerun keeps what it has.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t979/audio979.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "t863")]
import cells979 as C  # noqa: E402
from audio863 import RATE, db, measure_wave, wave  # noqa: E402

SULPHUR = "/home/smarton/sulphur/ltx-server"
# The level sulphur's h3.py gives the 10Eros-Max V1 modes (AUDIO_LEVEL_DB = {m: -15.0 for m in EROS_V1_FILES}; Turbo
# and Mystic are both in it), not the module's LIFT_TARGET_DB (-18 dB) of the other modes.
LEVEL_DB = -15.0
AAC_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]  # h3.py:616
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "2"]
OUT = C.R / "audio979.json"
KEEP = ("seconds", "lufs", "lra", "peak", "sample_peak", "rms", "clipped", "range_db", "crest_db", "events", "flatness", "centroid_hz")


def git(*args):
    return subprocess.run(["git", "-C", SULPHUR, *args], capture_output=True, text=True, check=True).stdout


def served_module():
    head = git("rev-parse", "--short=12", "HEAD").strip()
    last = git("log", "-1", "--format=%h %ad %s", "--date=short", "--", "ltx_server/audio_limit.py").strip()
    src = git("show", "HEAD:ltx_server/audio_limit.py")
    copy = C.R / "sulphur_export" / "audio_limit.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(src)
    spec = importlib.util.spec_from_file_location("sulphur_audio_limit", copy)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, dict(tree=SULPHUR, head=head, audio_limit_last_commit=last, sha256=hashlib.sha256(src.encode()).hexdigest(), copy=str(copy))


def voiced(x, rate=16000, n=1024):  # audio828.py
    k = len(x) // n
    f = x[: k * n].reshape(k, n).astype(np.float64)
    f = f - f.mean(axis=1, keepdims=True)
    lev = 10 * np.log10((f**2).mean(axis=1) + 1e-12)
    w = np.hanning(n)
    ac = np.fft.irfft(np.abs(np.fft.rfft(f * w, 2 * n)) ** 2)[:, :n]
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * n)) ** 2)[:n]
    lo, hi = rate // 400, rate // 80
    peak = (ac[:, lo:hi] / (ac[:, :1] + 1e-12) / (wac[lo:hi] / wac[0])).max(axis=1)
    return float(((peak > 0.5) & (lev > np.percentile(lev, 10) + 10)).mean())


def mono16k(path):
    out = subprocess.run(FF + ["-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f4")


def numbers(x, media):
    m = measure_wave(x, media, media[:-4])
    out = {k: m[k] for k in KEEP}
    out.update(clipped=m["clipped"] * 100.0, floor=m["pct"]["10"], top=m["pct"]["99"], voiced=voiced(mono16k(media)) * 100.0)
    return out


def export(key, stem, mod):
    x = wave(stem).astype(np.float32)
    n = int(RATE * mod.LIFT_BLOCK_S)
    p = (x[:, : x.shape[-1] // n * n].astype(np.float64) ** 2).mean(axis=0).reshape(-1, n).mean(axis=1)
    p = p[p > 10.0 ** (mod.LIFT_GATE_DB / 10.0)]
    a = mod.lift(x, RATE, LEVEL_DB)  # as h3._pcm: lift, limit, clip, s16le
    b = mod.limit(a, RATE)
    pcm = np.ascontiguousarray((np.clip(b, -1.0, 1.0).T * 32767.0).astype("<i2")).tobytes()
    m4a = C.R / "export" / f"{key}.m4a"
    mp4 = C.SHEET / "mp4" / f"{key}.mp4"
    tmp = mp4.with_suffix(".tmp.mp4")
    subprocess.run(FF + ["-f", "s16le", "-ar", str(RATE), "-ac", str(x.shape[0]), "-i", "pipe:0", *AAC_ARGS, str(m4a)], input=pcm, check=True)
    subprocess.run(FF + ["-i", stem + ".mp4", "-i", str(m4a), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(mp4)
    out = subprocess.run(FF + ["-i", str(mp4), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "pipe:1"], capture_output=True, check=True).stdout
    y = np.frombuffer(out, dtype="<f4").reshape(-1, 2).T.astype(np.float64)
    m = numbers(y, str(mp4))
    lift_db = float(20.0 * np.log10(np.abs(a).max() / max(np.abs(x).max(), 1e-12)))
    m.update(
        target=LEVEL_DB, raw_level=float(10.0 * np.log10(p.mean())) if p.size else None, lift_db=lift_db,
        lift_at_bound=bool(lift_db >= mod.LIFT_MAX_DB - 1e-3),
        need_db=float(LEVEL_DB - 10.0 * np.log10(p.mean())) if p.size else None,  # the lift that would reach the level
        limiter_over_db=max(0.0, float(db(np.abs(a).max() ** 2) - 20.0 * np.log10(mod.LIMIT_CEILING))),
        limited_share=float((np.abs(b) < np.abs(a) * 0.9999).mean()),  # share of samples the limiter turned down
    )
    return m


def rate_of(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip()
    return int(out) if out else None


def cosine(a, b):
    x, y = wave(a), wave(b)
    n = min(x.shape[1], y.shape[1])
    x, y = x[:, :n].ravel(), y[:, :n].ravel()
    return float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-20))


def main():
    (C.R / "export").mkdir(parents=True, exist_ok=True)
    (C.SHEET / "mp4").mkdir(parents=True, exist_ok=True)
    mod, source = served_module()
    got = json.loads(OUT.read_text()) if OUT.exists() else {}
    clips = got.setdefault("clips", {})
    got["source"] = source
    todo = list(C.clips())
    for key, cell, arm, seed, stem in todo:
        mark = C.stamp(stem)
        if clips.get(key, {}).get("stem") == stem and clips[key].get("stamp") == mark and (C.SHEET / "mp4" / f"{key}.mp4").exists():
            continue
        track = rate_of(stem + ".mp4")
        if track != RATE:
            raise SystemExit(f"{key}: the clip's audio track is {track} Hz, expected {RATE}")
        raw = numbers(wave(stem), stem + ".mp4")
        clips[key] = dict(stem=stem, stamp=mark, cell=cell["id"], arm=arm, seed=seed, raw=raw, exp=export(key, stem, mod))
        e = clips[key]["exp"]
        print(f"[audio979] {key}: raw {raw['lufs']:.1f} LUFS floor {raw['floor']:.1f} | lift {e['lift_db']:.1f}{'*' if e['lift_at_bound'] else ''} dB | "
              f"served {e['lufs']:.1f} LUFS, range {e['lra']:.1f} LU, peak {e['peak']:.1f} dBTP, clipped {e['clipped']:.4f}%, floor {e['floor']:.1f} dBFS, "
              f"voiced {e['voiced']:.1f}%", flush=True)
        C.save(OUT, got)
    stems = {key: stem for key, _, _, _, stem in todo}
    pairs = got["pairs"] = {}  # first pass: raw waveform cosine of a Sol clip against dense of the same seed
    for key, cell, arm, seed, stem in todo:
        ref = C.key(cell, C.REF, seed)
        if arm != C.REF and ref in stems:
            pairs[key] = cosine(stems[ref], stem)
    C.save(OUT, got)

    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    seeds = C.seeds()
    for c in C.cells():
        print(f"{c['id']} ({c['title']})")
        for arm in C.ARMS:
            rs = [clips[C.key(c, arm, s)] for s in seeds if C.key(c, arm, s) in clips]
            if not rs:
                continue
            ex, raw = [r["exp"] for r in rs], [r["raw"] for r in rs]
            line = (f"  {arm:8s} n={len(rs)}: raw {mean([r['lufs'] for r in raw]):.1f} LUFS (min {min(r['lufs'] for r in raw):.1f}) | served {mean([e['lufs'] for e in ex]):.1f} LUFS "
                    f"(min {min(e['lufs'] for e in ex):.1f}), lift at its bound on {sum(e['lift_at_bound'] for e in ex)}, range {mean([e['lra'] for e in ex]):.1f} LU, "
                    f"peak max {max(e['peak'] for e in ex):.1f} dBTP, clipped max {max(e['clipped'] for e in ex):.4f}%, floor {mean([e['floor'] for e in ex]):.1f} dBFS, "
                    f"top-floor {mean([e['range_db'] for e in ex]):.1f} dB, voiced {mean([e['voiced'] for e in ex]):.1f}%")
            if arm != C.REF:
                both = [s for s in seeds if C.key(c, arm, s) in clips and C.key(c, C.REF, s) in clips]
                gap = lambda part: mean([clips[C.key(c, arm, s)][part]["lufs"] - clips[C.key(c, C.REF, s)][part]["lufs"] for s in both])
                cos = [pairs[C.key(c, arm, s)] for s in seeds if C.key(c, arm, s) in pairs]
                if both:
                    line += f" | against dense, same seeds: raw {gap('raw'):+.1f} LU, served {gap('exp'):+.1f} LU"
                if cos:
                    line += f"; first pass: raw waveform cosine mean {mean(cos):.3f} (min {min(cos):.3f})"
            print(line)


if __name__ == "__main__":
    main()
