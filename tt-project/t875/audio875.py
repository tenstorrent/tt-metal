#!/usr/bin/env python3
"""t875: the audio of one cell's clips, each judged by its own quality, the default and the arms measured alike,
raw (the pipeline's waveform) and after sulphur's served export (h3._pcm: audio_limit.lift to the mode's level,
audio_limit.limit, clip, s16le, AAC 192k), read from sulphur's checkout at HEAD and never written there.

usage: fasth3-cpu python_env/bin/python -I audio875.py <cell>
Reads   /home/smarton/fasth3/data/t875/out/<cell>/<arm>_s<seed>.mp4 and .audio.npy
Writes  /home/smarton/fasth3/data/t875/audio-<cell>.json and .txt, and the clip with the exported soundtrack
        as /home/smarton/fasth3/private/lowres-5seed-sheet/mp4/<cell>_<arm>_s<seed>.mp4

Flags: CLIPS (true peak over -0.1 dBTP or over 0.01 % of raw samples at full scale), NON-FINITE, NEAR SILENT
(under -40 LUFS or over half of the 50 ms frames under -60 dBFS), each on what a viewer hears (after export)
and on the raw track. Against the default of the same seed, after export (t863's rule): level when within
1 LU and neither loudness range nor crest factor under the default's by more than the default's own
seed-to-seed spread. Speech and sync are not measured: the prompt (a fox in a snowy meadow) has no speech.
"""
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t863")
from audio863 import RATE, db, measure_wave  # noqa: E402

R = Path("/home/smarton/fasth3/data/t875")
SHEET = Path("/home/smarton/fasth3/private/lowres-5seed-sheet")
SULPHUR = "/home/smarton/sulphur/ltx-server"
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1"]
LEVEL_LU = 1.0
EROS_LEVEL_DB = -15.0  # sulphur's h3.AUDIO_LEVEL_DB for the 10Eros-Max V1 files; every other mode: LIFT_TARGET_DB
SCALARS = ("lufs", "lra", "peak", "sample_peak", "rms", "clipped", "range_db", "crest_db", "events", "flatness")


def git(*a):
    return subprocess.run(["git", "-C", SULPHUR, *a], capture_output=True, text=True, check=True).stdout


def served_module():
    src = git("show", "HEAD:ltx_server/audio_limit.py")
    copy = R / "sulphur_export" / "audio_limit.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(src)
    spec = importlib.util.spec_from_file_location("sulphur_audio_limit", copy)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, dict(head=git("rev-parse", "--short=12", "HEAD").strip(), sha256=hashlib.sha256(src.encode()).hexdigest())


def slim(m):
    env = np.array(m["env"])
    out = {k: m[k] for k in SCALARS}
    out.update(floor=m["pct"]["10"], silent=float((env < -60.0).mean()))
    return out


def flags(m, raw_clipped):
    f = []
    if m["peak"] > -0.1 or raw_clipped > 1e-4:
        f.append("CLIPS")
    if m["lufs"] < -40.0 or m["silent"] > 0.5:
        f.append("NEAR SILENT")
    return f


def one(stem, key, mod, target):
    x = np.load(stem + ".audio.npy").astype(np.float32)
    x = x.reshape(-1, x.shape[-1])[:2]
    bad = int((~np.isfinite(x)).sum())
    raw = slim(measure_wave(x.astype(np.float64), stem + ".mp4", stem))
    a = mod.lift(x, RATE, target)
    b = mod.limit(a, RATE)
    pcm = np.ascontiguousarray((np.clip(b, -1.0, 1.0).T * 32767.0).astype("<i2")).tobytes()
    m4a = R / "tmp" / f"{key}.m4a"
    mp4 = SHEET / "mp4" / f"{key}.mp4"
    subprocess.run(FF + ["-f", "s16le", "-ar", str(RATE), "-ac", str(x.shape[0]), "-i", "pipe:0", "-c:a", "aac", "-b:a", "192k",
                         "-ac", "2", str(m4a)], input=pcm, check=True)
    subprocess.run(FF + ["-i", stem + ".mp4", "-i", str(m4a), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                         "-movflags", "+faststart", str(mp4)], check=True)
    m4a.unlink()
    out = subprocess.run(FF + ["-i", str(mp4), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "pipe:1"], capture_output=True, check=True).stdout
    y = np.frombuffer(out, dtype="<f4").reshape(-1, 2).T.astype(np.float64)
    ex = slim(measure_wave(y, str(mp4), str(mp4)[:-4]))
    lift = float(20.0 * np.log10(np.abs(a).max() / max(np.abs(x).max(), 1e-12)))
    ex.update(lift_db=lift, lift_at_bound=bool(lift >= mod.LIFT_MAX_DB - 1e-3), limited=float((np.abs(b) < np.abs(a) * 0.9999).mean()))
    fl = flags(ex, raw["clipped"]) + [f"raw {f}" for f in flags(raw, raw["clipped"]) if f != "CLIPS"] + ([f"{bad} NON-FINITE"] if bad else [])
    return dict(raw=raw, export=ex, flags=fl)


def verdict(d_lufs, a, b, spread):
    quiet = d_lufs < -LEVEL_LU
    flat = b["lra"] < a["lra"] - spread["lra"] or b["crest_db"] < a["crest_db"] - spread["crest_db"]
    if quiet and flat:
        return "still quieter and loses dynamics"
    if quiet:
        return "still quieter"
    if flat:
        return "loses dynamics"
    return "level" if d_lufs <= LEVEL_LU else "louder"


def main():
    cell = sys.argv[1]
    src = R / "out" / cell
    (SHEET / "mp4").mkdir(parents=True, exist_ok=True)
    (R / "tmp").mkdir(parents=True, exist_ok=True)
    mod, source = served_module()
    target = EROS_LEVEL_DB if cell.startswith("eros") else float(mod.LIFT_TARGET_DB)
    rates = {json.loads(l).get("sampling_rate") for l in (src / "results.jsonl").read_text().splitlines()} - {None}
    if rates != {RATE}:
        raise SystemExit(f"{cell}: sampling rates {rates}, the measures assume {RATE}")
    got = {}  # arm -> seed -> numbers
    for mp4 in sorted(src.glob("f*_k*_s*.mp4")):
        if ".tmp" in mp4.name:
            continue
        arm, seed = re.fullmatch(r"(f\d+_k\d+(?:s\d+)?)_s(\d+)", mp4.stem).groups()
        got.setdefault(arm, {})[int(seed)] = one(str(mp4)[:-4], f"{cell}_{arm}_s{seed}", mod, target)
    base_arm = next(a for a in got if a.endswith("_k0"))
    base = got[base_arm]
    spread = {}
    for k in ("lra", "crest_db"):
        v = [c["export"][k] for c in base.values()]
        spread[k] = float(np.mean([abs(p - q) for i, p in enumerate(v) for q in v[i + 1:]])) if len(v) > 1 else 0.0
    lines = [
        f"audio, {cell}: raw (the pipeline's waveform) and after sulphur's export (lift to {target:g} dB, limiter to "
        f"{20 * np.log10(mod.LIMIT_CEILING):.0f} dBFS, AAC 192k; ltx-server {source['head']}, audio_limit.py sha256 {source['sha256'][:12]})",
        f"against the default of the same seed after export: level = within {LEVEL_LU:g} LU and loudness range and crest not under "
        f"the default's by more than its seed-to-seed spread (LRA {spread['lra']:.1f} LU, crest {spread['crest_db']:.1f} dB)",
        "arm seed | raw: LUFS  peak dBTP  clipped %  floor dBFS  silent % | exported: LUFS  LRA  peak dBTP  crest dB  lift dB  limited % | "
        "exported minus default LU, verdict | flags",
    ]
    summary = {}
    for arm in sorted(got, key=lambda a: (a != base_arm, a)):
        d_all, verds = [], []
        for seed, c in sorted(got[arm].items()):
            r, e = c["raw"], c["export"]
            tail = ""
            if arm != base_arm and seed in base:
                d = e["lufs"] - base[seed]["export"]["lufs"]
                c["d_lufs"], c["d_raw_lufs"] = d, r["lufs"] - base[seed]["raw"]["lufs"]
                c["verdict"] = verdict(d, base[seed]["export"], e, spread)
                d_all.append(d)
                verds.append(c["verdict"])
                tail = f"{d:+.1f} (raw {c['d_raw_lufs']:+.1f}), {c['verdict']}"
            lines.append(
                f"{arm:10} s{seed} | {r['lufs']:6.1f} {r['peak']:6.1f} {100 * r['clipped']:6.3f} {r['floor']:7.1f} {100 * r['silent']:5.1f} | "
                f"{e['lufs']:6.1f} {e['lra']:5.1f} {e['peak']:6.1f} {e['crest_db']:5.1f} {e['lift_db']:5.1f}{'*' if e['lift_at_bound'] else ' '} "
                f"{100 * e['limited']:5.2f} | {tail} | {'; '.join(c['flags'])}"
            )
        s = dict(
            n=len(got[arm]), raw_lufs=float(np.mean([c["raw"]["lufs"] for c in got[arm].values()])),
            export_lufs=float(np.mean([c["export"]["lufs"] for c in got[arm].values()])),
            flagged={str(seed): c["flags"] for seed, c in got[arm].items() if c["flags"]},
        )
        text = f"  {arm}: n={s['n']}, raw {s['raw_lufs']:.1f} LUFS, exported {s['export_lufs']:.1f} LUFS"
        if d_all:
            s.update(d_mean=float(np.mean(d_all)), d_min=float(min(d_all)), d_max=float(max(d_all)), level=verds.count("level"), verdicts=verds)
            text += f"; exported minus default {s['d_mean']:+.1f} LU (seeds {s['d_min']:+.1f} to {s['d_max']:+.1f}); level on {s['level']} of {len(verds)} seeds"
            if s["level"] < len(verds):
                text += " (" + ", ".join(f"s{seed}: {c['verdict']}" for seed, c in sorted(got[arm].items()) if c.get("verdict", "level") != "level") + ")"
        if s["flagged"]:
            text += "; flags: " + ", ".join(f"s{k}: {'/'.join(v)}" for k, v in sorted(s["flagged"].items()))
        summary[arm] = dict(s, text=text)
    lines += ["* the lift reached its +%g dB bound" % mod.LIFT_MAX_DB, "summary:"] + [summary[a]["text"] for a in summary]
    lines.append("no speech in this prompt: speech and sync not measured")
    (R / f"audio-{cell}.txt").write_text("\n".join(lines) + "\n")
    (R / f"audio-{cell}.json").write_text(json.dumps(dict(cell=cell, target=target, source=source, spread=spread, clips=got, summary=summary), indent=1))
    print("\n".join(lines))


main()
