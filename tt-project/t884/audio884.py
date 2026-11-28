"""t884: each exported clip's audio, raw and after sulphur's served H3 export, and its picture against the other arms.

From t863's export863.py (measure_wave is its own). The export is sulphur's code, read from its checkout with
`git show` (nothing is written there): ltx_server/audio_limit.py lift() to the mode's level (audio_limit.LIFT_TARGET_DB
for "h3-10eros" and HyperFlow: neither is in h3.py's AUDIO_LEVEL_DB), then limit(), clip, s16le, AAC 192k stereo, as
h3.py _pcm and write_mp4 do. Per cell and seed: default and explicit against off (LUFS raw and exported, picture PSNR),
and default against explicit (the driver's md5 of the raw output, PSNR of the mp4s when they differ).

Writes /home/smarton/fasth3/data/t884/audio884.json.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t884/audio884.py [cell ...]
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t863"))
from audio863 import RATE, db, measure_wave  # noqa: E402

SULPHUR = "/home/smarton/sulphur/ltx-server"
OUT = Path("/home/smarton/fasth3/data/t884")
CELLS = ["eros158", "hyperflow158", "hyperflow243"]
ARMS = ["off", "default", "explicit"]
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1"]
KEYS = ("lufs", "lra", "peak", "sample_peak", "clipped", "crest_db", "range_db", "flatness", "events", "seconds")


def served_module():
    git = lambda *a: subprocess.run(["git", "-C", SULPHUR, *a], capture_output=True, text=True, check=True).stdout
    src = git("show", "HEAD:ltx_server/audio_limit.py")
    copy = OUT / "sulphur_export" / "audio_limit.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(src)
    spec = importlib.util.spec_from_file_location("sulphur_audio_limit", copy)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, dict(head=git("rev-parse", "--short=12", "HEAD").strip(), sha256=hashlib.sha256(src.encode()).hexdigest())


def raw_wave(stem):
    x = np.load(stem + ".audio.npy").astype(np.float32)
    return x.reshape(-1, x.shape[-1])[:2]


def export(stem, m4a, mod):
    x = raw_wave(stem)
    a = mod.lift(x, RATE, mod.LIFT_TARGET_DB)
    b = mod.limit(a, RATE)
    pcm = np.ascontiguousarray((np.clip(b, -1.0, 1.0).T * 32767.0).astype("<i2")).tobytes()
    subprocess.run(FF + ["-f", "s16le", "-ar", str(RATE), "-ac", str(x.shape[0]), "-i", "pipe:0",
                         "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(m4a)], input=pcm, check=True)
    out = subprocess.run(FF + ["-i", str(m4a), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "pipe:1"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(out, dtype="<f4").reshape(-1, 2).T.astype(np.float64)
    m = measure_wave(y, str(m4a), stem)
    lift_db = float(20.0 * np.log10(np.abs(a).max() / np.abs(x).max()))
    m.update(lift_db=lift_db, lift_at_bound=bool(lift_db >= mod.LIFT_MAX_DB - 1e-3),
             limiter_over_db=max(0.0, float(db(np.abs(a).max() ** 2) - 20.0 * np.log10(mod.LIMIT_CEILING))))
    return m


def psnr(a, b):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-threads", "1", "-i", a, "-i", b,
                          "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    hit = re.search(r"average:(\S+)", err)
    return hit[1] if hit else None


def main():
    mod, source = served_module()
    (OUT / "export").mkdir(parents=True, exist_ok=True)
    result = dict(source=source, target_db=mod.LIFT_TARGET_DB, clips={}, pairs=[])
    for cell in sys.argv[1:] or CELLS:
        folder = OUT / "out" / cell
        if not (folder / "results.jsonl").exists():
            print(f"{cell}: no results"); continue
        recs = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
        assert all(r.get("sampling_rate", RATE) == RATE for r in recs), "sampling rate"
        md5 = {(r["arm"], r["seed"], r["kind"]): (r["video_md5"], r["audio_md5"]) for r in recs}
        clips = {}
        for arm in ARMS:
            for mp4 in sorted(folder.glob(f"{arm}_s*.mp4")):
                stem, seed = str(mp4)[:-4], int(mp4.stem.split("_s")[1])
                raw = measure_wave(raw_wave(stem).astype(np.float64), str(mp4), stem)
                exp = export(stem, OUT / "export" / f"{cell}_{mp4.stem}.m4a", mod)
                clips[arm, seed] = dict(raw={k: raw[k] for k in KEYS}, exp={k: exp[k] for k in KEYS} | {
                    k: exp[k] for k in ("lift_db", "lift_at_bound", "limiter_over_db")}, mp4=str(mp4))
                result["clips"][f"{cell}_{arm}_s{seed}"] = clips[arm, seed]
                r, e = clips[arm, seed]["raw"], clips[arm, seed]["exp"]
                print(f"{cell:13s} {arm:8s} s{seed} raw {r['lufs']:6.1f} LUFS peak {r['sample_peak']:6.1f} clip {r['clipped'] * 100:.3f}% "
                      f"lra {r['lra']:4.1f} flat {r['flatness']:.2f} | lift {e['lift_db']:4.1f}{'*' if e['lift_at_bound'] else ' '} "
                      f"| exp {e['lufs']:6.1f} LUFS peak {e['peak']:5.1f} clip {e['clipped'] * 100:.3f}% lra {e['lra']:4.1f} crest {e['crest_db']:4.1f}")
        for (arm, seed), c in clips.items():
            for base in ("off", "explicit"):
                if arm == base or (base, seed) not in clips or (arm, base) == ("off", "explicit"):
                    continue
                o = clips[base, seed]
                same = md5.get((arm, seed, "timed")) == md5.get((base, seed, "timed"))
                row = dict(cell=cell, arm=arm, base=base, seed=seed, raw_d=c["raw"]["lufs"] - o["raw"]["lufs"],
                           exp_d=c["exp"]["lufs"] - o["exp"]["lufs"], lra_d=c["exp"]["lra"] - o["exp"]["lra"],
                           crest_d=c["exp"]["crest_db"] - o["exp"]["crest_db"], md5_equal=same, psnr=psnr(c["mp4"], o["mp4"]))
                result["pairs"].append(row)
                print(f"{cell:13s} {arm} - {base} s{seed}: raw {row['raw_d']:+5.1f} LU, exported {row['exp_d']:+5.1f} LU, lra {row['lra_d']:+5.1f}, "
                      f"crest {row['crest_d']:+5.1f}, raw output md5 equal {same}, picture PSNR {row['psnr']}")
        # the same arm and seed twice in one process (the untimed clip, then the timed one): are runs repeatable?
        for (arm, seed, kind), v in md5.items():
            if kind != "timed" and (arm, seed, "timed") in md5:
                print(f"{cell:13s} {arm} s{seed} untimed against timed: md5 equal {v == md5[arm, seed, 'timed']}")
    (OUT / "audio884.json").write_text(json.dumps(result, indent=0))


if __name__ == "__main__":
    main()
