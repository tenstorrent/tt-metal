"""t863: every clip's raw audio through sulphur's served H3 export, then dense and arm measured alike.

From t853's export853.py (the export and the verdict rule are its own, unchanged). The export is sulphur's code, read
from its checkout with `git show` (nothing is written there) and copied to this task's data folder:
ltx_server/audio_limit.py lift() then limit(), called as ltx_server/h3.py _pcm does: lift to the model's level
(10Eros-Max V1: -15 dB) by at most +15 dB, limit peaks to -2 dBFS, clip, s16le, AAC 192k stereo. The exported track is
muxed with the clip's own picture (stream copy) for the page and measured from the decoded AAC.

Verdict per pair (the coordinator's rule, as in #853): 'level with dense after export' when the integrated loudness is
within 1 LU of dense and neither loudness range nor crest factor is below dense by more than the dense seed-to-seed
spread (mean over this task's prompts, after export).

Writes /home/smarton/fasth3/data/t863/audio863.json and the page's mp4 files.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t863/export863.py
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
sys.path.insert(0, str(HERE))
from audio863 import OUT, RATE, compare, db, measure_wave  # noqa: E402

SULPHUR = "/home/smarton/sulphur/ltx-server"
SHEET = Path("/home/smarton/fasth3/private/sol-audio-cause")
CLIPS = OUT / "out" / "v1"
TARGET_DB = -15.0  # h3.py:135, 10Eros-Max V1
AAC_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]  # h3.py:616
LEVEL_LU = 1.0
ARMS = ["dense", "card13", "d3", "ns"]
SEEDS = (0, 1)
GROUP = {"fox": "sound events (fox)", "ex1": "speech", "ex3": "speech", "ex5": "speech", "music": "music"}
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1"]


def git(*args):
    return subprocess.run(["git", "-C", SULPHUR, *args], capture_output=True, text=True, check=True).stdout


def served_module():
    head = git("rev-parse", "--short=12", "HEAD").strip()
    last = git("log", "-1", "--format=%h %ad %s", "--date=short", "--", "ltx_server/audio_limit.py").strip()
    src = git("show", "HEAD:ltx_server/audio_limit.py")
    copy = OUT / "sulphur_export" / "audio_limit.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(src)
    spec = importlib.util.spec_from_file_location("sulphur_audio_limit", copy)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, dict(tree=SULPHUR, head=head, audio_limit_last_commit=last, sha256=hashlib.sha256(src.encode()).hexdigest(), copy=str(copy))


def raw_wave(stem):
    x = np.load(stem + ".npy").astype(np.float32)
    return x.reshape(-1, x.shape[-1])[:2]


def export(key, stem, mod):
    x = raw_wave(stem)
    n = int(RATE * mod.LIFT_BLOCK_S)
    p = (x[:, : x.shape[-1] // n * n].astype(np.float64) ** 2).mean(axis=0).reshape(-1, n).mean(axis=1)
    p = p[p > 10.0 ** (mod.LIFT_GATE_DB / 10.0)]
    a = mod.lift(x, RATE, TARGET_DB)  # as h3._pcm: lift, limit, clip, s16le
    b = mod.limit(a, RATE)
    pcm = np.ascontiguousarray((np.clip(b, -1.0, 1.0).T * 32767.0).astype("<i2")).tobytes()
    m4a = OUT / "export" / f"{key}.m4a"
    mp4 = SHEET / "mp4" / f"{key}.mp4"
    subprocess.run(FF + ["-f", "s16le", "-ar", str(RATE), "-ac", str(x.shape[0]), "-i", "pipe:0", *AAC_ARGS, str(m4a)], input=pcm, check=True)
    subprocess.run(FF + ["-i", stem + ".mp4", "-i", str(m4a), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                         "-movflags", "+faststart", str(mp4)], check=True)
    out = subprocess.run(FF + ["-i", str(mp4), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "pipe:1"], capture_output=True, check=True).stdout
    y = np.frombuffer(out, dtype="<f4").reshape(-1, 2).T.astype(np.float64)
    m = measure_wave(y, str(mp4), str(mp4)[:-4])
    lift_db = float(20.0 * np.log10(np.abs(a).max() / np.abs(x).max()))
    m.update(
        target=TARGET_DB, raw_level=float(10.0 * np.log10(p.mean())) if p.size else None, lift_db=lift_db,
        lift_at_bound=bool(lift_db >= mod.LIFT_MAX_DB - 1e-3),
        need_db=float(TARGET_DB - 10.0 * np.log10(p.mean())) if p.size else None,  # the lift that would reach the level
        limiter_over_db=max(0.0, float(db(np.abs(a).max() ** 2) - 20.0 * np.log10(mod.LIMIT_CEILING))),  # lifted peak over the ceiling
        limited_share=float((np.abs(b) < np.abs(a) * 0.9999).mean()),  # share of samples the limiter turned down
    )
    return m


def verdict(d_lufs, a, b, spread):
    quiet = d_lufs < -LEVEL_LU
    flat = b["lra"] < a["lra"] - spread["lra"] or b["crest_db"] < a["crest_db"] - spread["crest_db"]
    if quiet and flat:
        return "still quieter and loses dynamics"
    if quiet:
        return "still quieter"
    if flat:
        return "loses dynamics"
    return "level with dense after export" if d_lufs <= LEVEL_LU else "louder than dense after export"


def main():
    prompts = json.loads((HERE / "prompts.json").read_text())
    (OUT / "export").mkdir(parents=True, exist_ok=True)
    (SHEET / "mp4").mkdir(parents=True, exist_ok=True)
    mod, source = served_module()
    raw, ex, info = {}, {}, {}
    for arm in ARMS:
        for prompt in prompts:
            for seed in SEEDS:
                stem = str(CLIPS / arm / f"{prompt}_s{seed}")
                if not (Path(stem + ".mp4").exists() and Path(stem + ".npy").exists()):
                    continue
                key = f"{arm}_{prompt}_s{seed}"
                x = raw_wave(stem).astype(np.float64)
                raw[key] = measure_wave(x, stem + ".mp4", stem)
                ex[key] = export(key, stem, mod)
                info[key] = dict(arm=arm, prompt=prompt, seed=seed, group=GROUP[prompt])

    keys = ("lufs", "lra", "crest_db", "range_db")
    per_prompt = {}
    for prompt in prompts:
        a, b = f"dense_{prompt}_s0", f"dense_{prompt}_s1"
        if a in ex and b in ex:
            per_prompt[prompt] = dict(
                exp={k: abs(ex[b][k] - ex[a][k]) for k in keys}, raw={k: abs(raw[b][k] - raw[a][k]) for k in keys},
                top=abs(raw[b]["pct"]["99"] - raw[a]["pct"]["99"]),
            )
    spread = {k: float(np.mean([s["exp"][k] for s in per_prompt.values()])) for k in keys} if per_prompt else {k: 0.0 for k in keys}

    rows = []
    for key, i in info.items():
        base = f"dense_{i['prompt']}_s{i['seed']}"
        if i["arm"] == "dense" or base not in ex:
            continue
        a, b, ra, rb = ex[base], ex[key], raw[base], raw[key]
        rows.append(dict(
            id=key, base=base, clip=key, arm=i["arm"], prompt=i["prompt"], seed=i["seed"], group=i["group"],
            raw_d=rb["lufs"] - ra["lufs"], exp_d=b["lufs"] - a["lufs"], lra_d=b["lra"] - a["lra"], crest_d=b["crest_db"] - a["crest_db"],
            range_d=b["range_db"] - a["range_db"], raw_range_d=rb["range_db"] - ra["range_db"],
            raw_top_d=rb["pct"]["99"] - ra["pct"]["99"], raw_bed_d=rb["pct"]["10"] - ra["pct"]["10"],
            exp_top_d=b["pct"]["99"] - a["pct"]["99"], exp_bed_d=b["pct"]["10"] - a["pct"]["10"],
            events_d=b["events"] - a["events"], raw_cmp=compare(ra, rb), exp_cmp=compare(a, b),
            verdict=verdict(b["lufs"] - a["lufs"], a, b, spread),
        ))
    groups = []
    for arm in ARMS[1:]:
        for group in dict.fromkeys(GROUP.values()):
            rs = [r for r in rows if r["arm"] == arm and r["group"] == group]
            if not rs:
                continue
            mean = lambda k: float(np.mean([r[k] for r in rs]))
            side = lambda which, src, f: float(np.mean([f(src[r[which]]) for r in rs]))
            count = lambda word: sum(word in r["verdict"] for r in rs)
            groups.append(dict(
                arm=arm, group=group, cells=len(rs), level=count("level with"), quieter=count("quieter"), flatter=count("loses dynamics"),
                louder=count("louder"), **{k: mean(k) for k in ("raw_d", "exp_d", "lra_d", "crest_d", "range_d", "raw_range_d", "raw_top_d", "raw_bed_d", "exp_top_d", "exp_bed_d", "events_d")},
                dense_raw_range=side("base", raw, lambda c: c["range_db"]), arm_raw_range=side("clip", raw, lambda c: c["range_db"]),
                dense_exp_range=side("base", ex, lambda c: c["range_db"]), arm_exp_range=side("clip", ex, lambda c: c["range_db"]),
                dense_raw_lufs=side("base", raw, lambda c: c["lufs"]), arm_raw_lufs=side("clip", raw, lambda c: c["lufs"]),
                dense_exp_lufs=side("base", ex, lambda c: c["lufs"]), arm_exp_lufs=side("clip", ex, lambda c: c["lufs"]),
                dense_at_bound=sum(ex[r["base"]]["lift_at_bound"] for r in rs), arm_at_bound=sum(ex[r["clip"]]["lift_at_bound"] for r in rs),
            ))
    tmp = OUT / "audio863.json.tmp"
    tmp.write_text(json.dumps(dict(source=source, info=info, raw=raw, exp=ex, rows=rows, groups=groups, spread=spread, per_prompt=per_prompt, level_lu=LEVEL_LU), indent=0))
    tmp.rename(OUT / "audio863.json")

    print("source", source)
    print("clips", len(ex), "pairs", len(rows), "spread", {k: round(v, 2) for k, v in spread.items()})
    star = lambda c: f"{c['lift_db']:.1f}" + ("*" if c["lift_at_bound"] else "")
    for key in ex:
        r, e = raw[key], ex[key]
        print(f"{key:20s} raw {r['lufs']:6.1f} LUFS range {r['range_db']:4.1f} top {r['pct']['99']:6.1f} bed {r['pct']['10']:6.1f} | lift {star(e):>5s} need {e['need_db']:5.1f} "
              f"| exp {e['lufs']:6.1f} lra {e['lra']:4.1f} crest {e['crest_db']:4.1f} range {e['range_db']:4.1f} peak {e['peak']:5.1f} clip {e['clipped'] * 100:.3f}% events {e['events']}")
    for r in rows:
        print(f"{r['id']:20s} raw {r['raw_d']:+5.1f} exp {r['exp_d']:+5.1f} lra {r['lra_d']:+5.1f} crest {r['crest_d']:+5.1f} range raw {r['raw_range_d']:+5.1f} exp {r['range_d']:+5.1f} "
              f"top {r['raw_top_d']:+5.1f} bed {r['raw_bed_d']:+5.1f} | {r['verdict']}")
    for g in groups:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in g.items()})


if __name__ == "__main__":
    main()
