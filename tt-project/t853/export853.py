"""t853 (user msg #1202): every cell's raw audio through sulphur's served H3 export, then dense and arm measured alike.

The export is sulphur's own code, read from its checkout with `git show` (nothing is written there) and copied to
this task's data folder: ltx_server/audio_limit.py lift() then limit(), called as ltx_server/h3.py _pcm does
(h3.py:703-719): lift to the model's level (10Eros-Max V1 -15 dB, h3.py:135; any other H3 mode -18 dB, h3.py:147)
by at most +15 dB, limit peaks to -2 dBFS, clip, s16le, AAC 192k stereo (h3.py:616). The exported track is muxed
with the clip's own picture (stream copy) for the sheet and measured from the decoded AAC.

Verdict per cell (the coordinator's rule): 'level with dense after export' when the integrated loudness is within
1 LU of dense and neither loudness range nor crest factor is below dense by more than the dense seed-to-seed spread.

Run after audio853.py: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t853/export853.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audio853 import OUT, RATE, db, measure_wave  # noqa: E402

SULPHUR = "/home/smarton/sulphur/ltx-server"
SHEET = Path("/home/smarton/fasth3/private/audio-export-sheet")
LEVEL_DB = {"eros": -15.0, "lowres": -15.0, "hyperflow": -18.0}  # h3.py:135 and :147; the low-res cells are 10Eros-Max
AAC_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]  # h3.py:616
LEVEL_LU = 1.0
MODEL = {"eros": "10Eros-Max", "hyperflow": "HyperFlow"}
SECONDS = {158: "6 s", 243: "10 s"}
TASK = {"t2v": "text", "fl2v": "image"}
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


def safe(key):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def raw_wave(stem):
    for suffix in (".npy", ".audio.npy"):
        if Path(stem + suffix).exists():
            x = np.load(stem + suffix).astype(np.float32)
            return x.reshape(-1, x.shape[-1])[:2]
    raise FileNotFoundError(stem)


def export(key, clip, mod):
    x = raw_wave(clip["stem"])
    target = LEVEL_DB[key.split("_")[0]]
    n = int(RATE * mod.LIFT_BLOCK_S)
    p = (x[:, : x.shape[-1] // n * n].astype(np.float64) ** 2).mean(axis=0).reshape(-1, n).mean(axis=1)
    p = p[p > 10.0 ** (mod.LIFT_GATE_DB / 10.0)]
    a = mod.lift(x, RATE, target)  # as h3._pcm: lift, limit, clip, s16le
    b = mod.limit(a, RATE)
    pcm = np.ascontiguousarray((np.clip(b, -1.0, 1.0).T * 32767.0).astype("<i2")).tobytes()
    m4a = OUT / "export" / f"{safe(key)}.m4a"
    mp4 = SHEET / "mp4" / f"{safe(key)}.mp4"
    subprocess.run(FF + ["-f", "s16le", "-ar", str(RATE), "-ac", str(x.shape[0]), "-i", "pipe:0", *AAC_ARGS, str(m4a)], input=pcm, check=True)
    subprocess.run(FF + ["-i", clip["stem"] + ".mp4", "-i", str(m4a), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                         "-movflags", "+faststart", str(mp4)], check=True)
    out = subprocess.run(FF + ["-i", str(mp4), "-vn", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "pipe:1"], capture_output=True, check=True).stdout
    y = np.frombuffer(out, dtype="<f4").reshape(-1, 2).T.astype(np.float64)
    m = measure_wave(y, str(mp4), str(mp4)[:-4])
    lift_db = float(20.0 * np.log10(np.abs(a).max() / np.abs(x).max()))
    m.update(
        target=target, raw_level=float(10.0 * np.log10(p.mean())) if p.size else None, lift_db=lift_db,
        lift_at_bound=bool(lift_db >= mod.LIFT_MAX_DB - 1e-3),
        need_db=float(target - 10.0 * np.log10(p.mean())) if p.size else None,  # the lift that would reach the level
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


def row(cells, tag="td"):
    return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


def main():
    data = json.loads((OUT / "audio853.json").read_text())
    raw, pairs = data["clips"], data["pairs"]
    (OUT / "export").mkdir(parents=True, exist_ok=True)
    (SHEET / "mp4").mkdir(parents=True, exist_ok=True)
    mod, source = served_module()
    ex = {key: export(key, clip, mod) for key, clip in raw.items()}

    spread = {}
    for model in MODEL:
        ss = [s for s in data["spread"] if s["cell"].startswith(model)]
        spread[model] = {k: float(np.mean([abs(ex[s["b"]][k] - ex[s["a"]][k]) for s in ss])) for k in ("lufs", "lra", "crest_db", "range_db")}
    rows, by_arm = [], {}
    for p in pairs:
        a, b, ra, rb = ex[p["base"]], ex[p["clip"]], raw[p["base"]], raw[p["clip"]]
        r = dict(id=p["id"], base=p["base"], clip=p["clip"], arm=p["arm"] if p["group"] == "sol" else "low-res",
                 cell=f"{MODEL[p['model']]}, {SECONDS[p['frames']]}, {TASK[p['task']]}, seed {p['seed']}" + ("" if p["group"] == "sol" else f", {p['arm']}"),
                 raw_d=rb["lufs"] - ra["lufs"], exp_d=b["lufs"] - a["lufs"], lra_d=b["lra"] - a["lra"], crest_d=b["crest_db"] - a["crest_db"],
                 range_d=b["range_db"] - a["range_db"],
                 # arithmetic only, not used for the verdict: the gap if the lift had no bound (both land on the same
                 # lift level; what is left is how LUFS weighs the two tracks; the limiter is ignored)
                 free_d=(rb["lufs"] - b["raw_level"]) - (ra["lufs"] - a["raw_level"]), verdict=verdict(b["lufs"] - a["lufs"], a, b, spread[p["model"]]))
        rows.append(r)
        by_arm.setdefault(r["arm"], []).append(r)
    arms = []
    for arm, rs in by_arm.items():
        count = lambda word: sum(word in r["verdict"] for r in rs)
        arms.append(dict(arm=arm, cells=len(rs), raw_d=float(np.mean([r["raw_d"] for r in rs])), exp_d=float(np.mean([r["exp_d"] for r in rs])),
                         lra_d=float(np.mean([r["lra_d"] for r in rs])), crest_d=float(np.mean([r["crest_d"] for r in rs])),
                         range_d=float(np.mean([r["range_d"] for r in rs])), level=count("level with"), quieter=count("quieter"),
                         flatter=count("loses dynamics"), louder=count("louder"), free_d=float(np.mean([r["free_d"] for r in rs])),
                         dense_need=float(np.mean([ex[r["base"]]["need_db"] for r in rs])), arm_need=float(np.mean([ex[r["clip"]]["need_db"] for r in rs])),
                         dense_at_bound=sum(ex[r["base"]]["lift_at_bound"] for r in rs), arm_at_bound=sum(ex[r["clip"]]["lift_at_bound"] for r in rs),
                         limited=sum(ex[r["clip"]]["limiter_over_db"] > 0 for r in rs)))
    bound = sum(c["lift_at_bound"] for c in ex.values())
    limited = sum(c["limiter_over_db"] > 0 for c in ex.values())
    need = [c["need_db"] for c in ex.values()]
    summary = dict(clips=len(ex), lift_at_bound=bound, need_db=[min(need), max(need)], limiter_hit=limited, worst_peak=max(c["peak"] for c in ex.values()),
                   worst_clipped=max(c["clipped"] for c in ex.values()), lufs=[min(c["lufs"] for c in ex.values()), max(c["lufs"] for c in ex.values())])
    (OUT / "export853.json").write_text(json.dumps(dict(source=source, clips=ex, rows=rows, arms=arms, spread=spread, summary=summary), indent=0))

    f1 = lambda v: "%.1f" % v
    two = lambda a, b, k: f"{a[k]:.1f} / {b[k]:.1f}"
    h = ["<!doctype html><meta charset='utf-8'><title>H3 audio after the served export</title>",
         "<style>body{font:14px sans-serif;max-width:1250px;margin:20px auto;padding:0 12px}table{border-collapse:collapse;margin:8px 0}"
         "td,th{border:1px solid #ccc;padding:3px 6px;text-align:right;font-size:12px}td:first-child,th:first-child{text-align:left}"
         "h2{margin-top:30px;border-top:2px solid #888;padding-top:10px}.n{color:#555;font-size:12.5px}.q{background:#fde3e3}.l{background:#e3f5e3}"
         ".v{display:inline-block;margin:4px 12px 4px 0;font-size:12.5px}video{display:block;width:560px;background:#000}</style>",
         "<h1>Sol and low-res audio after sulphur's served export</h1>",
         f"<p class='n'>FastH3 task 853, 27 Nov 2026 (PST), for user message 1202. Export code: sulphur ltx-server at {source['head']}, "
         f"ltx_server/audio_limit.py (last changed by {source['audio_limit_last_commit']}), called as ltx_server/h3.py _pcm calls it: one clip-wide "
         "lift toward the model's level (10Eros-Max V1 -15 dB, HyperFlow -18 dB) of at most +15 dB, then the peak limiter at -2 dBFS, then AAC 192k. "
         "Every number below is measured on the decoded AAC of the exported clip; the picture is the clip's own, copied.</p>",
         f"<p><b>{bound} of {len(ex)} clips needed more than the lift's +15 dB bound</b>, so they got exactly +15 dB and stay under the target; "
         f"the limiter turned down {limited} of {len(ex)}. After export the clips sit at {summary['lufs'][0]:.1f} to {summary['lufs'][1]:.1f} LUFS, "
         f"highest true peak {summary['worst_peak']:.1f} dBTP, clipped samples at most {summary['worst_clipped'] * 100:.3f}%.</p>",
         f"<p class='n'>Rule: 'level with dense after export' = integrated loudness within {LEVEL_LU:g} LU of dense, and neither loudness range nor "
         "crest factor below dense by more than the dense seed-to-seed spread after export ("
         + "; ".join(f"{MODEL[m]}: loudness {s['lufs']:.1f} LU, loudness range {s['lra']:.1f} LU, crest {s['crest_db']:.1f} dB, "
                     f"99th-10th range {s['range_db']:.1f} dB" for m, s in spread.items()) + "). The low-res cells have one seed only.</p>",
         f"<p>So the export raises dense and arm by the same 15 dB and the gap stays. Reaching the level would have taken +{min(need):.1f} to "
         f"+{max(need):.1f} dB. Where the gap shrinks a little, the limiter turned down the dense clip's peaks.</p>",
         "<h3>Per arm</h3><table>",
         row(["arm", "cells", "raw gap to dense (LU)", "gap after export (LU)", "level with dense", "still quieter", "loses dynamics", "louder",
              "loudness range gap (LU)", "crest gap (dB)", "99th-10th range gap (dB)", "lift at its +15 dB bound: dense / arm", "lift needed to reach the level (dB): dense / arm",
              "gap if the lift had no bound (LU, arithmetic)", "arm clips the limiter turned down"], "th")]
    for a in arms:
        h.append(row([a["arm"], a["cells"], "%+.1f" % a["raw_d"], "%+.1f" % a["exp_d"], a["level"], a["quieter"], a["flatter"], a["louder"],
                      "%+.1f" % a["lra_d"], "%+.1f" % a["crest_d"], "%+.1f" % a["range_d"], f"{a['dense_at_bound']} / {a['arm_at_bound']}", f"{a['dense_need']:.1f} / {a['arm_need']:.1f}", "%+.1f" % a["free_d"], a["limited"]]))
    h += ["</table><h3>Arm by cell (dense or default / arm)</h3><table>",
          row(["cell", "arm", "raw loudness (LUFS)", "raw gap (LU)", "lift applied (dB, * at bound)", "lift needed (dB)", "limiter: lifted peak over -2 dBFS (dB)",
               "loudness after export (LUFS)", "gap after export (LU)", "loudness range (LU)", "crest factor (dB)", "99th-10th range (dB)",
               "true peak (dBTP)", "clipped (%)", "noise floor (dB, 10th pct of 50 ms levels)", "verdict"], "th")]
    star = lambda c: f"{c['lift_db']:.1f}" + ("*" if c["lift_at_bound"] else "")
    for r in rows:
        a, b, ra, rb = ex[r["base"]], ex[r["clip"]], raw[r["base"]], raw[r["clip"]]
        cls = "l" if r["verdict"].startswith("level") else ("q" if "quieter" in r["verdict"] or "loses" in r["verdict"] else "")
        h.append(f"<tr class='{cls}'>" + row([f"<a href='#{safe(r['id'])}'>{r['cell']}</a>", r["arm"], two(ra, rb, "lufs"), "%+.1f" % r["raw_d"], f"{star(a)} / {star(b)}", two(a, b, "need_db"),
                      two(a, b, "limiter_over_db"), two(a, b, "lufs"), "%+.1f" % r["exp_d"], two(a, b, "lra"), two(a, b, "crest_db"), two(a, b, "range_db"),
                      two(a, b, "peak"), "%.3f / %.3f" % (a["clipped"] * 100, b["clipped"] * 100), f"{a['pct']['10']:.1f} / {b['pct']['10']:.1f}", r["verdict"]])[4:])
    h.append("</table><p class='n'>What the raw gap is made of (loudness over time, bands, the two tracks without the export): "
             "<a href='../sol-audio-level/index.html'>sol-audio-level</a>.</p>")
    for arm, rs in by_arm.items():
        h.append(f"<h2>{arm}</h2>")
        for r in rs:
            a, b = ex[r["base"]], ex[r["clip"]]
            h.append(f"<h3 id='{safe(r['id'])}'>{r['cell']}: {r['arm']} ({r['verdict']}, {r['exp_d']:+.1f} LU after export)</h3>")
            for name, key, c in (("dense or default", r["base"], a), (r["arm"], r["clip"], b)):
                h.append(f"<div class='v'><video controls preload='metadata' src='mp4/{safe(key)}.mp4'></video>{name}: {c['lufs']:.1f} LUFS after export, "
                         f"lift {star(c)} dB, loudness range {c['lra']:.1f} LU, crest {c['crest_db']:.1f} dB</div>")
    tmp = SHEET / "index.html.tmp"
    tmp.write_text("\n".join(h))
    os.replace(tmp, SHEET / "index.html")

    print("source", source)
    print("summary", summary, "spread", {m: {k: round(v, 1) for k, v in s.items()} for m, s in spread.items()})
    for r in rows:
        a, b = ex[r["base"]], ex[r["clip"]]
        print(f"{r['id']:28s} raw {r['raw_d']:+5.1f} exp {r['exp_d']:+5.1f} | lift {star(a):>5s}/{star(b):>5s} over {a['limiter_over_db']:4.1f}/{b['limiter_over_db']:4.1f} "
              f"| lufs {a['lufs']:6.1f}/{b['lufs']:6.1f} lra {a['lra']:4.1f}/{b['lra']:4.1f} crest {a['crest_db']:4.1f}/{b['crest_db']:4.1f} "
              f"range {a['range_db']:4.1f}/{b['range_db']:4.1f} peak {a['peak']:5.1f}/{b['peak']:5.1f} | {r['verdict']}")
    for a in arms:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in a.items()})


if __name__ == "__main__":
    main()
