"""t853: the listening page for the Sol / low-res audio level question. CPU only; reads audio853.json and the clips.

Writes /home/smarton/fasth3/private/sol-audio-level/: per pair a plot (loudness over time, octave bands), the level
and band table, and players: both tracks as made, both with one shared boost (the gap is kept), and the arm matched
to the dense loudness (so only the content differs). index.html is written beside itself and renamed over.

Run after audio853.py: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t853/page853.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audio853 import OUT, PCTS, RATE, wave  # noqa: E402

PAGE = Path("/home/smarton/fasth3/private/sol-audio-level")
MODEL = {"eros": "10Eros-Max", "hyperflow": "HyperFlow"}
SECONDS = {158: "6 s", 243: "10 s"}
TASK = {"t2v": "text", "fl2v": "image"}
ARMS = {
    "card13": "10Eros-Max card13: first 2 steps dense, all layers sparse, tau 1.13 (keeps 21%), audio and text rows dense",
    "c@1.97": "10Eros-Max c@1.97: as card13 at tau 1.97 (keeps 10%)",
    "hf": "HyperFlow hf: NVIDIA's shipped recipe, first 2 steps and first 2 layers dense, tau 1.0, audio rows routed like any row",
    "d2": "HyperFlow d2: as hf, with audio and text rows kept dense",
    "low-res": "10Eros-Max 10 s text, first 2 or 4 forwards at 896x512 (Sol on in the arm and in its default; seed 0 only)",
}
VERDICT = {
    "card13": "Weaker sound events, not a volume change. The quiet background drops 1.0 dB, the loudest moments 5.8 dB; the "
    "gap between them shrinks in 8 of 8 pairs (15.7 to 11.0 dB). The events are still at the same times (level curve "
    "matches dense, 0.85) and the drop is even across frequency. A mild quality loss: events stand out less.",
    "c@1.97": "Same as card13: background -1.9 dB, loudest moments -5.5 dB, the gap between them shrinks in 7 of 8 pairs "
    "(15.7 to 12.2 dB), same events at the same times (0.81). A mild quality loss.",
    "hf": "Not quieter on average (3 of 8 pairs, 1.1 LU, inside the dense seed-to-seed spread of 6.5 LU). What changes is "
    "content: the background rises 4 to 5 dB in the three seed-0 cells and the frequency balance shifts. One outlier "
    "(6 s image seed 1: 7.9 LU lower at every level). Not a level problem; listen for hiss.",
    "d2": "Closest to a plain volume drop: background -3.1 dB, median -3.6 dB, loudest moments -1.1 dB. Only 4 pairs "
    "against a seed-to-seed spread of 6.5 LU: weak evidence.",
    "low-res": "Weaker and changed events: background -0.8 dB, loudest moments -4.4 dB (3 of 3), and the level curve no longer "
    "follows the default (0.28): events move or vanish (14, 7 and 6 fewer). A quality change to judge by ear. Limits: "
    "seed 0 only, and that build still had the run-to-run picture change.",
}


def safe(key):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def encode(x, gain_db, path):
    pcm = (x * 10 ** (gain_db / 20.0)).T.astype("<f4").tobytes()
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1", "-f", "f32le", "-ar", str(RATE), "-ac", str(x.shape[0]),
         "-i", "pipe:0", "-c:a", "aac", "-b:a", "192k", str(path)],
        input=pcm, check=True,
    )


def as_made(stem, path):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1", "-i", stem + ".mp4", "-vn"]
    if subprocess.run(cmd + ["-c:a", "copy", str(path)]).returncode:
        subprocess.run(cmd + ["-c:a", "aac", "-b:a", "192k", str(path)], check=True)


def plot(pair, a, b, centres, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.1), gridspec_kw=dict(width_ratios=[3, 2]))
    for clip, colour, name in ((a, "#1f77b4", "dense or default"), (b, "#d62728", "arm")):
        t, m, s = np.array(clip["t"]), np.array(clip["m"]), np.array(clip["s"])
        left.plot(t[t >= 0.4], m[t >= 0.4], color=colour, lw=1.2, label=f"{name}, momentary (0.4 s)")
        left.plot(t[t >= 3.0], s[t >= 3.0], color=colour, lw=1.0, ls="--", label=f"{name}, short-term (3 s)")
        right.plot(range(len(centres)), clip["bands"], color=colour, marker="o", lw=1.2, label=name)
    left.set_xlabel("time (s)"), left.set_ylabel("loudness (LUFS)"), left.grid(alpha=0.3), left.legend(fontsize=7)
    right.set_xticks(range(len(centres)))
    right.set_xticklabels([f"{c:g}" if c < 1000 else f"{c / 1000:g}k" for c in centres], fontsize=7)
    right.set_xlabel("octave band (Hz)"), right.set_ylabel("band level (dB)"), right.grid(alpha=0.3), right.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def row(cells, tag="td"):
    return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


def player(label, name):
    return f'<div class="pl"><span>{label}</span><audio controls preload="none" src="audio/{name}"></audio></div>'


def main():
    data = json.loads((OUT / "audio853.json").read_text())
    clips, pairs, centres = data["clips"], data["pairs"], data["centres"]
    (PAGE / "audio").mkdir(parents=True, exist_ok=True)
    (PAGE / "png").mkdir(exist_ok=True)

    group = {}  # one shared boost per dense clip and its arms: -3 dBFS at the highest sample peak among them
    for p in pairs:
        group.setdefault(p["base"], {p["base"]}).add(p["clip"])
    boost = {}
    for base, keys in group.items():
        g = -3.0 - max(clips[k]["sample_peak"] for k in keys)
        for k in keys:
            boost[k] = g
            x = wave(clips[k]["stem"])
            as_made(clips[k]["stem"], PAGE / "audio" / f"{safe(k)}.m4a")
            encode(x, g, PAGE / "audio" / f"{safe(k)}.boost.m4a")
    matched = {}
    for p in pairs:
        a, b = clips[p["base"]], clips[p["clip"]]
        g = min(boost[p["clip"]] + a["lufs"] - b["lufs"], -1.0 - b["sample_peak"])
        matched[p["id"]] = g - boost[p["clip"]]
        encode(wave(b["stem"]), g, PAGE / "audio" / f"{safe(p['id'])}.match.m4a")
        plot(p, a, b, centres, PAGE / "png" / f"{safe(p['id'])}.png")

    arm_of = lambda p: p["arm"] if p["group"] == "sol" else "low-res"
    by_arm = {}
    for p in pairs:
        by_arm.setdefault(arm_of(p), []).append(p)
    mean = lambda xs: float(np.mean(xs))
    own, gaps = [], []
    for arm, ps in by_arm.items():
        A, B = [clips[p["base"]] for p in ps], [clips[p["clip"]] for p in ps]
        two = lambda f, fmt="%.1f": f"{fmt % mean([f(c) for c in A])} / {fmt % mean([f(c) for c in B])}"
        own.append([arm, len(ps), two(lambda c: c["lufs"]), two(lambda c: c["peak"]),
                    "%.0f / %.0f" % (max(c["clipped"] for c in A) * 100, max(c["clipped"] for c in B) * 100),
                    two(lambda c: c["pct"]["10"]), two(lambda c: c["pct"]["99"]), two(lambda c: c["range_db"]),
                    two(lambda c: c["events"]), two(lambda c: c["flatness"], "%.2f")])
        d = [p["d"] for p in ps]
        gaps.append([arm, len(ps), "%+.1f (%d of %d lower)" % (mean([x["lufs"] for x in d]), sum(x["lufs"] < 0 for x in d), len(d))]
                    + ["%+.1f" % mean([x["pct"][str(q)] for x in d]) for q in PCTS]
                    + ["%+.1f (%d of %d smaller)" % (mean([x["top_minus_bed"] for x in d]), sum(x["top_minus_bed"] < 0 for x in d), len(d)),
                       "%.1f" % mean([x["band_std"] for x in d]), "%.1f" % mean([x["time_std"] for x in d]),
                       "%.2f" % mean([x["env_corr"] for x in d]), "%+.1f" % mean([x["events"] for x in d])])
    for model in ("eros", "hyperflow"):
        d = [s["d"] for s in data["spread"] if s["cell"].startswith(model)]
        gaps.append([f"dense seed 1 against seed 0, {MODEL[model]} (size only)", len(d), "%.1f" % mean([abs(x["lufs"]) for x in d])]
                    + ["%.1f" % mean([abs(x["pct"][str(q)]) for x in d]) for q in PCTS]
                    + ["%.1f" % mean([abs(x["top_minus_bed"]) for x in d]), "%.1f" % mean([x["band_std"] for x in d]),
                       "%.1f" % mean([x["time_std"] for x in d]), "%.2f" % mean([x["env_corr"] for x in d]), ""])

    h = ["<!doctype html><meta charset='utf-8'><title>Sol and low-res audio level</title>",
         "<style>body{font:14px sans-serif;max-width:1150px;margin:20px auto;padding:0 12px}table{border-collapse:collapse;margin:8px 0}"
         "td,th{border:1px solid #ccc;padding:3px 7px;text-align:right;font-size:12.5px}td:first-child,th:first-child{text-align:left}"
         "h2{margin-top:34px;border-top:2px solid #888;padding-top:10px}.pl{display:inline-block;margin:4px 14px 4px 0;font-size:12.5px}"
         ".pl span{display:block}audio{height:32px;width:330px}.n{color:#555;font-size:12.5px}img{max-width:100%}</style>",
         "<h1>Sol and low-res clips are quieter: volume drop or lost sound events?</h1>",
         "<p class='n'>FastH3 task 853, 27 Nov 2026 (PST). 49 clips: the Sol sheet of task 828 (16 cells, 28 dense-Sol pairs) and "
         "task 832's 10 s low-res arms (3 pairs). No clip has clipped samples (highest peak -8.1 dBTP) and none has speech, so there "
         "is no speech or lip-sync to judge. Every clip is quiet as made (-31 to -53 LUFS), the dense ones too.</p>",
         "<h3>Verdict per arm</h3><ul>"]
    for arm in by_arm:
        h.append(f"<li><b>{ARMS[arm]}.</b><br>{VERDICT[arm]}</li>")
    h += ["</ul><p>How to read it: a plain volume change moves the quiet background, the loud moments and every frequency band by the "
          "same dB. Here the 10Eros-Max Sol arms and the low-res arms lose mostly the loud moments. A gain would not bring them back: "
          "it would raise the background by the same amount.</p>",
          "<h3>The clips' own quality, mean per arm (dense or default / arm)</h3><table>",
          row(["arm", "pairs", "loudness (LUFS)", "true peak (dBTP)", "clipped samples (%), worst", "background level (dB, 10th pct)",
               "loudest moments (dB, 99th pct)", "range between them (dB)", "sound events per clip", "noise-likeness 0-1"], "th")]
    h += [row(r) for r in own]
    h += ["</table><p class='n'>Levels are of 50 ms slices. A sound event is a run of slices more than 6 dB above the clip's median.</p>",
          "<h3>Gap, arm minus dense (dB), mean per arm, with the dense seed-to-seed spread</h3><table>",
          row(["arm", "pairs", "loudness (LU)", "background (10th)", "median (50th)", "90th", "loudest (99th)", "loudest minus background",
               "unevenness across bands (std)", "unevenness over time (std)", "level curve match (-1 to 1)", "events"], "th")]
    h += [row(r) for r in gaps]
    h.append("</table><p class='n'>Players below: 'as made' is the clip's own track. 'Boosted' applies one gain to both tracks of a cell "
             "(the gap is kept) so they can be heard without turning the volume up. 'Arm at the dense loudness' removes the level gap, "
             "so what is left is the change in content. The boosts are for listening only; no number on this page uses them.</p>")
    for arm, ps in by_arm.items():
        h.append(f"<h2>{ARMS[arm]}</h2>")
        for p in ps:
            a, b, d = clips[p["base"]], clips[p["clip"]], p["d"]
            title = f"{MODEL[p['model']]}, {SECONDS[p['frames']]}, {TASK[p['task']]}, seed {p['seed']}: {p['arm']}"
            h.append(f"<h3 id='{safe(p['id'])}'>{title} ({d['lufs']:+.1f} LU)</h3><img src='png/{safe(p['id'])}.png' loading='lazy'><br>")
            h.append(player("dense or default, as made", f"{safe(p['base'])}.m4a") + player("arm, as made", f"{safe(p['clip'])}.m4a"))
            h.append("<br>" + player(f"dense or default, boosted {boost[p['base']]:+.0f} dB", f"{safe(p['base'])}.boost.m4a")
                     + player(f"arm, boosted {boost[p['clip']]:+.0f} dB", f"{safe(p['clip'])}.boost.m4a")
                     + player(f"arm at the dense loudness (a further {matched[p['id']]:+.1f} dB)", f"{safe(p['id'])}.match.m4a"))
            names = ["loudness (LUFS)", "true peak (dBTP)"] + [f"{q}th pct level" for q in PCTS] + ["range 99th-10th", "events"] \
                + [f"{c:g} Hz" for c in centres]
            va = [a["lufs"], a["peak"]] + [a["pct"][str(q)] for q in PCTS] + [a["range_db"], a["events"]] + a["bands"]
            vb = [b["lufs"], b["peak"]] + [b["pct"][str(q)] for q in PCTS] + [b["range_db"], b["events"]] + b["bands"]
            h.append("<table>" + row([""] + names, "th") + row(["dense or default"] + ["%.1f" % v for v in va])
                     + row(["arm"] + ["%.1f" % v for v in vb]) + row(["gap"] + ["%+.1f" % (y - x) for x, y in zip(va, vb)]) + "</table>")
            h.append(f"<p class='n'>Level curve match with dense {d['env_corr']:+.2f}; gap over time: mean {d['time_mean']:+.1f}, "
                     f"std {d['time_std']:.1f} LU; across the bands that carry the sound: std {d['band_std']:.1f}, range {d['band_range']:.1f} dB.</p>")
    tmp = PAGE / "index.html.tmp"
    tmp.write_text("\n".join(h))
    os.replace(tmp, PAGE / "index.html")
    print(f"{len(pairs)} pairs, {len(boost)} clips, page {PAGE / 'index.html'}")


if __name__ == "__main__":
    main()
