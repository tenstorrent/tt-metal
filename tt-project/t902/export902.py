"""t902: every clip's raw audio through sulphur's served H3 export, then dense and the two Sol arms measured alike.

The export and the verdict rule are task 863's export863.py, imported unchanged (sulphur's ltx_server/audio_limit.py
read with `git show`, lift() toward -15 dB then limit(), s16le, AAC 192k stereo, measured from the decoded AAC); only
the data folder is this task's. The exported track is muxed with the clip's own picture into the page's mp4 folder
(/home/smarton/fasth3/private/sol-audio-cause/mp4/<arm>_<prompt>_s<seed>.mp4, names 863 does not use).

Per pair (arm against dense of the same prompt and seed): the gaps of 863's table, plus the loudest 50 ms, the
cosine of the raw waveforms (a first pass, never a verdict) and the verdict by 863's rule with the dense
seed-to-seed spread of this task's three prompts.

Writes /home/smarton/fasth3/data/t902/audio902.json.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t902/export902.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "t863"))
import cells902 as C  # noqa: E402
import export863 as E  # noqa: E402
from audio863 import compare, measure_wave  # noqa: E402

E.OUT = C.R  # the m4a files and the copy of sulphur's audio_limit.py go to this task's data folder
E.SHEET = C.SHEET
KEYS = ("lufs", "lra", "crest_db", "range_db")
GAPS = ("raw_d", "exp_d", "lra_d", "crest_d", "range_d", "raw_range_d", "raw_top_d", "raw_max_d", "raw_bed_d", "exp_top_d", "exp_bed_d", "events_d", "cos")


def cosine(a, b):
    n = min(a.shape[-1], b.shape[-1])
    a, b = a[:, :n].ravel(), b[:, :n].ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-20))


def main():
    prompts = json.loads((HERE / "prompts.json").read_text())
    (C.R / "export").mkdir(parents=True, exist_ok=True)
    (E.SHEET / "mp4").mkdir(parents=True, exist_ok=True)
    mod, source = E.served_module()
    raw, ex, info, wave = {}, {}, {}, {}
    for key, arm, prompt, seed, stem in C.clips():
        wave[key] = E.raw_wave(stem).astype(np.float64)
        raw[key] = measure_wave(wave[key], stem + ".mp4", stem)
        ex[key] = E.export(key, stem, mod)
        for m in (raw[key], ex[key]):
            m["max50"] = max(m["env"])  # the loudest 50 ms
        info[key] = dict(arm=arm, prompt=prompt, seed=seed, event=prompts[prompt]["event"])

    per_prompt = {}
    for prompt in C.PROMPTS:
        a, b = C.key("dense", prompt, 0), C.key("dense", prompt, 1)
        if a in ex and b in ex:
            per_prompt[prompt] = dict(
                exp={k: abs(ex[b][k] - ex[a][k]) for k in KEYS}, raw={k: abs(raw[b][k] - raw[a][k]) for k in KEYS},
                top=abs(raw[b]["pct"]["99"] - raw[a]["pct"]["99"]),
            )
    spread = {k: float(np.mean([s["exp"][k] for s in per_prompt.values()])) for k in KEYS} if per_prompt else {k: 0.0 for k in KEYS}

    rows = []
    for key, i in info.items():
        base = C.key("dense", i["prompt"], i["seed"])
        if i["arm"] == "dense" or base not in ex:
            continue
        a, b, ra, rb = ex[base], ex[key], raw[base], raw[key]
        rows.append(dict(
            id=key, base=base, clip=key, arm=i["arm"], prompt=i["prompt"], seed=i["seed"], event=i["event"],
            raw_d=rb["lufs"] - ra["lufs"], exp_d=b["lufs"] - a["lufs"], lra_d=b["lra"] - a["lra"], crest_d=b["crest_db"] - a["crest_db"],
            range_d=b["range_db"] - a["range_db"], raw_range_d=rb["range_db"] - ra["range_db"],
            raw_top_d=rb["pct"]["99"] - ra["pct"]["99"], raw_max_d=rb["max50"] - ra["max50"], raw_bed_d=rb["pct"]["10"] - ra["pct"]["10"],
            exp_top_d=b["pct"]["99"] - a["pct"]["99"], exp_bed_d=b["pct"]["10"] - a["pct"]["10"],
            events_d=b["events"] - a["events"], cos=cosine(wave[base], wave[key]), raw_cmp=compare(ra, rb), exp_cmp=compare(a, b),
            verdict=E.verdict(b["lufs"] - a["lufs"], a, b, spread),
        ))

    def group(rs, **tag):
        mean = lambda k: float(np.mean([r[k] for r in rs]))
        side = lambda which, src, f: float(np.mean([f(src[r[which]]) for r in rs]))
        count = lambda word: sum(word in r["verdict"] for r in rs)
        return dict(
            **tag, cells=len(rs), level=count("level with"), quieter=count("quieter"), flatter=count("loses dynamics"), louder=count("louder"),
            **{k: mean(k) for k in GAPS}, exp_d_worst=min(r["exp_d"] for r in rs), raw_top_d_worst=min(r["raw_top_d"] for r in rs),
            dense_raw_range=side("base", raw, lambda c: c["range_db"]), arm_raw_range=side("clip", raw, lambda c: c["range_db"]),
            dense_exp_range=side("base", ex, lambda c: c["range_db"]), arm_exp_range=side("clip", ex, lambda c: c["range_db"]),
            dense_exp_lufs=side("base", ex, lambda c: c["lufs"]), arm_exp_lufs=side("clip", ex, lambda c: c["lufs"]),
            dense_at_bound=sum(ex[r["base"]]["lift_at_bound"] for r in rs), arm_at_bound=sum(ex[r["clip"]]["lift_at_bound"] for r in rs),
            clipped_max=max(max(ex[r["clip"]]["clipped"], raw[r["clip"]]["clipped"]) for r in rs),
        )

    groups = []
    for arm in C.ARMS[1:]:
        for prompt in (*C.PROMPTS, None):
            rs = [r for r in rows if r["arm"] == arm and (prompt is None or r["prompt"] == prompt)]
            if rs:
                groups.append(group(rs, arm=arm, prompt=prompt or "all"))
    C.save(C.R / "audio902.json", dict(source=source, info=info, raw=raw, exp=ex, rows=rows, groups=groups, spread=spread, per_prompt=per_prompt, level_lu=E.LEVEL_LU))

    print("source", source)
    print("clips", len(ex), "pairs", len(rows), "spread", {k: round(v, 2) for k, v in spread.items()})
    star = lambda c: f"{c['lift_db']:.1f}" + ("*" if c["lift_at_bound"] else "")
    for key in ex:
        r, e = raw[key], ex[key]
        print(f"{key:16s} raw {r['lufs']:6.1f} LUFS range {r['range_db']:4.1f} top {r['pct']['99']:6.1f} max {r['max50']:6.1f} bed {r['pct']['10']:6.1f} | lift {star(e):>5s} need {e['need_db']:5.1f} "
              f"| exp {e['lufs']:6.1f} lra {e['lra']:4.1f} crest {e['crest_db']:4.1f} range {e['range_db']:4.1f} peak {e['peak']:5.1f} clip {e['clipped'] * 100:.3f}% events {e['events']}")
    for r in rows:
        print(f"{r['id']:16s} raw {r['raw_d']:+5.1f} exp {r['exp_d']:+5.1f} lra {r['lra_d']:+5.1f} crest {r['crest_d']:+5.1f} range raw {r['raw_range_d']:+5.1f} exp {r['range_d']:+5.1f} "
              f"top {r['raw_top_d']:+5.1f} max {r['raw_max_d']:+5.1f} bed {r['raw_bed_d']:+5.1f} cos {r['cos']:+.3f} | {r['verdict']}")
    for g in groups:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in g.items()})


if __name__ == "__main__":
    main()
