#!/usr/bin/env python3
"""t809: per cell, the off and on times over the timed clips and each clip's fields against the other arm. No device."""
import json
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t809/out")


def ms(v):
    return f"{sum(v) / len(v):.1f} ({min(v):.1f}-{max(v):.1f})"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


smoke = read(R / "smoke" / "results.jsonl")
for r in smoke:
    print(f"smoke f{r['frames']} {r['kind']}: wall {r['wall_s']} s, pipeline {r['create_s']} s (weight cache there: "
          f"{r['leaf_was_there']}), sha {r['video_sha']} {r['audio_sha']}, to_out {r['to_out']}, job {r['job']}")
anchor = R / "smoke" / "anchor.json"
print("anchors:", anchor.read_text() if anchor.exists() else "none")
for frames in (158, 243):
    recs = read(R / f"f{frames}" / "results.jsonl")
    done = [m for m in ("done", "done-extras") if (R / f"f{frames}" / m).exists()]
    print(f"== f{frames}: {len(recs)} clips, jobs {sorted({r['job'] for r in recs})}, markers {done}")
    mean = {}
    for arm in ("off", "on"):
        t = [r for r in recs if r["arm"] == arm and r["kind"] == "timed"]
        if not t:
            continue
        step = [(r["step_end_s"][-1] - r["step_end_s"][0]) / (len(r["step_end_s"]) - 1) * 1000 for r in t]
        setup = [r["step_end_s"][0] * 1000 - s for r, s in zip(t, step)]
        wall = [r["wall_s"] for r in t]
        mean[arm] = (sum(step) / len(step), sum(wall) / len(wall))
        print(f"  {arm}: n={len(t)} per-step ms {ms(step)}, first-step extra ms {ms(setup)}, clip s {ms(wall)}, "
              f"misses {sum(sum((r['cache_misses'] or {}).values()) for r in t)}, switch s {sorted({r['switch_s'] for r in t})}")
        for name in sorted({k for r in t for k in r["sections_s"]}):
            print(f"      {name}: {ms([r['sections_s'].get(name, 0.0) for r in t])} s")
    if len(mean) == 2:
        print(f"  on - off: {mean['on'][0] - mean['off'][0]:+.1f} ms a step (x8 = {(mean['on'][0] - mean['off'][0]) * 8 / 1000:+.3f} s), "
              f"clip {mean['on'][1] - mean['off'][1]:+.3f} s")
    for r in recs:
        keys = ("psnr_db", "psnr_worst_frame_db", "audio_cos", "bit_identical", "same_as_first", "anchor_match",
                "to_out_matches_smoke")
        got = {k: r[k] for k in keys if k in r}
        print(f"  block {r['block']} {r['arm']} s{r['seed']} {r['kind']}: wall {r['wall_s']} load1 {r.get('load1')} {got}")
