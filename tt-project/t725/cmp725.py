#!/usr/bin/env python3
# t725 compare, CPU only, on blx06 where the raw frames are (post725.sh runs it; no device is opened).
# The cap arm (data/t725/out_cap: the landing head in COMMIT, no fidelity flag, seeds 3-4) against #707's hifi2
# arm (data/t707/out_hifi2), clip by clip: video and audio sha256, and ms per denoise step as a ratio.
# Writes data/t725/cmp: table.txt, cmp.json, one video and one still. Exit 0 only if every clip matches.
import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t702")
import cmp702 as c  # noqa: E402  (T702_ROOT=data/t725, so its export() writes under data/t725/cmp)

MINE, REF = c.R / "out_cap", Path("/home/smarton/fasth3/data/t707/out_hifi2")


def gens(d):
    return {p.stem[4:]: json.loads(p.read_text()) for p in sorted(d.glob("gen_*.json"))}


def ms_per_step(rec):
    return 1000 * statistics.mean(rec["steps"][1:])


def main():
    mine, ref = gens(MINE), gens(REF)
    lines, rows, bad = [], [], []
    if not (MINE / "complete").exists():
        bad.append("the cap arm has no complete marker")
    for tag in sorted(set(mine) | set(ref)):
        if tag not in mine or tag not in ref:
            bad.append(f"{tag}: only in {'the cap arm' if tag in mine else '#707 hifi2'}")
            continue
        a, b = mine[tag], ref[tag]
        v, s = a["video_sha256"] == b["video_sha256"], a["audio_sha256"] == b["audio_sha256"]
        ratio = ms_per_step(a) / ms_per_step(b)
        rows.append({"tag": tag, "video_same": v, "audio_same": s, "video_sha256": a["video_sha256"],
                     "audio_sha256": a["audio_sha256"], "ms_per_step_ratio": round(ratio, 4)})  # fmt: skip
        lines.append(f"{tag:16s} video {'same' if v else 'DIFFERS'} {a['video_sha256'][:12]} | audio "
                     f"{'same' if s else 'DIFFERS'} {a['audio_sha256'][:12]} | ms/step x{ratio:.3f}")  # fmt: skip
        if not (v and s):
            bad.append(f"{tag}: video {a['video_sha256'][:12]} vs {b['video_sha256'][:12]}, "
                       f"audio {a['audio_sha256'][:12]} vs {b['audio_sha256'][:12]}")  # fmt: skip
    timed = [r["ms_per_step_ratio"] for r in rows if not r["tag"].endswith("_warm")]
    med = statistics.median(timed) if timed else float("nan")
    head = (f"cap arm against #707 hifi2: {sum(r['video_same'] and r['audio_same'] for r in rows)} of {len(rows)} "
            f"clips byte-identical (video and audio); ms per denoise step x{med:.3f} of #707 hifi2 (median of {len(timed)})")  # fmt: skip
    out = {"rows": rows, "ms_per_step_ratio_median": round(med, 4), "bad": bad}
    tag = next((r["tag"] for r in rows if r["tag"].startswith("t2v_") and (MINE / f"{r['tag']}.video.npy").exists()), None)
    if tag:
        video = np.load(MINE / f"{tag}.video.npy", mmap_mode="r")
        (c.CMP / "stills").mkdir(parents=True, exist_ok=True)
        still = c.CMP / "stills" / f"cap_{tag}.png"
        c.still(video[c.STILL]).save(still)
        out["still"], out["video"] = str(still), c.export("cap", tag, video, mine[tag].get("sampling_rate"))
    c.CMP.mkdir(parents=True, exist_ok=True)
    (c.CMP / "table.txt").write_text("\n".join([head, *lines, *(f"ERROR {b}" for b in bad)]) + "\n")
    (c.CMP / "cmp.json").write_text(json.dumps(out, indent=1))
    print((c.CMP / "table.txt").read_text())
    return 1 if bad or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
