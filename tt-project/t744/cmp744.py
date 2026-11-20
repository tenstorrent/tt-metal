#!/usr/bin/env python3
# t744 compare, CPU only, on blx06 where the raw frames are (post744.sh pipes it there; no device is opened).
# The landing head's clips (data/t731e/out_land) against #707's lofi arm (data/t707/out_lofi), clip by clip: the
# recorded video and audio sha256, and for clips whose raw frames were kept, the digest recomputed from the .npy and
# the two files compared byte for byte. #707's hifi2 arm is read to show the hashes tell the arms apart.
# Writes data/t731e/cmp: table.txt, cmp.json, one fl2v video and still. Exit 0 only if every clip matches.
import filecmp
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t702")
import cmp702 as c  # noqa: E402  (T702_ROOT=data/t731e, so its export() writes under data/t731e/cmp)

ARM, SHOW = "land", "fl2v_ex1_s3"
MINE, REF, HIFI = c.R / f"out_{ARM}", Path("/home/smarton/fasth3/data/t707/out_lofi"), Path("/home/smarton/fasth3/data/t707/out_hifi2")


def gens(d):
    return {p.stem[4:]: json.loads(p.read_text()) for p in sorted(d.glob("gen_*.json"))}


def ms_per_step(rec):
    return 1000 * statistics.mean(rec["steps"][1:])


def digest(path):
    h = hashlib.sha256()
    arr = np.load(path, mmap_mode="r")
    for i in range(0, len(arr), 16):
        h.update(np.ascontiguousarray(arr[i : i + 16]).tobytes())
    return h.hexdigest()


def main():
    mine, ref, hifi = gens(MINE), gens(REF), gens(HIFI)
    lines, rows, bad = [], [], []
    if not (MINE / "complete").exists():
        bad.append("the landing head has no complete marker")
    for tag in sorted(set(mine) | set(ref)):
        if tag not in mine or tag not in ref:
            bad.append(f"{tag}: only in {'the landing head' if tag in mine else '#707 lofi'}")
            continue
        a, b = mine[tag], ref[tag]
        row = {"tag": tag, "ms_per_step": round(ms_per_step(a)), "ms_per_step_707_lofi": round(ms_per_step(b)), "wall_s": a["wall_s"]}
        for kind in ("video", "audio"):
            key, f, g = f"{kind}_sha256", MINE / f"{tag}.{kind}.npy", REF / f"{tag}.{kind}.npy"
            row[f"{kind}_same"] = a[key] == b[key]
            row[key] = a[key]
            row[f"{kind}_differs_from_hifi2"] = tag in hifi and a[key] != hifi[tag][key]
            if f.exists() and g.exists():  # the warm clips keep no raw frames
                row[f"{kind}_raw"] = "same" if filecmp.cmp(f, g, shallow=False) and digest(f) == a[key] else "DIFFERS"
            else:
                row[f"{kind}_raw"] = "not kept"
            if not row[f"{kind}_same"] or row[f"{kind}_raw"] == "DIFFERS":
                bad.append(f"{tag}: {kind} {a[key][:12]} vs {b[key][:12]}, raw files {row[f'{kind}_raw']}")
        rows.append(row)
        lines.append(f"{tag:12s} video {'same' if row['video_same'] else 'DIFFERS'} {a['video_sha256'][:12]} (raw {row['video_raw']}) | "
                     f"audio {'same' if row['audio_same'] else 'DIFFERS'} {a['audio_sha256'][:12]} (raw {row['audio_raw']}) | "
                     f"ms/step {row['ms_per_step']} vs {row['ms_per_step_707_lofi']} | wall {a['wall_s']:.2f} s")  # fmt: skip
    same = sum(r["video_same"] and r["audio_same"] for r in rows)
    apart = sum(r["video_differs_from_hifi2"] for r in rows)
    med = {m: round(statistics.median(r["ms_per_step"] for r in rows if r["tag"].startswith(m) and not r["tag"].endswith("_warm"))) for m in ("t2v", "fl2v")}  # fmt: skip
    head = (f"landing head against #707 lofi: {same} of {len(rows)} clips byte-identical (video and audio); "
            f"{apart} of {len(rows)} differ from #707 hifi2; ms per denoise step t2v {med['t2v']}, fl2v {med['fl2v']} (median, record only)")  # fmt: skip
    out = {"rows": rows, "ms_per_step_median": med, "bad": bad}
    if (MINE / f"{SHOW}.video.npy").exists():
        video = np.load(MINE / f"{SHOW}.video.npy", mmap_mode="r")
        (c.CMP / "stills").mkdir(parents=True, exist_ok=True)
        still = c.CMP / "stills" / f"{ARM}_{SHOW}.png"
        c.still(video[c.STILL]).save(still)
        out["still"], out["video"] = str(still), c.export(ARM, SHOW, video, mine[SHOW].get("sampling_rate"))
    c.CMP.mkdir(parents=True, exist_ok=True)
    (c.CMP / "table.txt").write_text("\n".join([head, *lines, *(f"ERROR {b}" for b in bad)]) + "\n")
    (c.CMP / "cmp.json").write_text(json.dumps(out, indent=1))
    print((c.CMP / "table.txt").read_text())
    return 1 if bad or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
