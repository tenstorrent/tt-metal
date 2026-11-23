#!/usr/bin/env python3
# t744 compare, CPU only, on blx06 where the raw frames are (post744.sh pipes it there; no device is opened).
# The landing head with no flag (data/t744/out_land) against the ltx-rt tip it sits on with
# MINIMAX_H3_SDPA_MM_FIDELITY=lofi (data/t744/out_base), both on the head's build, clip by clip: the recorded video
# and audio sha256, and for clips whose raw frames were kept, the digest recomputed from the .npy and the two files
# compared byte for byte. Both arms must be complete, both logs must show the ring SDPA at LoFi (land with the flag
# unset, base with 'lofi'), and the clips of one arm must not all hash alike.
# Writes data/t744/cmp: table.txt, cmp.json, one fl2v video and still of the land arm. Exit 0 only if every clip matches.
import filecmp
import hashlib
import json
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t702")
import cmp702 as c  # noqa: E402  (T702_ROOT=data/t744, so its export() writes under data/t744/cmp)

ARM, SHOW = "land", "fl2v_ex1_s3"
MINE, REF = c.R / "out_land", c.R / "out_base"
FLAG = re.compile(r"\[t702\] MINIMAX_H3_SDPA_MM_FIDELITY=(\S+) -> ring SDPA (\S+)")
WANT = {"land": ("None", "MathFidelity.LoFi"), "base": ("'lofi'", "MathFidelity.LoFi")}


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


def flag_line(arm):
    log = c.R / f"out_{arm}" / f"{arm}.log"
    found = FLAG.findall(log.read_text(errors="replace")) if log.exists() else []
    return found[-1] if found else None


def main():
    mine, ref = gens(MINE), gens(REF)
    lines, rows, bad, flags = [], [], [], {}
    for arm, d in (("land", MINE), ("base", REF)):
        if not (d / "complete").exists():
            bad.append(f"{arm}: no complete marker")
        flags[arm] = flag_line(arm)
        if flags[arm] != WANT[arm]:
            bad.append(f"{arm}: log says flag and ring SDPA fidelity {flags[arm]}, expected {WANT[arm]}")
    for tag in sorted(set(mine) | set(ref)):
        if tag not in mine or tag not in ref:
            bad.append(f"{tag}: only in {'land' if tag in mine else 'base'}")
            continue
        a, b = mine[tag], ref[tag]
        row = {"tag": tag, "ms_per_step": round(ms_per_step(a)), "ms_per_step_base": round(ms_per_step(b)), "wall_s": a["wall_s"], "wall_s_base": b["wall_s"]}  # fmt: skip
        for kind in ("video", "audio"):
            key, f, g = f"{kind}_sha256", MINE / f"{tag}.{kind}.npy", REF / f"{tag}.{kind}.npy"
            row[f"{kind}_same"] = a[key] == b[key]
            row[key] = a[key]
            if f.exists() and g.exists():  # the warm clips keep no raw frames
                row[f"{kind}_raw"] = "same" if filecmp.cmp(f, g, shallow=False) and digest(f) == a[key] else "DIFFERS"
            else:
                row[f"{kind}_raw"] = "not kept"
            if not row[f"{kind}_same"] or row[f"{kind}_raw"] == "DIFFERS":
                bad.append(f"{tag}: {kind} {a[key][:12]} vs {b[key][:12]}, raw files {row[f'{kind}_raw']}")
        rows.append(row)
        lines.append(f"{tag:12s} video {'same' if row['video_same'] else 'DIFFERS'} {a['video_sha256'][:12]} (raw {row['video_raw']}) | "
                     f"audio {'same' if row['audio_same'] else 'DIFFERS'} {a['audio_sha256'][:12]} (raw {row['audio_raw']}) | "
                     f"ms/step {row['ms_per_step']} vs {row['ms_per_step_base']} | wall {a['wall_s']:.2f} vs {b['wall_s']:.2f} s")  # fmt: skip
    same = sum(r["video_same"] and r["audio_same"] for r in rows)
    distinct = len({r["video_sha256"] for r in rows})
    if len(rows) != 10:
        bad.append(f"{len(rows)} clips compared, expected 10")
    if distinct != len(rows):
        bad.append(f"only {distinct} distinct video hashes in {len(rows)} clips")
    med = {m: [round(statistics.median(r[k] for r in rows if r["tag"].startswith(m) and not r["tag"].endswith("_warm")))
               for k in ("ms_per_step", "ms_per_step_base")] if any(r["tag"].startswith(m) and not r["tag"].endswith("_warm") for r in rows) else None
           for m in ("t2v", "fl2v")}  # fmt: skip
    head = (f"landing head (no flag) against its ltx-rt base with the flag lofi: {same} of {len(rows)} clips byte-identical "
            f"(video and audio); {distinct} distinct video hashes; ring SDPA land {flags['land']}, base {flags['base']}; "
            f"ms per denoise step head vs base, median, record only: t2v {med['t2v']}, fl2v {med['fl2v']}")  # fmt: skip
    out = {"rows": rows, "ms_per_step_median": med, "flags": flags, "bad": bad}
    if (MINE / f"{SHOW}.video.npy").exists() and SHOW in mine:
        video = np.load(MINE / f"{SHOW}.video.npy", mmap_mode="r")
        (c.CMP / "stills").mkdir(parents=True, exist_ok=True)
        still = c.CMP / "stills" / f"{ARM}_{SHOW}.png"
        c.still(video[c.STILL]).save(still)
        out["still"], out["video"] = str(still), c.export(ARM, SHOW, video, mine[SHOW].get("sampling_rate"))
    else:
        bad.append(f"no raw frames of {SHOW} to export")
    c.CMP.mkdir(parents=True, exist_ok=True)
    (c.CMP / "table.txt").write_text("\n".join([head, *lines, *(f"ERROR {b}" for b in bad)]) + "\n")
    (c.CMP / "cmp.json").write_text(json.dumps(out, indent=1))
    print((c.CMP / "table.txt").read_text())
    return 1 if bad or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
