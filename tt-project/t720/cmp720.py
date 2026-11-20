#!/usr/bin/env python3
# t720/t721 compare, CPU only, on blx06 where the raw frames are (post720.sh runs it; no device is opened).
# Arms are run720.sh's (data/t720/out_<arm>); only complete ones are read. Each is set beside its references:
#   default (#720: no flag, seeds 3-4)   #707's lofi arm (data/t707/out_lofi): byte-identical expected
#   ring    (ring SDPA LoFi, seeds 0-2)  #702's lofi arm (byte-identical expected) and #702's all-HiFi2 arm
#   ffup, qkv (ring + one family)        this run's ring arm and #702's all-HiFi2 arm
#   ffup34, qkv34 (seeds 3-4)            #707's lofi arm (= ring on those seeds) and #707's all-HiFi2 arm
# Per pair and clip: same bytes or PSNR/PCC (cmp702.pair_stats) and audio PCC. Per arm: median clip seconds,
# denoise seconds and ms/step. Per family: seconds saved per clip against the ring arm of the same seeds
# (median denoise seconds, mean of t2v and fl2v) for #721's stop rule (under 0.15 s: shelved).
# Writes data/t720/cmp: table.txt, cmp.json, standing.txt (families at or over 0.15 s), stills/<arm>_<tag>_side.jpg
# (all-HiFi2 left, arm right, frame 72) and videos/<arm>/<tag>.mp4.
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t702")
import cmp702 as c  # noqa: E402  (T702_ROOT=data/t720, so its export() writes under data/t720/cmp)

R, CMP = c.R, c.CMP
D2, D7 = Path("/home/smarton/fasth3/data/t702"), Path("/home/smarton/fasth3/data/t707")
GEN = re.compile(r"\[t7\d\d\] gen (\S+):")
FIDELITY = re.compile(r"\[t720\] fidelity: .*")
REFS = {
    "default": {"lofi707": D7 / "out_lofi"},
    "ring": {"lofi702": D2 / "out_lofi", "hifi2": D2 / "out_hifi2"},
    "ffup": {"ring": R / "out_ring", "hifi2": D2 / "out_hifi2"},
    "qkv": {"ring": R / "out_ring", "hifi2": D2 / "out_hifi2"},
    "ffup34": {"ring": D7 / "out_lofi", "hifi2": D7 / "out_hifi2"},
    "qkv34": {"ring": D7 / "out_lofi", "hifi2": D7 / "out_hifi2"},
}
SPEED_BASE = {"ffup": "ring", "qkv": "ring", "ffup34": "default", "qkv34": "default"}
MIN_SAVING_S = 0.15


def load(d):
    """One arm's clips (gen_<tag>.json plus the denoise breakdown its log printed before each), or None."""
    if not (d / "complete").exists():
        return None
    gens = {p.stem[4:]: json.loads(p.read_text()) for p in sorted(d.glob("gen_*.json"))}
    fidelity, last = None, None
    for line in (d / f"{d.name[4:]}.log").read_text(errors="replace").splitlines():
        if fidelity is None and (m := FIDELITY.search(line)):
            fidelity = m.group(0)[len("[t720] ") :]
        if m := c.BREAKDOWN.search(line):
            last = {"first_step_s": float(m[3]), "steady_s": float(m[4]), "ms_per_step": int(m[6])}
        elif (m := GEN.search(line)) and m[1] in gens:
            gens[m[1]]["breakdown"], last = last, None
    return {"dir": d, "fidelity": fidelity, "gens": gens}


def pair(tag, arm, ref):
    a, b = arm["gens"][tag], ref["gens"][tag]
    st = {"identical": a["video_sha256"] == b["video_sha256"], "audio_identical": a["audio_sha256"] == b["audio_sha256"]}
    if not st["identical"]:
        va = np.load(arm["dir"] / f"{tag}.video.npy", mmap_mode="r")
        vb = np.load(ref["dir"] / f"{tag}.video.npy", mmap_mode="r")
        if va.shape != vb.shape:
            raise ValueError(f"{tag}: shape {va.shape} != {vb.shape}")
        st.update(c.pair_stats(vb, va))
    if not st["audio_identical"]:
        st["audio_pcc"] = c.audio_pcc(np.load(ref["dir"] / f"{tag}.audio.npy"), np.load(arm["dir"] / f"{tag}.audio.npy"))
    return st


def main():
    (CMP / "stills").mkdir(parents=True, exist_ok=True)
    arms = {a: v for a in REFS if (v := load(R / f"out_{a}"))}
    res = {"arms": {}, "pairs": {}, "families": {}, "errors": []}
    lines = ["speed, median of the saved clips per mode (the warm clip is left out)"]
    lines.append(f"{'arm':8} {'mode':5} {'clips':>5} {'clip s':>8} {'denoise s':>10} {'ms/step':>8} {'vae s':>7}")
    for a, v in arms.items():
        res["arms"][a] = {"fidelity": v["fidelity"], "speed": c.speed(v)}
        for mode, s in res["arms"][a]["speed"].items():
            lines.append(f"{a:8} {mode:5} {s['clips']:5d} {s['wall_s']:8.2f} {s['denoise_s']:10.2f} {s['ms_per_step']:8.0f} {s['vae_s']:7.2f}")
    lines += [""] + [f"{a}: {v['fidelity']}" for a, v in arms.items()] + [""]

    for a, base in SPEED_BASE.items():
        if a not in arms or base not in arms:
            continue
        sa, sb = res["arms"][a]["speed"], res["arms"][base]["speed"]
        modes = [m for m in sa if m in sb]
        fam = {m: {k: sb[m][k] - sa[m][k] for k in ("wall_s", "denoise_s", "ms_per_step")} for m in modes}
        fam["saving_s"] = sum(fam[m]["denoise_s"] for m in modes) / len(modes)
        fam["stands_on_speed"] = fam["saving_s"] >= MIN_SAVING_S
        res["families"][a] = fam
        for m in modes:
            lines.append(
                f"{a} against {base}, {m}: {fam[m]['ms_per_step']:+.0f} ms/step, denoise {fam[m]['denoise_s']:+.2f} s, "
                f"clip {fam[m]['wall_s']:+.2f} s saved"
            )
        lines.append(f"{a}: {fam['saving_s']:+.2f} s of denoise saved per clip (stop rule: under {MIN_SAVING_S} s is shelved)")

    lines += ["", "clips against their references, same case, seed and prompt (PSNR in dB, peak 255)"]
    lines.append(f"{'arm':8} {'against':8} {'clip':14} {'PSNR yuv':>9} {'PSNR Y':>8} {'worst Y frame':>14} {'PCC':>9} {'audio PCC':>10} {'same bytes':>10}")
    for a, v in arms.items():
        for name, d in REFS[a].items():
            ref = load(d)
            if ref is None:
                res["errors"].append(f"{a}: reference {d} is not complete")
                continue
            rows = res["pairs"][f"{a}/{name}"] = {}
            for tag in (t for t in v["gens"] if not t.endswith("_warm")):
                if tag not in ref["gens"]:
                    res["errors"].append(f"{a}: {tag} is not in {d}")
                    continue
                try:
                    s = rows[tag] = pair(tag, v, ref)
                except Exception as e:  # noqa: BLE001
                    res["errors"].append(f"{a}/{name} {tag}: {e!r}")
                    continue
                lines.append(
                    f"{a:8} {name:8} {tag:14} " + ("" if s["identical"] else f"{s['psnr_yuv']:9.2f} {s['psnr_y']:8.2f} "
                    f"{s['psnr_y_worst_frame']:8.2f} (f{s['worst_frame']:3d}) {s['pcc']:9.6f} {s.get('audio_pcc', 1.0):10.6f} ")
                    + ("same video" if s["identical"] else "") + (" same audio" if s["audio_identical"] else "")
                )
                if name == "hifi2":
                    try:
                        vid = np.load(v["dir"] / f"{tag}.video.npy", mmap_mode="r")
                        hi = np.load(d / f"{tag}.video.npy", mmap_mode="r")
                        c.side_by_side(c.still(hi[c.STILL]), c.still(vid[c.STILL]), (f"{tag} all-HiFi2 t=3s", f"{tag} {a} t=3s")).save(
                            CMP / "stills" / f"{a}_{tag}_side.jpg", quality=92
                        )
                        c.export(a, tag, vid, v["gens"][tag].get("sampling_rate"))
                    except Exception as e:  # noqa: BLE001
                        res["errors"].append(f"{a} {tag}: still or mp4 failed: {e!r}")
            diff = [s for s in rows.values() if not s["identical"]]
            summary = f"{a} against {name}: {len(rows) - len(diff)} of {len(rows)} clips byte-identical"
            if diff:
                p = sorted(s["psnr_yuv"] for s in diff)
                summary += f"; PSNR of the others {p[0]:.2f} to {p[-1]:.2f} dB (median {p[len(p) // 2]:.2f})"
                res["families"].setdefault(a, {})[f"psnr_vs_{name}"] = [p[0], p[len(p) // 2], p[-1]]
            lines.append(summary)
    lines += [f"ERROR {e}" for e in res["errors"]]
    (CMP / "table.txt").write_text("\n".join(lines) + "\n")
    (CMP / "cmp.json").write_text(json.dumps(res, indent=1, default=str))
    (CMP / "standing.txt").write_text("".join(f"{a}\n" for a in ("ffup", "qkv") if res["families"].get(a, {}).get("stands_on_speed")))
    print("\n".join(lines))
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
