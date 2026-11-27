#!/usr/bin/env python3
"""t808 read-out, host only. Clips: <root>/out/f<frames>_fw<forwards>/k<arm>/t2v_fox_s<seed>.mp4 and .audio.npy
(test_t808_drive.py); the reference of every arm is k0 of the same folder (full size, default schedule).

  post808.py quality <frames> <forwards> <arm>...   video PSNR and PCC over all frames, audio waveform cosine,
                                                    per seed -> cmp/f<frames>_fw<forwards>/quality.json
  post808.py vb <frames> <forwards> <arm>           #707's VBench summary and verdict rule on cmp/.../vb/k<arm>
  post808.py rows <frames> <forwards>               times per arm from results.jsonl and lat/upscale.jsonl
"""
import json
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("/home/smarton/fasth3/data/t808")
W, H = 1344, 768
SEEDS = range(5)


def frames(path):
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE
    )
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            p.wait()
            return
        yield np.frombuffer(b, np.uint8).astype(np.float64)


def video(a, b):
    """PSNR from the mean squared error over all frames, and Pearson's r over all pixel values of all frames."""
    n = sx = sy = sxx = syy = sxy = se = 0.0
    count = 0
    for x, y in zip(frames(a), frames(b)):
        n += x.size
        sx += x.sum()
        sy += y.sum()
        sxx += (x * x).sum()
        syy += (y * y).sum()
        sxy += (x * y).sum()
        se += ((x - y) ** 2).sum()
        count += 1
    cov, vx, vy = sxy - sx * sy / n, sxx - sx * sx / n, syy - sy * sy / n
    return {
        "psnr": round(10 * np.log10(255.0**2 / max(se / n, 1e-9)), 2),
        "pcc": round(cov / np.sqrt(vx * vy), 4),
        "frames": count,
    }


def cosine(a, b):
    x, y = np.load(a).ravel().astype(np.float64), np.load(b).ravel().astype(np.float64)
    n = min(len(x), len(y))
    return round(float(x[:n] @ y[:n] / (np.linalg.norm(x[:n]) * np.linalg.norm(y[:n]) + 1e-12)), 4)


def quality(out, cmp_dir, arms):
    path = cmp_dir / "quality.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for arm in arms:
        rows = res.setdefault(arm, {})
        for s in SEEDS:
            ref, clip = out / "k0" / f"t2v_fox_s{s}.mp4", out / f"k{arm}" / f"t2v_fox_s{s}.mp4"
            if str(s) in rows or not (ref.exists() and clip.exists()):
                continue
            rows[str(s)] = video(ref, clip)
            rows[str(s)]["audio_cos"] = cosine(ref.with_suffix(".audio.npy"), clip.with_suffix(".audio.npy"))
            path.write_text(json.dumps(res, indent=1))
    print(f"{'arm':5} {'n':>2} {'PSNR mean':>9} {'min':>6} {'PCC mean':>9} {'min':>7} {'audio cos mean':>14} {'min':>7}")
    for arm in arms:
        v = list(res.get(arm, {}).values())
        if v:
            cols = [[r[key] for r in v] for key in ("psnr", "pcc", "audio_cos")]
            print(
                f"{arm:5} {len(v):2d} {st.fmean(cols[0]):9.2f} {min(cols[0]):6.2f} {st.fmean(cols[1]):9.4f} "
                f"{min(cols[1]):7.4f} {st.fmean(cols[2]):14.4f} {min(cols[2]):7.4f}"
            )
            print("      per seed: " + "  ".join(f"s{s} {r['psnr']}/{r['pcc']}/{r['audio_cos']}" for s, r in sorted(res[arm].items())))


def vb(cmp_dir, arm, head):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t707"))
    import vbsum707 as m

    m.MODES, m.CASES = ("t2v",), ("fox",)
    sys.argv = [sys.argv[0], str(cmp_dir / "vb" / f"k{arm}")]
    rc = m.main()
    out = cmp_dir / "vb" / f"k{arm}" / "vbench.txt"
    out.write_text(head + out.read_text())
    return rc


def med(xs):
    return round(st.median(xs), 3)


def rows(out):
    """Per arm: median wall, sections and step durations of the timed gens, the hand-off, and what is left of the
    wall after every section (sections may nest: read the names)."""
    recs = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines() if line.strip()]
    print(f"== {out}: {len(recs)} gens, jobs {sorted({r['job'] for r in recs})}")
    for r in recs:
        if r["kind"] != "timed":
            d = [round(b - a, 2) for a, b in zip([0.0] + r["step_end_s"], r["step_end_s"])]
            print(f"   {r['kind']:5} f{r['forwards']} {r['arm']:3} {r['wall_s']:8.2f} job {r['job']} {r['cache_misses']} {d}")
    cells = defaultdict(list)
    for r in recs:
        if r["kind"] == "timed":
            cells[(r["forwards"], r["arm"])].append(r)
    res = {}
    for (fw, arm), rs in sorted(cells.items()):
        walls = [r["wall_s"] for r in rs]
        names = sorted({n for r in rs for n in r["sections_s"]})
        secs = {n: med([r["sections_s"].get(n, 0.0) for r in rs]) for n in names}
        durs = [[b - a for a, b in zip([0.0] + r["step_end_s"], r["step_end_s"])] for r in rs]
        per = [med([d[i] for d in durs]) for i in range(min(len(d) for d in durs))]
        hand = {key: med([r["handoff"][key] for r in rs]) for key in rs[0]["handoff"] if key != "lowres_pcc"}
        pcc = [r["handoff"]["lowres_pcc"] for r in rs if "lowres_pcc" in r["handoff"]]
        res[arm] = {"n": len(rs), "wall": med(walls), "sections": secs, "steps": per, "handoff": hand}
        print(f"-- f{fw} {arm}: n={len(rs)} seeds {sorted(r['seed'] for r in rs)} jobs {sorted({r['job'] for r in rs})}")
        print(f"   wall median {med(walls)} s (min {min(walls):.3f}, max {max(walls):.3f}); sections {secs}")
        print(f"   step durations (median; step 0 starts with the denoising section): {per} sum {sum(per):.3f}")
        print(f"   hand-off {hand}{f'; low-res latent against the saved one: PCC min {min(pcc)}' if pcc else ''}")
        print(f"   export median {med([r.get('export_s', 0.0) for r in rs])} s (not in wall)")
        for line in rs[len(rs) // 2]["log"]:
            print(f"   log s{rs[len(rs) // 2]['seed']}: {line[:600]}")
    up = R / "lat" / "upscale.jsonl"
    if up.exists():
        print("-- upscaler on the host (upscale.jsonl): stem frames threads seconds at_once load1_before")
        for line in up.read_text().splitlines():
            u = json.loads(line)
            print(f"   {u['stem']:22} {u['frames']:3} {u['threads']:2} {u['seconds']:8.2f} {u['at_once']} {u['load1_before']}")
    (out / "rows.json").write_text(json.dumps(res, indent=1))


def main():
    what, n, fw = sys.argv[1], sys.argv[2], sys.argv[3]
    out, cmp_dir = R / "out" / f"f{n}_fw{fw}", R / "cmp" / f"f{n}_fw{fw}"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    if what == "quality":
        quality(out, cmp_dir, sys.argv[4:])
    elif what == "vb":
        arm = sys.argv[4]
        head = f"t808: hifi2 = default schedule (k0, full size), lofi = arm {arm}; 10Eros-Max beta7, {n} frames, {fw} forwards, dense, fox prompt, seeds 0-4\n"
        sys.exit(vb(cmp_dir, arm, head))
    else:
        rows(out)


if __name__ == "__main__":
    main()
