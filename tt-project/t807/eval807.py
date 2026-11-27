#!/usr/bin/env python3
"""t807 read-out (from t772's eval772.py). Host only.

  eval807.py [--root /home/smarton/fasth3/data/t807/out] [--ckpt b7|v1] [--only <model>_f<frames>] [--stills]
             [--pick N]

Per checkpoint, cell (<model>_f<frames>) and arm: the measured share of key blocks kept (the cold gen's mask
read-back), the step time after the arm's dense steps, the whole clip, and the quality of each seed's clip against
the dense clip of the same seed and checkpoint: video PSNR and PCC over all frames, audio waveform cosine, as mean
and minimum of the seeds. Gate: PSNR >= 23 dB and audio cosine >= 0.88 (on the mean; `all` = on every seed).
Sparse ms/step = median of the steps after the leading dense steps (step_ms[i] is step i + 2).
Whole clip = to_step1 (text encode and step 1) + the later steps + after_denoise (decode), from the same gens.
A cell of <arm>.rN folders (the paired 10 s row) is read as repetitions: per arm the median over its reps, and each
rep's clip against the dense rep of the same number (dense.rN against dense.r1: the run-to-run floor).
Quality per clip pair is cached in <root>/<ckpt>/qcache.json. Writes <root>/<ckpt>/eval.json, prints markdown.
--stills: <root>/<ckpt>/stills/<cell>_<arm>_sheet.png (per seed: dense | arm at mid clip) and <cell>_<arm>_s<seed>.png
(the arm's mid frame of its first seed). --pick N: prints PICK=<arm>+... for the 10 s row: the v1 8-forward arms
that pass the gate on the mean, best PSNR first, at most N; with none passing, the best two by PSNR.
"""
import argparse
import json
import statistics as st
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

W, H = 1344, 768
PSNR_MIN, COS_MIN = 23.0, 0.88


def recs(d):
    f = d / "results.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def frames(path):
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE
    )
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            p.wait()
            return
        yield np.frombuffer(b, np.uint8).astype(np.float32)


def video(a, b):
    """PSNR (from the mean of the frames' MSE, as eval772) and Pearson correlation over all pixels of all frames."""
    mse, n = [], 0
    sx = sy = sxx = syy = sxy = 0.0
    for x, y in zip(frames(a), frames(b)):
        mse.append(float(np.mean((x - y) ** 2)))
        n += x.size
        sx += float(x.sum(dtype=np.float64))
        sy += float(y.sum(dtype=np.float64))
        sxx += float(np.dot(x, x))
        syy += float(np.dot(y, y))
        sxy += float(np.dot(x, y))
    if not mse:
        return None, None
    cov, vx, vy = sxy - sx * sy / n, sxx - sx * sx / n, syy - sy * sy / n
    pcc = cov / max((vx * vy) ** 0.5, 1e-9)
    return round(10 * np.log10(255.0**2 / max(st.fmean(mse), 1e-9)), 2), round(float(pcc), 4)


def cosine(a, b):
    x, y = np.load(a).ravel().astype(np.float64), np.load(b).ravel().astype(np.float64)
    n = min(len(x), len(y))
    return round(float(x[:n] @ y[:n] / (np.linalg.norm(x[:n]) * np.linalg.norm(y[:n]) + 1e-12)), 4)


def quality(pair):
    ref, clip = pair
    p, c = video(ref, clip)
    return p, c, cosine(Path(ref).with_suffix(".npy"), Path(clip).with_suffix(".npy"))


def timing(rs):
    t = [r for r in rs if r["kind"] == "timed" and r["task"] == "t2v"]
    if not t:
        return None
    sol = t[0].get("sol", {})
    skip = max(int(sol.get("H3_SOL_DENSE_STEPS", 1)) - 1, 0) if sol.get("H3_SOL_ATTN") == "1" else 0
    steps = [x for r in t for x in r["step_ms"][skip:]]
    out = {
        "n": len(t),
        "ms_step": round(st.median(steps), 1) if steps else None,
        "ms_step_all": round(st.fmean(x for r in t for x in r["step_ms"]), 1),
        "wall_s": round(st.median(r["wall_s"] for r in t), 3),
        "walls": [r["wall_s"] for r in t],
        "sol": sol,
    }
    if all(r.get("to_step1_s") is not None for r in t):
        out["to_step1_s"] = round(st.median(r["to_step1_s"] for r in t), 3)
        out["later_steps_s"] = round(st.median(sum(r["step_ms"]) / 1e3 for r in t), 3)
        out["after_denoise_s"] = round(st.median(r["after_denoise_s"] for r in t), 3)
        out["residue_s"] = round(
            st.median(r["wall_s"] - r["to_step1_s"] - sum(r["step_ms"]) / 1e3 - r["after_denoise_s"] for r in t), 3
        )
    return out


def density(rs):
    d = [r["density"] for r in rs if r.get("kind") == "cold" and "mean" in r.get("density", {})]
    return d[-1] if d else None


def mid_frame(path, nframes):
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{nframes / 24 / 2:.2f}", "-i", str(path), "-frames:v", "1"]
    b = subprocess.run(cmd + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, check=False).stdout
    return np.frombuffer(b, np.uint8).reshape(H, W, 3) if len(b) == W * H * 3 else None


def stills(out, cell, arm, pairs, nframes):
    from PIL import Image

    out.mkdir(exist_ok=True)
    rows, first = [], None
    for seed, ref, clip in pairs:
        a, b = mid_frame(ref, nframes), mid_frame(clip, nframes)
        if a is None or b is None:
            continue
        if first is None:
            first = seed
            Image.fromarray(b).save(out / f"{cell}_{arm}_s{seed}.png")
        rows.append(np.concatenate([a[::2, ::2], b[::2, ::2]], axis=1))
    if rows:
        Image.fromarray(np.concatenate(rows, axis=0)).save(out / f"{cell}_{arm}_sheet.png")


def agg(vals):
    vals = [v for v in vals if v is not None]
    return (round(st.fmean(vals), 4), round(min(vals), 4)) if vals else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/smarton/fasth3/data/t807/out")
    ap.add_argument("--ckpt")
    ap.add_argument("--only")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--pick", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    pick_rows = []
    for ck in [a.ckpt] if a.ckpt else ["v1", "b7"]:
        root = Path(a.root) / ck
        if not root.is_dir():
            continue
        cache_file = root / "qcache.json"
        cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        rows, jobs = [], {}
        for cell in sorted(p for p in root.iterdir() if p.is_dir() and "_f" in p.name and a.only in (None, p.name)):
            paired = not (cell / "dense").is_dir()
            if paired and not (cell / "dense.r1").is_dir():
                continue
            nframes = int(cell.name.split("_f")[1])
            for arm in sorted(p for p in cell.iterdir() if p.is_dir()):
                rs = recs(arm)
                t = timing(rs)
                if arm.name.startswith("p@"):
                    d = density(rs)
                    if d:
                        rows.append({"ckpt": ck, "cell": cell.name, "arm": arm.name, "probe": True, "density": d})
                    continue
                if not t:
                    continue
                base, _, rep = arm.name.partition(".r")
                row = {"ckpt": ck, "cell": cell.name, "arm": arm.name, "base": base, "rep": rep, **t, "density": density(rs)}
                if paired:
                    ref_arm = f"dense.r{rep}" if base != "dense" else ("dense.r1" if rep != "1" else None)
                else:
                    ref_arm = "dense" if base != "dense" else None
                pairs = []
                if ref_arm:
                    for clip in sorted(arm.glob("t2v_s*.mp4")):
                        ref = cell / ref_arm / clip.name
                        if ref.exists() and ref.with_suffix(".npy").exists() and clip.with_suffix(".npy").exists():
                            seed = clip.stem.split("_s")[1]
                            key = f"{cell.name}/{arm.name}/{seed}/{ref.stat().st_mtime_ns}/{clip.stat().st_mtime_ns}"
                            pairs.append((seed, str(ref), str(clip), key))
                            if key not in cache:
                                jobs[key] = (str(ref), str(clip))
                row["_pairs"] = pairs
                row["_nframes"] = nframes
                rows.append(row)
        if jobs:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                for key, q in zip(jobs, ex.map(quality, jobs.values())):
                    cache[key] = q
            cache_file.write_text(json.dumps(cache))
        for row in rows:
            pairs = row.pop("_pairs", [])
            nframes = row.pop("_nframes", None)
            if pairs:
                q = {seed: cache[key] for seed, _, _, key in pairs}
                row["psnr"] = {s: v[0] for s, v in q.items()}
                row["pcc"] = {s: v[1] for s, v in q.items()}
                row["cos"] = {s: v[2] for s, v in q.items()}
                row["psnr_mean"], row["psnr_min"] = agg(row["psnr"].values())
                row["pcc_mean"], row["pcc_min"] = agg(row["pcc"].values())
                row["cos_mean"], row["cos_min"] = agg(row["cos"].values())
                if row["psnr_mean"] is not None and row["cos_mean"] is not None:
                    row["gate_mean"] = bool(row["psnr_mean"] >= PSNR_MIN and row["cos_mean"] >= COS_MIN)
                    row["gate_all"] = bool(row["psnr_min"] >= PSNR_MIN and row["cos_min"] >= COS_MIN)
                if a.stills and row["base"] != "dense":
                    stills(root / "stills", row["cell"], row["arm"], [(s, r, c) for s, r, c, _ in pairs], nframes)
        dense = {(r["cell"], r.get("rep", "")): r for r in rows if r.get("base") == "dense"}
        for row in rows:
            d = dense.get((row["cell"], row.get("rep", "")))
            if d and not row.get("probe"):
                row["dense_ms_step"] = d["ms_step"]
                row["x_step"] = round(d["ms_step"] / row["ms_step"], 3) if row["ms_step"] else None
                row["x_e2e"] = round(d["wall_s"] / row["wall_s"], 3)
        (root / "eval.json").write_text(json.dumps(rows, indent=1))
        if ck == "v1":
            pick_rows = [r for r in rows if r["cell"] == "eros8_f158" and r.get("psnr_mean") is not None]
        for cell in sorted({r["cell"] for r in rows}):
            print(f"\n### {ck} {cell}\n")
            print(
                "| arm | n | share kept | by forward | ms/step after dense steps | x step | whole clip s | x e2e "
                "| to step 1 s | later steps s | after denoise s | residue s | PSNR dB mean / min | PCC mean / min "
                "| audio cos mean / min | gate mean / all |"
            )
            print("|" + "---|" * 16)
            for r in [r for r in rows if r["cell"] == cell]:
                d = r.get("density") or {}
                if r.get("probe"):
                    print(f"| {r['arm']} (probe) | - | {d.get('mean')} | {d.get('by_forward', '')} |" + " |" * 12)
                    continue
                print(
                    f"| {r['arm']} | {r['n']} | {d.get('mean', '')} | {d.get('by_forward', '')} | {r['ms_step']} "
                    f"| {r.get('x_step', '')} | {r['wall_s']} | {r.get('x_e2e', '')} | {r.get('to_step1_s', '')} "
                    f"| {r.get('later_steps_s', '')} | {r.get('after_denoise_s', '')} | {r.get('residue_s', '')} "
                    f"| {r.get('psnr_mean', '')} / {r.get('psnr_min', '')} | {r.get('pcc_mean', '')} / {r.get('pcc_min', '')} "
                    f"| {r.get('cos_mean', '')} / {r.get('cos_min', '')} | {r.get('gate_mean', '')} / {r.get('gate_all', '')} |"
                )
            reps = [r for r in rows if r["cell"] == cell and r.get("rep")]
            if reps:
                print(f"\nPaired reps, {ck} {cell} (median of each arm's reps):\n")
                print("| arm | reps | ms/step after dense steps | whole clip s (each rep) | whole clip s median | x e2e against dense |")
                print("|---|---|---|---|---|---|")
                dw = [r["wall_s"] for r in reps if r["base"] == "dense"]
                for base in sorted({r["base"] for r in reps}, key=lambda b: (b != "dense", b)):
                    rr = [r for r in reps if r["base"] == base]
                    w = st.median(r["wall_s"] for r in rr)
                    x = round(st.median(dw) / w, 3) if dw else ""
                    ms = round(st.median(r["ms_step"] for r in rr), 1)
                    print(f"| {base} | {len(rr)} | {ms} | {[r['wall_s'] for r in rr]} | {round(w, 3)} | {x} |")
    if a.pick:
        cand = sorted(pick_rows, key=lambda r: -r["psnr_mean"])
        ok = [r["arm"] for r in cand if r.get("gate_mean")][: a.pick]
        print("\nPICK=" + "+".join(ok or [r["arm"] for r in cand[:2]]))


if __name__ == "__main__":
    main()
