#!/usr/bin/env python3
"""t772 read-out: per model, clip length, arm and task, the step times and e2e against dense and the quality
against the dense clip of the same seed (video PSNR over all frames, audio waveform cosine). Host only.

  eval772.py [--root /home/smarton/fasth3/data/t772/out] [--stills] [--only <model>_f<frames>]

Sparse ms/step = median of the steps after the arm's leading dense steps (step_ms[i] is step i + 2); dense ms/step
= median of the dense arm's steps. Writes <root>/eval.json and prints a markdown table; --stills also writes
<root>/stills/<model>_f<frames>_<arm>_<task>_s<seed>.png (dense | arm at mid clip).
"""
import argparse
import json
import statistics as st
import subprocess
from pathlib import Path

import numpy as np

W, H = 1344, 768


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


def psnr(a, b):
    mse = [float(np.mean((x - y) ** 2)) for x, y in zip(frames(a), frames(b))]
    if not mse:
        return None
    return round(10 * np.log10(255.0**2 / max(st.fmean(mse), 1e-9)), 2)


def cosine(a, b):
    x, y = np.load(a).ravel().astype(np.float64), np.load(b).ravel().astype(np.float64)
    n = min(len(x), len(y))
    return round(float(x[:n] @ y[:n] / (np.linalg.norm(x[:n]) * np.linalg.norm(y[:n]) + 1e-12)), 4)


def timing(rs, task):
    t = [r for r in rs if r["kind"] == "timed" and r["task"] == task]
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
    }
    for kind in ("cold", "switch"):
        k = [r["wall_s"] for r in rs if r["kind"] == kind and r["task"] == task]
        if k:
            out[f"{kind}_wall_s"] = k[-1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/smarton/fasth3/data/t772/out")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--only")
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    for cell in sorted(p for p in root.iterdir() if (p / "dense").is_dir() and a.only in (None, p.name)):
        dense = recs(cell / "dense")
        for arm in sorted(p for p in cell.iterdir() if p.is_dir() and p.name != "stills"):
            rs = recs(arm)
            for task in ("t2v", "fl2v"):
                t, d = timing(rs, task), timing(dense, task)
                if not t or not d:
                    continue
                row = {"cell": cell.name, "arm": arm.name, "task": task, **t, "dense_ms_step": d["ms_step"]}
                row["x_step"] = round(d["ms_step"] / t["ms_step"], 3) if t["ms_step"] else None
                row["x_e2e"] = round(d["wall_s"] / t["wall_s"], 3)
                if arm.name != "dense":
                    q = {}
                    for clip in sorted(arm.glob(f"{task}_s*.mp4")):
                        # <arm>.rN is a repeat of <arm>: its row is the run-to-run noise floor, not a compare with dense
                        ref = cell / (arm.name.split(".r")[0] if ".r" in arm.name else "dense") / clip.name
                        if not ref.exists():
                            continue
                        seed = clip.stem.split("_s")[1]
                        q[seed] = (psnr(ref, clip), cosine(ref.with_suffix(".npy"), clip.with_suffix(".npy")))
                        if a.stills:
                            (root / "stills").mkdir(exist_ok=True)
                            png = root / "stills" / f"{cell.name}_{arm.name}_{clip.stem}.png"
                            mid = f"{int(cell.name.split('_f')[1]) / 24 / 2:.2f}"
                            cmd = ["ffmpeg", "-v", "error", "-y", "-ss", mid, "-i", str(ref), "-ss", mid, "-i", str(clip)]
                            subprocess.run(cmd + ["-filter_complex", "hstack", "-frames:v", "1", str(png)], check=False)
                    if q:
                        row["psnr"] = {s: v[0] for s, v in q.items()}
                        row["cos"] = {s: v[1] for s, v in q.items()}
                        row["psnr_mean"] = round(st.fmean(v[0] for v in q.values() if v[0] is not None), 2)
                        row["cos_mean"] = round(st.fmean(v[1] for v in q.values()), 4)
                rows.append(row)
    (root / "eval.json").write_text(json.dumps(rows, indent=1))
    print("| cell | arm | task | n | ms/step dense | ms/step arm | x step | e2e s | x e2e | switch s | PSNR dB | audio cos |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['cell']} | {r['arm']} | {r['task']} | {r['n']} | {r['dense_ms_step']} | {r['ms_step']} | {r['x_step']} "
            f"| {r['wall_s']} | {r['x_e2e']} | {r.get('switch_wall_s', '')} | {r.get('psnr_mean', '')} {r.get('psnr', '')} "
            f"| {r.get('cos_mean', '')} {r.get('cos', '')} |"
        )


if __name__ == "__main__":
    main()
