#!/usr/bin/env python3
"""t777: read t764's job outputs (no device). Prints the timed rows per tree/length and the tau-sweep fit.

  analyze.py rows            timed dense/Sol rows from out_{before,after}_f{243,158}/ (run.log + mp4/diag.json)
  analyze.py sweep           per-arm sweep table and the fit  per-call ms = fixed + cost x kept blocks
  analyze.py prepass         pre-pass call times per forward (where the >3 ms calls sit)
"""
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

R = Path("/home/smarton/fasth3/data/t764")
LAYERS = 50
K_CHUNK_BLOCKS = 4  # k_chunk 256 / block 64
TRACED = {243: (1880, 1414), 158: (1046, 762)}  # timed ms/step, after tree: dense, Sol tau 1.0 (jobs 685, 690)


def timed_rows():
    for frames in (243, 158):
        for tree in ("before", "after"):
            d = R / f"out_{tree}_f{frames}"
            if not (d / "run.log").exists():
                print(f"{tree} f{frames}: no run.log")
                continue
            log = (d / "run.log").read_text(errors="replace").splitlines()
            arm, rows, pend = None, {}, None
            for ln in log:
                m = re.search(r"denoise breakdown: (.*)", ln)
                if m:
                    pend = m.group(1)
                m = re.search(r"t764 gen wall arm=(\S+) rep=(\d+) ([\d.]+) s", ln)
                if m and pend:
                    ms = re.search(r"\((\d+) ms/step\)", pend).group(1)
                    first = re.search(r"first step ([\d.]+)s", pend).group(1)
                    steady = re.search(r"steady ([\d.]+)s", pend).group(1)
                    rows.setdefault(m.group(1), []).append((int(ms), float(m.group(3)), float(first), float(steady)))
                    pend = None
            diag = json.loads((d / "mp4" / "diag.json").read_text()) if (d / "mp4" / "diag.json").exists() else {}
            md5 = {m.group(2): m.group(1) for ln in log if (m := re.match(r"([0-9a-f]{32})\s+mp4/(\S+)\.mp4", ln))}
            for arm, r in rows.items():
                a = diag.get("arms", {}).get(arm, {})
                calls = {k.split(":")[1]: v for k, v in a.get("calls_ms", {}).items()}
                med = {}
                for k, v in calls.items():
                    v = v[-(len(v) // LAYERS - 1) * LAYERS :] if len(v) >= 2 * LAYERS else v  # drop the first forward
                    med[k] = (st.median(v), np.percentile(v, 10), np.percentile(v, 90))
                print(
                    f"{tree} f{frames} {arm}: ms/step {[x[0] for x in r]} wall {[x[1] for x in r]} first {[x[2] for x in r]}"
                    f" steady {[x[3] for x in r]} | eager "
                    + ", ".join(f"{k} {m[0]:.2f} (p10 {m[1]:.2f}, p90 {m[2]:.2f})" for k, m in med.items() if m[0] > 1.0)
                    + f" | md5 {md5.get(f'{arm}_f{frames}_s0', '?')}"
                )
            ms = [m for m in diag.get("masks", [])]
            if ms:
                dens = [m["density"] for m in ms]
                print(
                    f"   masks n={len(ms)} nb={ms[0]['nb']} sink_blocks={ms[0]['sink_blocks']} density {min(dens):.3f}-{max(dens):.3f}"
                    f" core max/mean {min(m['core_max_over_mean'] for m in ms):.2f}-{max(m['core_max_over_mean'] for m in ms):.2f}"
                    f" device max/mean {min(m['device_max_over_mean'] for m in ms):.2f}-{max(m['device_max_over_mean'] for m in ms):.2f}"
                    f" row0 dense {ms[0]['row0_dense_frac']:.3f}"
                )


def prepass():
    for d in sorted(glob.glob(str(R / "out_*" / "mp4" / "diag.json"))):
        diag = json.loads(Path(d).read_text())
        tag = Path(d).parent.parent.name
        for arm, a in diag["arms"].items():
            v = a.get("calls_ms", {}).get(f"{arm}:sol_prepass")
            if not v:
                continue
            fw = [v[i : i + LAYERS] for i in range(0, len(v), LAYERS)]
            hi = [sum(x > 3 for x in f) for f in fw]
            print(
                f"{tag} {arm}: calls {len(v)} >3ms {sum(hi)} (per forward {hi}) | forward 0: median {st.median(fw[0][1:]):.1f} ms,"
                f" first call {fw[0][0]:.0f} ms | forwards 1+: median {st.median(sum(fw[1:], [])):.2f} ms,"
                f" per-forward sum {min(sum(f) for f in fw[1:]):.0f}-{max(sum(f) for f in fw[1:]):.0f} ms"
            )


def mask_chunk_stats(frames, name):
    """Block-level and k-chunk-level kept counts of one dumped mask (8 SP shards of TP rank 0)."""
    p = R / "masks" / f"f{frames}" / f"mask_{name}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    m = z["mask"]  # [shards, H, nb, nb*shards]
    S, H, nb, _ = m.shape
    kb = m.reshape(S, H, nb, S, nb)
    padk = (-nb) % K_CHUNK_BLOCKS
    kc = np.pad(kb, ((0, 0),) * 4 + ((0, padk),)).reshape(S, H, nb, S, -1, K_CHUNK_BLOCKS)
    any_chunk = kc.any(-1)  # a k chunk (4 blocks) holding at least one kept block
    return {
        "kept_per_chip": m.reshape(S, -1).sum(1).astype(float),  # per SP device
        "pairs_per_chip": float(m[0].size),
        "chunk_any_frac": float(any_chunk.mean()),
        "chunk_any_per_chip": any_chunk.reshape(S, -1).sum(1).astype(float),
        "row_kept": m.sum(-1),  # [S, H, nb]
    }


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.stack([np.ones_like(x), x], 1)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ np.array([a, b])
    ss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ((y - pred) ** 2).sum() / ss if ss > 0 else float("nan")
    return a, b, r2, float(np.abs(y - pred).max())


def sweep():
    for frames in (243, 158):
        dirs = sorted(glob.glob(str(R / f"out_*_f{frames}_sweep_*")))
        arms = {}
        for d in dirs:
            p = Path(d) / "mp4" / "diag.json"
            if not p.exists():
                print(f"{Path(d).name}: no diag.json")
                continue
            diag = json.loads(p.read_text())
            if "skipped_from" in diag:
                print(f"{Path(d).name}: skipped from arm {diag['skipped_from']}")
            for arm, a in diag["arms"].items():
                arms[arm] = (a, [m for m in diag["masks"] if m["arm"] == arm], Path(d).name)
        if not arms:
            print(f"f{frames}: no sweep output")
            continue
        dense = None
        for tree in ("after", "before"):
            p = R / f"out_{tree}_f{frames}" / "mp4" / "diag.json"
            if p.exists():
                v = json.loads(p.read_text())["arms"]["dense"]["calls_ms"]["dense:ring_joint_scaled_dot_product_attention"]
                dense = (tree, st.median(v[2 * LAYERS :]))
                break
        print(f"\n== f{frames}: dense ring op (eager, {dense[0] if dense else '?'} tree) {dense[1] if dense else float('nan'):.2f} ms per call")
        print("arm | density | kept blocks/chip (mean, max) | k-chunk any-kept frac | sparse ms median (p10-p90) | pre-pass ms median | per-forward pre-pass ms | cold gen s")
        tot = {}
        pts = []  # (arm, layer, kept mean per chip, kept max per chip, chunk-any per chip mean, busiest core kept, ms)
        per_arm = []
        for arm, (a, masks, dname) in sorted(arms.items(), key=lambda kv: -float(kv[0].split("@")[1]) if "@" in kv[0] else 0):
            sp = a["calls_ms"].get(f"{arm}:sparse_ring_sdpa", [])
            pp = a["calls_ms"].get(f"{arm}:sol_prepass", [])
            if len(sp) < 2 * LAYERS:
                print(f"{arm}: only {len(sp)} sparse calls")
                continue
            fw = np.array(sp[: len(sp) // LAYERS * LAYERS]).reshape(-1, LAYERS)[1:]  # forwards 1+, [F, layers]
            ppf = np.array(pp[: len(pp) // LAYERS * LAYERS]).reshape(-1, LAYERS)[1:]
            lay_ms = np.median(fw, 0)
            dens = np.mean([m["density"] for m in masks]) if masks else float("nan")
            kept_mean, kept_max, chunk_fr = [], [], []
            name = arm.replace("@", "_tau")
            for layer in sorted({m["layer"] for m in masks}):
                ks, kmx, cc, cmax = [], [], [], []
                for m in masks:
                    if m["layer"] != layer:
                        continue
                    ks.append(np.mean(m["kept_per_device"]))
                    kmx.append(np.max(m["kept_per_device"]))
                    cmax.append(m["core_max"])
                    cs = mask_chunk_stats(frames, f"{name}_step{m['step']}_layer{layer}")
                    if cs:
                        cc.append(cs["chunk_any_per_chip"].mean())
                        chunk_fr.append(cs["chunk_any_frac"])
                pts.append((arm, layer, np.mean(ks), np.mean(kmx), np.mean(cc) if cc else np.nan, np.mean(cmax), lay_ms[layer]))
                kept_mean.append(np.mean(ks))
                kept_max.append(np.mean(kmx))
            flat = fw.ravel()
            per_arm.append((arm, dens, np.mean(kept_mean) if kept_mean else np.nan, np.median(flat)))
            tot[arm] = float(np.median((fw + ppf).sum(1)))  # eager op + pre-pass per forward
            print(
                f"{arm} | {dens:.3f} | {np.mean(kept_mean) / 1e3:.0f}k, {np.mean(kept_max) / 1e3:.0f}k | "
                f"{np.mean(chunk_fr) if chunk_fr else float('nan'):.3f} | {np.median(flat):.2f} ({np.percentile(flat, 10):.2f}-{np.percentile(flat, 90):.2f}) | "
                f"{np.median(ppf):.2f} | {ppf.sum(1).min():.0f}-{ppf.sum(1).max():.0f} | {a['cold_gen_s']:.0f}  [{dname}]"
            )
        if "sol@1.0" in tot:
            # The sweep gens are eager with mask dumps, so their own ms/step is not a timed row. Shift the timed
            # tau 1.0 step by the eager difference per forward (same ops and shapes, only the mask changes).
            dn, sol = TRACED[frames]
            print("estimated timed ms/step = timed tau 1.0 step + eager (op + pre-pass) per forward minus tau 1.0's:")
            for arm, t in tot.items():
                est = sol + t - tot["sol@1.0"]
                print(f"  {arm}: eager {t:.0f} ms per forward -> {est:.0f} ms/step, {dn / est:.2f}x dense")
        if len(pts) < 3:
            continue
        P = np.array([p[2:] for p in pts], float)
        y = P[:, 4]
        print(f"fit over {len(pts)} points (arm x dumped layer; ms = median of forwards 1+ of that layer):")
        for label, col, unit in (
            ("kept blocks per chip (mean of 8 SP chips)", 0, 1e5),
            ("kept blocks on the busiest chip", 1, 1e5),
            ("k chunks with any kept block, per chip", 2, 1e5),
            ("kept blocks on the busiest core", 3, 1e3),
        ):
            x = P[:, col]
            if np.isnan(x).any():
                print(f"  {label}: no data")
                continue
            a, b, r2, err = fit(x, y)
            print(f"  x = {label}: fixed {a:.2f} ms + {b * unit:.3f} ms per {unit:.0e} (R2 {r2:.4f}, max abs err {err:.2f} ms)")
        sub = [p for p in per_arm if not np.isnan(p[2])]
        if len(sub) >= 2:
            a, b, r2, err = fit([p[1] for p in sub], [p[3] for p in sub])
            print(f"  per-arm medians vs density: fixed {a:.2f} ms + {b:.2f} ms x density (R2 {r2:.4f}, max abs err {err:.2f} ms)")
            for arm, dens, _, ms in sub:
                print(f"    {arm}: density {dens:.3f} measured {ms:.2f} fit {a + b * dens:.2f}" + (f" | x dense {ms / dense[1]:.2f}" if dense else ""))


if __name__ == "__main__":
    {"rows": timed_rows, "sweep": sweep, "prepass": prepass}[sys.argv[1] if len(sys.argv) > 1 else "rows"]()
