# t769 frame check (CPU only, blx04): each arm against base, clip by clip, from the saved mp4s.
# Per pair: PSNR over all frames (mean and worst frame). PSNR alone decides nothing: two HiFi2 runs already differ
# by the drift floor (19-23 dB). Per clip: t707/motion707.py's reference-free motion and sharpness, with its rule.
# Per pair it writes a strip to look at: frames 0, 60, 120, 180, 240 of base (top row) and of the arm (bottom row).
# Usage: cmp769.py <root holding out_<arm>_f243/t2v_<case>_s<seed>.mp4> <base arm> <arm>...   -> <root>/cmp/
import json, math, sys
from pathlib import Path

import cv2, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t707"))
from motion707 import figures

PICK = (0, 60, 120, 180, 240)


def pair(base, arm, strip):
    a, b = cv2.VideoCapture(str(base)), cv2.VideoCapture(str(arm))
    ps, rows, i = [], ([], []), 0
    while True:
        (oa, fa), (ob, fb) = a.read(), b.read()
        if not (oa and ob):
            break
        mse = float(np.mean((fa.astype(np.float32) - fb.astype(np.float32)) ** 2))
        ps.append(99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse))
        if i in PICK:
            for row, f in zip(rows, (fa, fb)):
                row.append(cv2.resize(f, (448, 256), interpolation=cv2.INTER_AREA))
        i += 1
    assert i > 100, f"{arm}: only {i} frames in common with {base}"
    cv2.imwrite(str(strip), np.vstack([np.hstack(r) for r in rows]))
    return {"frames": i, "psnr_mean": float(np.mean(ps)), "psnr_min": float(np.min(ps))}


def main(root, base, *arms):
    root = Path(root)
    out = root / "cmp"
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    clips = lambda arm: {p.stem: p for p in sorted((root / f"out_{arm}_f243").glob("t2v_*_s*.mp4"))}
    b = clips(base)
    fig, res = {base: {t: figures(p) for t, p in b.items()}}, {}
    lines = [f"t769 frame check against {base} ({len(b)} base clips): motion707's figures and rule, PSNR for the record"]
    for arm in arms:
        a = {t: p for t, p in clips(arm).items() if t in b}
        if len(a) < 2:
            lines.append(f"\n{arm}: {len(a)} clips with a base clip, skipped")
            continue
        fig[arm] = {t: figures(p) for t, p in a.items()}
        pairs = {t: pair(b[t], p, out / f"strip_{arm}_{t}.png") for t, p in a.items()}
        res[arm] = {"pairs": pairs, "stats": {}}
        lines.append(f"\n{arm} vs {base}, {len(a)} pairs: PSNR mean {np.mean([v['psnr_mean'] for v in pairs.values()]):.1f} dB, "
                     f"worst frame {min(v['psnr_min'] for v in pairs.values()):.1f} dB")
        lines.append(f"{'figure':10} {base:>9} {arm:>9} {'gap':>9} {'seed sd':>8} {'gap se':>8}  verdict")
        cases = sorted({t.split("_")[1] for t in a})
        for name in ("motion", "sharpness"):
            h = [fig[base][t][name] for t in a]
            l = [fig[arm][t][name] for t in a]
            dev = []
            for c in cases:
                hs = [fig[base][t][name] for t in a if t.split("_")[1] == c]
                dev += [x - np.mean(hs) for x in hs]
            gaps = np.array(l) - np.array(h)
            sd = math.sqrt(sum(d * d for d in dev) / max(len(dev) - len(cases), 1))  # pooled within case
            gap, se = float(gaps.mean()), float(gaps.std(ddof=1) / math.sqrt(len(gaps)))
            verdict = "within spread" if abs(gap) <= sd else ("differs" if abs(gap) > 2 * se else "outside spread, not significant")
            res[arm]["stats"][name] = {base: float(np.mean(h)), arm: float(np.mean(l)), "gap": gap, "seed_sd": sd, "gap_se": se, "verdict": verdict}
            lines.append(f"{name:10} {np.mean(h):9.3f} {np.mean(l):9.3f} {gap:+9.3f} {sd:8.3f} {se:8.3f}  {verdict}")
        for t in a:
            x, y, p = fig[base][t], fig[arm][t], pairs[t]
            lines.append(f"  {t}: PSNR {p['psnr_mean']:.1f} (worst {p['psnr_min']:.1f}) dB, motion {x['motion']:.3f}->{y['motion']:.3f}, "
                         f"sharpness {x['sharpness']:.1f}->{y['sharpness']:.1f}, strip {out / f'strip_{arm}_{t}.png'}")
    (out / "table.txt").write_text("\n".join(lines) + "\n")
    (out / "cmp.json").write_text(json.dumps({"per_clip": fig, "arms": res}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
