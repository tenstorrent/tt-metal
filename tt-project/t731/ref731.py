# t731: reference check of the ref2v A/B (CPU, blx04, the VBench env): how close each clip stays to its reference
# image (the case's sheet.jpg), lofi against hifi2. Two measures per clip:
#   dino  cosine similarity of DINO ViT-B/16 features (the model VBench's subject consistency uses, same
#         transform) between the reference image and 16 evenly spaced frames, mean over the frames
#   hist  sulphur's own ref2v check (deploy/monitor/mode_matrix.py ref_similarity): intersection of the 4x4x4-bin
#         RGB histograms of the clip (4 frames per second, 64 px wide) and of the reference image
# Verdict per measure by #707's rule (vbsum707.py): the lofi-hifi2 gap, paired by clip, is within spread when it is
# no larger than hifi2's seed-to-seed sd (within case, pooled). -> data/t731/cmp/ref.txt, ref.json
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from vbench.utils import dino_transform, load_video

R = Path("/home/smarton/fasth3/data/t731")
CASES, SEEDS, ARMS, NFRAMES = ("ex1", "ex2"), (0, 1, 2, 3, 4), ("hifi2", "lofi"), 16
torch.set_num_threads(8)


def ffmpeg(args):
    p = subprocess.run(["ffmpeg", "-v", "error", *args], capture_output=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors="replace").strip()[-300:] or "ffmpeg failed")
    return p.stdout


def histogram(rgb, bins=4):
    px = np.frombuffer(rgb, np.uint8)
    px = px[: len(px) // 3 * 3].reshape(-1, 3) // (256 // bins)
    h = np.bincount(px[:, 0] * bins * bins + px[:, 1] * bins + px[:, 2], minlength=bins**3).astype(np.float64)
    return h / (h.sum() or 1)


def hist_similarity(mp4, image):
    video = histogram(ffmpeg(["-i", str(mp4), "-vf", "fps=4,scale=64:-2:flags=area,format=rgb24", "-f", "rawvideo", "-"]))
    ref = histogram(ffmpeg(["-i", str(image), "-vf", "scale=64:-2:flags=area,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-"]))
    return float(np.minimum(video, ref).sum())


def pooled_sd(groups):
    ss = sum(((np.asarray(g) - np.mean(g)) ** 2).sum() for g in groups)
    dof = sum(len(g) - 1 for g in groups)
    return float(np.sqrt(ss / dof)) if dof > 0 else float("nan")


def main():
    cases = json.loads((R / "cases" / "cases.json").read_text())
    dino = torch.hub.load(str(Path(os.environ["TORCH_HOME"]) / "hub" / "facebookresearch_dino_main"), "dino_vitb16", source="local").eval()
    tf = dino_transform(224)

    @torch.no_grad()
    def feats(frames):  # uint8 [N, 3, H, W]
        return F.normalize(dino(tf(frames)), dim=-1, p=2)

    ref_feat = {}
    for c in CASES:
        img = np.asarray(Image.open(R / "cases" / cases[c]["sheet"]).convert("RGB"))
        ref_feat[c] = feats(torch.from_numpy(img.copy()).permute(2, 0, 1)[None])
    clips, missing = {}, []
    for arm, c, s in itertools.product(ARMS, CASES, SEEDS):
        tag = f"ref2v_{c}_s{s}"
        mp4 = R / "cmp" / "videos" / arm / f"{tag}.mp4"
        if not mp4.is_file():
            missing.append(f"{arm}_{tag}")
            continue
        video = load_video(str(mp4))
        idx = np.linspace(0, len(video) - 1, NFRAMES).round().astype(int)
        sim = (feats(video[idx]) @ ref_feat[c].T).squeeze(1)
        clips[f"{arm}_{tag}"] = {"dino": float(sim.mean()), "dino_min": float(sim.min()), "hist": hist_similarity(mp4, R / "cases" / cases[c]["sheet"])}
        print(f"[ref731] {arm} {tag}: " + json.dumps(clips[f"{arm}_{tag}"]), flush=True)

    res, lines = {}, []
    lines.append("t731 reference check: similarity of each ref2v clip to its reference image, lofi against hifi2 (ex1, ex2 x seeds 0-4)")
    lines.append(f"{'measure':8} {'hifi2':>8} {'lofi':>8} {'gap':>9} {'seed sd':>8} {'gap se':>8} {'n':>3}  verdict")
    for m in ("dino", "hist"):
        groups, gaps, h, l = [], [], [], []
        for c in CASES:
            g = []
            for s in SEEDS:
                a, b = clips.get(f"hifi2_ref2v_{c}_s{s}"), clips.get(f"lofi_ref2v_{c}_s{s}")
                if a and b:
                    g.append(a[m]); h.append(a[m]); l.append(b[m]); gaps.append(b[m] - a[m])
            if len(g) > 1:
                groups.append(g)
        if len(gaps) < 2:
            continue
        sd, gap = pooled_sd(groups), float(np.mean(gaps))
        se = float(np.std(gaps, ddof=1) / np.sqrt(len(gaps)))
        if abs(gap) <= sd:
            verdict = "within spread"
        elif abs(gap) > 2 * se:
            verdict = "lower" if gap < 0 else "higher"
        else:
            verdict = "outside spread, not significant"
        res[m] = {"hifi2": float(np.mean(h)), "lofi": float(np.mean(l)), "gap": gap, "seed_sd": sd, "gap_se": se, "n": len(gaps), "verdict": verdict}
        lines.append(f"{m:8} {np.mean(h):8.4f} {np.mean(l):8.4f} {gap:+9.4f} {sd:8.4f} {se:8.4f} {len(gaps):3d}  {verdict}")
    if missing:
        lines.append(f"MISSING {len(missing)} clips: {' '.join(missing)}")
    lines += ["", "per clip (hifi2 -> lofi):"]
    for c, s in itertools.product(CASES, SEEDS):
        a, b = clips.get(f"hifi2_ref2v_{c}_s{s}"), clips.get(f"lofi_ref2v_{c}_s{s}")
        if a and b:
            lines.append(f"  ref2v_{c}_s{s}  dino {a['dino']:.4f}->{b['dino']:.4f}  hist {a['hist']:.3f}->{b['hist']:.3f}")
    (R / "cmp" / "ref.json").write_text(json.dumps({"summary": res, "missing": missing, "clips": clips}, indent=1))
    (R / "cmp" / "ref.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if missing or len(res) < 2 else 0


if __name__ == "__main__":
    sys.exit(main())
