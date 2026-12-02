#!/usr/bin/env python3
"""t1110: two sets of final video rows of one cell side by side (the device clip's against the fp32 reference's; the
reference's forward-1 prediction against its own final rows): PCC over the whole latent, over the top 45% band (where
the sign and wall are), under it, and of the band at latent frames 0/25/50/75/100%. One JSON line to stdout.

    fin1110.py --pr P --tree T --frames N --height H --width W --a ROWS.pt --b ROWS.pt --label TEXT
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    for name in ("--pr", "--tree", "--a", "--b", "--label"):
        p.add_argument(name, required=True)
    p.add_argument("--models", default="/home/smarton/models/minimax-h3")
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    sys.path.insert(0, f"{a.pr}/src")
    spec = importlib.util.spec_from_file_location("ref1110", str(HERE / "ref1110.py"))
    ref = importlib.util.module_from_spec(spec)
    sys.modules["ref1110"] = ref
    spec.loader.exec_module(ref)
    ref.r.HEIGHT, ref.r.WIDTH = a.height, a.width
    packing, _ = ref.r.tree_modules(a.tree)
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    s = ref.r.shapes(a.frames)
    patch = tuple(config["patch_size"])
    want = s["F"] * (s["H"] // patch[1]) * (s["W"] // patch[2])

    def lat(path):  # (C, F, H, W)
        rows = ref.target_rows(path)[:want]
        return packing.unpatchify_video_tokens(rows, s["F"], s["H"], s["W"], config["in_channels"], patch)[0]

    def pcc(x, y):
        x, y = x.double().flatten() - x.double().mean(), y.double().flatten() - y.double().mean()
        return round(float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-30)), 4)

    x, y = lat(a.a), lat(a.b)
    top = slice(0, round(0.45 * s["H"]))
    print(json.dumps({
        "label": a.label, "a": a.a, "b": a.b, "latent": list(x.shape), "pcc": pcc(x, y),
        "pcc_top45": pcc(x[:, :, top], y[:, :, top]), "pcc_bottom": pcc(x[:, :, top.stop:], y[:, :, top.stop:]),
        "pcc_top45_at": {f"{q}%": pcc(x[:, f, top], y[:, f, top])
                         for q in (0, 25, 50, 75, 100) for f in [round(q / 100 * (s["F"] - 1))]},
        "pcc_frame_at": {f"{q}%": pcc(x[:, f], y[:, f])
                         for q in (0, 25, 50, 75, 100) for f in [round(q / 100 * (s["F"] - 1))]},
        "rms_a": round(float(x.pow(2).mean().sqrt()), 4), "rms_b": round(float(y.pow(2).mean().sqrt()), 4),
        "rms_a_minus_b": round(float((x - y).pow(2).mean().sqrt()), 4)}))


if __name__ == "__main__":
    with torch.no_grad():
        main()
