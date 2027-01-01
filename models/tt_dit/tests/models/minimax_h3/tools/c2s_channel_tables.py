# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Per-channel native spectra tables of H3 latents, for the clean-part hand-over of the C2S experiment
(`pipelines/minimax_h3/c2s_channel_handover.ChannelTables` reads the file). CPU only, no ttnn, no device.

    python c2s_channel_tables.py --out <folder> --name channel_spectra_v1 [--threads 8] [--tree <tt-metal root>] \
        --latents 24x42:clip_a=<video_latents.npy> --latents 24x42:clip_b=<...> ... (every grid, every clip)

Each file is the final normalised video latents of one native run on that grid, (1, C, T, H, W), as the C2S bench
writes them with `dump_latents`. Writes <name>.npz and <name>.txt into --out. `--tree` defaults to the repository
this file sits in; `c2s_spectral.py` is loaded from it through a stand-in package, so nothing imports ttnn.

npz keys (float64 unless said):
  grids (G, 2) int64, sorted by size; clips (K,) names, the order of the clip axis everywhere
  dct_<H>x<W>   (K, C, H, W)         per clip and channel: mean over the frames of the squared orthonormal 2-D DCT
                                     coefficients (c2s_spectral.dct_power_map); white noise = 1
  tok_<H>x<W>   (K, C, 4, H/2, W/2)  the same for the Haar features of the 2x2 tokens on the token DCT plane
                                     (c2s_spectral.token_power_map; features mean, col, row, diag)
  radial_<H>x<W> (K, C, bins)        radial version of dct_ (c2s_spectral.dct_radial_spectrum; bin i = w = i + 1
                                     cycles per short side; bins above min(H, W) / 2 are corners)
  slopes (C,), slopes_r2 (C,)        b_c: power-law slope of the clip-mean full-grid radial spectrum over w = 8..24
  slopes_per_clip (K, C)             the same fit per clip (full grid)
  slopes_<H>x<W> (C,)                the same fit on each grid over w = H/6 .. H/2 (the same band per latent cell)
  meta                               JSON text: files, sha256, shapes, how made
The pooled map of a grid is the mean over the clip axis (mean over frames and clips).
"""

import argparse
import hashlib
import importlib
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PACKAGE = "c2s_tables_pkg"
BANDS = [(1, 2), (3, 5), (6, 8), (9, 12)]
REPO_ROOT = Path(__file__).resolve().parents[6]


def load_library(tree: Path):
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(tree / "models/tt_dit/pipelines/minimax_h3")]
    sys.modules[PACKAGE] = package
    return importlib.import_module(f"{PACKAGE}.c2s_spectral")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = torch.argsort(torch.argsort(a)).double()
    rb = torch.argsort(torch.argsort(b)).double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / torch.sqrt((ra * ra).sum() * (rb * rb).sum()))


def fmt(values, digits=2):
    return " ".join(f"{float(v):.{digits}f}" for v in values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", default=str(REPO_ROOT), help="tt-metal root (default: this repository)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", default="channel_spectra_v1")
    parser.add_argument("--latents", action="append", required=True, help="<H>x<W>:<clip>=<video_latents.npy>")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(8, args.threads)))
    spectral = load_library(Path(args.tree))
    assert "ttnn" not in sys.modules

    files: dict[tuple[int, int], dict[str, Path]] = {}
    for entry in args.latents:
        grid_text, _, rest = entry.partition(":")
        clip, _, path = rest.partition("=")
        height, width = (int(v) for v in grid_text.lower().split("x"))
        files.setdefault((height, width), {})[clip] = Path(path)
    grids = sorted(files, key=lambda g: g[0] * g[1])
    clips = sorted(files[grids[0]])
    for grid in grids:
        if sorted(files[grid]) != clips:
            raise SystemExit(f"grid {grid}: clips {sorted(files[grid])} differ from {clips}")
    full = grids[-1]

    arrays: dict[str, np.ndarray] = {"grids": np.asarray(grids, dtype=np.int64), "clips": np.asarray(clips)}
    library = Path(args.tree) / "models/tt_dit/pipelines/minimax_h3/c2s_spectral.py"
    meta = {
        "made_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "c2s_channel_tables.py",
        "library": str(library),
        "library_sha256": sha256(library),
        "definition": "dct_/tok_/radial_: per clip and channel, mean over the frames; pooled = mean over the clip axis; white noise = 1",
        "files": {},
    }
    dct: dict[tuple[int, int], torch.Tensor] = {}
    tok: dict[tuple[int, int], torch.Tensor] = {}
    radial: dict[tuple[int, int], torch.Tensor] = {}
    frames = channels = None
    for grid in grids:
        per_clip_dct, per_clip_tok = [], []
        for clip in clips:
            path = files[grid][clip]
            latents = torch.from_numpy(np.load(path, allow_pickle=False))
            if latents.ndim != 5 or latents.shape[0] != 1 or tuple(latents.shape[-2:]) != grid:
                raise SystemExit(f"{path}: shape {tuple(latents.shape)} is not (1, C, T, {grid[0]}, {grid[1]})")
            if channels is None:
                channels, frames = int(latents.shape[1]), int(latents.shape[2])
            if (int(latents.shape[1]), int(latents.shape[2])) != (channels, frames):
                raise SystemExit(
                    f"{path}: {tuple(latents.shape)} has other channels or frames than {channels}, {frames}"
                )
            per_clip_dct.append(spectral.dct_power_map(latents))
            per_clip_tok.append(spectral.token_power_map(latents))
            meta["files"][f"{grid[0]}x{grid[1]}:{clip}"] = {
                "file": str(path),
                "sha256": sha256(path),
                "shape": list(latents.shape),
                "dtype": str(latents.dtype),
                "mean": float(latents.double().mean()),
                "std": float(latents.double().std()),
            }
        dct[grid] = torch.stack(per_clip_dct)
        tok[grid] = torch.stack(per_clip_tok)
        radial[grid] = spectral.dct_radial_spectrum(dct[grid])[1]
        key = f"{grid[0]}x{grid[1]}"
        arrays[f"dct_{key}"] = dct[grid].numpy()
        arrays[f"tok_{key}"] = tok[grid].numpy()
        arrays[f"radial_{key}"] = radial[grid].numpy()
    meta["channels"], meta["frames"] = channels, frames

    pooled = {grid: dct[grid].mean(dim=0) for grid in grids}
    slopes, slopes_r2 = spectral.fit_channel_slopes(pooled[full], 8.0, full[0] / 2.0)
    per_clip = torch.stack(
        [spectral.fit_channel_slopes(dct[full][k], 8.0, full[0] / 2.0)[0] for k in range(len(clips))]
    )
    arrays["slopes"], arrays["slopes_r2"], arrays["slopes_per_clip"] = (
        slopes.numpy(),
        slopes_r2.numpy(),
        per_clip.numpy(),
    )
    per_grid = {}
    for grid in grids:
        per_grid[grid] = spectral.fit_channel_slopes(pooled[grid], grid[0] / 6.0, grid[0] / 2.0)[0]
        arrays[f"slopes_{grid[0]}x{grid[1]}"] = per_grid[grid].numpy()
    meta["slopes"] = "fit_power_law on the channel's radial DCT spectrum; slopes: clip-mean full grid, w = 8..24"
    arrays["meta"] = np.asarray(json.dumps(meta, indent=1))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{args.name}.npz"
    np.savez(npz_path, **arrays)

    # ------------------------------------------------------------------ text summary
    lines = []

    def say(text=""):
        lines.append(text)

    say(
        f"per-channel native spectra of H3 latents: {len(grids)} grids x {len(clips)} clips, {channels} channels, {frames} frames"
    )
    say(f"made {meta['made_utc']} by c2s_channel_tables.py; table file {npz_path.name} sha256 {sha256(npz_path)}")
    say("library " + meta["library"] + " sha256 " + meta["library_sha256"])
    say("")
    say("== 1. inputs (final normalised video latents of native runs)")
    for key, info in meta["files"].items():
        say(
            f"{key} | {info['file']} | sha256 {info['sha256'][:16]} | shape {info['shape']} | mean {info['mean']:+.4f} std {info['std']:.4f}"
        )

    say("")
    say("== 2. pooled radial DCT spectrum (mean over channels, frames, clips), w = 1 .. Nyquist index of the grid")
    pooled_radial = {grid: radial[grid].mean(dim=(0, 1)) for grid in grids}
    for grid in grids:
        say(f"{grid[0]}x{grid[1]}: " + fmt(pooled_radial[grid][: grid[0] // 2], 3))
    say("excess of the premise, E(w) = r^2 P_grid(w) / P_full(w) (1 = SPEED's premise), same w:")
    for grid in grids[:-1]:
        area = full[0] * full[1] / (grid[0] * grid[1])
        nyq = grid[0] // 2
        say(
            f"{grid[0]}x{grid[1]} (r^2 = {area:.4f}): "
            + fmt(area * pooled_radial[grid][:nyq] / pooled_radial[full][:nyq], 2)
        )

    say("")
    say("== 3. slope b_c per channel (P_c(w) ~ w^-b_c; fit of the channel's radial DCT spectrum)")
    say("clip-mean full grid, w = 8..24 (npz 'slopes'), channels 0..%d: %s" % (channels - 1, fmt(slopes, 2)))
    say("r2 of those fits: " + fmt(slopes_r2, 2))
    for k, clip in enumerate(clips):
        say(f"full grid, clip {clip}: " + fmt(per_clip[k], 2))
    for grid in grids:
        say(f"clip-mean {grid[0]}x{grid[1]}, w = {grid[0] / 6.0:.2f}..{grid[0] // 2}: " + fmt(per_grid[grid], 2))
    spread = per_clip.max(dim=0).values - per_clip.min(dim=0).values
    say(
        f"spread over the {len(clips)} clips (max - min of b_c): median {float(spread.median()):.2f}, largest {float(spread.max()):.2f} (channel {int(spread.argmax())})"
    )
    pairs = [(a, b) for a in range(len(clips)) for b in range(a + 1, len(clips))]
    rank = [spearman(per_clip[a], per_clip[b]) for a, b in pairs]
    say(
        "rank correlation of b_c between clips: "
        + " ".join(f"{clips[a]}/{clips[b]} {value:+.3f}" for (a, b), value in zip(pairs, rank))
    )
    say(
        "rank correlation of b_c between each smaller grid and the full grid: "
        + " ".join(f"{grid[0]}x{grid[1]} {spearman(per_grid[grid], per_grid[full]):+.3f}" for grid in grids[:-1])
    )
    flat = [c for c in range(channels) if float(slopes[c]) < 1.3]
    steep = [c for c in range(channels) if float(slopes[c]) >= 2.0]
    say(f"flat channels (b_c < 1.3): {flat}")
    say(f"steep channels (b_c >= 2): {steep}")
    top_band = spectral.dct_radial_spectrum(pooled[full])[1][:, 12:24].sum(dim=1)  # w = 13..24
    say(
        f"share of the full-grid power above w = 12 in the flat channels: {float(top_band[flat].sum() / top_band.sum()):.3f}"
    )

    say("")
    say("== 4. how stable are the spectra across clips (per channel radial spectrum, ln of clip / clip-mean)")
    for grid in grids:
        nyq = grid[0] // 2
        logs = torch.log(radial[grid][:, :, :nyq] / radial[grid][:, :, :nyq].mean(dim=0, keepdim=True))  # (K, C, w)
        rms_all = float(logs.pow(2).mean().sqrt())
        per_w = logs.pow(2).mean(dim=(0, 1)).sqrt()
        third = max(1, nyq // 3)
        say(
            f"{grid[0]}x{grid[1]}: RMS of ln(P_clip / P_mean) over clips, channels, w = 1..{nyq}: {rms_all:.3f}; "
            f"lowest third of w {float(per_w[:third].mean()):.3f}, middle {float(per_w[third:2 * third].mean()):.3f}, top {float(per_w[2 * third:].mean()):.3f}"
        )
    say("after the level is taken out (each clip's channel spectrum divided by its own mean over w >= 3; shape only):")
    for grid in grids:
        nyq = grid[0] // 2
        part = radial[grid][:, :, 2:nyq]
        shape_only = torch.log(part) - torch.log(part).mean(dim=2, keepdim=True)
        dev = shape_only - shape_only.mean(dim=0, keepdim=True)
        say(f"{grid[0]}x{grid[1]}: RMS over clips, channels, w = 3..{nyq}: {float(dev.pow(2).mean().sqrt()):.3f}")

    say("")
    say(
        "== 5. excess per channel, E_c = r^2 P_grid,c / P_full,c, power summed over the coefficients of a band of w (clip-mean maps)"
    )
    say("band | grid | min | quartile | median | quartile | max | pooled over channels")
    for grid in grids[:-1]:
        area = full[0] * full[1] / (grid[0] * grid[1])
        radius = torch.floor(spectral.dct_radial_frequency(*grid) + 0.5).to(torch.int64)
        for lo, hi in BANDS:
            if hi > grid[0] // 2:
                hi = grid[0] // 2
            mask = (radius >= lo) & (radius <= hi)
            small = pooled[grid][:, mask].sum(dim=1) * area
            big = pooled[full][:, : grid[0], : grid[1]][:, mask].sum(dim=1)
            excess = sorted((small / big).tolist())
            say(
                f"w {lo}..{hi} | {grid[0]}x{grid[1]} | {excess[0]:.3f} | {excess[channels // 4]:.3f} | {excess[channels // 2]:.3f} | "
                f"{excess[(3 * channels) // 4]:.3f} | {excess[-1]:.3f} | {float(small.sum() / big.sum()):.3f}"
            )
    say(
        "the same per clip (each clip's small-grid map against the SAME prompt's full-grid map), w 6..8 and w 9..12 of the smallest grid: min / median / max over channels"
    )
    grid = grids[0]
    area = full[0] * full[1] / (grid[0] * grid[1])
    radius = torch.floor(spectral.dct_radial_frequency(*grid) + 0.5).to(torch.int64)
    for lo, hi in ((6, 8), (9, 12)):
        mask = (radius >= lo) & (radius <= hi)
        per = []
        for k, clip in enumerate(clips):
            e = (dct[grid][k][:, mask].sum(dim=1) * area) / dct[full][k][:, : grid[0], : grid[1]][:, mask].sum(dim=1)
            per.append(e)
            say(f"w {lo}..{hi} | {clip}: {float(e.min()):.3f} / {float(e.median()):.3f} / {float(e.max()):.3f}")
        stack = torch.log(torch.stack(per))
        say(
            f"w {lo}..{hi}: std over the clips of ln E_c, median over channels {float(stack.std(dim=0).median()):.3f}, largest {float(stack.std(dim=0).max()):.3f}; "
            f"rank correlation of E_c between clips: " + " ".join(f"{spearman(per[a], per[b]):+.2f}" for a, b in pairs)
        )

    say("")
    say(
        "== 6. the grid-locked lines: last DCT row at column 0 (full-width row-to-row alternation) and last column at row 0"
    )
    say(
        "grid | row H-1, col 0: pooled over channels (clip mean) | per clip | strongest channels (clip mean) | rows H-4..H-1 of column 0 (clip mean)"
    )
    for grid in grids:
        h, w = grid
        top = dct[grid][:, :, h - 1, 0]  # (K, C)
        strongest = torch.argsort(pooled[grid][:, h - 1, 0], descending=True)[:3]
        say(
            f"{h}x{w} | {float(top.mean()):.3f} | "
            + " ".join(f"{clips[k]} {float(top[k].mean()):.3f}" for k in range(len(clips)))
            + " | "
            + " ".join(f"{int(c)}:{float(pooled[grid][c, h - 1, 0]):.1f}" for c in strongest)
            + " | "
            + fmt(pooled[grid][:, h - 4 :, 0].mean(dim=0), 3)
        )
    say("grid | row 0, col W-1: pooled | per clip | strongest channels | columns W-4..W-1 of row 0 (clip mean)")
    for grid in grids:
        h, w = grid
        top = dct[grid][:, :, 0, w - 1]
        strongest = torch.argsort(pooled[grid][:, 0, w - 1], descending=True)[:3]
        say(
            f"{h}x{w} | {float(top.mean()):.3f} | "
            + " ".join(f"{clips[k]} {float(top[k].mean()):.3f}" for k in range(len(clips)))
            + " | "
            + " ".join(f"{int(c)}:{float(pooled[grid][c, 0, w - 1]):.1f}" for c in strongest)
            + " | "
            + fmt(pooled[grid][:, 0, w - 4 :].mean(dim=0), 3)
        )
    say(
        "whole last row / last column against the rows / columns next to them (clip mean, mean over channels and the line):"
    )
    for grid in grids:
        h, w = grid
        say(
            f"{h}x{w}: rows {h - 3}..{h - 1}: "
            + fmt(pooled[grid][:, h - 3 :, :].mean(dim=(0, 2)), 3)
            + f" | columns {w - 3}..{w - 1}: "
            + fmt(pooled[grid][:, :, w - 3 :].mean(dim=(0, 1)), 3)
        )

    say("")
    say(
        "== 7. token features (Haar of the 2x2 tokens): share of each feature in the total power without the mean feature's DC (clip mean)"
    )
    say(
        "grid | mean | col | row | diag | DC coefficient of the row feature, pooled over channels (the frame-wide row alternation) | strongest channels"
    )
    for grid in grids:
        t = tok[grid].mean(dim=0).clone()  # (C, 4, ht, wt)
        row_dc = t[:, 2, 0, 0]
        t[:, 0, 0, 0] = 0.0
        share = t.sum(dim=(0, 2, 3)) / t.sum()
        strongest = torch.argsort(row_dc, descending=True)[:3]
        say(
            f"{grid[0]}x{grid[1]} | "
            + " | ".join(f"{float(v):.3f}" for v in share)
            + f" | {float(row_dc.mean()):.2f} | "
            + " ".join(f"{int(c)}:{float(row_dc[c]):.1f}" for c in strongest)
        )

    (out / f"{args.name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
