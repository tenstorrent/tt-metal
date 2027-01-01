# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Native spatial spectra of H3 latents per latent grid, pooled over clips, and the hand-over gain curves of the
C2S experiment (`pipelines/minimax_h3/c2s_minimax_h3.load_native_spectra` reads the JSON this writes).

CPU only (`c2s_spectral.py` is loaded through a stand-in package, so nothing imports ttnn).

    python c2s_native_spectra.py --out <folder> [--tree <tt-metal root>] \
        --clip 24x42:clip_a=<video_latents.npy> --clip 24x42:clip_b=... --clip 48x84:clip_a=... \
        [--pair 24x42:32x56 ...] [--rule u|w] [--check 34x60:clip_a=<video_latents.npy>] [--threads 8]

Per grid: the library's `spatial_power_spectrum` of every clip (final normalised latents of a run on that grid,
as the C2S bench writes them with `dump_latents`) and their mean = the pooled native spectrum, in that grid's own
orthonormal units (unit white noise = 1). `--tree` defaults to the repository this file sits in.

"Excess" of a grid against SPEED's premise, E(w) = r^2 * P_grid(w) / P_full(w) with r^2 = area(full) / area(grid):
1 where the premise holds, above 1 where a native sample of the small grid has more power than the same picture
would have. The gain of the equalised expansion between two grids is min(1, sqrt(E_target / E_source)).

Grids of the continuous list that were not measured get an interpolated spectrum (`--rule`, default u):
  rule u: log E is taken as a function of the RELATIVE frequency u = w / (grid Nyquist) and interpolated linearly in
          the grid's short side between the two measured grids around it (the full grid has log E = 0);
  rule w: the same at the same ABSOLUTE frequency w (above the smaller grid's Nyquist: the larger grid's value).
Both rules are scored by leaving one measured grid out and predicting it from its neighbours.

Writes native_spectra.json (the file the request's `handover.spectra` names), native_spectra.txt (tables),
gain_curves.json and gain_curves.csv.
"""

import argparse
import hashlib
import importlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

PACKAGE = "c2s_native_pkg"
CONTINUOUS = [(2 * rows, 2 * int(math.floor(1.75 * rows + 0.5))) for rows in range(12, 25)]
DEFAULT_PAIRS = ["24x42:32x56", "32x56:40x70", "40x70:48x84", "24x42:48x84"]
REPO_ROOT = Path(__file__).resolve().parents[6]


def load_library(tree: Path):
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(tree / "models/tt_dit/pipelines/minimax_h3")]
    sys.modules[PACKAGE] = package
    return importlib.import_module(f"{PACKAGE}.c2s_spectral")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def grid_of(text: str):
    height, width = (int(v) for v in text.lower().split("x"))
    return height, width


def key_of(grid) -> str:
    return f"{grid[0]}x{grid[1]}"


def interp_bins(values, position):
    """Linear interpolation of `values` (given at 1, 2, .., n) at real `position`, held at the ends."""
    n = len(values)
    p = min(max(position, 1.0), float(n))
    lower = int(math.floor(p))
    upper = min(lower + 1, n)
    fraction = p - lower
    return values[lower - 1] * (1.0 - fraction) + values[upper - 1] * fraction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", default=str(REPO_ROOT), help="tt-metal root (default: this repository)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--clip", action="append", required=True, help="GRID:NAME=PATH")
    parser.add_argument(
        "--check",
        action="append",
        help="GRID:NAME=PATH: a measured grid outside the pooled set, to test the interpolation",
    )
    parser.add_argument("--pair", action="append")
    parser.add_argument("--rule", choices=("u", "w"), default="u")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(16, args.threads)))
    spectral = load_library(Path(args.tree))
    assert "ttnn" not in sys.modules
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    def parse(values):
        parsed = []
        for value in values or []:
            head, _, path = value.partition("=")
            grid_text, _, name = head.partition(":")
            if not path or not name:
                raise SystemExit(f"expected GRID:NAME=PATH, got {value!r}")
            parsed.append((grid_of(grid_text), name, Path(path)))
        return parsed

    def measure(path, grid):
        array = np.load(path, allow_pickle=False)
        if tuple(array.shape[-2:]) != tuple(grid):
            raise SystemExit(f"{path}: grid {tuple(array.shape[-2:])}, expected {grid}")
        tensor = torch.from_numpy(array)
        _, power = spectral.spatial_power_spectrum(tensor)
        return power, {
            "file": str(path),
            "sha256": sha256(path),
            "shape": list(array.shape),
            "mean": float(array.mean()),
            "std": float(array.std()),
        }

    # ------------------------------------------------------------------ measured spectra
    per_grid = {}
    inputs = {}
    say(
        "native spatial spectra per latent grid (c2s_spectral.spatial_power_spectrum; unit white noise = 1 in every bin)"
    )
    say("")
    say("== inputs: grid | clip | std | file | sha256")
    for grid, name, path in parse(args.clip):
        power, info = measure(path, grid)
        per_grid.setdefault(grid, {})[name] = power
        inputs.setdefault(key_of(grid), {})[name] = info
        say(f"{key_of(grid)} | {name} | {info['std']:.4f} | {path} | {info['sha256']}")
    grids = sorted(per_grid)
    full = grids[-1]
    full_area = full[0] * full[1]
    pooled = {grid: torch.stack(list(clips.values())).mean(dim=0) for grid, clips in per_grid.items()}
    names = sorted({name for clips in per_grid.values() for name in clips})

    def excess(power, grid, reference):
        """E(w) = r^2 P_grid(w) / P_full(w) for w = 1 .. the grid's Nyquist."""
        r2 = full_area / (grid[0] * grid[1])
        return [float(r2 * power[i] / reference[i]) for i in range(len(power))]

    say("")
    say(f"== pooled spectra (mean over the clips of a grid; clips: {names}); full grid {key_of(full)}")
    say("w | " + " | ".join(f"P {key_of(g)}" for g in grids) + " | " + " | ".join(f"E {key_of(g)}" for g in grids[:-1]))
    pooled_excess = {grid: excess(pooled[grid], grid, pooled[full]) for grid in grids}
    for index in range(len(pooled[full])):
        cells = [f"{float(pooled[g][index]):9.4f}" if index < len(pooled[g]) else "        -" for g in grids]
        cells += [f"{pooled_excess[g][index]:6.3f}" if index < len(pooled[g]) else "     -" for g in grids[:-1]]
        say(f"{index + 1:2d} | " + " | ".join(cells))
    say("E = r^2 * P_grid / P_full (1 = SPEED's premise holds; above 1 = the native small-grid sample has more power)")
    say("")
    say("== excess E per clip (the same prompt on both grids), to show the spread behind the pooled numbers")
    for grid in grids[:-1]:
        say(f"grid {key_of(grid)}: w | " + " | ".join(names) + " | pooled")
        for index in range(len(pooled[grid])):
            cells = []
            for name in names:
                if name in per_grid[grid] and name in per_grid[full]:
                    cells.append(f"{excess(per_grid[grid][name], grid, per_grid[full][name])[index]:6.3f}")
                else:
                    cells.append("     -")
            say(f"{index + 1:2d} | " + " | ".join(cells) + f" | {pooled_excess[grid][index]:6.3f}")
        geo = math.exp(sum(math.log(v) for v in pooled_excess[grid]) / len(pooled_excess[grid]))
        r2 = full_area / (grid[0] * grid[1])
        say(
            f"   geometric mean of pooled E over w = 1..{len(pooled[grid])}: {geo:.3f}  (power(full) / power(small) = {r2 / geo:.3f}, premise {r2:.4f})"
        )

    # ------------------------------------------------------------------ interpolation between measured grids
    def log_excess_table(spectra):
        return {grid: [math.log(v) for v in excess(spectra[grid], grid, spectra[full])] for grid in spectra}

    def predict_log_excess(grid, table, rule):
        """log E of `grid` at w = 1 .. its Nyquist from the measured grids in `table` (which holds the full grid)."""
        short = grid[0]
        measured = sorted(table)
        lower = max((g for g in measured if g[0] <= short), default=measured[0])
        upper = min((g for g in measured if g[0] >= short), default=measured[-1])
        t = 0.0 if upper[0] == lower[0] else (short - lower[0]) / (upper[0] - lower[0])
        out = []
        for w in range(1, short // 2 + 1):
            if rule == "u":
                u = w / (short / 2.0)
                a = interp_bins(table[lower], u * lower[0] / 2.0)
                b = interp_bins(table[upper], u * upper[0] / 2.0)
            else:
                b = interp_bins(table[upper], float(w))
                a = interp_bins(table[lower], float(w)) if w <= lower[0] // 2 else b
            out.append((1.0 - t) * a + t * b)
        return out

    say("")
    say("== interpolation rules, leave one measured grid out and predict it from the others (pooled spectra):")
    say("left out | rule | RMS error of log E | worst |error| | as a factor (worst)")
    loo = {}
    for grid in grids[1:-1]:
        rest = {g: pooled[g] for g in grids if g != grid}
        truth = [math.log(v) for v in pooled_excess[grid]]
        for rule in ("u", "w"):
            guess = predict_log_excess(grid, log_excess_table(rest), rule)
            errors = [g - t for g, t in zip(guess, truth)]
            rms = math.sqrt(sum(e * e for e in errors) / len(errors))
            worst = max(abs(e) for e in errors)
            loo[f"{key_of(grid)}:{rule}"] = {"rms_log": rms, "worst_log": worst}
            say(f"{key_of(grid)} | {rule} | {rms:.4f} | {worst:.4f} | {math.exp(worst):.3f}")
    checks = {}
    for grid, name, path in parse(args.check):
        power, info = measure(path, grid)
        same_clip = {g: per_grid[g][name] for g in grids if name in per_grid[g]}
        if full not in same_clip:
            say(f"check {key_of(grid)} {name}: no full-grid clip of that name, skipped")
            continue
        truth = [math.log(v) for v in excess(power, grid, same_clip[full])]
        say(
            f"check grid {key_of(grid)} (clip {name}, not in the pooled set; predicted from that clip's own other grids):"
        )
        for rule in ("u", "w"):
            guess = predict_log_excess(grid, log_excess_table(same_clip), rule)
            errors = [g - t for g, t in zip(guess, truth)]
            rms = math.sqrt(sum(e * e for e in errors) / len(errors))
            worst = max(abs(e) for e in errors)
            checks[f"{key_of(grid)}:{name}:{rule}"] = {"rms_log": rms, "worst_log": worst, **info}
            say(f"   rule {rule}: RMS error of log E {rms:.4f}, worst {worst:.4f} (factor {math.exp(worst):.3f})")

    table = log_excess_table(pooled)
    spectra_out = {}
    for grid in grids:
        spectra_out[key_of(grid)] = {
            "power": [float(v) for v in pooled[grid]],
            "source": "measured",
            "clips": {name: [float(v) for v in power] for name, power in per_grid[grid].items()},
            "excess": pooled_excess[grid],
        }
    say("")
    say(f"== interpolated grids (rule {args.rule}): grid | E at w = 1 .. Nyquist")
    for grid in CONTINUOUS:
        if grid in pooled or grid[0] > full[0]:
            continue
        log_e = predict_log_excess(grid, table, args.rule)
        r2 = full_area / (grid[0] * grid[1])
        power = [math.exp(log_e[w - 1]) * float(pooled[full][w - 1]) / r2 for w in range(1, grid[0] // 2 + 1)]
        spectra_out[key_of(grid)] = {
            "power": power,
            "source": f"interpolated (rule {args.rule})",
            "excess": [math.exp(v) for v in log_e],
        }
        say(f"{key_of(grid)} | " + " ".join(f"{math.exp(v):.3f}" for v in log_e))

    result = {
        "format": "c2s-native-spectra-1",
        "units": "power per radial bin w = 1 .. short side / 2 (cycles per short side), orthonormal transform on the grid itself",
        "full_grid": list(full),
        "interpolation_rule": args.rule,
        "leave_one_out": loo,
        "checks": checks,
        "inputs": inputs,
        "grids": spectra_out,
    }
    (out_dir / "native_spectra.json").write_text(json.dumps(result, indent=1) + "\n")

    # ------------------------------------------------------------------ gain curves
    say("")
    say("== gain curves of the equalised expansion: g(w) = min(1, sqrt(P_target(w) / (r^2 P_source(w))))")
    say(
        "   (values at the integer frequencies = DCT row 2w of column 0; taper = the cosine roll-off on the source grid)"
    )
    curves = {}
    csv = ["pair,w,p_source,p_target,area_ratio,ratio,gain_equal,taper_075,taper_05,gain_min_clip,gain_max_clip"]
    for pair in args.pair or DEFAULT_PAIRS:
        src_text, _, dst_text = pair.partition(":")
        src, dst = grid_of(src_text), grid_of(dst_text)
        if key_of(src) not in spectra_out or key_of(dst) not in spectra_out:
            say(f"pair {pair}: no spectrum for one of the grids, skipped")
            continue
        p_src = torch.tensor(spectra_out[key_of(src)]["power"], dtype=torch.float64)
        p_dst = torch.tensor(spectra_out[key_of(dst)]["power"], dtype=torch.float64)
        area = (dst[0] * dst[1]) / (src[0] * src[1])
        gain = spectral.equal_gain(src[0], src[1], p_src, p_dst, area)
        taper75 = spectral.taper_gain(src[0], src[1], 0.75)
        taper50 = spectral.taper_gain(src[0], src[1], 0.5)
        per_clip = {}
        for name in names:
            if src in per_grid and dst in per_grid and name in per_grid[src] and name in per_grid[dst]:
                g = spectral.equal_gain(src[0], src[1], per_grid[src][name], per_grid[dst][name], area)
                per_clip[name] = [float(g[min(2 * w, src[0] - 1), 0]) for w in range(1, src[0] // 2 + 1)]
        rows = []
        say(
            f"pair {key_of(src)} -> {key_of(dst)}: r^2 = {area:.4f}; mean gain over the block {float(gain.mean()):.4f}, min {float(gain.min()):.4f}"
        )
        say(
            "   w | P source | P target | P_target / (r^2 P_source) | g equal | per clip min..max | taper 0.75 | taper 0.5"
        )
        for w in range(1, src[0] // 2 + 1):
            row_index = min(2 * w, src[0] - 1)  # frequency w on the vertical axis; the last one sits at w - 1/2
            ratio = float(p_dst[w - 1] / (area * p_src[w - 1]))
            clip_values = [values[w - 1] for values in per_clip.values()]
            spread = f"{min(clip_values):.3f}..{max(clip_values):.3f}" if clip_values else "-"
            rows.append(
                {
                    "w": w,
                    "p_source": float(p_src[w - 1]),
                    "p_target": float(p_dst[w - 1]),
                    "ratio": ratio,
                    "gain_equal": float(gain[row_index, 0]),
                    "taper_075": float(taper75[row_index, 0]),
                    "taper_05": float(taper50[row_index, 0]),
                    "gain_clip_min": min(clip_values) if clip_values else None,
                    "gain_clip_max": max(clip_values) if clip_values else None,
                }
            )
            say(
                f"   {w:2d} | {float(p_src[w - 1]):8.4f} | {float(p_dst[w - 1]):8.4f} | {ratio:6.3f} | {float(gain[row_index, 0]):.3f} | {spread} | "
                f"{float(taper75[row_index, 0]):.3f} | {float(taper50[row_index, 0]):.3f}"
            )
            csv.append(
                f"{key_of(src)}->{key_of(dst)},{w},{float(p_src[w - 1]):.8g},{float(p_dst[w - 1]):.8g},{area:.8g},{ratio:.8g},"
                f"{float(gain[row_index, 0]):.8g},{float(taper75[row_index, 0]):.8g},{float(taper50[row_index, 0]):.8g},"
                f"{min(clip_values) if clip_values else ''},{max(clip_values) if clip_values else ''}"
            )
        curves[f"{key_of(src)}->{key_of(dst)}"] = {
            "area_ratio": area,
            "rows": rows,
            "gain_mean": float(gain.mean()),
            "gain_min": float(gain.min()),
            "source_spectrum": spectra_out[key_of(src)]["source"],
            "target_spectrum": spectra_out[key_of(dst)]["source"],
            "per_clip": per_clip,
        }
    (out_dir / "gain_curves.json").write_text(json.dumps(curves, indent=1) + "\n")
    (out_dir / "gain_curves.csv").write_text("\n".join(csv) + "\n")
    (out_dir / "native_spectra.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
