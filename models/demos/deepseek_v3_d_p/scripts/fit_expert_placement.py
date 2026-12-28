# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Place a MoE model's experts on a stage's chips so that the busiest chip gets less work.

A MoE op takes as long as its busiest chip. This reads which experts a set of prompts picked, and assigns every expert a
chip (the same number on each) so that the busiest chip's share, averaged over windows of --window tokens, is small.

    python fit_expert_placement.py --routing DIR [DIR ...] --layers 1-91 --out chips.txt

The defaults are Kimi-K3.1's. GLM-5.4: --layers 3-77 --num-experts 256 --sp 8 --tp 4 --window 5120

DIR holds expert_ids_layer_<l>.safetensors, [tokens, top_k] checkpoint expert ids, as a prefill golden's routing/ does
(a layer that runs twice: the tokens of its second pass after those of the first, each a whole number of windows).
Every DIR counts the same, whatever its length: use several kinds of prompt. --check DIR takes prompts the fit does not
see, and prints the busiest chip's load on them.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# How much the busiest SP row and TP column count next to the busiest chip: they carry the fabric traffic.
ROW_COL_WEIGHT = 0.25


def picks_per_window(ids: np.ndarray, num_experts: int, window: int) -> np.ndarray:
    """[windows, experts]: how often each window of tokens picks each expert, as a share of the window's picks. The
    tokens past the last whole window are left out; a shorter prompt is one window."""
    starts = range(0, max(1, len(ids) - window + 1), window)
    picks = [ids[s : s + window] for s in starts]
    return np.stack([np.bincount(w.reshape(-1), minlength=num_experts) / w.size for w in picks])


def chip_loads(picks: np.ndarray, chips: np.ndarray, num_chips: int) -> np.ndarray:
    loads = np.zeros((num_chips, len(picks)))
    np.add.at(loads, chips, picks.T)
    return loads.T


def imbalance(loads: np.ndarray, weights=None) -> float:
    """The busiest chip's load over the average chip's, averaged over the windows."""
    return float(np.average(loads.max(1) / loads.mean(1), weights=weights))


def cost(loads: np.ndarray, weights: np.ndarray, sp: int, tp: int) -> float:
    grid = loads.reshape(-1, sp, tp)
    rows, cols = grid.mean(2).max(1), grid.mean(1).max(1)
    return float(np.average((loads.max(1) + ROW_COL_WEIGHT * (rows + cols)) / loads.mean(1), weights=weights))


def fit(picks: np.ndarray, weights: np.ndarray, sp: int, tp: int, swaps: int = 15000, seed: int = 0) -> np.ndarray:
    """The chip (SP row * tp + TP column) of each expert: most picked first onto the least loaded chip, then random swaps
    of two experts, kept when they lower the cost."""
    num_chips, num_experts = sp * tp, picks.shape[1]
    per_chip = num_experts // num_chips
    mean = np.average(picks, axis=0, weights=weights)
    chips, total, count = np.empty(num_experts, int), np.zeros(num_chips), np.zeros(num_chips, int)
    for e in np.argsort(-mean):
        chip = min((c for c in range(num_chips) if count[c] < per_chip), key=lambda c: total[c])
        chips[e] = chip
        total[chip] += mean[e]
        count[chip] += 1
    loads = chip_loads(picks, chips, num_chips)
    best = cost(loads, weights, sp, tp)
    rng = np.random.default_rng(seed)
    for _ in range(swaps):
        a, b = rng.integers(num_experts, size=2)
        p, q = chips[a], chips[b]
        if p == q:
            continue
        delta = picks[:, a] - picks[:, b]
        loads[:, p] -= delta
        loads[:, q] += delta
        new = cost(loads, weights, sp, tp)
        if new < best:
            best, chips[a], chips[b] = new, q, p
        else:
            loads[:, p] += delta
            loads[:, q] -= delta
    return chips


def load_picks(routing_dir: Path, layer: int, args) -> np.ndarray:
    from safetensors.numpy import load_file

    name = f"expert_ids_layer_{layer}"
    ids = load_file(routing_dir / f"{name}.safetensors")[name].astype(int)
    return picks_per_window(ids, args.num_experts, args.window)


def fit_layer(layer: int, args) -> tuple[int, np.ndarray, list[float]]:
    sources = [load_picks(d, layer, args) for d in args.routing]
    picks = np.concatenate(sources)
    weights = np.concatenate([np.full(len(s), 1 / len(s)) for s in sources])
    chips = fit(picks, weights, args.sp, args.tp)
    num_chips = args.sp * args.tp
    checks = [imbalance(chip_loads(load_picks(d, layer, args), chips, num_chips)) for d in args.check]
    return layer, chips, [imbalance(chip_loads(picks, chips, num_chips), weights), *checks]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--routing", type=Path, nargs="+", required=True)
    parser.add_argument("--check", type=Path, nargs="+", default=[])
    parser.add_argument("--layers", required=True, help="first-last, inclusive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-experts", type=int, default=896)
    parser.add_argument("--sp", type=int, default=4)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--window", type=int, default=10240, help="tokens a forward")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.sp * args.tp > 32 or args.num_experts % (args.sp * args.tp):
        parser.error("needs at most 32 chips (one base-32 digit) and the same number of experts on each")
    first, last = map(int, args.layers.split("-"))
    layers = range(first, last + 1)
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w") as out:
        out.write("# layer, then the chip (SP row * TP + TP column) of each expert, one base-32 digit an expert\n")
        out.write(f"# Fitted on {' '.join(map(str, args.routing))}, {args.window}-token windows\n")
        for layer, chips, busiest in pool.map(fit_layer, layers, [args] * len(layers)):
            out.write(f"{layer} {''.join(np.base_repr(c, 32).lower() for c in chips)}\n")
            print(
                f"layer {layer}: busiest chip / average, fitted then checked: {' '.join(f'{b:.2f}' for b in busiest)}"
            )


if __name__ == "__main__":
    main()
