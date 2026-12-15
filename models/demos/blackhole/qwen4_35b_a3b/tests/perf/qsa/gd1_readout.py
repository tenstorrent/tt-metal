# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-D G-D1 verdict (host only): reads the ``bench_mtp.py`` jsonl of ``gd1_window.sh`` (one ``layer`` event per cell tag, median us per QSA layer, 8K context) and prints the table, the model
(``qsa_wide.layer_us``) next to every cell, and the verdict.  Pass lines: chain at rpu 8 <= 350 us / layer (stop 403 = 1.15 x), marginal c_QSA = (layer(W) - layer(2)) x 10 / (W - 2) ms per extra row
<= 0.10 (D-713 top objective; stop 0.15 = 1.5 x).  ``python gd1_readout.py <jsonl> [...]``."""
import json
import sys

from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_wide as qw

CHAIN_PASS, CHAIN_STOP, C_PASS, C_STOP, LAYERS = 350.0, 403.0, 0.10, 0.15, qw.LAYERS
WIDTHS = (
    4,
    5,
    6,
    8,
)  # B = 4 cells: 2 users per pair, rpu W (k2_r<W>); k2_r2 is the rpu-2 base of the same index program


def load(paths):
    """tag -> median us of its last ``layer`` event."""
    out = {}
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            if d.get("event") == "layer":
                out[d["tag"]] = float(d["median_us"])
    return out


def verdict(cells: dict) -> dict:
    """{'rows': [(W, layer_us, model_us, c_ms)], 'chain8', 'c8', 'chain': PASS|ITERATE|STOP|MISSING, 'c': ..., 'k2_saving_us'} from the cell medians."""
    base, rows = cells.get("k2_r2"), []
    for W in WIDTHS:
        us = cells.get(f"k2_r{W}")
        if us is None or base is None:
            continue
        rows.append((W, us, qw.layer_us(W, "k2"), (us - base) * LAYERS / (W - 2) / 1000.0))
    chain8, c8 = cells.get("k2_r8"), next((r[3] for r in rows if r[0] == 8), None)
    grade = lambda x, ok, stop: "MISSING" if x is None else "PASS" if x <= ok else "ITERATE" if x <= stop else "STOP"
    return dict(
        rows=rows,
        chain8=chain8,
        c8=c8,
        chain=grade(chain8, CHAIN_PASS, CHAIN_STOP),
        c=grade(max((r[3] for r in rows), default=None), C_PASS, C_STOP),
        k2_saving_us=None if "k0_r2" not in cells or base is None else cells["k0_r2"] - base,
    )


if __name__ == "__main__":
    cells = load(sys.argv[1:])
    v = verdict(cells)
    for k in sorted(cells):
        print(f"{k:12s} {cells[k]:8.2f} us / layer")
    for W, us, model, c in v["rows"]:
        print(f"W={W}: {us:7.2f} us (model {model:7.2f})  c_QSA = {c:.3f} ms / extra row")
    print(f"K2 vs K0 at rpu 2: {v['k2_saving_us']} us saved (model 13.2 - 1.0)")
    print(
        f"chain rpu 8: {v['chain8']} us -> {v['chain']} (pass <= {CHAIN_PASS}, stop > {CHAIN_STOP}); c_QSA worst -> {v['c']} (pass <= {C_PASS}, stop > {C_STOP})"
    )
