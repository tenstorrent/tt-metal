# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Steer GLM-5.3-L6 and Kimi-K3.1-L3 indexer top-k with hidden states alone, at the soak's full size.

    python -m models.demos.deepseek_v3_d_p.scripts.indexer_steer_poc.run_steer --out results/full.json

Per model x stage (8x4: 5120-token chunk, 4x4: 2560) the keys of a 200K prefix plus the chunk come from hidden rows
through the layer's own wk / k_norm / RoPE / bf8 store, then every query row of the chunk takes its top-2048.
Real dims and the soak's synthetic weights (steer.MODELS). About 1 min per natural case and 2.5 min per steered one on the sandbox's 8 CPUs.
"""

import argparse
import json
import time

import torch
from loguru import logger

from .steer import MESHES, MODELS, PREFIX, IndexerLayer, Steer, run_case


def table(results: list[dict]) -> str:
    head = (
        f"{'model':<13} {'stage':<5} {'pattern':<14} {'rows':>5} {'hot %':>8} {'min chip %':>10} {'max chip %':>10}"
        f" {'max/min':>8} {'chunk %':>8} {'s':>5}"
    )
    lines = [head, "-" * len(head)]
    for r in results:
        hot = f"{r['containment_pct']:.2f}" if "containment_pct" in r else "-"
        mm = f"{r['max_over_min']:.3f}" if r["max_over_min"] is not None else "inf"
        lines.append(
            f"{r['model']:<13} {r['stage']:<5} {r['pattern']:<14} {r['rows']:>5} {hot:>8} {r['chip_share_min_pct']:>10.2f}"
            f" {r['chip_share_max_pct']:>10.2f} {mm:>8} {r['in_chunk_pct']:>8.2f} {r['seconds']:>5.0f}"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--stages", nargs="+", default=list(MESHES))
    p.add_argument("--query-stride", type=int, default=1, help="score every n-th chunk row (1: all)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--patterns",
        nargs="+",
        default=["nat-normal", "nat-rmsnorm", "avg-steered", "hot-0", "hot-{last}", "wonly-kbias-0"],
        help="{last} is the stage's last chip",
    )
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    results = []
    for m in a.models:
        layer = IndexerLayer(m, PREFIX + max(MESHES[s].chunk for s in a.stages))
        steer = Steer(layer)
        energy = steer.energy_split()
        for s in a.stages:
            layout = MESHES[s]
            for pattern in [x.format(last=layout.num_chips - 1) for x in a.patterns]:
                t = time.time()
                r = run_case(layer, layout, pattern, steer=steer, query_stride=a.query_stride)
                r.update(model=MODELS[m].label, stage=s, pattern=pattern, seconds=round(time.time() - t, 1), **energy)
                r["weights_seed"] = MODELS[m].seed_source
                results.append(r)
                logger.info(f"{m} {s} {pattern}: {({k: v for k, v in r.items() if k != 'per_chip_picks'})}")
                with open(a.out, "w") as f:
                    json.dump(results, f, indent=1)
    print(table(results))


if __name__ == "__main__":
    main()
