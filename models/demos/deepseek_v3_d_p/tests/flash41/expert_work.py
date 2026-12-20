# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Analyze one SC1 chunk using saved reference routes. No accelerator required.

Only the routed feed-forward projections are covered. The mandatory floor allows
perfect load balance and one read per distinct expert. The implementation
estimate uses contiguous 32-row groups, 12 experts per chip and the native
640-token microbatches. A streamed weight read per active group assumes no
reuse between groups. The actual selected routes can drift from the reference.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

HIDDEN, INNER = 5120, 2304
CHIPS, TOKENS, PICKS, EXPERTS = 32, 5120, 6, 384
# Matrix FLOPs per activated token and BFP4_B parameter bytes per expert.
FLOPS = 2 * 3 * HIDDEN * INNER
WEIGHT_BYTES = 3 * HIDDEN * INNER // 1024 * 576


def counts(scores):
    if tuple(scores.shape) != (TOKENS, EXPERTS) or not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid routing tensor")
    mask = scores > 0
    if not (mask.sum(1) == PICKS).all():
        raise ValueError("Expected exactly six experts per token")
    # Gather along columns, then rows. The 160-token stripes preserve row groups.
    active = mask.reshape(8, 20, 32, CHIPS, 12).any(dim=2)
    groups = active.sum(dim=(1, 3))
    return dict(
        assignments=TOKENS * PICKS,
        unique_experts=int(mask.any(0).sum()),
        groups=int(groups.sum()),
        busiest_chip_groups=int(groups.sum(0).max()),
        serial_batch_max_groups=int(groups.amax(1).sum()),
        groups_by_batch_and_chip=groups.tolist(),
    )


def analyze(layers, workers, mhz):
    if not layers or workers <= 0 or mhz <= 0:
        raise ValueError("Supply routing tensors, the post-harvest worker count and the clock in MHz")

    def total(key):
        return sum(layer[key] for layer in layers)

    useful = total("assignments")
    issued = total("groups") * 32
    # Blackhole HiFi2, one MAC counted as two FLOPs. DRAM from ttnn/core/operation.cpp.
    per_core = 2048 * mhz * 1000  # FLOPs/ms
    dram = 512e6  # bytes/ms
    # Operation boundary starts at normalized inputs and dense BF16 route weights
    # and ends at the summed routed output. Exclude shared expert, router and norm.
    payload = len(layers) * TOKENS * 2 * (2 * HIDDEN + EXPERTS)
    mandatory = total("unique_experts") * WEIGHT_BYTES + payload
    busiest = max(
        sum(batch[c] for layer in layers for batch in layer["groups_by_batch_and_chip"]) for c in range(CHIPS)
    )
    compute = useful * FLOPS / (CHIPS * workers * per_core)
    traffic = mandatory / (CHIPS * dram)
    return dict(
        num_layers=len(layers),
        workers=workers,
        clock_mhz=mhz,
        useful_flops=useful * FLOPS,
        useful_fpu_ms=compute,
        mandatory_dram_B=mandatory,
        mandatory_dram_ms=traffic,
        ideal_ms=max(compute, traffic),
        issued_flops=issued * FLOPS,
        issued_over_useful=issued / useful,
        busiest_chip_streamed_weight_B=busiest * WEIGHT_BYTES,
        busiest_chip_streamed_weight_ms=busiest * WEIGHT_BYTES / dram,
        busiest_chip_selected_grid_ms=busiest * 32 * FLOPS * (2 / 3 / 36 + 1 / 3 / 40) / per_core,
        serial_batch_max_weight_ms=total("serial_batch_max_groups") * WEIGHT_BYTES / dram,
        collective_payload_B_per_chip=payload * (CHIPS - 1) // CHIPS,
        silu_elements=useful * INNER,
        gate_multiplies=useful * INNER,
        route_multiplies=useful * INNER,
        sum_adds=len(layers) * TOKENS * (PICKS - 1) * HIDDEN,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chunk", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, required=True)
    cli.add_argument("--mhz", type=float, required=True)
    args = cli.parse_args()
    layers = []
    selected = []
    for layer in range(20):
        with safe_open(args.chunk / f"layer_{layer:02d}.safetensors", framework="pt") as f:
            if "router" not in f.keys():
                continue
            selected.append(layer)
            layers.append(counts(f.get_tensor("router")))
    summary = analyze(layers, args.workers, args.mhz)
    summary["reference_layers"] = selected
    print(json.dumps(summary, indent=2))
    args.output.write_text(json.dumps(dict(summary=summary, layers=layers)) + "\n")
