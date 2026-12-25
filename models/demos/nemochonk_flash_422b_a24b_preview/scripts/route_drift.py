# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolate changes in routing from BF16 residual rounding on a single reference chunk."""

import argparse
import json
from pathlib import Path

import torch

from ..reference._bringup_interface import run_block
from ..reference.golden import fingerprint
from ..reference.model import NemoChonkReference
from .compare_replays import terminal


@torch.inference_mode()
def compare(checkpoint, replay):
    manifest, read = terminal(replay)
    count = len(manifest["tokens"])
    if not 0 < count <= manifest["chunk_size"] or manifest["profile"] != "torch-fp32-bf16-weights-no-fp8":
        raise ValueError("Expected one FP32 replay chunk without FP8 rounding")
    for name, digest in manifest["inputs"].items():
        if fingerprint(checkpoint / name) != digest:
            raise ValueError(f"Checkpoint mismatch for {name}")
    ref = NemoChonkReference({"paths.hf": str(checkpoint), "reference.weight_dtype": "bfloat16"})
    try:
        # Keep both chains independent. A fixed router is a causal control only.
        h = {mode: read("L0")["in"] for mode in ("live", "fixed")}
        state = {mode: ref.new_state(count) for mode in h}
        for layer in ref.layer_ids:
            record = read(f"L{layer}")
            graph = ref.block_graph(layer)
            result = {"layer": layer}

            def rounded(fn):
                def apply(ctx, *xs):
                    return fn(ctx, *xs).bfloat16().float()

                return apply

            def live_router(ctx, x):
                actual = ref.component(layer, "router")(ctx, x)
                expected = record["router"]
                result["matched"] = int(((actual > 0) & (expected > 0)).sum())
                result["picks"] = int((expected > 0).sum())
                return actual

            for mode, inputs in h.items():
                ctx = ref.chunk_context(layer, 0, count, state[mode])
                overrides = {
                    step.name: rounded(ref.component(layer, step.name))
                    for step in graph
                    if step.name.endswith("_residual")
                }
                overrides["router"] = live_router if mode == "live" else lambda ctx, x: record["router"]
                actual = run_block(graph, lambda name: ref.component(layer, name), ctx, inputs, overrides=overrides)
                h[mode] = actual
                expected = record["out"]
                nrmse = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
                pcc = torch.corrcoef(torch.stack([actual.flatten(), expected.flatten()]))[0, 1]
                result[mode] = {"nrmse": float(nrmse), "pcc": float(pcc)}
            yield result
    finally:
        ref.ckpt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    for result in compare(args.checkpoint, args.replay):
        print(json.dumps(result, allow_nan=False), flush=True)
