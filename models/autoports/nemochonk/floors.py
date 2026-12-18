# SPDX-License-Identifier: Apache-2.0
"""TP4 planning model. Counts useful operands, excluding layout padding and read amplification.

Supply a [steps, 28, batch, 10] route tensor from the measured run for decode
accounting. The short reference option instead uses disjoint spans as users.
"""

import argparse
import json
from pathlib import Path

import torch

H = 3072
TP = 4
GDP = 32
DSA = 8
MOE = 28
EXPERT = 2 * 768 * 4096 // TP
# Matrix elements on one device. Every attention rank needs the single K and V
# head and a full set of indexer scores. The router and both latent projections are replicated.
PROJECTIONS = {
    "GDP input": GDP * H * (3072 + 9216 + 4608 + 1536 + 72 + 24) // TP,
    "GDP output": GDP * H * 1536 // TP,
    "DSA query/output": DSA * H * 2 * 4096 // TP,
    "DSA key/value": DSA * H * 2 * 256,
    "indexer": DSA * H * (512 + 128 + 4),
    "dense FFN": 4 * 2 * H * 12288 // TP,
    "shared FFN": MOE * 2 * H * 4096 // TP,
    "router": MOE * H * 512,
    "latent input": MOE * H * 768,
    "latent output": MOE * H * 768,
    "LM head": H * 262144 // TP,
}
BANDWIDTH = 512e9


def reference_routes(directory, batch):
    layers = []
    for path in sorted(directory.glob("layer_*.pt")):
        trace = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
        if "expert_ids" in trace:
            ids = trace["expert_ids"]
            steps = len(ids) // batch
            layers.append(ids[: steps * batch].reshape(batch, steps, 10).transpose(0, 1))
    assert len(layers) == MOE
    return torch.stack(layers, 1)


def expert_tile_size(model):
    sizes = {896 if layer.dual else 1088 for kind, layer in zip(model.pattern, model.layers) if kind == "E"}
    assert len(sizes) == 1, "Mixed expert formats need per-layer union accounting"
    return sizes.pop()


def decode(
    routes,
    context,
    expert_bytes=17 / 16,
    cache_bytes=2,
    *,
    index_shards=1,
    kv_shards=1,
    bfp8_gdp_columns=0,
    bfp8_vocab=0,
    bfp8_shared_layers=0,
):
    steps, layers, batch, k = routes.shape
    assert steps > 0 and layers == MOE and k == 10
    assert routes.min() >= 0 and routes.max() < 512
    ids = routes.flatten(2).sort(-1).values
    hits = 1 + (ids[:, :, 1:] != ids[:, :, :-1]).sum(-1)
    parts = {name: 2 * n for name, n in PROJECTIONS.items()}
    assert 0 <= bfp8_gdp_columns * H <= PROJECTIONS["GDP input"]
    assert 0 <= bfp8_vocab * H <= PROJECTIONS["LM head"]
    parts["GDP input"] -= bfp8_gdp_columns * H * (2 - 17 / 16)
    parts["LM head"] -= bfp8_vocab * H * (2 - 17 / 16)
    assert 0 <= bfp8_shared_layers <= MOE
    parts["shared FFN"] -= bfp8_shared_layers * H * 4096 // TP * (2 - 17 / 16)
    parts["routed FFN"] = hits.sum(1).double().mean().item() * EXPERT * expert_bytes
    parts["GDP state"] = GDP * batch * 6 * (128 * 64 * 4 + 3 * 704 * 2)
    parts["GDP conv and norm"] = GDP * 6 * (704 * 4 + 64 + 2) * 2
    parts["DSA KV"] = DSA * batch * min(context, 2047) * 512 * cache_bytes / kv_shards
    parts["indexer keys"] = context * DSA * batch * 128 * 2 / index_shards if context >= 2048 else 0
    parts["embedding"] = H * 2 * batch
    parts["wide norm"] = H * 2 * (72 + MOE + 1)
    parts["indexer norm"] = DSA * 2 * 2 * (3072 + 128)
    parts["router bias and latent norm"] = MOE * (512 * 4 + 768 * 2)
    return parts


def prefill(length, cycles=64, cores=110, clock=1350e6, *, index_shards=1, recurrence=True):
    """Useful tile-equivalent work for one cold prompt, excluding expert padding."""
    assert length >= 1
    macs = {name: (length if name != "LM head" else 1) * n for name, n in PROJECTIONS.items()}
    # Six local heads. Three keys each read the state and contribute
    # a rank-one update. Finally the query reads the updated state.
    # Count model MACs, excluding block scan padding and recomputation.
    # Use recurrence=False only to audit older measurement files.
    if recurrence:
        macs["GDP recurrence"] = GDP * (24 // TP) * 7 * 128 * 64 * length
    macs["routed FFN"] = MOE * 10 * EXPERT * length
    m = min(length, 2048)
    pairs = m * (m + 1) // 2 + (length - m) * 2048
    macs["attention"] = DSA * 4 * 2 * 256 * pairs
    macs["indexer scores"] = DSA * 4 * 128 * (length * (length + 1) // 2 - m * (m + 1) // 2) / index_shards
    return {key: value / (32**3) * cycles / (cores * clock) for key, value in macs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--short", type=Path)
    source.add_argument("--routes", type=Path)
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name("run_spec.json").read_text())
    if args.short:
        print("Planning only, short fp32 routes, BFP8_B experts, BF16 KV")
        routes = [reference_routes(args.short, b) for b in spec["batch_sizes"]]
    else:
        routes = [torch.load(args.routes, weights_only=True, map_location="cpu")]
    for r in routes:
        for context in spec["decode_contexts"]:
            parts = decode(r, context)
            print("B", r.shape[2], "context", context, "ms", round(sum(parts.values()) * 1e3 / BANDWIDTH, 4))
            if context == 32768:
                print("microseconds", {key: round(value * 1e6 / BANDWIDTH, 3) for key, value in parts.items()})
    for length in spec["prefill_lengths"]:
        print("prefill", length, "HiFi4 seconds", round(sum(prefill(length).values()), 6))
