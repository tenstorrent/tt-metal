# SPDX-License-Identifier: Apache-2.0
"""Grade a serving.sweep JSONL on CPU using the pinned text checkpoint's dimensions."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import torch

from .. import floors
from ..reference.fp32 import Checkpoint
from ..tt.cache_size import CacheSize
from . import shadow
from .launch import DEFAULT_PATH


def parameters(ckpt):
    """Count text parameters from tensor headers. Packed MXFP4 contains two weights per byte."""
    parts = Counter()
    for name, filename in ckpt.index.items():
        root = name.partition(".")[0]
        if root not in {"layers", "tok_embeddings", "output", "norm", "wide_residual_readout"}:
            continue
        if name.endswith(("weight_scale", "qscale_weight")):
            continue
        header = ckpt.files[filename].get_slice(name)
        hits = math.prod(header.get_shape())
        if header.get_dtype() == "U8":
            assert ".experts." in name
            hits *= 2
        parts["routed" if ".experts." in name else root] += hits

    moe = ckpt.config["moe"]
    experts = moe["num_experts"]
    k = moe["num_experts_per_tok"]
    assert parts["routed"] == experts * floors.MOE * floors.EXPERT * floors.TP
    total = sum(parts.values())
    active = total - parts["routed"] // experts * (experts - k)
    # A single token fetches one embedding row. The independent output matrix is read in full.
    reads = active - parts["tok_embeddings"] + ckpt.config["dim"]
    return dict(parts=dict(parts), total=total, active_including_embedding_table=active, decode_reads=reads)


def ceilings(counts):
    bandwidth = floors.TP * 560e9
    return dict(tokens_per_s=bandwidth / (2 * counts["decode_reads"]), ttft_s=2 * counts["total"] / bandwidth)


def grade(limits, rate, ttft):
    result = dict(decode_fraction=rate / limits["tokens_per_s"], ttft_multiple=ttft / limits["ttft_s"])
    missed = {}
    for name, threshold, multiplier in (("COMPLETE", 0.5, 2), ("FUNCTIONAL", 0.1, 10)):
        short = {}
        required = threshold * limits["tokens_per_s"]
        allowed = multiplier * limits["ttft_s"]
        if rate < required:
            short["minimum_tokens_per_s"] = required
            short["additional_tokens_per_s"] = required - rate
        if ttft > allowed:
            short["maximum_ttft_s"] = allowed
            short["reduce_ttft_s_by"] = ttft - allowed
        if not short:
            return dict(tier=name, **result, next_tier=missed)
        missed = {name: short}
    return dict(tier="BELOW FUNCTIONAL", **result, next_tier=missed)


def unique_experts(routes, length):
    """One prompt's routed expert IDs [rows, 28, 10]. Count each expert once per layer."""
    if routes.shape != (length, floors.MOE, 10) or routes.min() < 0 or routes.max() >= 512:
        raise ValueError(f"Expected [{length}, {floors.MOE}, 10] route IDs in [0, 512)")
    ordered = routes.sort(-1).values
    if (ordered[..., 1:] == ordered[..., :-1]).any():
        raise ValueError("Repeated expert for one token in a layer")
    return sum(layer.unique().numel() for layer in routes.unbind(1))


def roofline(
    length,
    hits=None,
    *,
    context=None,
    compact=False,
    head_precision="bf16",
    bfp8_w1=False,
    bfp8_shared_layers=None,
    dual=False,
    shadow_v=False,
    protect_gdp=None,
    chunk=None,
    prefill_256=False,
    short_projection=False,
):
    # B1 uses exactly ten experts per layer, independent of their IDs.
    ids = torch.arange(10).view(1, 1, 1, 10).expand(1, floors.MOE, 1, 10)
    # The device page table rounds up to 1024 tokens. Match tt.bench
    # and tt.bench_prompt on the single-user bucket.
    capacity = ((context or length) + 1023) // 1024 * 1024
    prefill_shards = 4 if capacity >= 32768 else 1
    decode_shards = 4 if capacity >= 262144 and length >= 65535 else 1
    vocab = {"bf16": 0, "bfp8": 65536, "mixed": 216 * 32 * 8}[head_precision]
    expert_bytes = (896 if dual else 1088) / 1024
    if bfp8_shared_layers is None:
        bfp8_shared_layers = floors.MOE if bfp8_w1 else 0
    parts = floors.decode(
        ids,
        length,
        expert_bytes=expert_bytes,
        bfp8_vocab=vocab,
        bfp8_shared_layers=bfp8_shared_layers,
        bfp8_gdp_columns=shadow.columns(protection=protect_gdp) if shadow_v else 0,
        cache_bytes=17 / 16 if compact else 2,
        index_shards=decode_shards,
    )
    step = sum(parts.values()) / floors.BANDWIDTH
    fpu = sum(floors.prefill(length, index_shards=prefill_shards).values())
    # Account for one read of the projection and norm weights per prompt.
    fixed = sum(
        n for name, n in parts.items() if name not in {"routed FFN", "GDP state", "DSA KV", "indexer keys", "embedding"}
    )
    # Both native W1 modes read rounded BF16 shadows during prefill.
    fixed += 2 * floors.PROJECTIONS["shared FFN"] - parts["shared FFN"]
    fixed += 2 * floors.H * length // floors.TP
    if shadow_v:
        # The 38-reader prompt path serves some columns from BF16 shadows.
        fixed += (
            (
                shadow.columns(protection=protect_gdp)
                - shadow.columns(
                    min(length, chunk or length),
                    protection=protect_gdp,
                    prefill_256=prefill_256,
                    short_projection=short_projection,
                )
            )
            * floors.H
            * (2 - 17 / 16)
        )
    per_expert = floors.EXPERT * expert_bytes
    minimum = floors.MOE * 10
    maximum = floors.MOE * min(length * 10, 512)
    if hits is not None and (not hits or any(not minimum <= n <= maximum for n in hits)):
        raise ValueError(f"{hits} expert reads outside [{minimum}, {maximum}]")

    def ttft(n):
        return max(fpu, (fixed + n * per_expert) / floors.BANDWIDTH) + step

    result = dict(decode_ms=step * 1000, fpu_s=fpu, ttft_lower_s=ttft(minimum), ttft_max_union_s=ttft(maximum))
    if hits is not None or ttft(minimum) == ttft(maximum):
        result.update(ttft_s=statistics.fmean(map(ttft, hits)) if hits else ttft(minimum), expert_union=hits)
    return result


def report(row, limits, hits=None):
    length = row["length"]
    result = {
        k: row[k]
        for k in (
            "users",
            "length",
            "outputs",
            "repeats",
            "mean_ttft_s",
            "mean_step_ms",
            "user_tokens_per_s",
            "aggregate_decode_tokens_per_s",
            "aggregate_wall_tokens_per_s",
            "host_fraction",
            "preemptions",
            "recomputed_prompt_tokens",
        )
        if k in row
    }
    if row["users"] != 1:
        return result
    compact = (
        bool(row.get("kv_tokens"))
        and CacheSize(row["kv_tokens"], row.get("capacity", 1), bf16_million=row.get("bf16_million", False)).compact
    )
    roof = roofline(
        length,
        hits,
        context=row.get("context"),
        compact=compact,
        head_precision=row.get("head_precision", "bf16"),
        bfp8_w1=row.get("bfp8_w1", False),
        bfp8_shared_layers=row.get("bfp8_shared_layers"),
        dual=row.get("dual", False),
        shadow_v=row.get("shadow_v", False),
        protect_gdp=row.get("protect_gdp"),
        chunk=row.get("chunk"),
        prefill_256=row.get("prefill_256", False),
        short_projection=row.get("short_projection", False),
    )
    result.update(floor=roof, decode_share=roof["decode_ms"] / row["mean_step_ms"])
    for key in ("ttft_s", "ttft_lower_s", "ttft_max_union_s"):
        if key in roof:
            result[key[:-2] + "_share"] = roof[key] / row["mean_ttft_s"]
    if length == 128 and row["outputs"] == 128:
        result.update(grade=grade(limits, 1000 / row["mean_step_ms"], row["mean_ttft_s"]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", default=[], help="One or more sweep.jsonl paths")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_PATH)
    p.add_argument(
        "--routes",
        type=Path,
        nargs="+",
        default=[],
        help="Optional route files. Each is a tensor [repeats, length, 28, 10] for one length",
    )
    args = p.parse_args()
    params = parameters(Checkpoint(args.checkpoint))
    limits = ceilings(params)
    print(json.dumps(dict(parameters=params, ceilings=limits)))
    routed = {}
    for path in args.routes:
        tensor = torch.load(path, weights_only=True, map_location="cpu")
        repeats, length, _, _ = tensor.shape
        counts = [unique_experts(r, length) for r in tensor]
        if (length, repeats) in routed:
            p.error("Duplicate lengths and repeats in --routes")
        routed[length, repeats] = counts
    for path in args.input:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            print(
                json.dumps(dict(source=str(path), **report(row, limits, routed.get((row["length"], row["repeats"])))))
            )
    if not args.input:
        for length in (128, 2048, 4096, 8192, 32768):
            print(
                json.dumps(
                    dict(
                        length=length,
                        floor=roofline(length, next((v for (n, _), v in routed.items() if n == length), None)),
                    )
                )
            )


if __name__ == "__main__":
    main()
