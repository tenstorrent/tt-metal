# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run GLM-5.3 L6 sparse MLA on CPU with its own top-k and with forced avg / hot selections.

    python -m models.demos.deepseek_v3_d_p.scripts.indexer_inject_poc.run_poc --case short --out short.json
    python -m models.demos.deepseek_v3_d_p.scripts.indexer_inject_poc.run_poc --case long --out long.json

short: one 5120-token chunk at position 0. long: a 204800-token prefix (40 chunks) then the chunk at 204800,
the nd:mla-soak shape (200K + 5K).
"""

import argparse
import json
import time

import torch
from loguru import logger

from .cpu_layer import GlmL6Attention, hidden_rows, pcc
from .layout import GLM53_8X4, ubb_chips
from .patterns import (
    SENTINEL,
    containment,
    dispatch_rows,
    is_causal,
    make_selection,
    per_chip_counts,
    to_reference_topk,
)
from .tt_glue import check_device_contract, from_global_host, to_global_host

CASES = {"short": (0, 5120), "long": (204800, 5120)}
SHAPES = {
    "avg": ("avg", None),
    "hot-chip0": ("hot", [0]),
    "hot-chip7": ("hot", [7]),
    "hot-chip31": ("hot", [31]),
    "hot-ubb0": ("hot", ubb_chips(0)),
    "hot-ubb3": ("hot", ubb_chips(3)),
}
SEED = 2026


def mmm(t: torch.Tensor) -> list:
    t = t.double()
    return [int(t.min()), round(float(t.mean()), 1), int(t.max())]


def stats(indices: torch.Tensor, targets, start: int) -> dict:
    counts = per_chip_counts(indices)
    sent, recv = dispatch_rows(indices)
    valid = indices != SENTINEL
    d = {
        "slots_valid": int(valid.sum()),
        "rows_short": int((valid.sum(1) < indices.shape[1]).sum()),
        "per_chip_slots": mmm(counts),
        "per_chip_slots_all": counts.tolist(),
        "dispatch_sent_per_owner": mmm(sent),
        "dispatch_sent_all": sent.tolist(),
        "dispatch_recv_per_requester": mmm(recv),
        "causal": is_causal(indices, start),
    }
    if targets is not None:
        d["containment_pct"] = round(100 * containment(indices, targets), 3)
        d["targets"] = targets
    return d


def same_set_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.sort(dim=1).values == b.sort(dim=1).values).all(dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shapes", default=",".join(SHAPES))
    p.add_argument("--repeat", type=int, default=2, help="forward runs per shape, compared bit for bit")
    p.add_argument("--crosscheck", action="store_true", help="short only: also run the repo's dense-mask forward")
    args = p.parse_args()
    start, rows = CASES[args.case]
    torch.manual_seed(0)
    t0 = time.time()
    layer = GlmL6Attention(seq_len=start + rows)
    dim = layer.config.hidden_size
    if start:
        logger.info(f"prefix {start} rows")
        layer.write_prefix(hidden_rows(0, start, dim, SEED), 0)
    x = hidden_rows(start, rows, dim, SEED)
    result = {"case": args.case, "start": start, "rows": rows, "layout": vars(GLM53_8X4), "shapes": {}}

    logger.info("normal routing")
    normal = layer.forward_chunk(x, start)
    normal2 = layer.forward_chunk(x, start)
    result["shapes"]["normal"] = {
        **stats(normal.indices, None, start),
        "deterministic": bool(torch.equal(normal.out, normal2.out) and torch.equal(normal.indices, normal2.indices)),
    }

    if args.crosscheck:
        assert start == 0, "the repo's dense-mask forward holds [S, H, T] scores: no-prefix only"
        from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference

        ref = SparseMLAReference(layer.config, layer.weights, seq_len=rows)
        out_ref = ref.forward(x)
        ref_idx = ref.indexer_topk[0]
        q = torch.arange(rows).unsqueeze(1)
        ref_idx = torch.where(ref_idx > q, torch.full_like(ref_idx, SENTINEL), ref_idx)
        result["crosscheck_normal"] = {
            "same_selection_rows_pct": round(100 * float(same_set_rows(ref_idx, normal.indices).float().mean()), 3),
            "pcc_vs_repo_forward": pcc(out_ref, normal.out),
        }

    for name in args.shapes.split(","):
        kind, targets = SHAPES[name]
        logger.info(f"{name}")
        sel = make_selection(kind, start=start, rows=rows, targets=targets, seed=SEED)
        sel2 = make_selection(kind, start=start, rows=rows, targets=targets, seed=SEED)
        check_device_contract(sel.indices, start)
        host = to_global_host(sel.indices)
        runs = [layer.forward_chunk(x, start, inject=sel.indices) for _ in range(args.repeat)]
        same = same_set_rows(sel.indices, normal.indices)
        diff = (runs[0].out[0] - normal.out[0]).abs().amax(dim=1)
        d = {
            **stats(sel.indices, targets, start),
            "self_fallback_rows": sel.self_fallback_rows,
            "selection_deterministic": bool(torch.equal(sel.indices, sel2.indices)),
            "deterministic": all(torch.equal(runs[0].out, r.out) for r in runs[1:]),
            "consumed": bool(torch.equal(runs[0].indices, sel.indices)),
            "rows_same_set_as_normal": int(same.sum()),
            "max_abs_diff_rows_same_set": float(diff[same].max()) if same.any() else None,
            "min_rowmax_abs_diff_rows_other_set": float(diff[~same].min()) if (~same).any() else None,
            "pcc_vs_normal": pcc(runs[0].out, normal.out),
            "tt_host_shape": list(host.shape),
            "tt_roundtrip": bool(torch.equal(from_global_host(host), sel.indices)),
        }
        if args.crosscheck:
            ref = SparseMLAReference(layer.config, layer.weights, seq_len=rows)
            out_ref = ref.forward(x, indexer_topk=to_reference_topk(sel.indices, rows).unsqueeze(0))
            d["pcc_vs_repo_forward_injected"] = pcc(out_ref, runs[0].out)
        result["shapes"][name] = d
        logger.info(json.dumps({k: v for k, v in d.items() if not k.endswith("_all")}))
    result["seconds"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    logger.info(f"wrote {args.out} in {result['seconds']} s")


if __name__ == "__main__":
    main()
