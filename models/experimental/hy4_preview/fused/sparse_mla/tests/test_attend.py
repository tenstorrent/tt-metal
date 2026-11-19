# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sparse row read + latent attention with all 64 heads for 8 query rows (8 users) on one chip.

The chip's partial (O, max, sum) per user and head is compared with the torch partial of the same rows
(layout.partial), and, merged with the sink (layout.merge, the contract of the cross-chip merge), with
reference/attention_decode.py's absorbed core. Rows come from a packed storage built with the prefill stack's
own pack ops: random latents, and latents and queries produced by the reference attention from a checkpoint
layer's weights.

Mock Galaxy (HY4_MOCK=1): the program is compiled and its CBs / kernel sizes checked, nothing is compared."""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.sparse_mla import layout as lo
from models.experimental.hy4_preview.fused.sparse_mla.op import SparseMla
from models.experimental.hy4_preview.fused.sparse_mla.tests import harness as hs
from models.experimental.hy4_preview.tests.common import pcc

FIDELITY = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}

COUNTS = {
    "one_user_64": [64, 0, 0, 0, 0, 0, 0, 0],
    "one_user_2048": [0, 0, 0, 2048, 0, 0, 0, 0],
    "all_1": [1] * 8,
    "all_37": [37] * 8,
    "all_64": [64] * 8,
    "all_512": [512] * 8,
    "all_2048": [2048] * 8,
    "all_0": [0] * 8,
    "mixed": [1, 37, 512, 2048, 0, 64, 129, 300],
}


def run_attend(device, cfg, kv, rows, lists, q_lat, layer, fidelity):
    """One launch. Returns the device partials (O, m, s) and the per-core status words."""
    op = SparseMla(cfg, device)
    sel = hs.make_selection(device, cfg, lists)
    q = hs.to_dev(op.queries_to_pages(q_lat), device, ttnn.bfloat16)
    out = hs.to_dev(torch.zeros(1, 1, cfg.users * cfg.head_groups, op.out_page_values), device, ttnn.bfloat16)
    if hs.MOCK:
        ttnn.experimental.prepare_generic_op([kv, sel, q, out], op.attend_program(kv, sel, q, out, layer, fidelity=fidelity))
        return None
    op.attend(kv, sel, q, out, layer, fidelity=fidelity)
    return op.pages_to_partials(ttnn.to_torch(out))


def check_partials(cfg, got, rows, lists, q_lat, sink, layer, tag, floor):
    o, m, s, status = got
    assert (status[:, :, 0] == 0x4D4B3353).all(), f"{tag}: a root core did not write its status page"
    assert (status[:, :, 1] == 0).all(), f"{tag}: a wait expired on a core: {status[:, :, 1].tolist()}"
    worst = {"o": 1.0, "ctx": 1.0}
    for u, ids in enumerate(lists):
        sel_rows = rows[cfg.slot(u, layer)][ids].float()
        q = q_lat[u].to(torch.bfloat16).float()
        ro, rm, rs = lo.partial(q, sel_rows, cfg)
        if ids.numel() == 0:
            assert torch.equal(o[u], torch.zeros_like(o[u])) and torch.equal(s[u], torch.zeros_like(s[u]))
            assert torch.allclose(m[u].double(), rm), f"{tag}: user {u} empty partial max {m[u][:4].tolist()}"
            continue
        m_err = (m[u].double() - rm).abs().max().item()
        s_err = ((s[u].double() - rs).abs() / rs).max().item()
        o_pcc = pcc(o[u], ro)
        o_err = (o[u].double() - ro).abs().max().item()
        ctx = lo.merge([(o[u], m[u], s[u])], sink, cfg)
        ref = lo.reference_ctx(q, sel_rows, sink, cfg)
        c_pcc = pcc(ctx, ref)
        c_err = (ctx - ref).abs().max().item()
        worst["o"], worst["ctx"] = min(worst["o"], o_pcc), min(worst["ctx"], c_pcc)
        logger.info(
            f"HY4_MK3 attend {tag} user {u} rows {ids.numel()}: max err {m_err:.3e} sum rel err {s_err:.3e} "
            f"O pcc {o_pcc:.6f} max abs {o_err:.3e} | ctx (merged with the sink) pcc {c_pcc:.6f} max abs {c_err:.3e} "
            f"(ref max abs {ref.abs().max().item():.3e})"
        )
        assert o_pcc >= floor and c_pcc >= floor, f"{tag}: user {u} O pcc {o_pcc:.6f} ctx pcc {c_pcc:.6f} < {floor}"
    logger.info(f"HY4_MK3 attend {tag}: worst O pcc {worst['o']:.6f} worst ctx pcc {worst['ctx']:.6f}")


@pytest.mark.parametrize("fidelity", ["lofi"])
@pytest.mark.parametrize("counts", list(COUNTS))
def test_attend_random(device, counts, fidelity):
    cfg = lo.SparseMlaConfig(rows_per_slot=4096, num_layers=2)
    layer = 1
    slots = cfg.users * cfg.num_layers
    latent, rope = hs.random_latents(slots, cfg.rows_per_slot, cfg, seed=3)
    kv, rows = hs.make_storage(device, cfg, slots, latent, rope)
    lists = [hs.spread_ids(cfg, n, seed=20 + u) for u, n in enumerate(COUNTS[counts])]
    gen = torch.Generator().manual_seed(7)
    q_lat = torch.randn(cfg.users, cfg.heads, cfg.width, generator=gen)
    sink = torch.randn(cfg.heads, generator=gen)
    got = run_attend(device, cfg, kv, rows, lists, q_lat, layer, FIDELITY[fidelity])
    if got is not None:
        check_partials(cfg, got, rows, lists, q_lat, sink, layer, f"random {counts} {fidelity}", floor=0.99)
