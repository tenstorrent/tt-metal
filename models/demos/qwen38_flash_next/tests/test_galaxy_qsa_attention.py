# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen38Attention (gated full attention + QSA indexer, 2D TP) prefill on Galaxy (8, 4) with Flash-Next dims
(random weights), against the official HF Qwen4ExpTextAttention.

Each mesh row prefills its own sequence; every chip's output (full all-reduce over the row) must match its row's
reference. Below the budget the indexer is off and attention is plain causal. Above it, two references:
- the HF attention given the device indexer's selection: checks that the block applies the mask,
- the HF attention with its own indexer: the end-to-end result (the two indexers may keep different tied blocks).

On the simulator the attention core runs from plain ops instead of SDPA (see tt/attention.py). Attention over the
real budget (T > 2051) does not finish within hours on the 32-chip simulator, so the budget-256 cases shrink the
indexer budget on both sides (HF and device): the same code paths at a few hundred tokens. The real-budget cases
(budget 2048) run on hardware only.
"""

import os
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import rot_mats_decode, rot_mats_prefill
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, pcc, per_device, to_rows
from models.demos.qwen38_flash_next.tt.attention import Qwen38Attention
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig, Qwen38QSAIndexer
from models.tt_transformers.tt.ccl import TT_CCL

PCC = 0.99
# Block scores closer than this (relative to the query's top score) are treated as tied: the bf16 device scores
# cannot order them reliably. The same tolerance as in test_qsa_indexer.py.
SCORE_TOL = 0.01


def _real_budget(*values, id):
    """A case at the real 2048-token budget: hardware only, it does not finish on the 32-chip simulator."""
    reason = "attention over the real QSA budget takes hours on the 32-chip simulator"
    return pytest.param(*values, id=id, marks=pytest.mark.skipif(ON_SIMULATOR, reason=reason))


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "budget, seq_len",
    [
        pytest.param(256, 64, id="budget256-64"),  # below the budget: indexer off
        pytest.param(256, 384, id="budget256-384"),  # above it: 96 blocks, 64 kept per query
        # The real budget, at the lengths of the single-chip indexer tests: padded (2070), just above it (2176: 544
        # blocks, 512 kept), and half of the blocks dropped (4096).
        _real_budget(2048, 2070, id="budget2048-2070"),
        _real_budget(2048, 2176, id="budget2048-2176"),
        _real_budget(2048, 4096, id="budget2048-4096"),
    ],
)
def test_qsa_attention_prefill_matches_hf(mesh_device, budget, seq_len):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=-(-seq_len // 128) * 128)
    cfg = ref.text_config(indexer_budget=budget)
    hf_attn = ref.attention(cfg)
    indexer_cfg = replace(IndexerConfig.from_args(args), budget=budget)
    attn = Qwen38Attention(mesh_device, args, ref.state_dict(hf_attn), TT_CCL(mesh_device), indexer_cfg=indexer_cfg)
    attn.reset_state()

    rows = mesh_device.shape[0]
    g = torch.Generator().manual_seed(2)
    x = torch.randn(rows, seq_len, args.dim, generator=g).to(torch.bfloat16)
    cos, sin = rot_mats_prefill(mesh_device, args.rope_head_dim, seq_len, args.rope_theta)
    x_tt = to_rows(mesh_device, x[:, None])
    out = per_device(mesh_device, attn.forward_prefill(x_tt, cos, sin))  # [rows, cols, T, H]

    what = f"budget={budget} T={seq_len}"
    hf = ref.run_attention(hf_attn, cfg, x)  # the HF indexer selects per row (keeps everything below the budget)
    worst = assert_rows_match(out, hf, PCC, f"attention vs HF {what}")
    print(f"QSA attention {what}: device vs HF (its own indexer), worst chip PCC {worst:.6f}")

    if seq_len // indexer_cfg.compress_ratio > indexer_cfg.block_topk:
        # Same selection on both sides: run the device indexer alone and feed its mask to the HF attention.
        kept = per_device(mesh_device, attn.indexer.forward_prefill(x_tt, cos, sin)) == 0  # [rows, cols, T, T]
        same = torch.stack(
            [ref.run_attention_with_selection(hf_attn, cfg, x[r : r + 1], kept[r, 0])[0] for r in range(rows)]
        )
        worst = assert_rows_match(out, same, PCC, f"attention vs HF with the device selection {what}")
        print(f"QSA attention {what}: device vs HF with the device selection, worst chip PCC {worst:.6f}")
        # With random weights, dense attention is itself close to the sparse result, so the PCC gate alone would not
        # notice an ignored mask: on the queries that drop blocks, the device must also be clearly closer to sparse
        # than dense is. (Over all queries the mask changes too little at the real budget: at T=2176 only 125 of
        # 2176 queries drop 32 of their blocks.) Each mesh row has its own sequence, so each row is compared with its
        # own dense reference.
        sparse = (torch.arange(seq_len) + 1) // indexer_cfg.compress_ratio > indexer_cfg.block_topk
        causal = torch.ones(seq_len, seq_len).tril().bool()
        for r in range(rows):
            dense = ref.run_attention_with_selection(hf_attn, cfg, x[r : r + 1], causal)[0]
            dense_pcc = pcc(same[r][sparse], dense[sparse])
            device_pcc = min(pcc(out[r, c][sparse], same[r][sparse]) for c in range(out.shape[1]))
            print(
                f"QSA attention {what}, row {r}, the {int(sparse.sum())} queries that drop blocks: device vs HF with "
                f"the device selection {device_pcc:.6f} (worst chip), HF dense vs HF sparse {dense_pcc:.6f}"
            )
            assert device_pcc > dense_pcc, (
                f"{what}, row {r}: on the sparse queries the device ({device_pcc:.6f}) is no closer to sparse "
                f"attention than dense is ({dense_pcc:.6f})"
            )


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "budget, prefill_len, steps, max_seq_len",
    [
        # The indexer turns on during decode: position 259 is the first to see 65 > 64 complete blocks.
        pytest.param(256, 256, 5, None, id="budget256-256+5"),
        # Above the budget from the first step; position 387 completes a block.
        pytest.param(256, 384, 4, None, id="budget256-384+4"),
        # The real budget, as in the single-chip indexer decode tests: the indexer turns on at position 2051; sparse
        # from the first step (2179 completes a block); padded prefill (2071 completes the half-padded block).
        _real_budget(2048, 2048, 5, None, id="budget2048-2048+5"),
        _real_budget(2048, 2176, 4, None, id="budget2048-2176+4"),
        _real_budget(2048, 2070, 4, None, id="budget2048-2070+4"),
        # A long prompt where half of the blocks are dropped; position 4099 completes a block.
        _real_budget(2048, 4096, 4, None, id="budget2048-4096+4"),
        # The KV cache much longer than the sequence (a server's max_seq_len): whole masked k-chunks past the
        # position, which SDPA decode turns into zeros when masked with -inf (test_qsa_indexer.py).
        _real_budget(2048, 2176, 4, 4096, id="budget2048-2176+4-cache4096"),
    ],
)
def test_qsa_attention_decode_matches_hf(mesh_device, budget, prefill_len, steps, max_seq_len):
    """Prefill, then decode one token at a time (the indexer budget is lowered on both sides for the simulator, as in
    the prefill test). Attention is causal, so the reference for decode position t is row t of one full-sequence HF
    pass. A second, standalone device indexer with the same weights and inputs gives the selection the attention
    used, for the same-selection reference (row t of the HF attention depends only on row t of the selection)."""
    total = prefill_len + steps
    max_seq_len = max_seq_len or -(-total // 128) * 128
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
    cfg = ref.text_config(indexer_budget=budget)
    hf_attn = ref.attention(cfg)
    sd = ref.state_dict(hf_attn)
    indexer_cfg = replace(IndexerConfig.from_args(args), budget=budget)
    attn = Qwen38Attention(mesh_device, args, sd, TT_CCL(mesh_device), indexer_cfg=indexer_cfg)
    attn.reset_state()
    indexer_sd = {name.removeprefix("indexer."): w for name, w in sd.items() if name.startswith("indexer.")}
    probe = Qwen38QSAIndexer(mesh_device, indexer_cfg, indexer_sd)
    probe.reset_state(max_seq_len)

    rows = mesh_device.shape[0]
    g = torch.Generator().manual_seed(3)
    x = torch.randn(rows, total, args.dim, generator=g).to(torch.bfloat16)
    hf = ref.run_attention(hf_attn, cfg, x)  # [rows, total, H]

    cos, sin = rot_mats_prefill(mesh_device, args.rope_head_dim, prefill_len, args.rope_theta)
    prompt = to_rows(mesh_device, x[:, None, :prefill_len])
    attn.forward_prefill(prompt, cos, sin)
    probe.forward_prefill(prompt, cos, sin)

    causal = torch.ones(total, total).tril().bool()
    block_scores = torch.stack([ref.qsa_block_scores(hf_attn.indexer, cfg, x[r : r + 1])[0] for r in range(rows)])
    for t in range(prefill_len, total):
        what = f"budget={budget} decode position {t}"
        pos = torch.tensor([t], dtype=torch.int32)
        cos_d, sin_d = rot_mats_decode(mesh_device, args.rope_head_dim, args.max_seq_len, args.rope_theta, pos)
        cur = ttnn.from_torch(
            pos, dtype=ttnn.int32, device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
        )
        x_t = to_rows(mesh_device, x[:, None, t : t + 1])
        out = per_device(mesh_device, attn.forward_decode(x_t, cur, cos_d, sin_d, pos=t))  # [rows, cols, 1, H]
        mask = probe.forward_decode(x_t, pos=t)

        if mask is None:  # indexer off: plain causal attention on both sides
            worst = assert_rows_match(out, hf[:, t : t + 1], PCC, f"attention vs HF {what}")
            print(f"QSA attention {what}: device vs HF, worst chip PCC {worst:.6f}")
            continue

        # 1. Same selection on both sides: checks that the block applies the mask (ties cannot matter here).
        kept = per_device(mesh_device, mask)[:, 0, 0, : t + 1] == 0  # [rows, t + 1], one chip per row
        same = []
        for r in range(rows):
            selection = causal.clone()
            selection[t, : t + 1] = kept[r]
            same.append(ref.run_attention_with_selection(hf_attn, cfg, x[r : r + 1], selection)[0, t : t + 1])
        worst = assert_rows_match(out, torch.stack(same), PCC, f"attention vs HF with the device selection {what}")
        print(f"QSA attention {what}: device vs HF with the device selection, worst chip PCC {worst:.6f}")

        # 2. HF's own selection. A single decode row is sensitive to which block is dropped, and when the top-k
        # boundary falls on tied or near-tied scores (relu zeroes many with random weights; the device scores are
        # bf16) HF and the device may legitimately drop different blocks. As in the indexer tests, scores within
        # SCORE_TOL of the query's top score count as tied: such rows are reported, the others must match.
        k = indexer_cfg.block_topk
        for r in range(rows):
            s = block_scores[r, t][torch.isfinite(block_scores[r, t])].sort(descending=True).values
            tied = bool(s[k - 1] - s[k] <= SCORE_TOL * s[0])
            for c in range(out.shape[1]):
                p = pcc(out[r, c], hf[r, t : t + 1])
                if tied:
                    if c == 0:
                        print(f"QSA attention {what}: row {r} has tied blocks at the boundary, PCC vs HF {p:.6f}")
                    continue
                assert p >= PCC, f"attention vs HF {what}: PCC {p:.6f} < {PCC} on chip (row {r}, col {c})"
