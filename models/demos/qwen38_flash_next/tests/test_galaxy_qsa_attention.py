# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen38Attention (gated full attention + QSA indexer, 2D TP) prefill on Galaxy (8, 4) with Flash-Next dims
(random weights), against the official HF Qwen4ExpTextAttention.

Each mesh row prefills its own sequence; every chip's output (full all-reduce over the row) must match its row's
reference. Below the budget the indexer is off and attention is plain causal. Above it, two references:
- the HF attention given the device indexer's selection: checks that the block applies the mask,
- the HF attention with its own indexer: the end-to-end result (the two indexers may keep different tied blocks).

On the simulator the attention core runs from plain ops instead of SDPA (see tt/attention.py). Attention over the
real budget (T > 2051) does not finish within hours on the 32-chip simulator, so the default cases shrink the
indexer budget on both sides (HF and device) to 256 tokens: the same code paths at T = 384. The real-budget case
(budget 2048, T = 2176) is kept for hardware or a long simulator run.
"""
import os
from dataclasses import replace

import pytest
import torch

from models.demos.blackhole.qwen36.tt.attention.rope_tp import rot_mats_prefill
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, pcc, per_device, to_rows
from models.demos.qwen38_flash_next.tt.attention import Qwen38Attention
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
from models.tt_transformers.tt.ccl import TT_CCL

PCC = 0.99


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "budget, seq_len",
    [
        (256, 64),  # below the budget: indexer off
        (256, 384),  # above it: 96 blocks, 64 kept per query (as 544 / 512 at the real budget)
        # TODO: run on Galaxy hardware (SDPA with the QSA mask); on the 32-chip simulator it times out after 3 h.
        (2048, 2176),  # the real budget
    ],
    ids=["budget256-64", "budget256-384", "budget2048-2176"],
)
def test_qsa_attention_prefill_matches_hf(mesh_device, budget, seq_len):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=seq_len)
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
        # With random weights, dense attention is itself close to the sparse result (PCC ~0.99), so the PCC gate
        # alone would not notice an ignored mask: the device must also be clearly closer to sparse than dense is.
        dense = ref.run_attention_with_selection(hf_attn, cfg, x[:1], torch.ones(seq_len, seq_len).tril().bool())
        dense_pcc = pcc(same[0], dense[0])
        print(f"QSA attention {what}: HF dense vs HF sparse PCC {dense_pcc:.6f} (row 0, what ignoring the mask gives)")
        assert worst > dense_pcc, f"{what}: device ({worst:.6f}) is no closer to sparse attention than dense is"
