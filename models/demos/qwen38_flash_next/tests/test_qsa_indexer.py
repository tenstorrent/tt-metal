# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the HF QSA indexer reference (tests/hf_reference.py) with Flash-Next dims.

Pins down what the device indexer must reproduce: the dense causal mask while a query sees at most
indexer_budget // indexer_compress_ratio complete blocks, and above that the top blocks plus the partial tail.
"""
import pytest
import torch

from models.demos.qwen38_flash_next.tests import hf_reference as ref


def _mask(seq_len, seed=0):
    cfg = ref.text_config()
    torch.manual_seed(seed + 1)
    x = torch.randn(1, seq_len, cfg.hidden_size).to(torch.bfloat16)
    return cfg, ref.run_qsa_indexer(ref.qsa_indexer(cfg, seed), cfg, x)[0, 0]


def test_hf_qsa_indexer_is_causal_below_budget():
    seq_len = 2051  # last query: 512 complete blocks + 3 tail tokens
    _, mask = _mask(seq_len)
    assert torch.equal(mask, torch.ones(seq_len, seq_len, dtype=torch.bool).tril())


@pytest.mark.parametrize("seq_len", [4096])
def test_hf_qsa_indexer_selects_top_blocks_and_tail(seq_len):
    cfg, mask = _mask(seq_len)
    ratio = cfg.indexer_compress_ratio
    max_blocks = cfg.indexer_budget // ratio
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool).tril()
    assert not (mask & ~causal).any(), "a query sees a future token"

    for t in range(seq_len):
        visible = t + 1
        blocks, tail = divmod(visible, ratio)
        row = mask[t]
        assert row.sum() == ratio * min(blocks, max_blocks) + tail, f"query {t}"
        assert row[blocks * ratio : visible].all(), f"query {t}: partial tail block not kept"
        per_block = row[: blocks * ratio].view(blocks, ratio)
        assert (per_block.all(-1) | ~per_block.any(-1)).all(), f"query {t}: a block is only partly selected"
