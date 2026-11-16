# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused input projections (QWEN38_FUSED_PROJ, RunConfig.fused_projections): the GDN's [qkv | z | a | b] weight
and the one-user-per-chip attention's [q | k | v | gate] weight, one matmul each.

- Host (no device): the fused weights' columns are the separate projections' columns, so x @ fused, split, equals the
  separate products exactly (fp32).
- Galaxy: the bounded random-weight stack of test_galaxy_slots built twice from the same weights, fused off and on;
  prefill and decode logits must agree (PCC >= PCC, same argmax). Not bit-exact: the bfloat8_b weights share an
  exponent per 16 values, and the fused weight groups the small a / b columns with different neighbours.
"""

import os
from dataclasses import replace

import pytest
import torch

from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc

PCC = 0.999


def test_fused_attention_weight_is_the_separate_projections():
    """prepare_attn_qkv_deint [q | k | v | gate] (every head on the chip) vs q_proj (q / gate interleaved per head),
    k_proj, v_proj."""
    g = torch.Generator().manual_seed(0)
    nh, nkv, hd, dim, n = 4, 2, 64, 96, 5
    q_proj = torch.randn(nh * 2 * hd, dim, generator=g)
    k_proj = torch.randn(nkv * hd, dim, generator=g)
    v_proj = torch.randn(nkv * hd, dim, generator=g)
    x = torch.randn(n, dim, generator=g)
    fused = tpc.prepare_attn_qkv_deint(q_proj, k_proj, v_proj, nh, hd, nkv * hd, 1)
    y = x @ fused.T
    qg = (x @ q_proj.T).reshape(n, nh, 2, hd)
    q, gate = qg[:, :, 0].reshape(n, nh * hd), qg[:, :, 1].reshape(n, nh * hd)
    k, v = x @ k_proj.T, x @ v_proj.T
    expected = torch.cat([q, k, v, gate], dim=-1)
    assert torch.equal(y, expected)


@pytest.mark.parametrize("tp", [1, 4])
def test_fused_gdn_weight_is_the_separate_projections(tp):
    """load_gdn_weights_tp's [qkv | z | a | b] per device (the fused branch) vs the separate qkvz and ab weights."""
    g = torch.Generator().manual_seed(1)
    dim, n = 64, 3
    qkv_per, z_per, nv_per = 48, 32, 2
    qkv_re = torch.randn(tp * qkv_per, dim, generator=g)
    z_w = torch.randn(tp * z_per, dim, generator=g)
    a_w = torch.randn(tp * nv_per, dim, generator=g)
    b_w = torch.randn(tp * nv_per, dim, generator=g)
    x = torch.randn(n, dim, generator=g)

    def per_device(*blocks):
        return torch.cat([torch.cat([w[d * s : (d + 1) * s] for w, s in blocks], dim=0) for d in range(tp)], dim=0)

    fused = per_device((qkv_re, qkv_per), (z_w, z_per), (a_w, nv_per), (b_w, nv_per))
    qkvz = per_device((qkv_re, qkv_per), (z_w, z_per))
    ab = per_device((a_w, nv_per), (b_w, nv_per))
    w_f, w_qkvz, w_ab = fused.shape[0] // tp, qkvz.shape[0] // tp, ab.shape[0] // tp
    for d in range(tp):  # device d's slice of the fused output is its qkvz slice then its ab slice
        y = x @ fused[d * w_f : (d + 1) * w_f].T
        assert torch.equal(y[:, :w_qkvz], x @ qkvz[d * w_qkvz : (d + 1) * w_qkvz].T)
        assert torch.equal(y[:, w_qkvz:], x @ ab[d * w_ab : (d + 1) * w_ab].T)


def _stack(mesh_device, hf_model, cfg, fused):
    from models.demos.qwen38_flash_next.tests import hf_reference as ref
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import BUDGET, MAX_SEQ_LEN, N_EXPERTS, N_LAYERS
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
    from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
    from models.demos.qwen38_flash_next.tt.run_config import RunConfig
    from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

    args = Qwen38FlashNextModelArgs(
        mesh_device,
        max_batch_size=1,
        max_seq_len=MAX_SEQ_LEN,
        run_config=replace(RunConfig.from_env(), fused_projections=fused),
    )
    args.moe_num_experts = N_EXPERTS
    return Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=N_LAYERS,
        text_config=cfg,
        indexer_cfg=replace(IndexerConfig.from_args(args), budget=BUDGET),
        slot_users=True,
    )


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(2 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_fused_projections_match_separate(mesh_device):
    from models.demos.qwen38_flash_next.tests import hf_reference as ref
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import BUDGET, N_EXPERTS, N_LAYERS

    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, indexer_budget=BUDGET)
    hf_model = ref.causal_lm(cfg, N_LAYERS)
    models = {fused: _stack(mesh_device, hf_model, cfg, fused) for fused in (False, True)}
    for fused, model in models.items():
        layers = [l.attention for l in model.layers]
        assert all(bool(a._fuse_ab) == fused for a in layers if hasattr(a, "_fuse_ab"))
        assert all(bool(a._fused_qkv) == fused for a in layers if hasattr(a, "kv_caches"))
        assert not any(getattr(a, "_fuse_agmm", False) for a in layers), "the fused all-gather matmul must stay off"

    g = torch.Generator().manual_seed(7)
    lengths = {0: 300, 5: 130, 18: 384, 31: 200}  # slot -> prompt length (rows 0, 1, 4, 7)
    prompts = {s: torch.randint(0, cfg.vocab_size, (n + 4,), generator=g) for s, n in lengths.items()}
    out = {}
    for fused, model in models.items():
        logits = model.prefill_slots({s: prompts[s][:n] for s, n in lengths.items()})
        steps = [{s: logits[s] for s in lengths}]
        rows, cols = model.rows, model.cols
        for t in range(3):  # teacher-forced decode of every user
            grid = torch.zeros(rows, cols, dtype=torch.long)
            active = torch.zeros(rows, cols, dtype=torch.bool)
            for s, n in lengths.items():
                grid[divmod(s, cols)], active[divmod(s, cols)] = prompts[s][n + t], True
            step = model.decode_slots(grid, active)
            steps.append({s: step[divmod(s, cols)] for s in lengths})
        out[fused] = steps
    failed = []
    for i, (a, b) in enumerate(zip(out[False], out[True])):
        what = "prefill" if i == 0 else f"decode {i}"
        for s in lengths:
            p = pcc(a[s], b[s])
            same = int(a[s].argmax()) == int(b[s].argmax())
            print(f"{what} slot {s}: PCC {p:.6f} (fused vs separate), same argmax {same}")
            if p < PCC or not same:
                failed.append(f"{what} slot {s}: PCC {p:.6f}, same argmax {same}")
    assert not failed, "; ".join(failed)
