# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""2D-TP qwen36 GDN and gated-attention blocks on Galaxy (8, 4) with Flash-Next dims (random weights),
against the official HF Qwen4ExpTextGatedDeltaNet / Qwen4ExpTextAttention.

TP=4 along axis 1, data parallel along axis 0: each mesh row prefills its own sequence (and optionally
decodes from it); every chip's output (full all-reduce over the row) must match its row's reference.
"""
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import rot_mats_decode, rot_mats_prefill
from models.demos.blackhole.qwen36.tt.attention.tp import TPAttention, load_attention_weights_tp
from models.demos.blackhole.qwen36.tt.gdn.tp import load_gdn_weights_tp
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, per_device, to_rows
from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.tt_transformers.tt.ccl import TT_CCL

PCC = 0.99
# Decode steps checked after the prefill (QWEN38_DECODE_STEPS).
DECODE_STEPS = int(os.environ.get("QWEN38_DECODE_STEPS", "2"))


def _args(mesh_device):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=256)
    assert (args.tp, args.tp_axis, args.is_2d_tp) == (4, 1, True)
    return args


def _inputs(rows, seq_len, hidden, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, seq_len + DECODE_STEPS, hidden, generator=g).to(torch.bfloat16)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("seq_len", [128])
def test_gdn_2d_tp_matches_hf(mesh_device, seq_len):
    args = _args(mesh_device)
    cfg = ref.text_config()
    assert args.gdn_output_gate == cfg.output_gate_type == "sigmoid"
    hf_gdn = ref.gdn(cfg)
    gdn = Qwen38GatedDeltaNet(
        mesh_device, args, load_gdn_weights_tp(mesh_device, ref.state_dict(hf_gdn), args), TT_CCL(mesh_device)
    )
    gdn.reset_state()

    x = _inputs(mesh_device.shape[0], seq_len, args.dim, seed=1)
    reference = ref.run_gdn(hf_gdn, x)  # [rows, T + steps, H]; causal, so decode refs come from one pass

    out = per_device(mesh_device, gdn.forward_prefill(to_rows(mesh_device, x[:, None, :seq_len]), capture_state=True))
    assert_rows_match(out, reference[:, :seq_len], PCC, f"GDN prefill T={seq_len}")
    for step in range(DECODE_STEPS):
        t = seq_len + step
        out = per_device(mesh_device, gdn.forward_decode(to_rows(mesh_device, x[:, None, t : t + 1])))
        assert_rows_match(out, reference[:, t : t + 1], PCC, f"GDN decode step {step}")


@torch.no_grad()
@parametrize_galaxy()
# SDPA uses packer L1 accumulation in its softmax row reductions whatever the compute config; ttsim aborts on it.
@pytest.mark.skipif(ON_SIMULATOR, reason="SDPA uses packer L1 accumulation, which ttsim does not model")
@pytest.mark.parametrize("seq_len", [64])
def test_gated_attention_2d_tp_matches_hf(mesh_device, seq_len):
    args = _args(mesh_device)
    cfg = ref.text_config()
    assert args.n_kv_heads < args.tp  # exercises the KV-head replication
    hf_attn = ref.attention(cfg)
    attn = TPAttention(
        mesh_device, args, load_attention_weights_tp(mesh_device, ref.state_dict(hf_attn), args), TT_CCL(mesh_device)
    )
    attn.reset_state()

    x = _inputs(mesh_device.shape[0], seq_len, args.dim, seed=2)
    reference = ref.run_attention(hf_attn, cfg, x)  # QSA indexer keeps every token below its budget

    cos, sin = rot_mats_prefill(mesh_device, args.rope_head_dim, seq_len, args.rope_theta)
    out = per_device(mesh_device, attn.forward_prefill(to_rows(mesh_device, x[:, None, :seq_len]), cos, sin))
    assert_rows_match(out, reference[:, :seq_len], PCC, f"attention prefill S={seq_len}")
    for step in range(DECODE_STEPS):
        pos = seq_len + step
        cos_d, sin_d = rot_mats_decode(
            mesh_device, args.rope_head_dim, args.max_seq_len, args.rope_theta, torch.tensor([pos], dtype=torch.int32)
        )
        cur = ttnn.from_torch(
            torch.tensor([pos], dtype=torch.int32),
            dtype=ttnn.int32,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        out = per_device(
            mesh_device, attn.forward_decode(to_rows(mesh_device, x[:, None, pos : pos + 1]), cur, cos_d, sin_d)
        )
        assert_rows_match(out, reference[:, pos : pos + 1], PCC, f"attention decode step {step}")
