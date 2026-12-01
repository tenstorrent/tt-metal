# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The YaRN RoPE tables (tt/rope.py) on device: upload round trip, and apply_partial_rope_prefill / _decode against
HF apply_rotary_pos_emb with the HF YaRN cos / sin, at positions across the whole served range (up to 1,048,575).
The full-head RoPE of Qwen38Attention (AttentionOpts.full_head_rope: q / k head dims permuted, full_head_tables built
on device from the same tables, one rotary_embedding_hf) is checked the same way at head dim 256, prefill and decode.
One chip: the RoPE ops run per device and are unchanged by the mesh.
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_decode, apply_partial_rope_prefill
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import pcc
from models.demos.qwen38_flash_next.tt.attention import full_head_rope_permutation, full_head_tables
from models.demos.qwen38_flash_next.tt.rope import RopeConfig, RopeTables

ONE_M = 1 << 20
# Both ends of the trained context, the YaRN extension and the last served position, then spread positions up to a
# whole tile of rows.
POSITIONS = [0, 1, 262143, 262144, 524288, ONE_M - 1]
ROPE_PCC = 0.9999
N_HEADS = 6  # local query heads per chip (24 / TP 4)


@pytest.fixture(scope="module")
def yarn():
    """HF YaRN config, its HF rotary embedding (served correction range), our tables of every served position."""
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    cfg = ref.text_config(rope_parameters=ref.YARN_ROPE_PARAMETERS)
    return cfg, ref.rotary_embedding(cfg), RopeTables(RopeConfig.from_text_config(cfg), ONE_M)


def _positions():
    g = torch.Generator().manual_seed(0)
    extra = torch.randint(0, ONE_M, (ttnn.TILE_SIZE - len(POSITIONS),), generator=g)
    return torch.tensor(POSITIONS + extra.tolist())


def _hf_cos_sin(rotary, positions):
    """HF bf16 cos / sin [N, 64] (the model casts them to the bf16 activations)."""
    cos, sin = rotary(torch.zeros(1, dtype=torch.bfloat16), positions[None, None].expand(3, 1, -1))
    return cos[0], sin[0]


def _host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _check_rope(what, got, x, cos, sin, unsqueeze_dim):
    """got (device) vs HF apply_rotary_pos_emb of x (fp32 math on the bf16 inputs): PCC on the rotated dims, the
    pass-through dims bit-identical."""
    rd = cos.shape[-1]
    expected = ref.hf.apply_rotary_pos_emb(x.float(), cos=cos.float(), sin=sin.float(), unsqueeze_dim=unsqueeze_dim)
    got = got.float()
    p = pcc(got[..., :rd], expected[..., :rd])
    err = (got[..., :rd] - expected[..., :rd]).abs().max().item()
    print(f"{what}: rotated dims PCC {p:.6f}, max abs error {err:.4f}")
    assert p >= ROPE_PCC, f"{what}: rotated dims PCC {p:.6f} < {ROPE_PCC}"
    assert torch.equal(got[..., rd:], x[..., rd:].float()), f"{what}: the pass-through dims changed"


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
def test_yarn_tables_round_trip(mesh_device, yarn):
    _, rotary, tables = yarn
    positions = _positions()
    hf_cos, hf_sin = _hf_cos_sin(rotary, positions)
    cos, sin = tables.rows(mesh_device, positions)
    assert torch.equal(_host(cos)[0, 0], hf_cos) and torch.equal(_host(sin)[0, 0], hf_sin)
    cos, sin = tables.decode(mesh_device, positions)
    assert torch.equal(_host(cos)[0, :, 0], hf_cos) and torch.equal(_host(sin)[0, :, 0], hf_sin)


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
@pytest.mark.parametrize("n_heads", [N_HEADS, 1], ids=["q", "k"])
def test_yarn_rope_prefill_matches_hf(mesh_device, yarn, n_heads):
    """apply_partial_rope_prefill: x [1, heads, N, 256], cos / sin [1, 1, N, 64] at the positions of the N rows."""
    cfg, rotary, tables = yarn
    positions = _positions()
    x = torch.randn(1, n_heads, len(positions), cfg.head_dim).to(torch.bfloat16)
    cos, sin = tables.rows(mesh_device, positions)
    x_tt = ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    got = _host(apply_partial_rope_prefill(x_tt, cos, sin, n_heads, tables.dim))
    hf_cos, hf_sin = _hf_cos_sin(rotary, positions)
    _check_rope(f"prefill RoPE, {n_heads} heads", got, x, hf_cos[None], hf_sin[None], unsqueeze_dim=1)


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
@pytest.mark.parametrize("n_heads", [N_HEADS, 1], ids=["q", "k"])
def test_yarn_rope_decode_matches_hf(mesh_device, yarn, n_heads):
    """apply_partial_rope_decode: x [1, B, heads, 256], one position per user, cos / sin [1, B, 1, 64]."""
    cfg, rotary, tables = yarn
    positions = _positions()
    B = len(positions)
    x = torch.randn(1, B, n_heads, cfg.head_dim).to(torch.bfloat16)
    cos, sin = tables.decode(mesh_device, positions)
    x_tt = ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    got = _host(apply_partial_rope_decode(x_tt, cos, sin, n_heads, B, tables.dim))
    hf_cos, hf_sin = _hf_cos_sin(rotary, positions)  # [B, 64]: user b's position, broadcast over its heads
    _check_rope(f"decode RoPE, {n_heads} heads", got[0], x[0], hf_cos, hf_sin, unsqueeze_dim=1)


def _full_head_rope(mesh_device, x_perm, cos, sin, head_dim, decode_heads=None):
    """Qwen38Attention._rope with full_head_rope: tables from cos / sin, then one rotary_embedding_hf (prefill mode)."""
    cos_full, sin_full = full_head_tables(mesh_device, cos, sin, head_dim, decode_heads=decode_heads)
    x_tt = ttnn.from_torch(x_perm, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out = ttnn.experimental.rotary_embedding_hf(x_tt, cos_full, sin_full, is_decode_mode=False)
    got = _host(out)
    for t in (cos_full, sin_full, x_tt, out):
        ttnn.deallocate(t)
    return got


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
@pytest.mark.parametrize("n_heads", [N_HEADS, 1], ids=["q", "k"])
def test_yarn_full_head_rope_prefill_matches_hf(mesh_device, yarn, n_heads):
    """Full-head RoPE, prefill: x [1, heads, N, 256] with its head dims permuted, tables [1, 1, N, 256] from the
    partial ones at the N positions; un-permuted, it must equal HF's partial RoPE (rotated dims PCC, pass-through
    dims bit-identical)."""
    cfg, rotary, tables = yarn
    positions = _positions()
    perm = full_head_rope_permutation(cfg.head_dim, tables.dim)
    x = torch.randn(1, n_heads, len(positions), cfg.head_dim).to(torch.bfloat16)
    cos, sin = tables.rows(mesh_device, positions)
    got = _full_head_rope(mesh_device, x[..., perm], cos, sin, cfg.head_dim)[..., torch.argsort(perm)]
    hf_cos, hf_sin = _hf_cos_sin(rotary, positions)
    _check_rope(f"full-head prefill RoPE, {n_heads} heads", got, x, hf_cos[None], hf_sin[None], unsqueeze_dim=1)


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
@pytest.mark.parametrize("n_heads", [N_HEADS, 1], ids=["q", "k"])
def test_yarn_full_head_rope_decode_matches_hf(mesh_device, yarn, n_heads):
    """Full-head RoPE, decode (one user per mesh row, as Qwen38Attention.forward_decode): x [1, 1, heads, 256] with the
    heads in the sequence dim, tables [1, 1, decode_heads, 256] repeated from the user's position; every position."""
    cfg, rotary, tables = yarn
    positions = _positions()
    perm = full_head_rope_permutation(cfg.head_dim, tables.dim)
    inv = torch.argsort(perm)
    x = torch.randn(len(positions), n_heads, cfg.head_dim).to(torch.bfloat16)
    got = []
    for b, p in enumerate(positions.tolist()):
        cos, sin = tables.decode(mesh_device, torch.tensor([p]))  # [1, 1, 1, 64]
        out = _full_head_rope(mesh_device, x[b][None, None][..., perm], cos, sin, cfg.head_dim, decode_heads=N_HEADS)
        got.append(out[0, 0, :n_heads][..., inv])
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
    hf_cos, hf_sin = _hf_cos_sin(rotary, positions)  # [B, 64]
    _check_rope(f"full-head decode RoPE, {n_heads} heads", torch.stack(got), x, hf_cos, hf_sin, unsqueeze_dim=1)
