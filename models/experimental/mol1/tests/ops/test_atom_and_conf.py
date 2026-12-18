# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Mol-1 Stage 2b Atom and ConfidenceHead TTNN ops.

Compares TTNN implementations in ``atom_ops.py`` and ``confidence_ops.py`` directly
against upstream ``molence/Mol-1`` CPU PyTorch reference functions on realistic,
non-32-aligned Mol-1 shapes (e.g. ``N_token=245, N_atom=2507`` and ``N_token=644, N_atom=4513``).
"""

from __future__ import annotations

import math

import pytest
import torch

import ttnn

from models.experimental.mol1.ops.atom_ops import (
    aggregate_atom_to_token_ttnn,
    build_k_trunk_indices,
    build_local_mask_bias,
    build_pair_gather_indices,
    gather_pair_embedding_in_dense_trunk_ttnn,
    local_windowed_attention_ttnn,
    prepare_scatter_mean_tensors,
    rearrange_qk_to_dense_trunk_ttnn,
)
from models.experimental.mol1.ops.confidence_ops import (
    build_distance_bins,
    build_slot_bucket_plan,
    distance_bin_one_hot_ttnn,
    fp32_cdist_ttnn,
    indexed_slot_linear_ttnn,
    prepare_slot_weights,
)
from models.experimental.mol1.tests.utils import check_accuracy, ensure_mol1_src_on_path

# Ensure upstream molence/Mol-1 is importable
ensure_mol1_src_on_path()

from mol.model.modules.primitives import (  # noqa: E402
    _local_attention,
    broadcast_token_to_local_atom_pair,
    gather_pair_embedding_in_dense_trunk,
    rearrange_qk_to_dense_trunk,
)
from mol.model.utils import aggregate_atom_to_token, one_hot  # noqa: E402


def _make_realistic_atom_token_maps(
    n_token: int,
    n_atom: int,
    *,
    max_atoms_per_token: int = 24,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic protein-like ``atom_to_token_idx`` and ``atom_to_tokatom_idx``.

    Each token receives between 1 and ``max_atoms_per_token`` atoms summing to ``n_atom``,
    producing uneven, non-32-aligned per-slot counts (and empty tail slots when ``n_atom / n_token``
    is realistic ~7-10) matching real Mol-1 inputs.
    """
    assert n_token <= n_atom <= n_token * max_atoms_per_token
    gen = torch.Generator().manual_seed(seed)
    # Start with 1 atom per token, distribute remaining (n_atom - n_token) atoms across tokens
    counts = torch.ones(n_token, dtype=torch.int64)
    remaining = n_atom - n_token
    # Sample realistic amino-acid-like extra counts in [0, 14] first, then adjust to exact sum
    raw = torch.randint(0, min(15, max_atoms_per_token), (n_token,), generator=gen, dtype=torch.int64)
    # Scale raw to roughly match remaining
    if raw.sum().item() > 0:
        scaled = (raw.float() * (remaining / float(raw.sum().item()))).to(torch.int64)
        scaled = torch.clamp(scaled, max=max_atoms_per_token - 1)
    else:
        scaled = torch.zeros(n_token, dtype=torch.int64)
    counts += scaled
    diff = n_atom - int(counts.sum().item())
    order = torch.randperm(n_token, generator=gen)
    idx_ptr = 0
    while diff > 0:
        t = int(order[idx_ptr % n_token].item())
        if counts[t] < max_atoms_per_token:
            counts[t] += 1
            diff -= 1
        idx_ptr += 1
    while diff < 0:
        t = int(order[idx_ptr % n_token].item())
        if counts[t] > 1:
            counts[t] -= 1
            diff += 1
        idx_ptr += 1

    assert int(counts.sum().item()) == n_atom
    atom_to_token_idx = torch.repeat_interleave(torch.arange(n_token, dtype=torch.int64), counts)
    slot_chunks = [torch.arange(int(c.item()), dtype=torch.int64) for c in counts]
    atom_to_tokatom_idx = torch.cat(slot_chunks, dim=0)
    return atom_to_token_idx, atom_to_tokatom_idx


# ---------------------------------------------------------------------------
# (a) rearrange_qk_to_dense_trunk_ttnn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize(
    "shape",
    [
        (2507, 128),
        (2507, 32),
        (4, 2507, 32),
    ],
    ids=["2d_2507x128", "2d_2507x32", "3d_4x2507x32"],
)
def test_rearrange_qk_to_dense_trunk(device, dtype, shape):
    torch.manual_seed(101)
    n_atom = shape[-2]
    n_queries, n_keys = 32, 128

    q_cpu = torch.randn(shape, dtype=torch.float32)
    k_cpu = torch.randn(shape, dtype=torch.float32)

    # Upstream Mol-1 CPU reference
    q_ref, k_ref, pad_info_ref = rearrange_qk_to_dense_trunk(
        q=q_cpu,
        k=k_cpu,
        dim_q=-2,
        dim_k=-2,
        n_queries=n_queries,
        n_keys=n_keys,
        compute_mask=True,
    )

    # Verify static index & mask_trunked match upstream identically
    k_idx_cpu, mask_trunked, pad_info_tt = build_k_trunk_indices(n_atom, n_queries=n_queries, n_keys=n_keys)
    ref_mask = pad_info_ref["mask_trunked"].reshape(mask_trunked.shape)
    assert torch.equal(mask_trunked, ref_mask), "mask_trunked mismatch vs upstream!"
    assert pad_info_tt["q_pad"] == pad_info_ref["q_pad"]
    assert pad_info_tt["k_pad_left"] == pad_info_ref["k_pad_left"]
    assert pad_info_tt["k_pad_right"] == pad_info_ref["k_pad_right"]

    k_idx_ttnn = ttnn.from_torch(k_idx_cpu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    q_ttnn = ttnn.from_torch(q_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    k_ttnn = ttnn.from_torch(k_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    q_out_tt, k_out_tt, _ = rearrange_qk_to_dense_trunk_ttnn(
        q_ttnn,
        k_ttnn,
        n_atom=n_atom,
        n_queries=n_queries,
        n_keys=n_keys,
        k_trunk_idx_ttnn=k_idx_ttnn,
        device=device,
    )

    q_out = ttnn.to_torch(q_out_tt).to(torch.float32)
    k_out = ttnn.to_torch(k_out_tt).to(torch.float32)

    check_accuracy(q_ref, q_out, dtype=dtype, name=f"rearrange_qk_q_{shape}")
    check_accuracy(k_ref, k_out, dtype=dtype, name=f"rearrange_qk_k_{shape}")


# ---------------------------------------------------------------------------
# (b) gather_pair_embedding_in_dense_trunk_ttnn (2D token -> local atom pair)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_gather_pair_embedding_in_dense_trunk(device, dtype):
    torch.manual_seed(202)
    n_token, n_atom, d = 245, 2507, 16
    n_queries, n_keys = 32, 128

    atom_to_token_idx, _ = _make_realistic_atom_token_maps(n_token, n_atom, seed=202)
    z_token_cpu = torch.randn((n_token, n_token, d), dtype=torch.float32)

    # Upstream Mol-1 CPU reference (broadcast_token_to_local_atom_pair wraps gather_pair_embedding_in_dense_trunk)
    z_ref, pad_info_ref = broadcast_token_to_local_atom_pair(
        z_token=z_token_cpu,
        atom_to_token_idx=atom_to_token_idx,
        n_queries=n_queries,
        n_keys=n_keys,
        compute_mask=True,
    )
    # Cross-check direct gather_pair_embedding_in_dense_trunk consistency
    idx_q_ref, idx_k_ref, _ = rearrange_qk_to_dense_trunk(
        atom_to_token_idx,
        atom_to_token_idx,
        dim_q=-1,
        dim_k=-1,
        n_queries=n_queries,
        n_keys=n_keys,
        compute_mask=False,
    )
    z_ref_direct = gather_pair_embedding_in_dense_trunk(z_token_cpu, idx_q=idx_q_ref, idx_k=idx_k_ref)
    assert torch.equal(z_ref, z_ref_direct)

    flat_idx_cpu, pad_info_tt = build_pair_gather_indices(
        atom_to_token_idx, n_token=n_token, n_queries=n_queries, n_keys=n_keys
    )
    n_trunks = pad_info_tt["n_trunks"]
    assert z_ref.shape == (n_trunks, n_queries, n_keys, d)

    flat_idx_ttnn = ttnn.from_torch(flat_idx_cpu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    z_token_ttnn = ttnn.from_torch(z_token_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    z_out_tt = gather_pair_embedding_in_dense_trunk_ttnn(
        z_token_ttnn,
        flat_idx_ttnn,
        n_trunks=n_trunks,
        n_queries=n_queries,
        n_keys=n_keys,
    )
    z_out = ttnn.to_torch(z_out_tt).to(torch.float32)

    check_accuracy(z_ref, z_out, dtype=dtype, name=f"gather_pair_{n_token}_{n_atom}_d{d}")


# ---------------------------------------------------------------------------
# (c) aggregate_atom_to_token_ttnn (scatter_mean)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_token, n_atom, feat_dim, batch_dims, dtype",
    [
        (245, 2507, 384, (), ttnn.bfloat16),
        (245, 2507, 768, (), ttnn.float32),
        (644, 4513, 384, (), ttnn.bfloat16),
        (245, 2507, 384, (2,), ttnn.float32),
    ],
    ids=[
        "bf16_2507to245_d384",
        "fp32_2507to245_d768",
        "bf16_4513to644_d384",
        "fp32_b2_2507to245_d384",
    ],
)
def test_aggregate_atom_to_token_scatter_mean(device, n_token, n_atom, feat_dim, batch_dims, dtype):
    torch.manual_seed(303)
    atom_to_token_idx, _ = _make_realistic_atom_token_maps(n_token, n_atom, seed=303)
    x_shape = (*batch_dims, n_atom, feat_dim)
    x_atom_cpu = torch.randn(x_shape, dtype=torch.float32)

    # Upstream Mol-1 CPU reference
    out_ref = aggregate_atom_to_token(
        x_atom=x_atom_cpu,
        atom_to_token_idx=atom_to_token_idx,
        n_token=n_token,
        reduce="mean",
    )

    idx_ttnn, inv_count_ttnn = prepare_scatter_mean_tensors(
        atom_to_token_idx,
        n_token=n_token,
        feat_dim=feat_dim,
        device=device,
        dtype=dtype,
        batch_dims=batch_dims,
    )
    x_atom_ttnn = ttnn.from_torch(x_atom_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    out_tt = aggregate_atom_to_token_ttnn(
        x_atom_ttnn,
        idx_ttnn,
        inv_count_ttnn,
        n_token=n_token,
        device=device,
    )
    out_actual = ttnn.to_torch(out_tt).to(torch.float32)

    check_accuracy(out_ref, out_actual, dtype=dtype, name=f"scatter_mean_{x_shape}")


# ---------------------------------------------------------------------------
# (d) local_windowed_attention_ttnn (32x128, BF16 SDPA + FP32 composite)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16_sdpa", "fp32_composite"])
@pytest.mark.parametrize("scale_mode", ["default", "prescaled"], ids=["scale_inv_sqrt_d", "scale_1.0"])
def test_local_windowed_attention(device, dtype, scale_mode):
    torch.manual_seed(404)
    num_heads, n_atom, head_dim = 4, 2507, 32
    n_queries, n_keys = 32, 128
    n_trunks = int(math.ceil(n_atom / n_queries))

    q_cpu = torch.randn((num_heads, n_atom, head_dim), dtype=torch.float32) * 0.5
    k_cpu = torch.randn((num_heads, n_atom, head_dim), dtype=torch.float32) * 0.5
    v_cpu = torch.randn((num_heads, n_atom, head_dim), dtype=torch.float32) * 0.5
    trunked_bias_cpu = torch.randn((num_heads, n_trunks, n_queries, n_keys), dtype=torch.float32) * 0.25

    if scale_mode == "default":
        scale_arg = None
        q_ref_in = q_cpu * (head_dim**-0.5)
    else:
        scale_arg = 1.0
        q_ref_in = q_cpu * (head_dim**-0.5)
        q_cpu = q_ref_in  # caller already pre-scaled q (upstream Attention._prep_qkv convention)

    # Upstream Mol-1 CPU reference (_local_attention expects q pre-scaled and uses scale=1.0 internally)
    out_ref = _local_attention(
        q=q_ref_in,
        k=k_cpu,
        v=v_cpu,
        n_queries=n_queries,
        n_keys=n_keys,
        trunked_attn_bias=trunked_bias_cpu,
        use_efficient_implementation=True,
    )

    k_idx_cpu, _, _ = build_k_trunk_indices(n_atom, n_queries=n_queries, n_keys=n_keys)
    k_idx_ttnn = ttnn.from_torch(k_idx_cpu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    local_mask_ttnn = build_local_mask_bias(
        n_atom, n_queries=n_queries, n_keys=n_keys, device=device, dtype=dtype, neg_inf=-1e9
    )

    q_ttnn = ttnn.from_torch(q_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    k_ttnn = ttnn.from_torch(k_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    v_ttnn = ttnn.from_torch(v_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    bias_ttnn = ttnn.from_torch(
        trunked_bias_cpu,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    out_tt = local_windowed_attention_ttnn(
        q_ttnn,
        k_ttnn,
        v_ttnn,
        bias_ttnn,
        n_atom=n_atom,
        n_queries=n_queries,
        n_keys=n_keys,
        scale=scale_arg,
        dtype=dtype,
        k_trunk_idx_ttnn=k_idx_ttnn,
        local_mask_bias_ttnn=local_mask_ttnn,
    )
    out_actual = ttnn.to_torch(out_tt).to(torch.float32)

    assert not torch.isnan(out_actual).any(), "NaN detected in local_windowed_attention_ttnn output!"
    assert not torch.isinf(out_actual).any(), "Inf detected in local_windowed_attention_ttnn output!"
    check_accuracy(out_ref, out_actual, dtype=dtype, name=f"local_attn_{scale_mode}_n{n_atom}")


# ---------------------------------------------------------------------------
# (e) fp32_cdist_ttnn + distance_bin_one_hot_ttnn (39 bins)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_token", [245, 644], ids=["N245", "N644"])
def test_fp32_cdist_and_distance_bin_one_hot(device, n_token):
    torch.manual_seed(505 + n_token)
    # Realistic 3D protein coordinates spanning ~0..60 Angstroms
    coords_cpu = torch.randn((n_token, 3), dtype=torch.float32) * 15.0

    # Upstream Mol-1 CPU reference (confidence.py:287-296).
    # Note: PyTorch's default torch.cdist uses the approximate ||a||^2+||b||^2-2a.b mm path for
    # N>25 (~2e-2 diagonal/cancellation error), whereas explicit difference (donot_use_mm_for_euclid_dist)
    # matches float64 to 1 ULP. Check fp32_cdist_ttnn against BOTH, and use exact distances for the
    # discontinuous one-hot bin edges so PyTorch's mm cancellation does not create false edge flips.
    dist_ref_default = torch.cdist(coords_cpu, coords_cpu)
    dist_ref_exact = torch.cdist(coords_cpu, coords_cpu, compute_mode="donot_use_mm_for_euclid_dist")
    lower_cpu, upper_cpu = build_distance_bins(3.25, 52.0, 1.25, 1e6, device=None)
    assert len(lower_cpu) == 39 and len(upper_cpu) == 39
    onehot_ref = one_hot(x=dist_ref_exact, lower_bins=lower_cpu, upper_bins=upper_cpu)

    # 1. Test fp32_cdist_ttnn
    coords_ttnn = ttnn.from_torch(coords_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    dist_ttnn = fp32_cdist_ttnn(coords_ttnn)
    dist_actual = ttnn.to_torch(dist_ttnn).to(torch.float32)

    assert not torch.isnan(dist_actual).any(), "NaN in fp32_cdist_ttnn output (check sqrt(0))!"
    diag_max = dist_actual.diagonal().abs().max().item()
    assert diag_max == 0.0, f"Expected exact 0.0 on cdist diagonal, got max={diag_max}"
    check_accuracy(dist_ref_default, dist_actual, dtype=ttnn.float32, name=f"fp32_cdist_vs_default_N{n_token}")
    check_accuracy(dist_ref_exact, dist_actual, dtype=ttnn.float32, name=f"fp32_cdist_vs_exact_N{n_token}")

    # 2. Test standalone distance_bin_one_hot_ttnn on exact CPU dist_ref (bit-exact match!)
    lower_ttnn, upper_ttnn = build_distance_bins(3.25, 52.0, 1.25, 1e6, device=device)
    dist_ref_ttnn = ttnn.from_torch(dist_ref_exact, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    onehot_exact_ttnn = distance_bin_one_hot_ttnn(dist_ref_ttnn, lower_ttnn, upper_ttnn)
    onehot_exact = ttnn.to_torch(onehot_exact_ttnn).to(torch.float32)
    assert torch.equal(onehot_ref, onehot_exact), "Standalone distance_bin_one_hot_ttnn mismatch vs upstream one_hot!"

    # 3. Test end-to-end cdist -> one_hot pipeline
    onehot_e2e_ttnn = distance_bin_one_hot_ttnn(dist_ttnn, lower_ttnn, upper_ttnn)
    onehot_e2e = ttnn.to_torch(onehot_e2e_ttnn).to(torch.float32)
    check_accuracy(onehot_ref, onehot_e2e, dtype=ttnn.float32, name=f"cdist_onehot_e2e_N{n_token}")


# ---------------------------------------------------------------------------
# (f) indexed_slot_linear_ttnn (zero-extra-FLOP pLDDT [50] & resolved [2])
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_token, n_atom, out_dim, head_name",
    [
        (245, 2507, 50, "plddt_2507"),
        (245, 2507, 2, "resolved_2507"),
        (644, 4513, 50, "plddt_4513"),
        (644, 4513, 2, "resolved_4513"),
    ],
    ids=["plddt_N2507_out50", "resolved_N2507_out2", "plddt_N4513_out50", "resolved_N4513_out2"],
)
def test_indexed_slot_linear(device, n_token, n_atom, out_dim, head_name):
    torch.manual_seed(606 + out_dim + n_atom)
    max_atoms_per_token = 24
    c_s = 384

    _, atom_to_tokatom_idx = _make_realistic_atom_token_maps(
        n_token, n_atom, max_atoms_per_token=max_atoms_per_token, seed=606
    )
    x_atom_cpu = torch.randn((n_atom, c_s), dtype=torch.float32)
    weight_cpu = torch.randn((max_atoms_per_token, c_s, out_dim), dtype=torch.float32) * (c_s**-0.5)

    # Upstream Mol-1 CPU reference (confidence.py:345-354)
    out_ref = torch.einsum("...nc,ncb->...nb", x_atom_cpu, weight_cpu[atom_to_tokatom_idx])

    slot_plan = build_slot_bucket_plan(
        atom_to_tokatom_idx,
        max_atoms_per_token=max_atoms_per_token,
        device=device,
    )
    # Verify exact FLOP preservation: sum of bucket counts equals n_atom (zero 24x waste)
    assert sum(cnt for _, _, cnt in slot_plan["slot_ranges"]) == n_atom

    slot_weights_ttnn = prepare_slot_weights(weight_cpu, device=device, dtype=ttnn.float32)
    x_atom_ttnn = ttnn.from_torch(x_atom_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    out_tt = indexed_slot_linear_ttnn(x_atom_ttnn, slot_weights_ttnn, slot_plan)
    out_actual = ttnn.to_torch(out_tt).to(torch.float32)

    check_accuracy(out_ref, out_actual, dtype=ttnn.float32, name=f"indexed_slot_linear_{head_name}")
