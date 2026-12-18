# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2b unit tests for MolLayerNorm, OuterProductMeanOp, and MSAPairWeightedAveragingOp."""

from __future__ import annotations

import sys
import types

import pytest
import torch

import ttnn

from models.experimental.mol1.ops.msa import MSAPairWeightedAveragingOp, OuterProductMeanOp
from models.experimental.mol1.ops.normalization import MolLayerNorm
from models.experimental.mol1.tests.utils import check_accuracy, ensure_mol1_src_on_path


def _install_optional_mol1_import_stubs() -> None:
    """Stub optional third-party imports unused by LayerNorm/OPM/MSAPWA if absent from the TTNN venv."""
    try:
        import optree  # noqa: F401
    except ModuleNotFoundError:
        sys.modules.setdefault("optree", types.ModuleType("optree"))

    try:
        import rdkit  # noqa: F401
    except ModuleNotFoundError:
        rdkit_mod = types.ModuleType("rdkit")
        chem_mod = types.ModuleType("rdkit.Chem")

        class _DummyPeriodicTable:
            def GetElementSymbol(self, atomic_num: int) -> str:
                return f"E{atomic_num}"

        chem_mod.GetPeriodicTable = lambda: _DummyPeriodicTable()
        rdkit_mod.Chem = chem_mod
        sys.modules.setdefault("rdkit", rdkit_mod)
        sys.modules.setdefault("rdkit.Chem", chem_mod)


ensure_mol1_src_on_path()
_install_optional_mol1_import_stubs()

from mol.model.modules.pairformer import MSAPairWeightedAveraging  # noqa: E402
from mol.model.triangular.layers import OpenFoldLayerNorm, OuterProductMean  # noqa: E402


def _randomize_layernorm_params(ln: torch.nn.Module, gen: torch.Generator) -> None:
    with torch.no_grad():
        if getattr(ln, "weight", None) is not None:
            ln.weight.copy_(1.0 + 0.2 * torch.randn(ln.weight.shape, generator=gen, dtype=torch.float32))
        if getattr(ln, "bias", None) is not None:
            ln.bias.copy_(0.1 * torch.randn(ln.bias.shape, generator=gen, dtype=torch.float32))


def _randomize_linear_params(linear: torch.nn.Linear, gen: torch.Generator, scale: float = 0.05) -> None:
    with torch.no_grad():
        linear.weight.copy_(scale * torch.randn(linear.weight.shape, generator=gen, dtype=torch.float32))
        if linear.bias is not None:
            linear.bias.copy_(0.05 * torch.randn(linear.bias.shape, generator=gen, dtype=torch.float32))


# ---------------------------------------------------------------------------
# 1. MolLayerNorm tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,create_scale,create_offset,dtype",
    [
        # AtomTransformer W=16 (BF16 & FP32, create_offset=False & True, non-32-aligned rows)
        ((245, 16), True, False, ttnn.bfloat16),
        ((245, 16), True, True, ttnn.bfloat16),
        ((644, 16), True, False, ttnn.float32),
        ((245, 16), True, True, ttnn.float32),
        # DiffusionConditioning.layernorm_s W=833 (FP32 create_offset=False & BF16)
        ((245, 833), True, False, ttnn.float32),
        ((644, 833), True, False, ttnn.float32),
        ((245, 833), True, False, ttnn.bfloat16),
        ((245, 833), True, True, ttnn.bfloat16),
        # Standard Mol-1 widths (384, 448, 768) including AdaptiveLayerNorm (no affine)
        ((245, 384), True, True, ttnn.bfloat16),
        ((2, 644, 448), True, True, ttnn.bfloat16),
        ((245, 768), False, False, ttnn.bfloat16),
        ((644, 768), False, False, ttnn.float32),
    ],
    ids=[
        "W16_N245_no_offset_bf16",
        "W16_N245_affine_bf16",
        "W16_N644_no_offset_fp32",
        "W16_N245_affine_fp32",
        "W833_N245_no_offset_fp32",
        "W833_N644_no_offset_fp32",
        "W833_N245_no_offset_bf16",
        "W833_N245_affine_bf16",
        "W384_N245_affine_bf16",
        "W448_B2_N644_affine_bf16",
        "W768_N245_no_affine_bf16",
        "W768_N644_no_affine_fp32",
    ],
)
def test_mol_layernorm(device, shape, create_scale, create_offset, dtype):
    gen = torch.Generator().manual_seed(1001 + shape[-1] + (1 if dtype == ttnn.float32 else 0))
    width = shape[-1]

    ref_ln = OpenFoldLayerNorm(width, create_scale=create_scale, create_offset=create_offset, eps=1e-5).eval()
    _randomize_layernorm_params(ref_ln, gen)

    # Include a non-zero mean shift so mean subtraction and Welford accuracy are exercised.
    x_cpu = torch.randn(shape, generator=gen, dtype=torch.float32) + 0.5
    with torch.no_grad():
        ref_out = ref_ln(x_cpu)

    tt_ln = MolLayerNorm.from_torch_module(ref_ln, device, dtype=dtype)
    x_tt = ttnn.from_torch(x_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    out_tt = tt_ln(x_tt)
    out_cpu = ttnn.to_torch(out_tt)

    assert tuple(out_cpu.shape) == tuple(ref_out.shape)
    check_accuracy(
        ref_out,
        out_cpu,
        dtype=dtype,
        name=f"MolLayerNorm(shape={shape}, scale={create_scale}, offset={create_offset})",
    )


# ---------------------------------------------------------------------------
# 2. OuterProductMeanOp tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_msa,n_res,row_chunk_size,msa_chunk_size,use_mask",
    [
        (128, 245, 64, 512, False),
        (133, 245, 64, 512, False),
        (133, 245, 64, 64, False),
        (64, 644, 64, 512, False),
        (133, 245, 64, 512, True),
    ],
    ids=[
        "N245_Nmsa128_bf16",
        "N245_Nmsa133_non32_bf16",
        "N245_Nmsa133_msa_chunk64_bf16",
        "N644_Nmsa64_row_chunked_bf16",
        "N245_Nmsa133_masked_bf16",
    ],
)
def test_outer_product_mean(device, n_msa, n_res, row_chunk_size, msa_chunk_size, use_mask):
    c_m, c_z, c_hidden = 192, 448, 32
    dtype = ttnn.bfloat16
    gen = torch.Generator().manual_seed(2026 + n_msa + n_res + (100 if use_mask else 0))

    ref_opm = OuterProductMean(c_m=c_m, c_z=c_z, c_hidden=c_hidden, eps=1e-3).eval()
    _randomize_layernorm_params(ref_opm.layer_norm, gen)
    # Upstream OuterProductMean initializes linear_out with init="final" (zeros);
    # randomize so outputs are non-zero and accuracy checks are meaningful.
    _randomize_linear_params(ref_opm.linear_out, gen, scale=0.05)

    m_cpu = torch.randn((n_msa, n_res, c_m), generator=gen, dtype=torch.float32) * 0.5
    mask_cpu = None
    if use_mask:
        # Non-trivial mask with missing MSA sequences and residue gaps (kept >0 valid entries per pair).
        row_keep = (torch.rand((n_msa, 1), generator=gen) > 0.25).float()
        col_keep = (torch.rand((1, n_res), generator=gen) > 0.10).float()
        entry_keep = (torch.rand((n_msa, n_res), generator=gen) > 0.15).float()
        mask_cpu = row_keep * col_keep * entry_keep
        # Ensure at least a few valid sequences across all tokens so norm is non-trivial.
        mask_cpu[:4, :] = 1.0

    with torch.no_grad():
        ref_out = ref_opm(m_cpu, mask=mask_cpu)

    tt_opm = OuterProductMeanOp.from_torch_module(
        ref_opm,
        device,
        dtype=dtype,
        row_chunk_size=row_chunk_size,
        msa_chunk_size=msa_chunk_size,
    )
    m_tt = ttnn.from_torch(m_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    mask_tt = (
        ttnn.from_torch(mask_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        if mask_cpu is not None
        else None
    )

    out_tt = tt_opm(m_tt, mask=mask_tt)
    out_cpu = ttnn.to_torch(out_tt)

    assert tuple(out_cpu.shape) == tuple(ref_out.shape)
    check_accuracy(
        ref_out,
        out_cpu,
        dtype=dtype,
        name=(
            f"OuterProductMeanOp(N_msa={n_msa}, N={n_res}, row_chunk={row_chunk_size}, "
            f"msa_chunk={msa_chunk_size}, mask={use_mask})"
        ),
    )


# ---------------------------------------------------------------------------
# 3. MSAPairWeightedAveragingOp tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_msa,n_res,msa_chunk_size",
    [
        (128, 245, 128),
        (133, 245, 64),
        (64, 644, 32),
    ],
    ids=[
        "N245_Nmsa128_bf16",
        "N245_Nmsa133_chunk64_non32_bf16",
        "N644_Nmsa64_chunk32_bf16",
    ],
)
def test_msa_pair_weighted_averaging(device, n_msa, n_res, msa_chunk_size):
    c_m, c, c_z, n_heads = 192, 8, 448, 8
    dtype = ttnn.bfloat16
    gen = torch.Generator().manual_seed(3036 + n_msa + n_res)

    ref_msapwa = MSAPairWeightedAveraging(c_m=c_m, c=c, c_z=c_z, n_heads=n_heads).eval()
    _randomize_layernorm_params(ref_msapwa.layernorm_m, gen)
    _randomize_layernorm_params(ref_msapwa.layernorm_z, gen)
    # Upstream MSAPairWeightedAveraging initializes linear_no_bias_mg and linear_no_bias_out
    # with initializer="zeros"; randomize both so gate and output projections are non-trivial.
    _randomize_linear_params(ref_msapwa.linear_no_bias_mg, gen, scale=0.1)
    _randomize_linear_params(ref_msapwa.linear_no_bias_out, gen, scale=0.1)

    m_cpu = torch.randn((n_msa, n_res, c_m), generator=gen, dtype=torch.float32) * 0.5
    z_cpu = torch.randn((n_res, n_res, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_out = ref_msapwa(m_cpu, z_cpu)

    tt_msapwa = MSAPairWeightedAveragingOp.from_torch_module(
        ref_msapwa,
        device,
        dtype=dtype,
        msa_chunk_size=msa_chunk_size,
    )
    m_tt = ttnn.from_torch(m_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    z_tt = ttnn.from_torch(z_cpu, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    out_tt = tt_msapwa(m_tt, z_tt)
    out_cpu = ttnn.to_torch(out_tt)

    assert tuple(out_cpu.shape) == tuple(ref_out.shape)
    check_accuracy(
        ref_out,
        out_cpu,
        dtype=dtype,
        name=f"MSAPairWeightedAveragingOp(N_msa={n_msa}, N={n_res}, msa_chunk={msa_chunk_size})",
    )
