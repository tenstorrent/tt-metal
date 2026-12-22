# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""4-chip Blackhole QuietBox (1x4 FABRIC_1D_RING / 2x2 FABRIC_2D) trunk-sharded unit tests.

Validates lossless 4-chip row-sharded trunk execution against 1-chip replicated serial
execution (whole tensor + explicit shard-seam rows at boundaries 63/64, 127/128, 191/192):
  1. Mol1CCLHelper primitives (BF16/FP32 AllGather, ReduceScatter, distributed transpose)
  2. TTPairMixerBlock (c_z=448, c_s=384, FP32 residual streams, N=245 -> N_pad=256)
  3. TTPairformerBlock (c_z=320, c_s=384, FP32 residual streams, N=245 -> N_pad=256)
  4. TTMSAModule (2 blocks, N=245, N_msa=65 non-multiple-of-4, FP32 residual stream)
  5. TTTemplateEmbedder (4-way template DP for num_templates=4 & row-sharded for num_templates=2)
  6. TTPairformerStack (2 PairMixer + WidthAdapter 448->320 + 2 Pairformer + WidthAdapter 320->448)
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.mol1.modules.msa_template import TTMSAModule, TTTemplateEmbedder
from models.experimental.mol1.modules.pairformer import (
    TTPairformerBlock,
    TTPairformerStack,
    TTPairMixerBlock,
)
from models.experimental.mol1.parallel import (
    Mol1CCLHelper,
    close_mol1_mesh_device,
    open_mol1_mesh_device,
)
from models.experimental.mol1.tests.modules.conftest import (
    ensure_mol1_src_on_path,
    randomize_module_params,
)
from models.experimental.mol1.tests.utils import compute_quality_metrics

SHARD_PCC_MIN = 0.9999
SHARD_RMSE_MAX = 0.01  # <= 1%
SEAM_ROWS_N245 = [63, 64, 127, 128, 191, 192]


@pytest.fixture(scope="module")
def mesh_4chip_and_ccl():
    if int(ttnn.get_num_devices()) < 4:
        pytest.skip("Requires >= 4 devices for 4-chip trunk-sharded tests")
    mesh = open_mol1_mesh_device(enable_fabric=True)
    ccl = Mol1CCLHelper(mesh)
    try:
        yield mesh, ccl
    finally:
        ccl.clear_caches()
        close_mol1_mesh_device(mesh)


def _assert_sharded_vs_serial(
    serial: torch.Tensor,
    sharded: torch.Tensor,
    *,
    name: str,
    seam_rows: list[int] | None = None,
    pcc_min: float = SHARD_PCC_MIN,
    rmse_max: float = SHARD_RMSE_MAX,
) -> None:
    assert serial.shape == sharded.shape, f"{name}: shape mismatch {serial.shape} vs {sharded.shape}"
    assert not torch.isnan(sharded).any() and not torch.isinf(sharded).any(), f"{name}: NaN/Inf in sharded output"
    pcc, rmse, max_abs = compute_quality_metrics(serial, sharded)
    print(
        f"[{name}] whole: PCC={pcc:.6f} (bar>={pcc_min}) RMSE/std={rmse * 100:.4f}% (bar<={rmse_max * 100:.2f}%) max_abs={max_abs:.3e}",
        flush=True,
    )
    assert pcc >= pcc_min, f"{name}: whole PCC {pcc:.6f} < {pcc_min}"
    assert rmse <= rmse_max, f"{name}: whole RMSE/std {rmse:.6f} > {rmse_max}"

    if seam_rows is not None:
        s_pcc, s_rmse, s_max = compute_quality_metrics(serial[seam_rows], sharded[seam_rows])
        print(
            f"[{name}] seams{seam_rows}: PCC={s_pcc:.6f} RMSE/std={s_rmse * 100:.4f}% max_abs={s_max:.3e}",
            flush=True,
        )
        assert s_pcc >= pcc_min, f"{name}: seam PCC {s_pcc:.6f} < {pcc_min}"
        assert s_rmse <= rmse_max, f"{name}: seam RMSE/std {s_rmse:.6f} > {rmse_max}"


def _read_first_chip(t: ttnn.Tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def _make_synthetic_templates(n_tok: int, num_templates: int, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    asym_id = torch.zeros((n_tok,), dtype=torch.long)
    asym_id[n_tok // 2 :] = 1
    return {
        "asym_id": asym_id,
        "template_aatype": torch.randint(0, 32, (num_templates, n_tok), generator=gen, dtype=torch.long),
        "template_distogram": torch.randn((num_templates, n_tok, n_tok, 39), generator=gen) * 0.25,
        "template_pseudo_beta_mask": (torch.rand((num_templates, n_tok, n_tok), generator=gen) > 0.2).float(),
        "template_unit_vector": torch.randn((num_templates, n_tok, n_tok, 3), generator=gen) * 0.5,
        "template_backbone_frame_mask": (torch.rand((num_templates, n_tok, n_tok), generator=gen) > 0.2).float(),
    }


@pytest.mark.timeout(300)
def test_ccl_helper_primitives_4chip(mesh_4chip_and_ccl):
    """Verify every Mol1CCLHelper primitive (BF16/FP32 AG, RS, transpose, scatter/gather)."""
    mesh, ccl = mesh_4chip_and_ccl
    n_valid, n_pad, c_dim = 245, 256, 320
    gen = torch.Generator().manual_seed(401)
    x_cpu = torch.randn((n_pad, n_pad, c_dim), generator=gen, dtype=torch.bfloat16) * 0.5
    shard0 = ttnn.ShardTensorToMesh(mesh, dim=0)

    # 1. all_gather_dim0 (BF16)
    x_shard = ttnn.from_torch(x_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard0)
    x_ag, owns_ag = ccl.all_gather_dim0(x_shard)
    got_ag = _read_first_chip(x_ag)
    assert float((got_ag - x_cpu.float()).abs().max().item()) == 0.0
    if owns_ag:
        ttnn.deallocate(x_ag)

    # 2. all_gather_dim_last (TriMulOut layout [C, N_pad, N_pad/4] -> [C, N_pad, N_pad])
    b_local = ttnn.permute(x_shard, (2, 1, 0), pad_value=0.0)
    b_full, owns_bf = ccl.all_gather_dim_last(b_local)
    got_bf = _read_first_chip(b_full)
    ref_bf = x_cpu.float().permute(2, 1, 0)
    assert float((got_bf - ref_bf).abs().max().item()) == 0.0
    ttnn.deallocate(b_local)
    if owns_bf:
        ttnn.deallocate(b_full)

    # 3. transpose_row_to_col + transpose_col_to_row round-trip (TriAttEnd)
    x_col, is_col_major = ccl.transpose_row_to_col(x_shard)
    x_col_full, owns_cf = ccl.all_gather_dim0(x_col, col_major=is_col_major)
    got_t = _read_first_chip(x_col_full)
    ref_t = x_cpu.float().transpose(0, 1)
    assert float((got_t - ref_t).abs().max().item()) == 0.0
    if owns_cf:
        ttnn.deallocate(x_col_full)

    x_back = ccl.transpose_col_to_row(x_col, is_col_major=is_col_major)
    got_back = ttnn.to_torch(x_back, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
    assert float((got_back - x_cpu.float()).abs().max().item()) == 0.0
    ttnn.deallocate(x_col)
    ttnn.deallocate(x_back)
    ttnn.deallocate(x_shard)

    # 4. reduce_scatter_dim0 and reduce_scatter_dim1_3d (TriMulIn / Template / OPM)
    p_cpu = torch.randn((c_dim, n_pad, n_pad), generator=gen, dtype=torch.bfloat16) * 0.2
    p_dev = ttnn.from_torch(p_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
    p_rs, owns_rs = ccl.reduce_scatter_dim1_3d(p_dev)
    got_rs = ttnn.to_torch(p_rs, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=1)).float()
    pcc_rs, rmse_rs, _ = compute_quality_metrics(p_cpu.float() * 4.0, got_rs)
    assert pcc_rs >= 0.99999 and rmse_rs <= 0.005, f"RS dim1 failed: PCC={pcc_rs}, RMSE={rmse_rs}"
    ttnn.deallocate(p_dev)
    if owns_rs:
        ttnn.deallocate(p_rs)

    # 5. FP32 scatter_from_replicated + gather_to_replicated (N=245 -> N_pad=256 -> N=245)
    z_f32_cpu = torch.randn((n_valid, n_valid, 64), generator=gen, dtype=torch.float32) * 100.0
    z_f32_rep = ttnn.from_torch(z_f32_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
    z_f32_shard = ccl.scatter_from_replicated(z_f32_rep, n_pad)
    z_f32_back = ccl.gather_to_replicated(z_f32_shard, n_valid)
    got_f32 = _read_first_chip(z_f32_back)
    pcc_f32, rmse_f32, _ = compute_quality_metrics(z_f32_cpu, got_f32)
    assert pcc_f32 >= 0.999999 and rmse_f32 <= 1e-4, f"FP32 roundtrip failed: PCC={pcc_f32}, RMSE={rmse_f32}"
    for t in (z_f32_rep, z_f32_shard, z_f32_back):
        ttnn.deallocate(t)


@pytest.mark.timeout(300)
def test_sharded_pairmixer_block_4chip(mesh_4chip_and_ccl):
    """4-chip row-sharded TTPairMixerBlock (c_z=448, c_s=384, N=245) vs 1-chip serial + shard seams."""
    ensure_mol1_src_on_path()
    from mol.model.modules.pairformer import PairMixerBlock

    mesh, ccl = mesh_4chip_and_ccl
    n_valid, c_z, c_s, n_heads = 245, 448, 384, 16
    n_pad = ccl.pad_len(n_valid)

    ref_blk = PairMixerBlock(
        n_heads=n_heads, c_z=c_z, c_s=c_s, num_intermediate_factor=4, dropout=0.0, hidden_scale_up=True
    )
    randomize_module_params(ref_blk, seed=501)

    tt_blk = TTPairMixerBlock(
        n_heads=n_heads,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
        mesh_device=mesh,
        dtype=ttnn.bfloat16,
        single_dtype=ttnn.float32,
        high_precision=True,
    )
    tt_blk.load_torch_state_dict(ref_blk.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(502)
    s_cpu = torch.randn((n_valid, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_cpu = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5

    s_tt = ttnn.from_torch(s_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
    z_rep = ttnn.from_torch(z_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)

    # 1-chip replicated serial baseline
    s_ser_tt, z_ser_tt = tt_blk(s_tt, z_rep, n_valid=n_valid, ccl=None)
    s_ser = _read_first_chip(s_ser_tt)
    z_ser = _read_first_chip(z_ser_tt)
    ttnn.deallocate(s_ser_tt)
    ttnn.deallocate(z_ser_tt)

    # 4-chip row-sharded execution
    z_shard = ccl.scatter_from_replicated(z_rep, n_pad)
    s_sh_tt, z_sh_tt = tt_blk(s_tt, z_shard, n_valid=n_valid, ccl=ccl)
    z_sh_rep = ccl.gather_to_replicated(z_sh_tt, n_valid)
    s_sh = _read_first_chip(s_sh_tt)
    z_sh = _read_first_chip(z_sh_rep)

    for t in (s_tt, z_rep, z_shard, s_sh_tt, z_sh_tt, z_sh_rep):
        ttnn.deallocate(t)
    tt_blk.deallocate_weights()

    _assert_sharded_vs_serial(s_ser, s_sh, name="4chip_PairMixer_N245.s")
    _assert_sharded_vs_serial(z_ser, z_sh, name="4chip_PairMixer_N245.z", seam_rows=SEAM_ROWS_N245)


@pytest.mark.timeout(300)
def test_sharded_pairformer_block_4chip(mesh_4chip_and_ccl):
    """4-chip row-sharded TTPairformerBlock (c_z=320, c_s=384, N=245) vs 1-chip serial + shard seams."""
    ensure_mol1_src_on_path()
    from mol.model.modules.pairformer import PairformerBlock

    mesh, ccl = mesh_4chip_and_ccl
    n_valid, c_z, c_s, n_heads = 245, 320, 384, 16
    n_pad = ccl.pad_len(n_valid)

    ref_blk = PairformerBlock(
        n_heads=n_heads, c_z=c_z, c_s=c_s, num_intermediate_factor=4, dropout=0.0, hidden_scale_up=True
    )
    randomize_module_params(ref_blk, seed=511)

    tt_blk = TTPairformerBlock(
        n_heads=n_heads,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
        mesh_device=mesh,
        dtype=ttnn.bfloat16,
        single_dtype=ttnn.float32,
        high_precision=True,
    )
    tt_blk.load_torch_state_dict(ref_blk.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(512)
    s_cpu = torch.randn((n_valid, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_cpu = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5

    s_tt = ttnn.from_torch(s_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
    z_rep = ttnn.from_torch(z_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)

    # 1-chip replicated serial baseline
    s_ser_tt, z_ser_tt = tt_blk(s_tt, z_rep, n_valid=n_valid, ccl=None)
    s_ser = _read_first_chip(s_ser_tt)
    z_ser = _read_first_chip(z_ser_tt)
    ttnn.deallocate(s_ser_tt)
    ttnn.deallocate(z_ser_tt)

    # 4-chip row-sharded execution
    z_shard = ccl.scatter_from_replicated(z_rep, n_pad)
    s_sh_tt, z_sh_tt = tt_blk(s_tt, z_shard, n_valid=n_valid, ccl=ccl)
    z_sh_rep = ccl.gather_to_replicated(z_sh_tt, n_valid)
    s_sh = _read_first_chip(s_sh_tt)
    z_sh = _read_first_chip(z_sh_rep)

    for t in (s_tt, z_rep, z_shard, s_sh_tt, z_sh_tt, z_sh_rep):
        ttnn.deallocate(t)
    tt_blk.deallocate_weights()

    _assert_sharded_vs_serial(s_ser, s_sh, name="4chip_Pairformer_N245.s")
    _assert_sharded_vs_serial(z_ser, z_sh, name="4chip_Pairformer_N245.z", seam_rows=SEAM_ROWS_N245)


@pytest.mark.timeout(300)
def test_sharded_msa_module_4chip(mesh_4chip_and_ccl):
    """4-chip sharded TTMSAModule (2 blocks, N=245, N_msa=65 non-mult-of-4) vs 1-chip serial."""
    ensure_mol1_src_on_path()
    from mol.model.modules.pairformer import MSAModule

    mesh, ccl = mesh_4chip_and_ccl
    n_valid, n_msa, c_m, c_z, c_s_inputs = 245, 65, 192, 448, 449
    n_pad = ccl.pad_len(n_valid)

    ref_mod = MSAModule(
        n_blocks=2,
        c_m=c_m,
        c_z=c_z,
        c_s_inputs=c_s_inputs,
        msa_dropout=0.0,
        pair_dropout=0.0,
        msa_configs={},
        hidden_scale_up=True,
    )
    randomize_module_params(ref_mod, seed=521)

    tt_mod = TTMSAModule(
        n_blocks=2,
        c_m=c_m,
        c_z=c_z,
        c_s_inputs=c_s_inputs,
        hidden_scale_up=True,
        mesh_device=mesh,
        dtype=ttnn.bfloat16,
        high_precision=True,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(522)
    msa_dict = {
        "msa": torch.randint(0, 32, (n_msa, n_valid), generator=gen, dtype=torch.long),
        "has_deletion": (torch.rand((n_msa, n_valid), generator=gen) > 0.7).float(),
        "deletion_value": torch.rand((n_msa, n_valid), generator=gen) * 0.5,
    }
    s_in_cpu = torch.randn((n_valid, c_s_inputs), generator=gen, dtype=torch.float32) * 0.5
    z_cpu = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5

    s_in_tt = ttnn.from_torch(s_in_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
    z_rep = ttnn.from_torch(z_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)

    # 1-chip replicated serial baseline
    z_ser_tt = tt_mod(msa_dict, z_rep, s_in_tt, n_valid=n_valid, sample_msa=False, ccl=None)
    z_ser = _read_first_chip(z_ser_tt)
    ttnn.deallocate(z_ser_tt)

    # 4-chip sharded execution
    z_shard = ccl.scatter_from_replicated(z_rep, n_pad)
    z_sh_tt = tt_mod(msa_dict, z_shard, s_in_tt, n_valid=n_valid, sample_msa=False, ccl=ccl)
    z_sh_rep = ccl.gather_to_replicated(z_sh_tt, n_valid)
    z_sh = _read_first_chip(z_sh_rep)

    for t in (s_in_tt, z_rep, z_shard, z_sh_tt, z_sh_rep):
        ttnn.deallocate(t)
    tt_mod.deallocate_weights()

    _assert_sharded_vs_serial(z_ser, z_sh, name="4chip_MSAModule_2blk_N245_M65.z", seam_rows=SEAM_ROWS_N245)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("num_templates", [4, 2])
def test_sharded_template_embedder_4chip(mesh_4chip_and_ccl, num_templates: int):
    """4-chip DP (num_templates=4) and row-sharded (num_templates=2) TTTemplateEmbedder vs 1-chip serial."""
    ensure_mol1_src_on_path()
    from mol.model.modules.pairformer import TemplateEmbedder

    mesh, ccl = mesh_4chip_and_ccl
    n_valid, c_tmpl, c_z = 245, 64, 448
    n_pad = ccl.pad_len(n_valid)

    ref_mod = TemplateEmbedder(
        n_blocks=2, c=c_tmpl, c_z=c_z, num_intermediate_factor=2, dropout=0.0, hidden_scale_up=True
    )
    randomize_module_params(ref_mod, seed=531 + num_templates)

    tt_mod = TTTemplateEmbedder(
        n_blocks=2,
        c=c_tmpl,
        c_z=c_z,
        num_intermediate_factor=2,
        hidden_scale_up=True,
        mesh_device=mesh,
        dtype=ttnn.bfloat16,
        high_precision=True,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    feat = _make_synthetic_templates(n_valid, num_templates=num_templates, seed=532 + num_templates)
    gen = torch.Generator().manual_seed(533 + num_templates)
    z_cpu = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5
    z_rep = ttnn.from_torch(z_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)

    # 1-chip replicated serial baseline
    pre_ser = tt_mod.prepare_template_features(feat, ccl=None)
    u_ser_tt = tt_mod(feat, z_rep, precomputed_template_at=pre_ser, n_valid=n_valid, ccl=None)
    u_ser = _read_first_chip(u_ser_tt)
    ttnn.deallocate(u_ser_tt)
    TTTemplateEmbedder.release_template_features(pre_ser)

    # 4-chip parallel execution
    z_shard = ccl.scatter_from_replicated(z_rep, n_pad)
    pre_sh = tt_mod.prepare_template_features(feat, ccl=ccl)
    u_sh_tt = tt_mod(feat, z_shard, precomputed_template_at=pre_sh, n_valid=n_valid, ccl=ccl)
    u_sh_rep = ccl.gather_to_replicated(u_sh_tt, n_valid)
    u_sh = _read_first_chip(u_sh_rep)

    TTTemplateEmbedder.release_template_features(pre_sh)
    for t in (z_rep, z_shard, u_sh_tt, u_sh_rep):
        ttnn.deallocate(t)
    tt_mod.deallocate_weights()

    _assert_sharded_vs_serial(
        u_ser, u_sh, name=f"4chip_TemplateEmbedder_T{num_templates}_N245.u", seam_rows=SEAM_ROWS_N245
    )


@pytest.mark.timeout(300)
def test_sharded_pairformer_stack_4chip(mesh_4chip_and_ccl):
    """4-chip row-sharded TTPairformerStack (2 PairMixer + Adapter + 2 Pairformer + Adapter) vs 1-chip serial."""
    ensure_mol1_src_on_path()
    from mol.model.modules.pairformer import PairformerStack

    mesh, ccl = mesh_4chip_and_ccl
    n_valid, c_z, c_z_pm, c_z_pf, c_s = 245, 448, 448, 320, 384
    n_pad = ccl.pad_len(n_valid)

    ref_stack = PairformerStack(
        n_blocks=4,
        n_heads=16,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        dropout=0.0,
        hidden_scale_up=True,
        n_pairmixer_blocks=2,
        c_z_pairmixer=c_z_pm,
        c_z_pairformer=c_z_pf,
    )
    randomize_module_params(ref_stack, seed=541)

    tt_stack = TTPairformerStack(
        n_blocks=4,
        n_heads=16,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
        n_pairmixer_blocks=2,
        c_z_pairmixer=c_z_pm,
        c_z_pairformer=c_z_pf,
        mesh_device=mesh,
        dtype=ttnn.bfloat16,
        single_dtype=ttnn.float32,
        high_precision=True,
    )
    tt_stack.load_torch_state_dict(ref_stack.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(542)
    s_cpu = torch.randn((n_valid, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_cpu = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5

    s_tt = ttnn.from_torch(s_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
    z_rep = ttnn.from_torch(z_cpu, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)

    # 1-chip replicated serial baseline
    s_ser_tt, z_ser_tt = tt_stack(s_tt, z_rep, n_valid=n_valid, ccl=None)
    s_ser = _read_first_chip(s_ser_tt)
    z_ser = _read_first_chip(z_ser_tt)
    ttnn.deallocate(s_ser_tt)
    ttnn.deallocate(z_ser_tt)

    # 4-chip row-sharded execution
    z_shard = ccl.scatter_from_replicated(z_rep, n_pad)
    s_sh_tt, z_sh_tt = tt_stack(s_tt, z_shard, n_valid=n_valid, ccl=ccl)
    z_sh_rep = ccl.gather_to_replicated(z_sh_tt, n_valid)
    s_sh = _read_first_chip(s_sh_tt)
    z_sh = _read_first_chip(z_sh_rep)

    for t in (s_tt, z_rep, z_shard, s_sh_tt, z_sh_tt, z_sh_rep):
        ttnn.deallocate(t)
    tt_stack.deallocate_weights()

    _assert_sharded_vs_serial(s_ser, s_sh, name="4chip_PairformerStack_4blk_N245.s")
    _assert_sharded_vs_serial(z_ser, z_sh, name="4chip_PairformerStack_4blk_N245.z", seam_rows=SEAM_ROWS_N245)
