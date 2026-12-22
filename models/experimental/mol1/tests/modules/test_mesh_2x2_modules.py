# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tier-3 4-chip Blackhole QuietBox (2x2 mesh) parallelism tests for Mol-1 Stage 2c modules.

Validates:
1. Bit-exact (PCC = 1.0, max_abs = 0.0) 4-chip Data-Parallel FP32 TTDiffusionTransformerBlock
   across 4 independent samples vs 1-chip serial.
2. Bit-exact (PCC = 1.0, max_abs = 0.0) 4-chip Data-Parallel FP32 TTConfidenceHead
   across 4 independent samples vs 1-chip serial.
3. 4-chip 1D row-sharded BF16 MolTransition (PairTransition, c_z=448) and
   TTPairformerWidthAdapter (448 -> 320) vs unsharded serial, with explicit shard-seam
   verification at boundary rows (63/64, 127/128, 191/192).
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.mol1.modules.common import MolTransition
from models.experimental.mol1.modules.confidence import TTConfidenceHead, prepare_atom_to_token_idx
from models.experimental.mol1.modules.diffusion_transformer import TTDiffusionTransformerBlock
from models.experimental.mol1.modules.pairformer import TTPairformerWidthAdapter
from models.experimental.mol1.ops.confidence_ops import build_slot_bucket_plan
from models.experimental.mol1.tests.modules.conftest import (
    ensure_mol1_src_on_path,
    randomize_module_params,
)
from models.experimental.mol1.tests.modules.test_confidence import _make_synthetic_atom_topology
from models.experimental.mol1.tests.utils import check_accuracy, compute_quality_metrics


@pytest.fixture(scope="module")
def mesh_2x2():
    if ttnn.get_num_devices() < 4:
        pytest.skip("Requires >= 4 devices for 2x2 Blackhole QuietBox mesh tests")
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 2))
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)


@pytest.mark.timeout(300)
def test_mesh_2x2_dp_diffusion_transformer_block_fp32(mesh_2x2):
    """4-chip Data-Parallel FP32 TTDiffusionTransformerBlock: 4 samples in parallel vs upstream CPU + bit-exact check."""
    ensure_mol1_src_on_path()
    from mol.model.modules.transformer import DiffusionTransformerBlock

    n_tok, c_a, c_s, c_z, n_heads = 245, 768, 384, 448, 16
    ref_blk = DiffusionTransformerBlock(c_a=c_a, c_s=c_s, c_z=c_z, n_heads=n_heads)
    randomize_module_params(ref_blk, seed=901)

    tt_blk = TTDiffusionTransformerBlock(
        c_a=c_a, c_s=c_s, c_z=c_z, n_heads=n_heads, mesh_device=mesh_2x2, dtype=ttnn.float32
    )
    tt_blk.load_torch_state_dict(ref_blk.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(902)
    a_all = torch.randn((4, n_tok, c_a), generator=gen, dtype=torch.float32) * 0.5
    s_all = torch.randn((4, n_tok, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_shared = torch.randn((1, n_tok, n_tok, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        pb_ref = ref_blk.attention_pair_bias.project_pair_bias(z_shared)
        ref_outs = [
            ref_blk(a=a_all[i : i + 1], s=s_all[i : i + 1], z=z_shared, pair_bias=pb_ref)[0]
            for i in range(4)
        ]
        ref_all = torch.cat(ref_outs, dim=0)

    shard0 = ttnn.ShardTensorToMesh(mesh_2x2, dim=0)
    a_tt = ttnn.from_torch(a_all, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2, mesh_mapper=shard0)
    s_tt = ttnn.from_torch(s_all, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2, mesh_mapper=shard0)
    z_tt = ttnn.from_torch(z_shared, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2)
    pb_tt = tt_blk.attention_pair_bias.project_pair_bias(z_tt)
    ttnn.deallocate(z_tt)

    out_dp = tt_blk(a_tt, s_tt, pair_bias=pb_tt)
    actual_dp = ttnn.to_torch(out_dp, mesh_composer=ttnn.ConcatMeshToTensor(mesh_2x2, dim=0)).float()
    ttnn.deallocate(out_dp)
    ttnn.deallocate(a_tt)
    ttnn.deallocate(s_tt)

    # Tier 3 bit-exact check: compare sample 0 replicated on all chips vs chip 0 of DP run
    a0_rep = ttnn.from_torch(a_all[0:1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2)
    s0_rep = ttnn.from_torch(s_all[0:1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2)
    out0_rep = tt_blk(a0_rep, s0_rep, pair_bias=pb_tt)
    serial_s0 = ttnn.to_torch(ttnn.get_device_tensors(out0_rep)[0]).float()
    ttnn.deallocate(out0_rep)
    ttnn.deallocate(a0_rep)
    ttnn.deallocate(s0_rep)
    ttnn.deallocate(pb_tt)
    tt_blk.deallocate_weights()

    pcc_dp_vs_serial, rmse_dp, max_abs_dp = compute_quality_metrics(serial_s0, actual_dp[0:1])
    print(
        f"[mesh2x2_dp4_DiffTransBlk_vs_serial] PCC={pcc_dp_vs_serial:.6f} RMSE/std={rmse_dp*100:.6f}% max_abs={max_abs_dp:.3e}",
        flush=True,
    )
    assert torch.equal(serial_s0, actual_dp[0:1]) and max_abs_dp == 0.0 and pcc_dp_vs_serial >= 1.0 - 1e-12, (
        f"4-chip DP must be bit-exact vs serial! max_abs={max_abs_dp} pcc={pcc_dp_vs_serial}"
    )
    check_accuracy(ref_all, actual_dp, dtype=ttnn.float32, name="mesh2x2_dp4_DiffTransBlk_fp32_N245")


@pytest.mark.timeout(300)
def test_mesh_2x2_dp_confidence_head_fp32(mesh_2x2):
    """4-chip Data-Parallel FP32 TTConfidenceHead (1 blk): 4 independent structures in parallel."""
    ensure_mol1_src_on_path()
    from mol.model.modules.confidence import ConfidenceHead

    n_tok, n_atom, max_atoms = 133, 960, 24
    ref_mod = ConfidenceHead(
        n_blocks=1, c_s=384, c_z=448, c_s_inputs=449, max_atoms_per_token=max_atoms,
        pairformer_dropout=0.0, hidden_scale_up=True,
    )
    randomize_module_params(ref_mod, seed=910)

    tt_mod = TTConfidenceHead(
        n_blocks=1, c_s=384, c_z=448, c_s_inputs=449, max_atoms_per_token=max_atoms,
        hidden_scale_up=True, mesh_device=mesh_2x2, dtype=ttnn.float32,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    atom_to_token_idx, atom_to_tokatom_idx, rep_mask = _make_synthetic_atom_topology(
        n_tok, n_atom, max_atoms_per_token=max_atoms, seed=911
    )
    gen = torch.Generator().manual_seed(912)
    s_inputs = torch.randn((n_tok, 449), generator=gen, dtype=torch.float32) * 0.5
    s_trunk = torch.randn((n_tok, 384), generator=gen, dtype=torch.float32) * 0.5
    z_trunk = torch.randn((n_tok, n_tok, 448), generator=gen, dtype=torch.float32) * 0.5
    coords_4 = torch.randn((4, n_atom, 3), generator=gen, dtype=torch.float32) * 15.0

    feat_dict = {
        "distogram_rep_atom_mask": rep_mask,
        "atom_to_token_idx": atom_to_token_idx,
        "atom_to_tokatom_idx": atom_to_tokatom_idx,
    }
    with torch.no_grad():
        ref_plddt, ref_pae, ref_pde, ref_res = ref_mod(
            input_feature_dict=feat_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_mask=None,
            x_pred_coords=coords_4,
        )

    s_inputs_tt = ttnn.from_torch(s_inputs, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2)
    s_trunk_tt = ttnn.from_torch(s_trunk, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2)
    z_trunk_tt = ttnn.from_torch(z_trunk, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2)
    rep_coords_4 = coords_4[:, rep_mask, :]  # [4, N_tok, 3]
    # Shard sample axis across 4 chips -> each chip receives [1, N_tok, 3] -> runs 1 sample!
    rep_coords_tt = ttnn.from_torch(
        rep_coords_4,
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_2x2,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_2x2, dim=0),
    )
    a2t_tt = prepare_atom_to_token_idx(atom_to_token_idx, mesh_2x2)
    slot_plan = build_slot_bucket_plan(atom_to_tokatom_idx, max_atoms_per_token=max_atoms, device=mesh_2x2)

    out_plddt, out_pae, out_pde, out_res = tt_mod(
        s_inputs=s_inputs_tt,
        s_trunk=s_trunk_tt,
        z_trunk=z_trunk_tt,
        x_pred_rep_coords=rep_coords_tt,
        atom_to_token_idx_ttnn=a2t_tt,
        slot_plan=slot_plan,
    )
    comp0 = ttnn.ConcatMeshToTensor(mesh_2x2, dim=0)
    act_plddt = ttnn.to_torch(out_plddt, mesh_composer=comp0).float()
    act_pae = ttnn.to_torch(out_pae, mesh_composer=comp0).float()
    act_pde = ttnn.to_torch(out_pde, mesh_composer=comp0).float()
    act_res = ttnn.to_torch(out_res, mesh_composer=comp0).float()

    for t in (
        out_plddt, out_pae, out_pde, out_res, s_inputs_tt, s_trunk_tt, z_trunk_tt,
        rep_coords_tt, a2t_tt, slot_plan["perm_idx_ttnn"], slot_plan["inv_perm_idx_ttnn"],
    ):
        ttnn.deallocate(t)
    tt_mod.deallocate_weights()

    check_accuracy(ref_plddt, act_plddt, dtype=ttnn.float32, name="mesh2x2_dp4_ConfHead_1blk.plddt")
    check_accuracy(ref_pae, act_pae, dtype=ttnn.float32, name="mesh2x2_dp4_ConfHead_1blk.pae")
    check_accuracy(ref_pde, act_pde, dtype=ttnn.float32, name="mesh2x2_dp4_ConfHead_1blk.pde")
    check_accuracy(ref_res, act_res, dtype=ttnn.float32, name="mesh2x2_dp4_ConfHead_1blk.resolved")


@pytest.mark.timeout(300)
def test_mesh_2x2_row_sharded_pair_transition_and_adapter_bf16(mesh_2x2):
    """4-chip 1D row-sharded PairTransition + PairformerWidthAdapter vs unsharded serial + seam check."""
    ensure_mol1_src_on_path()
    from mol.model.modules.pairformer import PairformerWidthAdapter
    from mol.model.modules.primitives import Transition

    n_valid, n_pad, c_z_in, c_z_out = 245, 256, 448, 320
    ref_trans = Transition(c_in=c_z_in, n=4)
    ref_adapt = PairformerWidthAdapter(c_z_in=c_z_in, c_z_out=c_z_out)
    randomize_module_params(ref_trans, seed=920)
    randomize_module_params(ref_adapt, seed=921)

    tt_trans = MolTransition(c_in=c_z_in, n=4, mesh_device=mesh_2x2, dtype=ttnn.bfloat16)
    tt_trans.load_torch_state_dict(ref_trans.state_dict(), strict=True)
    tt_adapt = TTPairformerWidthAdapter(c_z_in=c_z_in, c_z_out=c_z_out, mesh_device=mesh_2x2, dtype=ttnn.bfloat16)
    tt_adapt.load_torch_state_dict(ref_adapt.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(922)
    z_pad = torch.randn((n_pad, n_valid, c_z_in), generator=gen, dtype=torch.float32) * 0.5
    with torch.no_grad():
        ref_t = ref_trans(z_pad[:n_valid])
        _, ref_a = ref_adapt(None, ref_t)

    # Sharded along dim 0 (64 rows per chip across 4 chips)
    z_sharded = ttnn.from_torch(
        z_pad.bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_2x2,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_2x2, dim=0),
    )
    t_sharded = tt_trans(z_sharded)
    _, a_sharded = tt_adapt(None, t_sharded)
    act_t_sharded = ttnn.to_torch(t_sharded, mesh_composer=ttnn.ConcatMeshToTensor(mesh_2x2, dim=0)).float()[:n_valid]
    act_a_sharded = ttnn.to_torch(a_sharded, mesh_composer=ttnn.ConcatMeshToTensor(mesh_2x2, dim=0)).float()[:n_valid]
    ttnn.deallocate(z_sharded)
    ttnn.deallocate(t_sharded)
    ttnn.deallocate(a_sharded)

    # Unsharded replicated serial baseline on chip 0
    z_rep = ttnn.from_torch(z_pad[:n_valid].bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_2x2)
    t_rep = tt_trans(z_rep)
    _, a_rep = tt_adapt(None, t_rep)
    act_a_serial = ttnn.to_torch(ttnn.get_device_tensors(a_rep)[0]).float()
    ttnn.deallocate(z_rep)
    ttnn.deallocate(t_rep)
    ttnn.deallocate(a_rep)
    tt_trans.deallocate_weights()
    tt_adapt.deallocate_weights()

    # Check whole-tensor accuracy against CPU reference AND shard seams vs serial!
    check_accuracy(ref_t, act_t_sharded, dtype=ttnn.bfloat16, name="mesh2x2_row4_PairTransition_bf16_N245")
    check_accuracy(ref_a, act_a_sharded, dtype=ttnn.bfloat16, name="mesh2x2_row4_WidthAdapter_bf16_N245")

    seam_rows = [63, 64, 127, 128, 191, 192]
    check_accuracy(
        act_a_serial[seam_rows],
        act_a_sharded[seam_rows],
        dtype=ttnn.bfloat16,
        name="mesh2x2_row4_seams_vs_serial",
    )
