# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2c unit tests for Mol-1 TTConfidenceHead (AF3 Algorithm 31, FP32)."""

from __future__ import annotations

import time

import pytest
import torch

import ttnn
from models.experimental.mol1.modules.confidence import TTConfidenceHead, prepare_atom_to_token_idx
from models.experimental.mol1.ops.confidence_ops import build_slot_bucket_plan
from models.experimental.mol1.tests.modules.conftest import (
    ensure_mol1_src_on_path,
    from_ttnn,
    randomize_module_params,
    to_ttnn,
)
from models.experimental.mol1.tests.utils import check_accuracy


def _make_synthetic_atom_topology(n_token: int, n_atom: int, max_atoms_per_token: int = 24, seed: int = 42):
    """Build realistic atom->token, intra-token slot, and representative-atom masks."""
    gen = torch.Generator().manual_seed(seed)
    # Assign at least 1 atom per token so every token has a representative atom
    base = torch.arange(n_token, dtype=torch.int64)
    extra = torch.randint(0, n_token, (n_atom - n_token,), generator=gen, dtype=torch.int64)
    atom_to_token_idx = torch.sort(torch.cat([base, extra], dim=0)).values

    # Clamp counts per token to max_atoms_per_token and build slot indices 0..count-1
    atom_to_tokatom_idx = torch.zeros(n_atom, dtype=torch.int64)
    rep_mask = torch.zeros(n_atom, dtype=torch.bool)
    counts = torch.zeros(n_token, dtype=torch.int64)
    for idx in range(n_atom):
        tok = int(atom_to_token_idx[idx].item())
        c = int(counts[tok].item())
        if c >= max_atoms_per_token:
            # Reassign overflow atom to a token with spare capacity
            spare = int(torch.argmin(counts).item())
            atom_to_token_idx[idx] = spare
            tok = spare
            c = int(counts[tok].item())
        atom_to_tokatom_idx[idx] = c
        if c == 0:
            rep_mask[idx] = True
        counts[tok] = c + 1

    assert int(rep_mask.sum().item()) == n_token
    return atom_to_token_idx, atom_to_tokatom_idx, rep_mask


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "n_blocks,n_token,n_atom,n_sample",
    [
        pytest.param(1, 245, 2507, 1, id="N245_1blk_S1_strict"),
        pytest.param(4, 245, 2507, 1, id="N245_4blk_S1_full"),
    ],
)
def test_confidence_head_fp32(mesh_1x1, n_blocks, n_token, n_atom, n_sample):
    ensure_mol1_src_on_path()
    from mol.model.modules.confidence import ConfidenceHead

    c_s, c_z, c_s_inputs, max_atoms = 384, 448, 449, 24
    ref_mod = ConfidenceHead(
        n_blocks=n_blocks,
        c_s=c_s,
        c_z=c_z,
        c_s_inputs=c_s_inputs,
        max_atoms_per_token=max_atoms,
        pairformer_dropout=0.0,
        hidden_scale_up=True,
    )
    randomize_module_params(ref_mod, seed=600 + n_blocks)

    tt_mod = TTConfidenceHead(
        n_blocks=n_blocks,
        c_s=c_s,
        c_z=c_z,
        c_s_inputs=c_s_inputs,
        max_atoms_per_token=max_atoms,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.float32,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    atom_to_token_idx, atom_to_tokatom_idx, rep_mask = _make_synthetic_atom_topology(
        n_token, n_atom, max_atoms_per_token=max_atoms, seed=610 + n_blocks
    )
    gen = torch.Generator().manual_seed(620 + n_blocks)
    s_inputs = torch.randn((n_token, c_s_inputs), generator=gen, dtype=torch.float32) * 0.5
    s_trunk = torch.randn((n_token, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_trunk = torch.randn((n_token, n_token, c_z), generator=gen, dtype=torch.float32) * 0.5
    x_pred_coords = torch.randn((n_sample, n_atom, 3), generator=gen, dtype=torch.float32) * 15.0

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
            x_pred_coords=x_pred_coords,
        )

    s_inputs_tt = to_ttnn(s_inputs, mesh_1x1, ttnn.float32)
    s_trunk_tt = to_ttnn(s_trunk, mesh_1x1, ttnn.float32)
    z_trunk_tt = to_ttnn(z_trunk, mesh_1x1, ttnn.float32)
    rep_coords = x_pred_coords[:, rep_mask, :]  # [S, N_token, 3]
    rep_coords_tt = to_ttnn(rep_coords, mesh_1x1, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
    atom_to_token_tt = prepare_atom_to_token_idx(atom_to_token_idx, mesh_1x1)
    slot_plan = build_slot_bucket_plan(atom_to_tokatom_idx, max_atoms_per_token=max_atoms, device=mesh_1x1)

    # Warmup / accuracy run
    out_plddt, out_pae, out_pde, out_res = tt_mod(
        s_inputs=s_inputs_tt,
        s_trunk=s_trunk_tt,
        z_trunk=z_trunk_tt,
        x_pred_rep_coords=rep_coords_tt,
        atom_to_token_idx_ttnn=atom_to_token_tt,
        slot_plan=slot_plan,
    )
    ttnn.synchronize_device(mesh_1x1)

    act_plddt = from_ttnn(out_plddt)
    act_pae = from_ttnn(out_pae)
    act_pde = from_ttnn(out_pde)
    act_res = from_ttnn(out_res)
    for t in (out_plddt, out_pae, out_pde, out_res):
        ttnn.deallocate(t)

    # Timed warm run
    t0 = time.perf_counter()
    o2 = tt_mod(
        s_inputs=s_inputs_tt,
        s_trunk=s_trunk_tt,
        z_trunk=z_trunk_tt,
        x_pred_rep_coords=rep_coords_tt,
        atom_to_token_idx_ttnn=atom_to_token_tt,
        slot_plan=slot_plan,
    )
    ttnn.synchronize_device(mesh_1x1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TIMING] TTConfidenceHead(n_blocks={n_blocks}, N={n_token}, N_atom={n_atom}, S={n_sample}, FP32): {elapsed_ms:.2f} ms", flush=True)
    for t in o2:
        ttnn.deallocate(t)

    for t in (s_inputs_tt, s_trunk_tt, z_trunk_tt, rep_coords_tt, atom_to_token_tt, slot_plan["perm_idx_ttnn"], slot_plan["inv_perm_idx_ttnn"]):
        ttnn.deallocate(t)
    tt_mod.deallocate_weights()

    # Single-block uses strict FP32 bars (PCC>=0.99999, RMSE<=0.50%);
    # 4-block stack scales as ~sqrt(4) of single-block FP32 error (PCC>=0.99995, RMSE<=1.0%).
    pcc_bar = 0.99999 if n_blocks == 1 else 0.99995
    rmse_bar = 0.005 if n_blocks == 1 else 0.010

    check_accuracy(ref_plddt, act_plddt, dtype=ttnn.float32, name=f"ConfidenceHead_{n_blocks}blk_N{n_token}.plddt", pcc_threshold=pcc_bar, rmse_threshold=rmse_bar)
    check_accuracy(ref_pae, act_pae, dtype=ttnn.float32, name=f"ConfidenceHead_{n_blocks}blk_N{n_token}.pae", pcc_threshold=pcc_bar, rmse_threshold=rmse_bar)
    check_accuracy(ref_pde, act_pde, dtype=ttnn.float32, name=f"ConfidenceHead_{n_blocks}blk_N{n_token}.pde", pcc_threshold=pcc_bar, rmse_threshold=rmse_bar)
    check_accuracy(ref_res, act_res, dtype=ttnn.float32, name=f"ConfidenceHead_{n_blocks}blk_N{n_token}.resolved", pcc_threshold=pcc_bar, rmse_threshold=rmse_bar)
