# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU numerical parity tests for Mol-1 host features, noise, confidence, and metrics.

Requires NO Tenstorrent hardware and NO optional host packages (biotite, rdkit, ml_collections,
optree). Verifies exact numerical parity (``max_abs < 1e-5``) against upstream ``molence/Mol-1``.
"""

from __future__ import annotations

import os
import shlex
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.experimental.mol1.features import (
    DiffusionNoisePack,
    InferenceNoiseScheduler,
    _uniform_random_rotation_torch_qr,
    centre_random_augmentation,
    generate_relp,
    load_mol1_checkpoint_state_dict,
    rot_vec_mul,
    update_input_feature_dict,
    write_cif_structure,
)
from models.experimental.mol1.metrics import (
    compute_all_atom_aligned_rmsd,
    compute_all_atom_lddt,
    compute_contact_prob,
    compute_summary_confidence,
    evaluate_mol1_parity,
)


def _ensure_upstream_mol1_on_path() -> Path:
    """Add upstream ``mol1-src`` to ``sys.path`` with lightweight shims for optional packages."""
    os.environ.setdefault("LAYERNORM_TYPE", "torch")

    if "optree" not in sys.modules:
        try:
            import optree  # noqa: F401
        except ModuleNotFoundError:
            import torch.utils._pytree as _pytree

            shim = types.ModuleType("optree")
            shim.tree_map = _pytree.tree_map
            shim.tree_flatten = _pytree.tree_flatten
            sys.modules["optree"] = shim

    if "rdkit" not in sys.modules:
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
            sys.modules["rdkit"] = rdkit_mod
            sys.modules["rdkit.Chem"] = chem_mod

    if "ml_collections" not in sys.modules:
        try:
            import ml_collections  # noqa: F401
        except ModuleNotFoundError:
            mlc = types.ModuleType("ml_collections")
            mlc_cd = types.ModuleType("ml_collections.config_dict")
            mlc_cd.ConfigDict = dict
            mlc.config_dict = mlc_cd
            sys.modules["ml_collections"] = mlc
            sys.modules["ml_collections.config_dict"] = mlc_cd

    candidates = []
    if os.environ.get("MOL1_SRC_DIR"):
        candidates.append(Path(os.environ["MOL1_SRC_DIR"]))
    tt_metal_home = os.environ.get("TT_METAL_HOME")
    if tt_metal_home:
        candidates.append(Path(tt_metal_home).parent / "mol1-src")
    repo_root = Path(__file__).resolve().parents[4]
    candidates.append(repo_root.parent / "mol1-src")
    candidates.append(repo_root.parent.parent / "mol1-src")

    for cand in candidates:
        if (cand / "mol" / "model").is_dir():
            cand_str = str(cand)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            return cand
    pytest.skip("Upstream mol1-src checkout not found; set MOL1_SRC_DIR to enable upstream parity.")


# ---------------------------------------------------------------------------
# 1. generate_relp parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_shape", [(), (2,)])
def test_generate_relp_parity(batch_shape: tuple[int, ...]) -> None:
    _ensure_upstream_mol1_on_path()
    from mol.model.modules.embedders import RelativePositionEncoding

    gen = torch.Generator().manual_seed(17)
    n_token = 48
    asym_id = torch.tensor([0] * 16 + [1] * 16 + [2] * 16, dtype=torch.long)
    entity_id = torch.tensor([0] * 16 + [0] * 16 + [1] * 16, dtype=torch.long)
    sym_id = torch.tensor([0] * 16 + [1] * 16 + [0] * 16, dtype=torch.long)
    # Include multi-token residues (e.g., ligand / modified residue) and large gaps > r_max
    residue_index = torch.cat(
        [
            torch.arange(16, dtype=torch.long),
            torch.tensor([0, 1, 2, 2, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]),
            torch.tensor([0, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        ]
    )
    token_index = torch.arange(n_token, dtype=torch.long)

    if batch_shape:
        asym_id = asym_id.unsqueeze(0).expand(*batch_shape, -1).clone()
        entity_id = entity_id.unsqueeze(0).expand(*batch_shape, -1).clone()
        sym_id = sym_id.unsqueeze(0).expand(*batch_shape, -1).clone()
        residue_index = residue_index.unsqueeze(0).expand(*batch_shape, -1).clone()
        token_index = token_index.unsqueeze(0).expand(*batch_shape, -1).clone()
        # Perturb second batch element
        residue_index[1] = torch.randint(0, 80, (n_token,), generator=gen)

    feat_ours = {
        "asym_id": asym_id.clone(),
        "residue_index": residue_index.clone(),
        "entity_id": entity_id.clone(),
        "token_index": token_index.clone(),
        "sym_id": sym_id.clone(),
    }
    feat_ref = {k: v.clone() for k, v in feat_ours.items()}

    out_ours = generate_relp(feat_ours, r_max=32, s_max=2)["relp"]
    out_ref = RelativePositionEncoding(r_max=32, s_max=2).generate_relp(feat_ref)["relp"]

    assert out_ours.shape == (*batch_shape, n_token, n_token, 139)
    assert out_ours.dtype == torch.float32
    max_abs = (out_ours - out_ref).abs().max().item()
    assert max_abs < 1e-5, f"generate_relp max_abs={max_abs}"


# ---------------------------------------------------------------------------
# 2. update_input_feature_dict parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_atom", [17, 32, 45, 100, 150])
@pytest.mark.parametrize("batch_shape", [(), (2,)])
def test_update_input_feature_dict_parity(n_atom: int, batch_shape: tuple[int, ...]) -> None:
    _ensure_upstream_mol1_on_path()
    from mol.model.mol import update_input_feature_dict as ref_update_input_feature_dict

    gen = torch.Generator().manual_seed(100 + n_atom)
    ref_pos = torch.randn((*batch_shape, n_atom, 3), generator=gen, dtype=torch.float32)
    ref_space_uid = torch.randint(0, 8, (*batch_shape, n_atom), generator=gen, dtype=torch.long)

    feat_ours = {"ref_pos": ref_pos.clone(), "ref_space_uid": ref_space_uid.clone()}
    feat_ref = {"ref_pos": ref_pos.clone(), "ref_space_uid": ref_space_uid.clone()}

    update_input_feature_dict(feat_ours, n_queries=32, n_keys=128)
    ref_update_input_feature_dict(feat_ref)

    d_lm_diff = (feat_ours["d_lm"] - feat_ref["d_lm"]).abs().max().item()
    assert d_lm_diff < 1e-5, f"d_lm max_abs={d_lm_diff}"
    assert torch.equal(feat_ours["v_lm"], feat_ref["v_lm"])
    assert torch.equal(
        feat_ours["pad_info"]["mask_trunked"], feat_ref["pad_info"]["mask_trunked"]
    )
    assert feat_ours["pad_info"]["q_pad"] == feat_ref["pad_info"]["q_pad"]
    assert feat_ours["pad_info"]["k_pad"] == (
        feat_ref["pad_info"]["k_pad_left"],
        feat_ref["pad_info"]["k_pad_right"],
    )
    assert feat_ours["pad_info"]["n_trunks"] == feat_ours["d_lm"].shape[-4]


# ---------------------------------------------------------------------------
# 3. InferenceNoiseScheduler parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_step", [20, 200])
def test_inference_noise_scheduler_parity(n_step: int) -> None:
    _ensure_upstream_mol1_on_path()
    from mol.model.generator import InferenceNoiseScheduler as RefScheduler

    sched_ours = InferenceNoiseScheduler(s_max=160.0, s_min=4e-4, rho=7.0, sigma_data=16.0)
    sched_ref = RefScheduler(s_max=160.0, s_min=4e-4, rho=7, sigma_data=16.0)

    t_ours = sched_ours(N_step=n_step, dtype=torch.float32)
    t_ref = sched_ref(N_step=n_step, dtype=torch.float32)

    assert t_ours.shape == (n_step + 1,)
    assert t_ours[-1].item() == 0.0
    max_abs = (t_ours - t_ref).abs().max().item()
    assert max_abs < 1e-5, f"InferenceNoiseScheduler max_abs={max_abs}"


# ---------------------------------------------------------------------------
# 4. centre_random_augmentation & DiffusionNoisePack parity
# ---------------------------------------------------------------------------


def test_centre_random_augmentation_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_upstream_mol1_on_path()
    import mol.model.utils as upstream_utils

    gen = torch.Generator().manual_seed(42)
    n_sample = 3
    n_atom = 40
    coords = torch.randn((n_atom, 3), generator=gen, dtype=torch.float32) * 10.0 + 5.0
    mask = (torch.rand((n_atom,), generator=gen) > 0.2).float()

    # Centre-only parity (unmasked and masked)
    c_ours = centre_random_augmentation(coords, N_sample=n_sample, centre_only=True)
    c_ref = upstream_utils.centre_random_augmentation(coords, N_sample=n_sample, centre_only=True)
    assert (c_ours - c_ref).abs().max().item() < 1e-5

    cm_ours = centre_random_augmentation(coords, N_sample=n_sample, centre_only=True, mask=mask)
    cm_ref = upstream_utils.centre_random_augmentation(
        coords, N_sample=n_sample, centre_only=True, mask=mask
    )
    assert (cm_ours - cm_ref).abs().max().item() < 1e-5

    # Fixed rotation & translation parity vs upstream
    pack = DiffusionNoisePack.from_seed(n_step=2, n_sample=n_sample, n_atom=n_atom, seed=101)
    rot_fixed = pack.rot_matrices[0]  # [N_sample, 3, 3]
    trans_fixed = pack.trans_vectors[0]  # [N_sample, 3]

    aug_ours = centre_random_augmentation(
        coords,
        N_sample=n_sample,
        s_trans=1.0,
        mask=mask,
        rot_matrix=rot_fixed,
        trans_vector=trans_fixed,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            upstream_utils,
            "uniform_random_rotation",
            lambda N_sample=1: rot_fixed.reshape(N_sample, 3, 3),
        )
        mp.setattr(
            upstream_utils.torch,
            "randn",
            lambda size, device=None, **kw: trans_fixed.reshape(size),
        )
        aug_ref = upstream_utils.centre_random_augmentation(
            coords, N_sample=n_sample, s_trans=1.0, mask=mask
        )
    assert (aug_ours - aug_ref).abs().max().item() < 1e-5

    # Also test batched [S, N_atom, 3] with N_sample=1 (diffusion loop convention)
    coords_batched = torch.randn((n_sample, n_atom, 3), generator=gen, dtype=torch.float32)
    aug_b = centre_random_augmentation(
        coords_batched,
        N_sample=1,
        rot_matrix=rot_fixed,
        trans_vector=trans_fixed,
    ).squeeze(-3)
    centered_b = coords_batched - coords_batched.mean(dim=-2, keepdim=True)
    expected_b = rot_vec_mul(rot_fixed[:, None, :, :], centered_b) + trans_fixed[:, None, :]
    assert (aug_b - expected_b).abs().max().item() < 1e-5


def test_diffusion_noise_pack_determinism_and_so3() -> None:
    p1 = DiffusionNoisePack.from_seed(n_step=4, n_sample=3, n_atom=20, seed=101)
    p2 = DiffusionNoisePack.from_seed(n_step=4, n_sample=3, n_atom=20, seed=101)
    assert torch.equal(p1.x_init, p2.x_init)
    assert torch.equal(p1.rot_matrices, p2.rot_matrices)
    assert torch.equal(p1.trans_vectors, p2.trans_vectors)
    assert torch.equal(p1.step_noise, p2.step_noise)

    # Check SO(3): R^T R == I and det(R) == +1
    rots = p1.rot_matrices.reshape(-1, 3, 3)
    eye = torch.eye(3).unsqueeze(0).expand_as(rots)
    assert (rots.transpose(-1, -2) @ rots - eye).abs().max().item() < 1e-5
    assert (torch.linalg.det(rots) - 1.0).abs().max().item() < 1e-5

    # Check pure-torch QR fallback produces valid SO(3) matrices too
    qr_rots = _uniform_random_rotation_torch_qr(16, generator=torch.Generator().manual_seed(7))
    eye_qr = torch.eye(3).unsqueeze(0).expand_as(qr_rots)
    assert (qr_rots.transpose(-1, -2) @ qr_rots - eye_qr).abs().max().item() < 1e-5
    assert (torch.linalg.det(qr_rots) - 1.0).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 5. compute_contact_prob & compute_summary_confidence parity
# ---------------------------------------------------------------------------


def test_contact_prob_and_summary_confidence_parity() -> None:
    _ensure_upstream_mol1_on_path()
    from mol.model import sample_confidence as ref_sc

    gen = torch.Generator().manual_seed(2026)
    n_sample = 2
    n_token = 24
    # 2 polymer chains (asym_id 0 and 2 — intentional gap to test remapping!) + 1 ligand chain (asym_id 4)
    token_asym_id = torch.tensor([0] * 10 + [2] * 10 + [4] * 4, dtype=torch.long)
    token_has_frame = torch.tensor([1] * 20 + [0] * 4, dtype=torch.long)
    # 2 atoms per polymer token, 1 atom per ligand token => 44 atoms
    atom_to_token_idx = torch.tensor(
        [t for t in range(20) for _ in range(2)] + [20, 21, 22, 23], dtype=torch.long
    )
    n_atom = int(atom_to_token_idx.numel())
    atom_is_polymer = torch.tensor([1] * 40 + [0] * 4, dtype=torch.long)

    distogram_logits = torch.randn((n_token, n_token, 64), generator=gen, dtype=torch.float32)
    pae_logits = torch.randn((n_sample, n_token, n_token, 64), generator=gen, dtype=torch.float32)
    plddt_logits = torch.randn((n_sample, n_atom, 50), generator=gen, dtype=torch.float32)
    pde_logits = torch.randn((n_sample, n_token, n_token, 64), generator=gen, dtype=torch.float32)

    # Sample 0: well-separated chains (no clash)
    # Sample 1: chain 0 and chain 2 placed on top of each other (triggers AF3 clash!)
    coords = torch.zeros((n_sample, n_atom, 3), dtype=torch.float32)
    coords[0, :20] = torch.randn((20, 3), generator=gen) * 5.0
    coords[0, 20:40] = torch.randn((20, 3), generator=gen) * 5.0 + 40.0
    coords[0, 40:] = torch.randn((4, 3), generator=gen) * 2.0 + 80.0
    coords[1, :20] = torch.randn((20, 3), generator=gen) * 0.2
    coords[1, 20:40] = coords[1, :20] + 0.1  # all 20 atoms < 1.1 A -> relative_clash > 0.5
    coords[1, 40:] = torch.randn((4, 3), generator=gen) * 2.0 + 80.0

    # Contact prob parity
    cp_ours = compute_contact_prob(distogram_logits)
    cp_ref = ref_sc.compute_contact_prob(
        distogram_logits, min_bin=2.3125, max_bin=21.6875, no_bins=64, thres=8.0
    )
    assert (cp_ours - cp_ref).abs().max().item() < 1e-5

    # Summary confidence parity
    ref_cfg = SimpleNamespace(
        loss=SimpleNamespace(
            plddt=SimpleNamespace(min_bin=0.0, max_bin=1.0, no_bins=50),
            pde=SimpleNamespace(min_bin=0.0, max_bin=32.0, no_bins=64),
            pae=SimpleNamespace(min_bin=0.0, max_bin=32.0, no_bins=64),
        ),
        metrics=SimpleNamespace(
            clash=SimpleNamespace(af3_clash_threshold=1.1, vdw_clash_threshold=0.75)
        ),
    )

    sum_ours, full_ours = compute_summary_confidence(
        pae_logits=pae_logits,
        plddt_logits=plddt_logits,
        pde_logits=pde_logits,
        contact_probs=cp_ours,
        token_asym_id=token_asym_id,
        token_has_frame=token_has_frame,
        atom_coordinate=coords,
        atom_to_token_idx=atom_to_token_idx,
        atom_is_polymer=atom_is_polymer,
        N_recycle=20,
    )
    sum_ref, full_ref = ref_sc.compute_full_data_and_summary(
        configs=ref_cfg,
        pae_logits=pae_logits,
        plddt_logits=plddt_logits,
        pde_logits=pde_logits,
        contact_probs=cp_ref,
        token_asym_id=token_asym_id,
        token_has_frame=token_has_frame,
        atom_coordinate=coords,
        atom_to_token_idx=atom_to_token_idx,
        atom_is_polymer=atom_is_polymer,
        N_recycle=20,
        return_full_data=True,
    )

    assert len(sum_ours) == n_sample
    assert not bool(sum_ours[0]["has_clash"].item())
    assert bool(sum_ours[1]["has_clash"].item())

    keys_to_check = [
        "plddt",
        "ptm",
        "iptm",
        "gpde",
        "has_clash",
        "disorder",
        "ranking_score",
        "chain_ptm",
        "chain_iptm",
        "chain_plddt",
        "num_recycles",
    ]
    for s in range(n_sample):
        for k in keys_to_check:
            ours_v = sum_ours[s][k].float()
            ref_v = sum_ref[s][k].float()
            max_abs = (ours_v - ref_v).abs().max().item()
            assert max_abs < 1e-5, f"sample {s} key={k} max_abs={max_abs}"

        assert (full_ours["atom_plddt"][s] - full_ref[s]["atom_plddt"]).abs().max().item() < 1e-5
        assert (
            (full_ours["token_pair_pae"][s] - full_ref[s]["token_pair_pae"]).abs().max().item()
            < 1e-5
        )
        assert (
            (full_ours["token_pair_pde"][s] - full_ref[s]["token_pair_pde"]).abs().max().item()
            < 1e-5
        )


# ---------------------------------------------------------------------------
# 6. compute_all_atom_aligned_rmsd parity
# ---------------------------------------------------------------------------


def test_all_atom_aligned_rmsd_parity() -> None:
    _ensure_upstream_mol1_on_path()
    from mol.metrics.rmsd import self_aligned_rmsd

    gen = torch.Generator().manual_seed(77)
    n_sample, n_atom = 4, 60
    ref_coords = torch.randn((n_sample, n_atom, 3), generator=gen, dtype=torch.float32) * 8.0
    pred_coords = ref_coords + torch.randn((n_sample, n_atom, 3), generator=gen) * 0.7
    mask = (torch.rand((n_sample, n_atom), generator=gen) > 0.15).float()

    rmsd_ours = compute_all_atom_aligned_rmsd(pred_coords, ref_coords, mask=mask)
    rmsd_ref, _, _, _ = self_aligned_rmsd(
        pred_coords, ref_coords, atom_mask=mask, reduce=False, allowing_reflection=False
    )
    assert rmsd_ours.shape == (n_sample,)
    assert (rmsd_ours - rmsd_ref).abs().max().item() < 1e-5

    # 2D input -> scalar
    r2d = compute_all_atom_aligned_rmsd(pred_coords[0], ref_coords[0])
    r2d_ref, _, _, _ = self_aligned_rmsd(
        pred_coords[0],
        ref_coords[0],
        atom_mask=torch.ones(n_atom),
        reduce=False,
        allowing_reflection=False,
    )
    assert r2d.ndim == 0
    assert abs(r2d.item() - r2d_ref.item()) < 1e-5

    # Exact SO(3) rotation + translation invariance -> RMSD ~ 0
    rot = _uniform_random_rotation_torch_qr(1, generator=gen)[0]
    trans = torch.tensor([12.3, -4.5, 7.8], dtype=torch.float32)
    rigid = ref_coords[0] @ rot.T + trans
    assert compute_all_atom_aligned_rmsd(rigid, ref_coords[0]).item() < 1e-5

    # Reflection check (allowing_reflection=False): chiral mirror must have RMSD > 0 matching ref
    reflected = ref_coords[0].clone()
    reflected[:, 2] *= -1.0
    rmsd_refl_ours = compute_all_atom_aligned_rmsd(reflected, ref_coords[0])
    rmsd_refl_ref, _, _, _ = self_aligned_rmsd(
        reflected,
        ref_coords[0],
        atom_mask=torch.ones(n_atom),
        reduce=False,
        allowing_reflection=False,
    )
    assert rmsd_refl_ours.item() > 1.0
    assert abs(rmsd_refl_ours.item() - rmsd_refl_ref.item()) < 1e-5


# ---------------------------------------------------------------------------
# 7. compute_all_atom_lddt parity
# ---------------------------------------------------------------------------


def test_all_atom_lddt_parity() -> None:
    _ensure_upstream_mol1_on_path()
    from mol.metrics.lddt_metrics import LDDT

    gen = torch.Generator().manual_seed(99)
    n_sample, n_atom = 3, 80
    ref_coords = torch.randn((n_atom, 3), generator=gen, dtype=torch.float32) * 12.0
    pred_coords = ref_coords.unsqueeze(0) + torch.randn((n_sample, n_atom, 3), generator=gen) * 1.2
    is_nuc = torch.zeros((n_atom,), dtype=torch.bool)
    is_nuc[:20] = True

    lddt_mod = LDDT(eps=1e-10)
    mask_plain = LDDT.compute_lddt_mask(
        ref_coords, torch.ones(n_atom, dtype=torch.float32), threshold=15.0
    )
    lddt_ref_plain = lddt_mod(pred_coords, ref_coords, mask_plain)
    lddt_ours_plain = compute_all_atom_lddt(pred_coords, ref_coords, row_chunk_size=16)
    assert (lddt_ours_plain - lddt_ref_plain).abs().max().item() < 1e-5

    mask_nuc = LDDT.compute_lddt_mask(
        ref_coords,
        torch.ones(n_atom, dtype=torch.float32),
        is_nucleotide=is_nuc,
        is_nucleotide_threshold=30.0,
        threshold=15.0,
    )
    lddt_ref_nuc = lddt_mod(pred_coords, ref_coords, mask_nuc)
    lddt_ours_nuc = compute_all_atom_lddt(
        pred_coords, ref_coords, is_nucleotide_mask=is_nuc, row_chunk_size=19
    )
    assert (lddt_ours_nuc - lddt_ref_nuc).abs().max().item() < 1e-5

    # 2D identical coordinates -> LDDT == 1.0
    assert abs(compute_all_atom_lddt(ref_coords, ref_coords).item() - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# 8. evaluate_mol1_parity, checkpoint loader, and mmCIF writer
# ---------------------------------------------------------------------------


def test_evaluate_mol1_parity() -> None:
    gen = torch.Generator().manual_seed(55)
    ref_coords = torch.randn((2, 50, 3), generator=gen) * 10.0
    pred_coords_good = ref_coords + torch.randn((2, 50, 3), generator=gen) * 0.05
    s_ref = torch.randn((16, 384), generator=gen)
    z_ref = torch.randn((16, 16, 64), generator=gen)

    ref_out = {
        "s_trunk": s_ref,
        "z_trunk": z_ref,
        "coordinate": ref_coords,
        "summary_confidence": [
            {"plddt": torch.tensor(85.0), "ptm": torch.tensor(0.82), "iptm": torch.tensor(0.75)},
            {"plddt": torch.tensor(87.0), "ptm": torch.tensor(0.84), "iptm": torch.tensor(0.78)},
        ],
    }
    pred_out_good = {
        "s_trunk": s_ref + 1e-3 * torch.randn_like(s_ref),
        "z_trunk": z_ref + 1e-3 * torch.randn_like(z_ref),
        "coordinate": pred_coords_good,
        "summary_confidence": [
            {"plddt": torch.tensor(85.5), "ptm": torch.tensor(0.81), "iptm": torch.tensor(0.76)},
            {"plddt": torch.tensor(86.2), "ptm": torch.tensor(0.85), "iptm": torch.tensor(0.77)},
        ],
    }
    res_good = evaluate_mol1_parity(pred_out_good, ref_out)
    assert res_good["passed_spec"] is True
    assert res_good["s_pcc"] >= 0.995
    assert res_good["z_pcc"] >= 0.995
    assert res_good["all_atom_rmsd_mean_angstrom"] <= 1.0
    assert res_good["lddt_mean"] >= 0.95
    assert res_good["plddt_mae"] <= 2.0
    assert res_good["ptm_abs_diff"] <= 0.02
    assert res_good["iptm_abs_diff"] <= 0.02

    # Failing case: ptm diff exceeds 0.02
    pred_out_bad = {
        **pred_out_good,
        "summary_confidence": [
            {"plddt": torch.tensor(85.5), "ptm": torch.tensor(0.75), "iptm": torch.tensor(0.76)},
            {"plddt": torch.tensor(86.2), "ptm": torch.tensor(0.85), "iptm": torch.tensor(0.77)},
        ],
    }
    res_bad = evaluate_mol1_parity(pred_out_bad, ref_out)
    assert res_bad["passed_spec"] is False
    assert abs(res_bad["ptm_abs_diff"] - 0.07) < 1e-5


def test_load_mol1_checkpoint_state_dict(tmp_path: Path) -> None:
    raw = {"module.layer.weight": torch.ones(2, 2), "module.bias": torch.zeros(2)}
    for name, payload in (
        ("plain.pt", raw),
        ("model_wrapped.pt", {"model": raw, "step": 100}),
        ("sd_wrapped.pt", {"state_dict": raw}),
    ):
        p = tmp_path / name
        torch.save(payload, p)
        loaded = load_mol1_checkpoint_state_dict(p)
        assert set(loaded.keys()) == {"layer.weight", "bias"}
        assert torch.equal(loaded["layer.weight"], torch.ones(2, 2))


def test_write_cif_structure_roundtrip(tmp_path: Path) -> None:
    coords = torch.tensor(
        [[1.234, -2.5, 3.0], [4.567, 5.0, -6.125], [7.891, 8.1, 9.2]], dtype=torch.float32
    )
    meta = {
        "atom_name": ["CA", "O5'", "C1"],
        "res_name": ["ALA", "DA", "ATP"],
        "res_id": [1, 2, 101],
        "chain_id": ["A", "B", "C"],
        "element": ["C", "O", "C"],
        "hetero": [False, False, True],
    }
    b_factors = torch.tensor([92.5, 84.25, 71.0], dtype=torch.float32)

    out_file = write_cif_structure(
        tmp_path / "pred.cif",
        coords=coords,
        atom_metadata=meta,
        b_factors=b_factors,
        entry_id="test_entry",
    )
    assert out_file.is_file()
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "data_test_entry"
    assert "loop_" in lines

    cols = [ln.strip() for ln in lines if ln.startswith("_atom_site.")]
    assert len(cols) == 15
    data_rows = [ln for ln in lines if ln.startswith("ATOM ") or ln.startswith("HETATM ")]
    assert len(data_rows) == 3

    for i, row in enumerate(data_rows):
        tokens = shlex.split(row)
        assert len(tokens) == 15
        assert tokens[0] == ("HETATM" if meta["hetero"][i] else "ATOM")
        assert int(tokens[1]) == i + 1
        assert tokens[2] == meta["element"][i]
        assert tokens[3] == meta["atom_name"][i]
        assert tokens[4] == meta["res_name"][i]
        assert tokens[5] == meta["chain_id"][i]
        assert int(tokens[6]) == meta["res_id"][i]
        parsed_xyz = np.array([float(tokens[7]), float(tokens[8]), float(tokens[9])], dtype=np.float32)
        assert np.allclose(parsed_xyz, coords[i].numpy(), atol=1e-3)
        assert abs(float(tokens[11]) - float(b_factors[i])) < 1e-2
        assert int(tokens[12]) == meta["res_id"][i]
        assert tokens[13] == meta["chain_id"][i]
        assert tokens[14] == "1"


def test_precision_mode_config_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    import ttnn
    from models.experimental.mol1.config import Mol1Config, resolve_mol1_config

    monkeypatch.delenv("MOL1_LOW_PRECISION", raising=False)
    cfg_default = resolve_mol1_config()
    assert cfg_default.precision_mode == "lossless"
    assert cfg_default.diffusion_dtype == ttnn.float32
    assert cfg_default.confidence_dtype == ttnn.float32
    assert cfg_default.trunk_precision is None

    cfg_lp = Mol1Config.low_precision()
    assert cfg_lp.precision_mode == "low_precision"
    assert cfg_lp.diffusion_dtype == ttnn.bfloat16
    assert cfg_lp.confidence_dtype == ttnn.bfloat16
    assert cfg_lp.confidence_single_dtype == ttnn.float32
    assert cfg_lp.trunk_residual_dtype == ttnn.float32
    assert cfg_lp.trunk_single_dtype == ttnn.float32
    assert cfg_lp.trunk_precision is not None
    assert cfg_lp.trunk_precision.sdpa_fp32_dest_acc is False
    assert cfg_lp.trunk_precision.weight_dtype == ttnn.bfloat8_b

    assert resolve_mol1_config(precision_mode="low_precision").precision_mode == "low_precision"
    assert resolve_mol1_config(precision_mode="lossless").precision_mode == "lossless"

    monkeypatch.setenv("MOL1_LOW_PRECISION", "1")
    assert resolve_mol1_config().precision_mode == "low_precision"
    assert resolve_mol1_config(precision_mode="lossless").precision_mode == "lossless"

    with pytest.raises(ValueError, match="Conflicting"):
        resolve_mol1_config(config=cfg_lp, precision_mode="lossless")

