# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch confidence summary, structural metrics, and parity evaluation for Mol-1.

Matches upstream ``molence/Mol-1`` confidence, clash, aligned RMSD, and LDDT math without
requiring ``ml_collections`` or ``biotite``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn.functional as F

# Exact upstream bin parameters from mol/config/base.py
DISTOGRAM_MIN_BIN = 2.3125
DISTOGRAM_MAX_BIN = 21.6875
DISTOGRAM_NO_BINS = 64

PLDDT_MIN_BIN = 0.0
PLDDT_MAX_BIN = 1.0
PLDDT_NO_BINS = 50

PDE_MIN_BIN = 0.0
PDE_MAX_BIN = 32.0
PDE_NO_BINS = 64

PAE_MIN_BIN = 0.0
PAE_MAX_BIN = 32.0
PAE_NO_BINS = 64

AF3_CLASH_THRESHOLD = 1.1


# ---------------------------------------------------------------------------
# Bin helpers & contact probability (matching mol/model/sample_confidence.py)
# ---------------------------------------------------------------------------


def get_bin_centers(min_bin: float, max_bin: float, no_bins: int) -> torch.Tensor:
    """Compute bin centers for ``no_bins`` equal-width bins spanning ``[min_bin, max_bin]``."""
    bin_width = (max_bin - min_bin) / no_bins
    boundaries = torch.linspace(
        start=min_bin,
        end=max_bin - bin_width,
        steps=no_bins,
    )
    return boundaries + 0.5 * bin_width


def _logits_to_score(
    logits: torch.Tensor,
    min_bin: float,
    max_bin: float,
    no_bins: int,
    return_prob: bool = False,
):
    prob = F.softmax(logits.float(), dim=-1)
    bin_centers = get_bin_centers(min_bin, max_bin, no_bins).to(
        device=logits.device, dtype=prob.dtype
    )
    score = prob @ bin_centers
    if return_prob:
        return score, prob
    return score


def compute_contact_prob(
    distogram_logits: torch.Tensor,
    min_bin: float = DISTOGRAM_MIN_BIN,
    max_bin: float = DISTOGRAM_MAX_BIN,
    no_bins: int = DISTOGRAM_NO_BINS,
    thres: float = 8.0,
) -> torch.Tensor:
    """Compute token-pair contact probability ``P(dist < thres)`` from distogram logits."""
    distogram_prob = F.softmax(distogram_logits.float(), dim=-1)
    distogram_bins = get_bin_centers(min_bin, max_bin, no_bins)
    thres_idx = int((distogram_bins < thres).sum().item())
    return distogram_prob[..., :thres_idx].sum(dim=-1)


# ---------------------------------------------------------------------------
# pTM / ipTM / chain metrics / AF3 clash (matching sample_confidence.py & clash.py)
# ---------------------------------------------------------------------------


def _remap_asym_id(asym_id: torch.Tensor) -> tuple[torch.Tensor, int]:
    asym_id = asym_id.long()
    unique_ids = torch.unique(asym_id)
    n_chain = int(unique_ids.numel())
    if n_chain != int(asym_id.max().item()) + 1:
        remap = {int(old.item()): new for new, old in enumerate(unique_ids)}
        asym_id = torch.tensor(
            [remap[int(x.item())] for x in asym_id],
            dtype=torch.long,
            device=asym_id.device,
        )
    return asym_id, n_chain


def _calculate_normalization(n: int) -> float:
    return 1.24 * (max(n, 19) - 15) ** (1.0 / 3.0) - 1.8


def _calculate_ptm(
    pae_prob: torch.Tensor,
    has_frame: torch.Tensor,
    min_bin: float = PAE_MIN_BIN,
    max_bin: float = PAE_MAX_BIN,
    no_bins: int = PAE_NO_BINS,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    has_frame = has_frame.bool()
    if token_mask is not None:
        token_mask = token_mask.bool()
        pae_prob = pae_prob[..., token_mask, :, :][..., :, token_mask, :]
        has_frame = has_frame[token_mask]

    if int(has_frame.sum().item()) == 0:
        return torch.zeros(size=pae_prob.shape[:-3], device=pae_prob.device, dtype=pae_prob.dtype)

    n_d = int(has_frame.shape[-1])
    ptm_norm = _calculate_normalization(n_d)
    bin_center = get_bin_centers(min_bin, max_bin, no_bins)
    per_bin_weight = (1.0 / (1.0 + (bin_center / ptm_norm) ** 2)).to(
        device=pae_prob.device, dtype=pae_prob.dtype
    )
    token_token_ptm = (pae_prob * per_bin_weight).sum(dim=-1)
    return token_token_ptm.mean(dim=-1)[..., has_frame].max(dim=-1).values


def _calculate_iptm(
    pae_prob: torch.Tensor,
    has_frame: torch.Tensor,
    asym_id: torch.Tensor,
    min_bin: float = PAE_MIN_BIN,
    max_bin: float = PAE_MAX_BIN,
    no_bins: int = PAE_NO_BINS,
    token_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    has_frame = has_frame.bool()
    asym_id = asym_id.long()
    if token_mask is not None:
        token_mask = token_mask.bool()
        pae_prob = pae_prob[..., token_mask, :, :][..., :, token_mask, :]
        has_frame = has_frame[token_mask]
        asym_id = asym_id[token_mask]

    if int(has_frame.sum().item()) == 0:
        return torch.zeros(size=pae_prob.shape[:-3], device=pae_prob.device, dtype=pae_prob.dtype)

    n_d = int(has_frame.shape[-1])
    ptm_norm = _calculate_normalization(n_d)
    bin_center = get_bin_centers(min_bin, max_bin, no_bins)
    per_bin_weight = (1.0 / (1.0 + (bin_center / ptm_norm) ** 2)).to(
        device=pae_prob.device, dtype=pae_prob.dtype
    )
    token_token_ptm = (pae_prob * per_bin_weight).sum(dim=-1)
    is_diff_chain = asym_id[None, :] != asym_id[:, None]
    iptm = (token_token_ptm * is_diff_chain).sum(dim=-1) / (eps + is_diff_chain.sum(dim=-1))
    return iptm[..., has_frame].max(dim=-1).values


def _calculate_chain_based_ptm(
    pae_prob: torch.Tensor,
    has_frame: torch.Tensor,
    asym_id: torch.Tensor,
    token_is_ligand: torch.Tensor,
    min_bin: float = PAE_MIN_BIN,
    max_bin: float = PAE_MAX_BIN,
    no_bins: int = PAE_NO_BINS,
) -> dict[str, torch.Tensor]:
    has_frame = has_frame.bool()
    asym_id, n_chain = _remap_asym_id(asym_id)
    asym_masks = {aid: (asym_id == aid) for aid in range(n_chain)}
    chain_is_ligand = {
        aid: bool(token_is_ligand[asym_masks[aid]].sum() >= asym_masks[aid].sum() // 2)
        for aid in range(n_chain)
    }

    batch_shape = pae_prob.shape[:-3]
    device = pae_prob.device
    dtype = pae_prob.dtype

    chain_pair_iptm = torch.zeros(size=batch_shape + (n_chain, n_chain), device=device, dtype=dtype)
    for aid_1 in range(n_chain):
        for aid_2 in range(n_chain):
            if aid_1 == aid_2:
                continue
            if aid_1 > aid_2:
                chain_pair_iptm[:, aid_1, aid_2] = chain_pair_iptm[:, aid_2, aid_1]
                continue
            pair_mask = asym_masks[aid_1] | asym_masks[aid_2]
            chain_pair_iptm[:, aid_1, aid_2] = _calculate_iptm(
                pae_prob,
                has_frame,
                asym_id,
                min_bin=min_bin,
                max_bin=max_bin,
                no_bins=no_bins,
                token_mask=pair_mask,
            )

    chain_ptm = torch.zeros(size=batch_shape + (n_chain,), device=device, dtype=dtype)
    for aid, mask in asym_masks.items():
        chain_ptm[:, aid] = _calculate_ptm(
            pae_prob,
            has_frame,
            min_bin=min_bin,
            max_bin=max_bin,
            no_bins=no_bins,
            token_mask=mask,
        )

    chain_has_frame = [bool((asym_masks[i] & has_frame).any().item()) for i in range(n_chain)]
    chain_iptm = torch.zeros(size=batch_shape + (n_chain,), device=device, dtype=dtype)
    for aid in range(n_chain):
        pairs = [
            (i, j)
            for i in range(n_chain)
            for j in range(n_chain)
            if (i == aid or j == aid) and (i != j) and chain_has_frame[i]
        ]
        if pairs:
            vals = [chain_pair_iptm[:, i, j] for (i, j) in pairs]
            chain_iptm[:, aid] = torch.stack(vals, dim=-1).mean(dim=-1)

    chain_pair_iptm_global = torch.zeros(
        size=batch_shape + (n_chain, n_chain), device=device, dtype=dtype
    )
    for aid_1 in range(n_chain):
        for aid_2 in range(n_chain):
            if aid_1 == aid_2:
                continue
            if chain_is_ligand[aid_1]:
                chain_pair_iptm_global[:, aid_1, aid_2] = chain_iptm[:, aid_1]
            elif chain_is_ligand[aid_2]:
                chain_pair_iptm_global[:, aid_1, aid_2] = chain_iptm[:, aid_2]
            else:
                chain_pair_iptm_global[:, aid_1, aid_2] = (
                    chain_iptm[:, aid_1] + chain_iptm[:, aid_2]
                ) * 0.5

    return {
        "chain_ptm": chain_ptm,
        "chain_iptm": chain_iptm,
        "chain_pair_iptm": chain_pair_iptm,
        "chain_pair_iptm_global": chain_pair_iptm_global,
    }


def _calculate_chain_based_gpde(
    token_pair_pde: torch.Tensor,
    contact_probs: torch.Tensor,
    asym_id: torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    asym_id, n_chain = _remap_asym_id(asym_id)
    batch_shape = token_pair_pde.shape[:-2]
    device = token_pair_pde.device
    dtype = token_pair_pde.dtype

    def _cal_gpde(mask_1: torch.Tensor, mask_2: torch.Tensor) -> torch.Tensor:
        masked_cp = contact_probs[..., mask_1, :][..., mask_2]
        masked_pde = token_pair_pde[..., mask_1, :][..., mask_2]
        return (masked_pde * masked_cp).sum(dim=(-1, -2)) / (masked_cp.sum(dim=(-1, -2)) + eps)

    chain_gpde = torch.zeros(size=batch_shape + (n_chain,), device=device, dtype=dtype)
    for aid in range(n_chain):
        m = asym_id == aid
        chain_gpde[..., aid] = _cal_gpde(m, m)

    chain_pair_gpde = torch.zeros(
        size=batch_shape + (n_chain, n_chain), device=device, dtype=dtype
    )
    for aid_1 in range(n_chain):
        for aid_2 in range(n_chain):
            if aid_1 == aid_2:
                continue
            if aid_2 < aid_1:
                chain_pair_gpde[..., aid_1, aid_2] = chain_pair_gpde[..., aid_2, aid_1]
                continue
            chain_pair_gpde[..., aid_1, aid_2] = _cal_gpde(asym_id == aid_1, asym_id == aid_2)

    return {"chain_gpde": chain_gpde, "chain_pair_gpde": chain_pair_gpde}


def _calculate_chain_based_plddt(
    atom_plddt: torch.Tensor,
    asym_id: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
) -> dict[str, torch.Tensor]:
    asym_id, n_chain = _remap_asym_id(asym_id)
    atom_to_token_idx = atom_to_token_idx.long()
    asym_masks = {aid: (asym_id == aid) for aid in range(n_chain)}

    def _plddt_for_mask(token_mask: torch.Tensor) -> torch.Tensor:
        atom_mask = token_mask[atom_to_token_idx]
        return atom_plddt[:, atom_mask].mean(dim=-1)

    batch_shape = atom_plddt.shape[:-1]
    device = atom_plddt.device
    dtype = atom_plddt.dtype

    chain_plddt = torch.zeros(size=batch_shape + (n_chain,), device=device, dtype=dtype)
    for aid, mask in asym_masks.items():
        chain_plddt[:, aid] = _plddt_for_mask(mask)

    chain_pair_plddt = torch.zeros(
        size=batch_shape + (n_chain, n_chain), device=device, dtype=dtype
    )
    for aid_1 in range(n_chain):
        for aid_2 in range(n_chain):
            if aid_1 == aid_2:
                continue
            pair_mask = asym_masks[aid_1] | asym_masks[aid_2]
            chain_pair_plddt[:, aid_1, aid_2] = _plddt_for_mask(pair_mask)

    return {"chain_plddt": chain_plddt, "chain_pair_plddt": chain_pair_plddt}


def _calculate_af3_clash(
    pred_coordinate: torch.Tensor,
    asym_id: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
    atom_is_polymer: torch.Tensor,
    af3_clash_threshold: float = AF3_CLASH_THRESHOLD,
) -> torch.Tensor:
    """Compute per-sample AF3 inter-polymer-chain clash flag matching ``mol/metrics/clash.py``."""
    device = pred_coordinate.device
    coords = pred_coordinate.float()
    n_sample = int(coords.shape[0])
    asym_id, n_chains = _remap_asym_id(asym_id)
    atom_to_token_idx = atom_to_token_idx.long()
    is_poly_bool = atom_is_polymer.bool()

    chain_atom_masks: list[torch.Tensor] = []
    chain_is_polymer: list[bool] = []
    for aid in range(n_chains):
        atom_mask = (asym_id == aid)[atom_to_token_idx]
        chain_atom_masks.append(atom_mask)
        poly_flags = is_poly_bool[atom_mask]
        # Matches upstream Clash: polymer if atoms are polymer; skip ligand chains
        chain_is_polymer.append(bool(poly_flags.numel() > 0 and poly_flags.all().item()))

    has_clash = torch.zeros((n_sample,), device=device, dtype=torch.bool)
    for s in range(n_sample):
        sample_coords = coords[s]
        clashed = False
        for i in range(n_chains):
            if not chain_is_polymer[i]:
                continue
            mask_i = chain_atom_masks[i]
            n_i = int(mask_i.sum().item())
            coords_i = sample_coords[mask_i]
            for j in range(i + 1, n_chains):
                if not chain_is_polymer[j]:
                    continue
                mask_j = chain_atom_masks[j]
                n_j = int(mask_j.sum().item())
                coords_j = sample_coords[mask_j]
                dists = torch.cdist(coords_i, coords_j)
                total_clash = int((dists < af3_clash_threshold).sum().item())
                rel_clash = total_clash / min(n_i, n_j)
                if total_clash > 100 or rel_clash > 0.5:
                    clashed = True
                    break
            if clashed:
                break
        has_clash[s] = clashed
    return has_clash


@torch.no_grad()
def compute_summary_confidence(
    pae_logits: torch.Tensor,
    plddt_logits: torch.Tensor,
    pde_logits: torch.Tensor,
    contact_probs: torch.Tensor,
    token_asym_id: torch.Tensor,
    token_has_frame: torch.Tensor,
    atom_coordinate: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
    atom_is_polymer: torch.Tensor,
    N_recycle: int = 20,
    af3_clash_threshold: float = AF3_CLASH_THRESHOLD,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor]]:
    """Compute per-sample summary confidence scores and full-data tensors.

    Matches upstream ``mol.model.sample_confidence.compute_full_data_and_summary`` with the
    exact Mol-1 bin definitions (``plddt: 0..1/50``, ``pde: 0..32/64``, ``pae: 0..32/64``,
    ``af3_clash_threshold: 1.1``).

    Returns:
        ``(summary_list, full_data)`` where:
        - ``summary_list``: list of length ``N_sample`` with per-sample dicts containing
          ``plddt`` (0..100), ``ptm``, ``iptm``, ``gpde``, ``has_clash``, ``disorder`` (0),
          ``ranking_score``, ``chain_ptm``, ``chain_iptm``, ``chain_plddt``, ``num_recycles``,
          and chain-pair breakdown keys.
        - ``full_data``: dict with ``atom_plddt [S, N_atom]``, ``token_pair_pae [S, N, N]``,
          ``token_pair_pde [S, N, N]``.
    """
    n_sample = int(pae_logits.size(0))
    if contact_probs.dim() == 2:
        contact_probs_batched = contact_probs.float().unsqueeze(0).expand(n_sample, -1, -1)
    elif contact_probs.dim() == 3:
        contact_probs_batched = contact_probs.float()
    else:
        raise ValueError(f"contact_probs must be 2D or 3D, got shape {tuple(contact_probs.shape)}")

    device = plddt_logits.device
    pae_logits = pae_logits.to(device=device)
    pde_logits = pde_logits.to(device=device)
    contact_probs_batched = contact_probs_batched.to(device=device)
    token_asym_id = token_asym_id.to(device=device)
    token_has_frame = token_has_frame.to(device=device)
    atom_coordinate = atom_coordinate.to(device=device)
    atom_to_token_idx = atom_to_token_idx.to(device=device).long()
    atom_is_polymer = atom_is_polymer.to(device=device)

    atom_is_ligand = (1 - atom_is_polymer.long()).long()
    token_is_ligand = (
        torch.zeros_like(token_asym_id.long()).scatter_add(0, atom_to_token_idx, atom_is_ligand)
        > 0
    )

    atom_plddt = _logits_to_score(
        plddt_logits, PLDDT_MIN_BIN, PLDDT_MAX_BIN, PLDDT_NO_BINS
    )  # [S, N_atom]
    token_pair_pde = _logits_to_score(
        pde_logits, PDE_MIN_BIN, PDE_MAX_BIN, PDE_NO_BINS
    )  # [S, N_token, N_token]
    token_pair_pae, pae_prob = _logits_to_score(
        pae_logits, PAE_MIN_BIN, PAE_MAX_BIN, PAE_NO_BINS, return_prob=True
    )  # [S, N_token, N_token], [S, N_token, N_token, 64]

    plddt = atom_plddt.mean(dim=-1) * 100.0
    gpde = (token_pair_pde * contact_probs_batched).sum(dim=(-1, -2)) / (
        contact_probs_batched.sum(dim=(-1, -2))
    )
    ptm = _calculate_ptm(pae_prob, token_has_frame)
    iptm = _calculate_iptm(pae_prob, token_has_frame, token_asym_id)

    chain_gpde_dict = _calculate_chain_based_gpde(
        token_pair_pde, contact_probs_batched, token_asym_id
    )
    chain_ptm_dict = _calculate_chain_based_ptm(
        pae_prob, token_has_frame, token_asym_id, token_is_ligand
    )
    chain_plddt_dict = _calculate_chain_based_plddt(atom_plddt, token_asym_id, atom_to_token_idx)

    has_clash = _calculate_af3_clash(
        atom_coordinate,
        token_asym_id,
        atom_to_token_idx,
        atom_is_polymer,
        af3_clash_threshold=af3_clash_threshold,
    )
    disorder = torch.zeros_like(ptm)
    ranking_score = 0.8 * iptm + 0.2 * ptm + 0.5 * disorder - 100.0 * has_clash.to(ptm.dtype)
    num_recycles_tensor = torch.tensor(N_recycle, device=atom_coordinate.device)

    batched_summary: dict[str, torch.Tensor] = {
        "plddt": plddt,
        "gpde": gpde,
        "ptm": ptm,
        "iptm": iptm,
        **chain_gpde_dict,
        **chain_ptm_dict,
        **chain_plddt_dict,
        "has_clash": has_clash,
        "disorder": disorder,
        "ranking_score": ranking_score,
    }

    summary_list: list[dict[str, Any]] = []
    for s in range(n_sample):
        entry: dict[str, Any] = {k: v[s] for k, v in batched_summary.items()}
        entry["num_recycles"] = num_recycles_tensor
        summary_list.append(entry)

    full_data: dict[str, torch.Tensor] = {
        "atom_plddt": atom_plddt,
        "token_pair_pae": token_pair_pae,
        "token_pair_pde": token_pair_pde,
    }
    return summary_list, full_data


# ---------------------------------------------------------------------------
# All-atom aligned RMSD & all-atom LDDT (matching mol/metrics/rmsd.py & lddt_metrics.py)
# ---------------------------------------------------------------------------


def compute_all_atom_aligned_rmsd(
    pred_coords: torch.Tensor,
    ref_coords: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute Kabsch SVD-aligned all-atom RMSD (Angstroms) with ``allowing_reflection=False``.

    Matches upstream ``mol.metrics.rmsd.self_aligned_rmsd``.
    Accepts 2D ``[N_atom, 3]`` (returns 0-D scalar tensor) or 3D+ ``[S, N_atom, 3]``
    (returns ``[S]``). If ``pred_coords`` is ``[S, N_atom, 3]`` and ``ref_coords`` is
    ``[N_atom, 3]``, ``ref_coords`` is broadcast across samples.
    """
    squeeze_out = False
    pred = pred_coords.to(torch.float64)
    ref = ref_coords.to(torch.float64)

    if pred.ndim == 2 and ref.ndim == 2:
        pred = pred.unsqueeze(0)
        ref = ref.unsqueeze(0)
        squeeze_out = True
    elif pred.ndim == 3 and ref.ndim == 2:
        ref = ref.unsqueeze(0).expand_as(pred)
    elif pred.ndim == 2 and ref.ndim == 3:
        pred = pred.unsqueeze(0).expand_as(ref)

    if pred.shape != ref.shape or pred.shape[-1] != 3:
        raise ValueError(
            f"pred_coords {tuple(pred_coords.shape)} and ref_coords {tuple(ref_coords.shape)} "
            "must match with trailing dim 3"
        )

    if mask is None:
        atom_mask = torch.ones(pred.shape[:-1], device=pred.device, dtype=torch.float64)
    else:
        atom_mask = mask.to(device=pred.device, dtype=torch.float64)
        if atom_mask.ndim == 1:
            atom_mask = atom_mask.unsqueeze(0).expand(pred.shape[:-1])

    pred_m = pred * atom_mask.unsqueeze(-1)
    ref_m = ref * atom_mask.unsqueeze(-1)

    n_valid = atom_mask.sum(dim=-1, keepdim=True).unsqueeze(-1)  # [..., 1, 1]
    pred_centroid = pred_m.sum(dim=-2, keepdim=True) / n_valid
    ref_centroid = ref_m.sum(dim=-2, keepdim=True) / n_valid
    pred_centered = pred_m - pred_centroid
    ref_centered = ref_m - ref_centroid

    h_mat = torch.matmul(
        (pred_centered * atom_mask.unsqueeze(-1)).transpose(-2, -1),
        ref_centered * atom_mask.unsqueeze(-1),
    )
    u, _, vh = torch.linalg.svd(h_mat)
    u_t = u.transpose(-1, -2)
    v = vh.transpose(-1, -2)

    det = torch.linalg.det(torch.matmul(v, u_t))
    det_sign = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    ones = torch.ones_like(det_sign)
    diag = torch.stack([ones, ones, det_sign], dim=-1)
    rot = torch.matmul(v, torch.matmul(torch.diag_embed(diag), u_t))

    aligned_pred = torch.matmul(pred_centered, rot.transpose(-1, -2)) + ref_centroid
    sq_err = ((aligned_pred - ref) ** 2).sum(dim=-1) * atom_mask
    rmsd_val = (sq_err.sum(dim=-1) / atom_mask.sum(dim=-1)).clamp_min(0.0).sqrt()

    out = rmsd_val.to(dtype=torch.float32)
    return out.squeeze(0) if squeeze_out else out


@torch.no_grad()
def compute_all_atom_lddt(
    pred_coords: torch.Tensor,
    ref_coords: torch.Tensor,
    inclusion_radius: float = 15.0,
    is_nucleotide_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-10,
    row_chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute AF3/Mol-1 all-atom LDDT at thresholds (0.5, 1.0, 2.0, 4.0) A.

    Matches upstream ``mol.metrics.lddt_metrics.LDDT`` while chunking over rows ``i`` so memory
    stays ``O(row_chunk_size * N_atom)`` even for large complexes.

    Pairs ``(i != j)`` are included when ``dist_ref(i, j) < radius_i``, where ``radius_i`` is
    ``30.0`` A if ``is_nucleotide_mask[i]`` is True, else ``inclusion_radius`` (default 15.0 A).
    """
    squeeze_out = False
    pred = pred_coords.float()
    ref = ref_coords.float()

    if pred.ndim == 2 and ref.ndim == 2:
        pred = pred.unsqueeze(0)
        ref = ref.unsqueeze(0)
        squeeze_out = True
    elif pred.ndim == 3 and ref.ndim == 2:
        ref = ref.unsqueeze(0).expand_as(pred)
    elif pred.ndim == 2 and ref.ndim == 3:
        pred = pred.unsqueeze(0).expand_as(ref)

    if pred.shape != ref.shape or pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError(
            f"pred_coords {tuple(pred_coords.shape)} and ref_coords {tuple(ref_coords.shape)} "
            "must be 2D [N_atom, 3] or 3D [S, N_atom, 3]"
        )

    n_sample, n_atom, _ = pred.shape
    device = pred.device

    if is_nucleotide_mask is not None:
        nuc_mask = is_nucleotide_mask.bool().to(device=device)
        if nuc_mask.shape != (n_atom,):
            raise ValueError(
                f"is_nucleotide_mask shape {tuple(nuc_mask.shape)} != ({n_atom},)"
            )
        row_radii = torch.where(
            nuc_mask,
            torch.full((n_atom,), 30.0, device=device, dtype=torch.float32),
            torch.full((n_atom,), float(inclusion_radius), device=device, dtype=torch.float32),
        )
    else:
        row_radii = torch.full(
            (n_atom,), float(inclusion_radius), device=device, dtype=torch.float32
        )

    results = torch.zeros((n_sample,), device=device, dtype=torch.float32)
    chunk = max(1, int(row_chunk_size))

    for s in range(n_sample):
        p_s = pred[s]  # [N_atom, 3]
        r_s = ref[s]  # [N_atom, 3]
        score_sum = 0.0
        pair_count = 0

        for start in range(0, n_atom, chunk):
            end = min(start + chunk, n_atom)
            d_ref = torch.cdist(r_s[start:end], r_s)  # [chunk_len, N_atom]
            radii_chunk = row_radii[start:end].unsqueeze(-1)  # [chunk_len, 1]
            valid = d_ref < radii_chunk

            # Exclude diagonal (i == j)
            row_ids = torch.arange(start, end, device=device)
            valid[torch.arange(end - start, device=device), row_ids] = False

            cnt = int(valid.sum().item())
            if cnt == 0:
                continue

            d_pred = torch.cdist(p_s[start:end], p_s)
            diff = torch.abs(d_pred[valid] - d_ref[valid])
            pair_scores = (
                (diff < 0.5).to(torch.float32)
                + (diff < 1.0).to(torch.float32)
                + (diff < 2.0).to(torch.float32)
                + (diff < 4.0).to(torch.float32)
            ) * 0.25
            score_sum += float(pair_scores.to(torch.float64).sum().item())
            pair_count += cnt

        results[s] = float(score_sum / (pair_count + eps)) if pair_count > 0 else 0.0

    return results.squeeze(0) if squeeze_out else results


# ---------------------------------------------------------------------------
# End-to-end parity evaluation
# ---------------------------------------------------------------------------


def _compute_pcc_f64(ref: torch.Tensor, actual: torch.Tensor) -> float:
    a = ref.detach().cpu().flatten().to(torch.float64)
    b = actual.detach().cpu().flatten().to(torch.float64)
    if torch.isnan(b).any() or torch.isinf(b).any():
        return float("nan")
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = torch.sqrt((a_c * a_c).sum() * (b_c * b_c).sum()).item()
    if denom == 0.0:
        return 1.0 if torch.allclose(a, b, atol=0.0, rtol=0.0) else 0.0
    return float((a_c * b_c).sum().item() / denom)


def _as_float(val: Any) -> float:
    if isinstance(val, torch.Tensor):
        return float(val.detach().cpu().item())
    return float(val)


def _extract_nucleotide_atom_mask(
    input_feature_dict: Optional[dict[str, Any]],
    n_atom: int,
) -> Optional[torch.Tensor]:
    if not input_feature_dict:
        return None
    is_dna = input_feature_dict.get("is_dna")
    is_rna = input_feature_dict.get("is_rna")
    if is_dna is None and is_rna is None:
        return None
    if is_dna is not None and is_rna is not None:
        nuc = is_dna.bool() | is_rna.bool()
    else:
        nuc = (is_dna if is_dna is not None else is_rna).bool()
    if nuc.ndim == 1 and int(nuc.shape[0]) == n_atom:
        return nuc
    if "atom_to_token_idx" in input_feature_dict:
        idx = input_feature_dict["atom_to_token_idx"].long()
        if idx.ndim == 1 and int(idx.shape[0]) == n_atom and int(nuc.shape[-1]) > int(idx.max().item()):
            return nuc[idx]
    return None


def evaluate_mol1_parity(
    pred_out: dict[str, Any],
    ref_out: dict[str, Any],
    input_feature_dict: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate end-to-end Mol-1 TTNN vs PyTorch reference parity against spec thresholds.

    Spec bars:
      - ``all_atom_rmsd_mean_angstrom <= 1.0``
      - ``lddt_mean >= 0.95``
      - ``plddt_mae <= 2.0`` (0-100 scale)
      - ``ptm_abs_diff <= 0.02``
      - ``iptm_abs_diff <= 0.02``
      - ``s_pcc >= 0.995`` and ``z_pcc >= 0.995`` when trunk tensors are present
    """
    result: dict[str, Any] = {}
    passed = True

    if pred_out.get("s_trunk") is not None and ref_out.get("s_trunk") is not None:
        s_pcc = _compute_pcc_f64(ref_out["s_trunk"], pred_out["s_trunk"])
        result["s_pcc"] = s_pcc
        passed = passed and (not math.isnan(s_pcc)) and (s_pcc >= 0.995)

    if pred_out.get("z_trunk") is not None and ref_out.get("z_trunk") is not None:
        z_pcc = _compute_pcc_f64(ref_out["z_trunk"], pred_out["z_trunk"])
        result["z_pcc"] = z_pcc
        passed = passed and (not math.isnan(z_pcc)) and (z_pcc >= 0.995)

    pred_coords = pred_out["coordinate"] if "coordinate" in pred_out else pred_out["coordinates"]
    ref_coords = ref_out["coordinate"] if "coordinate" in ref_out else ref_out["coordinates"]

    if pred_coords.ndim == 2:
        pred_coords = pred_coords.unsqueeze(0)
    if ref_coords.ndim == 2:
        ref_coords = ref_coords.unsqueeze(0)

    n_atom = int(pred_coords.shape[-2])
    nuc_mask = _extract_nucleotide_atom_mask(input_feature_dict, n_atom)

    rmsd_per = compute_all_atom_aligned_rmsd(pred_coords, ref_coords)
    rmsd_list = [float(x) for x in rmsd_per.detach().cpu().tolist()]
    rmsd_mean = float(sum(rmsd_list) / len(rmsd_list))
    rmsd_max = float(max(rmsd_list))

    lddt_per = compute_all_atom_lddt(
        pred_coords, ref_coords, is_nucleotide_mask=nuc_mask
    )
    lddt_list = [float(x) for x in lddt_per.detach().cpu().tolist()]
    lddt_mean = float(sum(lddt_list) / len(lddt_list))
    lddt_min = float(min(lddt_list))

    result.update(
        {
            "all_atom_rmsd_per_sample": rmsd_list,
            "all_atom_rmsd_mean_angstrom": rmsd_mean,
            "all_atom_rmsd_max_angstrom": rmsd_max,
            "lddt_per_sample": lddt_list,
            "lddt_mean": lddt_mean,
            "lddt_min": lddt_min,
        }
    )
    passed = passed and (rmsd_mean <= 1.0) and (lddt_mean >= 0.95)

    pred_conf = pred_out.get("summary_confidence")
    ref_conf = ref_out.get("summary_confidence")
    if pred_conf is not None and ref_conf is not None:
        if len(pred_conf) != len(ref_conf):
            raise ValueError(
                f"summary_confidence length mismatch: pred {len(pred_conf)} vs ref {len(ref_conf)}"
            )
        plddt_diffs = [
            abs(_as_float(p["plddt"]) - _as_float(r["plddt"]))
            for p, r in zip(pred_conf, ref_conf)
        ]
        ptm_diffs = [
            abs(_as_float(p["ptm"]) - _as_float(r["ptm"]))
            for p, r in zip(pred_conf, ref_conf)
        ]
        iptm_diffs = [
            abs(_as_float(p["iptm"]) - _as_float(r["iptm"]))
            for p, r in zip(pred_conf, ref_conf)
        ]

        plddt_mae = float(sum(plddt_diffs) / len(plddt_diffs))
        ptm_abs_diff = float(max(ptm_diffs))
        ptm_mae = float(sum(ptm_diffs) / len(ptm_diffs))
        iptm_abs_diff = float(max(iptm_diffs))
        iptm_mae = float(sum(iptm_diffs) / len(iptm_diffs))

        result.update(
            {
                "plddt_mae": plddt_mae,
                "plddt_per_sample_abs_diff": plddt_diffs,
                "ptm_abs_diff": ptm_abs_diff,
                "ptm_mae": ptm_mae,
                "iptm_abs_diff": iptm_abs_diff,
                "iptm_mae": iptm_mae,
            }
        )
        passed = (
            passed
            and (plddt_mae <= 2.0)
            and (ptm_abs_diff <= 0.02)
            and (iptm_abs_diff <= 0.02)
        )

    result["passed_spec"] = bool(passed)
    return result
