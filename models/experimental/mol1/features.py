# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch host preprocessing, diffusion noise, checkpoint, and mmCIF helpers for Mol-1.

Matches upstream ``molence/Mol-1`` math without requiring optional host featurization packages
(``biotite``, ``rdkit``, ``ml_collections``, or ``optree``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.spatial.transform import Rotation as _ScipyRotation
except ImportError:  # pragma: no cover - fallback tested directly
    _ScipyRotation = None


# ---------------------------------------------------------------------------
# Tensor layout helpers (matching upstream mol/model/utils.py & primitives.py)
# ---------------------------------------------------------------------------


def _expand_at_dim(x: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    """Insert a dimension at ``dim`` and expand it to size ``n``."""
    x = x.unsqueeze(dim=dim)
    if dim < 0:
        dim = x.dim() + dim
    before_shape = x.shape[:dim]
    after_shape = x.shape[dim + 1 :]
    return x.expand(*before_shape, n, *after_shape)


def _pad_at_dim(
    x: torch.Tensor,
    dim: int,
    pad_length: Sequence[int],
    value: float = 0.0,
) -> torch.Tensor:
    """Pad tensor ``x`` along ``dim`` with ``(pad_left, pad_right)``."""
    n_dim = len(x.shape)
    if dim < 0:
        dim = n_dim + dim

    pad = (int(pad_length[0]), int(pad_length[1]))
    if pad == (0, 0):
        return x
    k = n_dim - (dim + 1)
    if k > 0:
        pad = (*((0, 0) * k), *pad)
    return F.pad(x, pad=pad, value=value)


def _reshape_at_dim(
    x: torch.Tensor,
    dim: int,
    target_shape: Sequence[int],
) -> torch.Tensor:
    """Reshape dimension ``dim`` of ``x`` to ``target_shape``."""
    n_dim = len(x.shape)
    if dim < 0:
        dim = n_dim + dim

    new_shape = (*x.shape[:dim], *tuple(target_shape))
    if dim + 1 < n_dim:
        new_shape = (*new_shape, *x.shape[dim + 1 :])
    return x.reshape(new_shape)


def _move_final_dim_to_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Move the final dimension of ``x`` to ``dim``."""
    n_dim = len(x.shape)
    if dim < 0:
        dim = n_dim + dim
    if dim >= n_dim - 1:
        return x

    new_order = (n_dim - 1,)
    if dim > 0:
        new_order = tuple(range(dim)) + new_order
    if dim < n_dim - 1:
        new_order = new_order + tuple(range(dim, n_dim - 1))
    return x.permute(new_order)


def _optimized_concat_split(attn_bias: torch.Tensor, n_queries: int) -> torch.Tensor:
    """Reshape ``[..., D, E]`` into ``[..., n_queries, (D // n_queries) * E]``."""
    D = attn_bias.size(-2)
    E = attn_bias.size(-1)
    assert D % n_queries == 0
    num_splits = D // n_queries
    reshaped = attn_bias.reshape(*attn_bias.shape[:-2], num_splits, n_queries, E)
    permuted = reshaped.permute(*range(reshaped.dim() - 3), -2, -3, -1)
    return permuted.reshape(*attn_bias.shape[:-2], n_queries, num_splits * E)


def rearrange_qk_to_dense_trunk(
    q: Union[torch.Tensor, list[torch.Tensor]],
    k: Union[torch.Tensor, list[torch.Tensor]],
    dim_q: Union[int, list[int]],
    dim_k: Union[int, list[int]],
    n_queries: int = 32,
    n_keys: int = 128,
    compute_mask: bool = True,
) -> tuple[
    Union[torch.Tensor, list[torch.Tensor]],
    Union[torch.Tensor, list[torch.Tensor]],
    dict[str, Any],
]:
    """Rearrange ``q``/``k`` into dense local trunks matching upstream Mol-1 exactly."""
    assert n_keys >= n_queries, f"n_keys ({n_keys}) must be >= n_queries ({n_queries})"
    assert (n_queries & 0x01) == 0, f"n_queries must be even, got {n_queries}"
    assert (n_keys & 0x01) == 0, f"n_keys must be even, got {n_keys}"

    def _basic_checks(x: Union[torch.Tensor, list[torch.Tensor]], dim_x: Union[int, list[int]]):
        if isinstance(x, list):
            x_is_list = True
            assert isinstance(dim_x, list)
            dim_list = list(dim_x)
        else:
            x_is_list = False
            x = [x]
            dim_list = [int(dim_x)]
        n_x = x[0].size(dim_list[0])
        for i in range(len(dim_list)):
            if dim_list[i] < 0:
                dim_list[i] = len(x[i].shape) + dim_list[i]
            assert x[i].size(dim_list[i]) == n_x
        return x, dim_list, x_is_list, n_x, len(x)

    q_list, dim_q_list, q_is_list, n, num_q = _basic_checks(q, dim_q)
    k_list, dim_k_list, k_is_list, n_k, num_k = _basic_checks(k, dim_k)
    assert n == n_k

    n_trunks = int(math.ceil(n / n_queries))
    q_pad_length = n_trunks * n_queries - n

    q_new = [
        _pad_at_dim(q_list[i], dim=dim_q_list[i], pad_length=(0, q_pad_length))
        for i in range(num_q)
    ]
    q_trunked = [
        _reshape_at_dim(q_new[i], dim=dim_q_list[i], target_shape=(n_trunks, n_queries))
        for i in range(num_q)
    ]

    pad_left = (n_keys - n_queries) // 2
    pad_right = int((n_trunks - 0.5) * n_queries + n_keys / 2 - n + 0.5)

    k_new = [
        _pad_at_dim(k_list[i], dim=dim_k_list[i], pad_length=(pad_left, pad_right))
        for i in range(num_k)
    ]
    k_trunked = [
        k_new[i].unfold(dim_k_list[i], size=n_keys, step=n_queries)
        for i in range(num_k)
    ]
    k_trunked = [
        _move_final_dim_to_dim(k_trunked[i], dim=dim_k_list[i] + 1)
        for i in range(num_k)
    ]

    if compute_mask:
        pad_mask = q_list[0].new_ones(
            *(1,) * len(q_list[0].shape[:-2]),
            n + q_pad_length,
            n + pad_left + pad_right,
            requires_grad=False,
        )
        pad_mask[..., :n, :pad_left] = 0
        pad_mask[..., :n, (pad_left + n) :] = 0
        pad_mask[..., n:, :] = 0

        concat_split_data = _optimized_concat_split(pad_mask, n_queries)
        pad_mask_trunked = (
            concat_split_data.unfold(
                -1, n_keys, pad_mask.size(-1) + n_queries
            ).transpose(-2, -3)
        ).bool()
    else:
        pad_mask_trunked = None

    q_out: Union[torch.Tensor, list[torch.Tensor]] = q_trunked if q_is_list else q_trunked[0]
    k_out: Union[torch.Tensor, list[torch.Tensor]] = k_trunked if k_is_list else k_trunked[0]

    padding_info: dict[str, Any] = {
        "mask_trunked": pad_mask_trunked,
        "q_pad": q_pad_length,
        "k_pad": (pad_left, pad_right),
        "k_pad_left": pad_left,
        "k_pad_right": pad_right,
        "n_trunks": n_trunks,
        "n_queries": n_queries,
        "n_keys": n_keys,
        "n_atom": n,
    }
    return q_out, k_out, padding_info


# ---------------------------------------------------------------------------
# Relative position encoding & local atom pair preprocessing
# ---------------------------------------------------------------------------


def generate_relp(
    input_feature_dict: dict[str, Any],
    r_max: int = 32,
    s_max: int = 2,
) -> dict[str, Any]:
    """Compute relative position one-hot feature ``relp`` (AF3 Algorithm 3).

    Matches upstream ``mol.model.modules.embedders.RelativePositionEncoding.generate_relp``
    exactly, writing float32 ``input_feature_dict["relp"]`` with shape
    ``[..., N_token, N_token, 4 * r_max + 2 * s_max + 7]`` (139 for defaults).
    """
    with torch.no_grad():
        asym_id = input_feature_dict["asym_id"].long()
        residue_index = input_feature_dict["residue_index"].long()
        entity_id = input_feature_dict["entity_id"].long()
        token_index = input_feature_dict["token_index"].long()
        sym_id = input_feature_dict["sym_id"].long()

        b_same_chain = (
            asym_id[..., :, None] == asym_id[..., None, :]
        ).long()  # [..., N_token, N_token]
        b_same_residue = (
            residue_index[..., :, None] == residue_index[..., None, :]
        ).long()  # [..., N_token, N_token]
        b_same_entity = (
            entity_id[..., :, None] == entity_id[..., None, :]
        ).long()  # [..., N_token, N_token]

        d_residue = torch.clip(
            input=residue_index[..., :, None] - residue_index[..., None, :] + r_max,
            min=0,
            max=2 * r_max,
        ) * b_same_chain + (1 - b_same_chain) * (2 * r_max + 1)
        a_rel_pos = F.one_hot(d_residue, 2 * (r_max + 1))

        d_token = torch.clip(
            input=token_index[..., :, None] - token_index[..., None, :] + r_max,
            min=0,
            max=2 * r_max,
        ) * b_same_chain * b_same_residue + (1 - b_same_chain * b_same_residue) * (
            2 * r_max + 1
        )
        a_rel_token = F.one_hot(d_token, 2 * (r_max + 1))

        d_chain = torch.clip(
            input=sym_id[..., :, None] - sym_id[..., None, :] + s_max,
            min=0,
            max=2 * s_max,
        ) * b_same_entity + (1 - b_same_entity) * (2 * s_max + 1)
        a_rel_chain = F.one_hot(d_chain, 2 * (s_max + 1))

        relp = torch.cat(
            [a_rel_pos, a_rel_token, b_same_entity[..., None], a_rel_chain],
            dim=-1,
        ).float()
        input_feature_dict["relp"] = relp
    return input_feature_dict


def update_input_feature_dict(
    input_feature_dict: dict[str, Any],
    n_queries: int = 32,
    n_keys: int = 128,
) -> dict[str, Any]:
    """Compute local atom pair features ``d_lm``, ``v_lm``, and ``pad_info`` (AF3 Alg. 5 lines 1-3).

    Matches upstream ``mol.model.mol.update_input_feature_dict`` exactly.
    """
    with torch.no_grad():
        q_trunked_list, k_trunked_list, pad_info = rearrange_qk_to_dense_trunk(
            q=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            k=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            dim_q=[-2, -1],
            dim_k=[-2, -1],
            n_queries=n_queries,
            n_keys=n_keys,
            compute_mask=True,
        )
        d_lm = (
            q_trunked_list[0][..., None, :] - k_trunked_list[0][..., None, :, :]
        )  # [..., n_trunks, n_queries, n_keys, 3]
        v_lm = (
            q_trunked_list[1][..., None].int() == k_trunked_list[1][..., None, :].int()
        ).unsqueeze(dim=-1)  # [..., n_trunks, n_queries, n_keys, 1]

        input_feature_dict["d_lm"] = d_lm
        input_feature_dict["v_lm"] = v_lm
        input_feature_dict["pad_info"] = pad_info
    return input_feature_dict


# ---------------------------------------------------------------------------
# Diffusion noise scheduler & SO(3) rigid augmentation
# ---------------------------------------------------------------------------


class InferenceNoiseScheduler:
    """EDM-style noise-level schedule matching upstream ``mol.model.generator.InferenceNoiseScheduler``."""

    def __init__(
        self,
        s_max: float = 160.0,
        s_min: float = 4e-4,
        rho: float = 7.0,
        sigma_data: float = 16.0,
    ) -> None:
        self.sigma_data = sigma_data
        self.s_max = s_max
        self.s_min = s_min
        self.rho = rho

    def __call__(
        self,
        N_step: int = 200,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return noise levels of shape ``[N_step + 1]`` with final step set to 0."""
        step_size = 1.0 / N_step
        step_indices = torch.arange(N_step + 1, device=device, dtype=dtype)
        t_step_list = (
            self.sigma_data
            * (
                self.s_max ** (1.0 / self.rho)
                + step_indices
                * step_size
                * (self.s_min ** (1.0 / self.rho) - self.s_max ** (1.0 / self.rho))
            )
            ** self.rho
        )
        t_step_list[..., -1] = 0
        return t_step_list


def _uniform_random_rotation_torch_qr(
    n_sample: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Pure-PyTorch uniform Haar SO(3) rotation sampler via QR decomposition (Mezzadri 2007)."""
    a = torch.randn((n_sample, 3, 3), dtype=torch.float64, generator=generator)
    q, r = torch.linalg.qr(a)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    q = q * signs.unsqueeze(-2)
    det = torch.linalg.det(q)
    neg = det < 0
    if neg.any():
        q = q.clone()
        q[neg, :, 0] = -q[neg, :, 0]
    return q.to(dtype=torch.float32)


def uniform_random_rotation(
    N_sample: int = 1,
    rng: Optional[np.random.Generator] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Generate ``N_sample`` uniform random SO(3) rotation matrices of shape ``[N_sample, 3, 3]``."""
    if _ScipyRotation is not None:
        rotation = _ScipyRotation.random(num=N_sample, random_state=rng)
        return torch.from_numpy(np.asarray(rotation.as_matrix(), dtype=np.float32)).reshape(
            N_sample, 3, 3
        )
    return _uniform_random_rotation_torch_qr(N_sample, generator=generator)


def rot_vec_mul(r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Apply rotation matrix ``r [..., 3, 3]`` to vector ``t [..., 3]`` in float32.

    Matches upstream ``mol.model.utils.rot_vec_mul`` exactly.
    """
    if t.dtype != torch.float32:
        t = t.to(dtype=torch.float32)
    if r.dtype != torch.float32:
        r = r.to(dtype=torch.float32)

    x, y, z = torch.unbind(input=t, dim=-1)
    return torch.stack(
        tensors=[
            r[..., 0, 0] * x + r[..., 0, 1] * y + r[..., 0, 2] * z,
            r[..., 1, 0] * x + r[..., 1, 1] * y + r[..., 1, 2] * z,
            r[..., 2, 0] * x + r[..., 2, 1] * y + r[..., 2, 2] * z,
        ],
        dim=-1,
    )


def centre_random_augmentation(
    x_input_coords: torch.Tensor,
    N_sample: int = 1,
    s_trans: float = 1.0,
    centre_only: bool = False,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
    rot_matrix: Optional[torch.Tensor] = None,
    trans_vector: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Center coordinates and apply random (or pre-supplied) SO(3) rotation and translation.

    Matches upstream ``mol.model.utils.centre_random_augmentation`` (AF3 Algorithm 19)
    exactly, with optional ``rot_matrix [..., N_sample, 3, 3]`` and
    ``trans_vector [..., N_sample, 3]`` for deterministic fixed-noise parity tests.
    When ``N_sample == 1``, ``rot_matrix`` of shape ``[..., 3, 3]`` and ``trans_vector``
    of shape ``[..., 3]`` are also accepted and unsqueezed automatically.
    """
    N_atom = x_input_coords.size(-2)
    device = x_input_coords.device

    if mask is None:
        x_centered = x_input_coords - torch.mean(input=x_input_coords, dim=-2, keepdim=True)
    else:
        center = (x_input_coords * mask.unsqueeze(dim=-1)).sum(dim=-2) / (
            mask.sum(dim=-1, keepdim=True) + eps
        )
        x_centered = x_input_coords - center.unsqueeze(dim=-2)

    # Expand to [..., N_sample, N_atom, 3]
    x_expanded = _expand_at_dim(x_centered, dim=-3, n=N_sample)
    if centre_only:
        return x_expanded

    batch_size_shape = x_expanded.shape[:-3]
    expected_rot_shape = (*batch_size_shape, N_sample, 3, 3)
    expected_trans_shape = (*batch_size_shape, N_sample, 3)

    if rot_matrix is None:
        N_augment = torch.numel(x_expanded[..., 0, 0])
        rot = (
            uniform_random_rotation(N_sample=N_augment)
            .to(device=device)
            .reshape(expected_rot_shape)
            .detach()
        )
    else:
        rot = rot_matrix.to(device=device)
        if N_sample == 1 and tuple(rot.shape) == (*batch_size_shape, 3, 3):
            rot = rot.unsqueeze(dim=-3)
        if tuple(rot.shape) != expected_rot_shape:
            raise ValueError(
                f"rot_matrix shape {tuple(rot.shape)} does not match expected {expected_rot_shape}"
            )

    if trans_vector is None:
        trans = s_trans * torch.randn(size=expected_trans_shape, device=device)
    else:
        trans = trans_vector.to(device=device)
        if N_sample == 1 and tuple(trans.shape) == (*batch_size_shape, 3):
            trans = trans.unsqueeze(dim=-2)
        if tuple(trans.shape) != expected_trans_shape:
            raise ValueError(
                f"trans_vector shape {tuple(trans.shape)} does not match expected {expected_trans_shape}"
            )

    x_augment_coords = (
        rot_vec_mul(
            r=_expand_at_dim(rot, dim=-3, n=N_atom),
            t=x_expanded,
        )
        + trans[..., None, :]
    )

    if mask is not None:
        x_augment_coords = x_augment_coords * mask[..., None, :, None]
    return x_augment_coords


@dataclass
class DiffusionNoisePack:
    """Deterministic pre-sampled noise tensors for fixed-noise diffusion parity runs."""

    x_init: torch.Tensor  # [N_sample, N_atom, 3]
    rot_matrices: torch.Tensor  # [N_step, N_sample, 3, 3]
    trans_vectors: torch.Tensor  # [N_step, N_sample, 3]
    step_noise: torch.Tensor  # [N_step, N_sample, N_atom, 3]

    @classmethod
    def from_seed(
        cls,
        n_step: int,
        n_sample: int,
        n_atom: int,
        seed: int = 101,
    ) -> "DiffusionNoisePack":
        """Create a deterministic ``DiffusionNoisePack`` from ``seed``."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        rng = np.random.default_rng(seed)

        x_init = torch.randn((n_sample, n_atom, 3), generator=gen, dtype=torch.float32)
        rot_matrices = uniform_random_rotation(
            N_sample=n_step * n_sample,
            rng=rng,
            generator=gen,
        ).reshape(n_step, n_sample, 3, 3)
        trans_vectors = torch.randn((n_step, n_sample, 3), generator=gen, dtype=torch.float32)
        step_noise = torch.randn(
            (n_step, n_sample, n_atom, 3), generator=gen, dtype=torch.float32
        )
        return cls(
            x_init=x_init,
            rot_matrices=rot_matrices,
            trans_vectors=trans_vectors,
            step_noise=step_noise,
        )


# ---------------------------------------------------------------------------
# Checkpoint loading & mmCIF serialization
# ---------------------------------------------------------------------------


def load_mol1_checkpoint_state_dict(path: Union[str, Path]) -> dict[str, torch.Tensor]:
    """Load a Mol-1 PyTorch checkpoint, unwrap ``model``/``state_dict``, and strip ``module.``."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            raw_state = ckpt["model"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            raw_state = ckpt["state_dict"]
        else:
            raw_state = ckpt
    else:
        raise TypeError(f"Unsupported checkpoint object type: {type(ckpt).__name__}")

    state_dict: dict[str, torch.Tensor] = {}
    for k, v in raw_state.items():
        clean_key = k[7:] if k.startswith("module.") else k
        state_dict[clean_key] = v
    return state_dict


def _format_cif_token(value: Any) -> str:
    """Format a scalar value as a valid single-line mmCIF data item."""
    s = str(value).strip()
    if not s:
        return "?"
    needs_quotes = any(ch.isspace() for ch in s) or s[0] in {"_", "#", "$", "[", "]", ";"}
    if "'" in s:
        if '"' in s:
            s = s.replace('"', "")
        return f'"{s}"'
    if '"' in s or needs_quotes:
        return f"'{s}'"
    return s


def _to_sequence(value: Any) -> list[Any]:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value)


def write_cif_structure(
    output_path: Union[str, Path],
    coords: torch.Tensor,
    atom_metadata: dict[str, Any],
    b_factors: Optional[torch.Tensor] = None,
    entry_id: str = "mol1_pred",
) -> Path:
    """Write predicted all-atom coordinates and metadata to a standard mmCIF file."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    coords_arr = (
        coords.detach().cpu().to(torch.float32).numpy()
        if isinstance(coords, torch.Tensor)
        else np.asarray(coords, dtype=np.float32)
    )
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"coords must have shape [N_atom, 3], got {coords_arr.shape}")
    n_atom = int(coords_arr.shape[0])

    atom_names = _to_sequence(atom_metadata["atom_name"])
    res_names = _to_sequence(atom_metadata["res_name"])
    res_ids = _to_sequence(atom_metadata["res_id"])
    chain_ids = _to_sequence(atom_metadata["chain_id"])
    elements = _to_sequence(atom_metadata["element"])
    hetero = (
        _to_sequence(atom_metadata["hetero"])
        if "hetero" in atom_metadata and atom_metadata["hetero"] is not None
        else [False] * n_atom
    )

    for name, seq in (
        ("atom_name", atom_names),
        ("res_name", res_names),
        ("res_id", res_ids),
        ("chain_id", chain_ids),
        ("element", elements),
        ("hetero", hetero),
    ):
        if len(seq) != n_atom:
            raise ValueError(
                f"atom_metadata['{name}'] length ({len(seq)}) != N_atom ({n_atom})"
            )

    if b_factors is not None:
        b_arr = (
            b_factors.detach().cpu().to(torch.float32).numpy()
            if isinstance(b_factors, torch.Tensor)
            else np.asarray(b_factors, dtype=np.float32)
        )
        if b_arr.shape != (n_atom,):
            raise ValueError(f"b_factors must have shape [{n_atom}], got {b_arr.shape}")
    else:
        b_arr = np.zeros((n_atom,), dtype=np.float32)

    lines: list[str] = [
        f"data_{entry_id}",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]

    for i in range(n_atom):
        group_pdb = "HETATM" if bool(hetero[i]) else "ATOM"
        elem = _format_cif_token(str(elements[i]).strip())
        atom_id = _format_cif_token(atom_names[i])
        comp_id = _format_cif_token(res_names[i])
        asym_id = _format_cif_token(chain_ids[i])
        seq_id = _format_cif_token(int(res_ids[i]))
        x, y, z = float(coords_arr[i, 0]), float(coords_arr[i, 1]), float(coords_arr[i, 2])
        bfac = float(b_arr[i])
        lines.append(
            f"{group_pdb} {i + 1} {elem} {atom_id} {comp_id} {asym_id} {seq_id} "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 {bfac:.2f} {seq_id} {asym_id} 1"
        )

    lines.append("#")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
