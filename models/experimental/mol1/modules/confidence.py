# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ConfidenceHead TTNN module for Mol-1 (AF3 Algorithm 31, lossless FP32 for N <= 2560)."""

from __future__ import annotations

from typing import Any, Optional

import torch

import ttnn
from models.experimental.mol1.modules.common import (
    MolLayerNormModule,
    MolLinear,
    ensure_mesh_device,
)
from models.experimental.mol1.modules.pairformer import TTPairformerStack
from models.experimental.mol1.ops.atom_ops import gather_rows_ttnn
from models.experimental.mol1.ops.common import TILE_SIZE, Mol1OpPrecision, round_up_tile, safe_deallocate
from models.experimental.mol1.ops.confidence_ops import (
    build_slot_bucket_plan,
    distance_bin_one_hot_ttnn,
    fp32_cdist_ttnn,
    indexed_slot_linear_ttnn,
)
from models.tt_dit.layers.module import Module, Parameter


def prepare_atom_to_token_idx(
    atom_to_token_idx: torch.Tensor,
    device,
) -> ttnn.Tensor:
    """Upload 1D ``atom_to_token_idx [N_atom]`` padded to a multiple of 32 for tiled ``gather_rows_ttnn``."""
    idx = atom_to_token_idx.detach().cpu().to(torch.int32).reshape(-1)
    n_atom = int(idx.numel())
    n_pad = round_up_tile(n_atom, TILE_SIZE)
    if n_pad > n_atom:
        idx = torch.cat([idx, torch.zeros(n_pad - n_atom, dtype=torch.int32)], dim=0)
    return ttnn.from_torch(
        idx,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )


def _unsqueeze_last_dim_tile(x: ttnn.Tensor) -> ttnn.Tensor:
    shape = tuple(int(d) for d in x.shape)
    owns_rm = x.layout != ttnn.ROW_MAJOR_LAYOUT
    x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if owns_rm else x
    x_u = ttnn.reshape(x_rm, (*shape, 1))
    out = ttnn.to_layout(x_u, ttnn.TILE_LAYOUT)
    if owns_rm:
        ttnn.deallocate(x_rm)
    return out


class TTConfidenceHead(Module):
    """Implements upstream ``mol.model.modules.confidence.ConfidenceHead`` (AF3 Alg. 31).

    Matches all upstream ``state_dict`` keys strictly (``load_torch_state_dict(..., strict=True)``):
      - ``linear_no_bias_s1``, ``linear_no_bias_s2``
      - ``lower_bins``, ``upper_bins``
      - ``linear_no_bias_d``, ``linear_no_bias_d_wo_onehot``
      - ``pairformer_stack`` (4-block FP32 ``TTPairformerStack``, ``c_z=448, c_s=384, H_pair=14``)
      - ``linear_no_bias_pae``, ``linear_no_bias_pde``
      - ``plddt_weight`` (split into 24 per-slot ``[c_s, b_plddt]`` TILE weights for zero-extra-FLOP slot bucketing)
      - ``resolved_weight`` (split into 24 per-slot ``[c_s, b_resolved]`` TILE weights)
      - ``input_strunk_ln``, ``pae_ln``, ``pde_ln``, ``plddt_ln``, ``resolved_ln``
    """

    def __init__(
        self,
        n_blocks: int = 4,
        c_s: int = 384,
        c_z: int = 448,
        c_s_inputs: int = 449,
        b_pae: int = 64,
        b_pde: int = 64,
        b_plddt: int = 50,
        b_resolved: int = 2,
        max_atoms_per_token: int = 24,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
        hidden_scale_up: bool = True,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        single_dtype: Optional[ttnn.DataType] = None,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.n_blocks = int(n_blocks)
        self.c_s = int(c_s)
        self.c_z = int(c_z)
        self.c_s_inputs = int(c_s_inputs)
        self.b_pae = int(b_pae)
        self.b_pde = int(b_pde)
        self.b_plddt = int(b_plddt)
        self.b_resolved = int(b_resolved)
        self.max_atoms_per_token = int(max_atoms_per_token)
        self.num_bins = len(torch.arange(distance_bin_start, distance_bin_end, distance_bin_step))
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.single_dtype = dtype if single_dtype is None else single_dtype
        # Keep input projections & residual stream in FP32 even when pairformer_stack runs in BF16
        # (matches the Trunk mixed-precision residual architecture: FP32 residual + BF16 heavy 2D ops).
        prep_dtype = ttnn.float32 if (dtype != ttnn.float32 and self.single_dtype == ttnn.float32) else dtype
        prep_hp = True if prep_dtype == ttnn.float32 else high_precision

        self.linear_no_bias_s1 = MolLinear(
            self.c_s_inputs, self.c_z, bias=False, mesh_device=mesh_device, dtype=prep_dtype, high_precision=prep_hp
        )
        self.linear_no_bias_s2 = MolLinear(
            self.c_s_inputs, self.c_z, bias=False, mesh_device=mesh_device, dtype=prep_dtype, high_precision=prep_hp
        )
        # Distance bin boundaries always stored in FP32 TILE [1, num_bins]
        self.lower_bins = Parameter(total_shape=[1, self.num_bins], device=mesh_device, dtype=ttnn.float32)
        self.upper_bins = Parameter(total_shape=[1, self.num_bins], device=mesh_device, dtype=ttnn.float32)

        self.linear_no_bias_d = MolLinear(
            self.num_bins, self.c_z, bias=False, mesh_device=mesh_device, dtype=prep_dtype, high_precision=prep_hp
        )
        self.linear_no_bias_d_wo_onehot = MolLinear(
            1, self.c_z, bias=False, mesh_device=mesh_device, dtype=prep_dtype, high_precision=prep_hp
        )

        self.pairformer_stack = TTPairformerStack(
            n_blocks=self.n_blocks,
            n_heads=16,
            c_z=self.c_z,
            c_s=self.c_s,
            num_intermediate_factor=4,
            hidden_scale_up=hidden_scale_up,
            mesh_device=mesh_device,
            dtype=dtype,
            single_dtype=self.single_dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

        # Output heads always run in FP32 (matching upstream autocast disabled lines 327-354)
        self.linear_no_bias_pae = MolLinear(
            self.c_z, self.b_pae, bias=False, mesh_device=mesh_device, dtype=ttnn.float32, high_precision=True
        )
        self.linear_no_bias_pde = MolLinear(
            self.c_z, self.b_pde, bias=False, mesh_device=mesh_device, dtype=ttnn.float32, high_precision=True
        )

        self._plddt_slot_names: list[str] = []
        self._resolved_slot_names: list[str] = []
        for k in range(self.max_atoms_per_token):
            pname = f"plddt_weight_{k}"
            rname = f"resolved_weight_{k}"
            setattr(
                self,
                pname,
                Parameter(total_shape=[self.c_s, self.b_plddt], device=mesh_device, dtype=ttnn.float32),
            )
            setattr(
                self,
                rname,
                Parameter(total_shape=[self.c_s, self.b_resolved], device=mesh_device, dtype=ttnn.float32),
            )
            self._plddt_slot_names.append(pname)
            self._resolved_slot_names.append(rname)

        self.input_strunk_ln = MolLayerNormModule(self.c_s, mesh_device=mesh_device, dtype=prep_dtype)
        self.pae_ln = MolLayerNormModule(self.c_z, mesh_device=mesh_device, dtype=ttnn.float32)
        self.pde_ln = MolLayerNormModule(self.c_z, mesh_device=mesh_device, dtype=ttnn.float32)
        self.plddt_ln = MolLayerNormModule(self.c_s, mesh_device=mesh_device, dtype=ttnn.float32)
        self.resolved_ln = MolLayerNormModule(self.c_s, mesh_device=mesh_device, dtype=ttnn.float32)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "lower_bins" in state:
            state["lower_bins"] = state["lower_bins"].detach().to(torch.float32).reshape(1, self.num_bins).contiguous()
        if "upper_bins" in state:
            state["upper_bins"] = state["upper_bins"].detach().to(torch.float32).reshape(1, self.num_bins).contiguous()
        if "plddt_weight" in state:
            w = state.pop("plddt_weight").detach().to(torch.float32)
            assert tuple(w.shape) == (self.max_atoms_per_token, self.c_s, self.b_plddt), (
                f"Unexpected plddt_weight shape {tuple(w.shape)}"
            )
            for k, name in enumerate(self._plddt_slot_names):
                state[name] = w[k].contiguous()
        if "resolved_weight" in state:
            w = state.pop("resolved_weight").detach().to(torch.float32)
            assert tuple(w.shape) == (self.max_atoms_per_token, self.c_s, self.b_resolved), (
                f"Unexpected resolved_weight shape {tuple(w.shape)}"
            )
            for k, name in enumerate(self._resolved_slot_names):
                state[name] = w[k].contiguous()

    def _plddt_slot_weights(self) -> list[ttnn.Tensor]:
        return [getattr(self, name).data for name in self._plddt_slot_names]

    def _resolved_slot_weights(self) -> list[ttnn.Tensor]:
        return [getattr(self, name).data for name in self._resolved_slot_names]

    def prepare_trunk_inputs(
        self,
        s_inputs: ttnn.Tensor,
        s_trunk: ttnn.Tensor,
        z_trunk: ttnn.Tensor,
        *,
        use_embedding: bool = True,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Compute shared ``(s_trunk_norm [N, c_s], z_base [N, N, c_z])`` once across samples."""
        s_clamped = ttnn.clip(s_trunk, -512.0, 512.0)
        s_norm = self.input_strunk_ln(s_clamped)
        ttnn.deallocate(s_clamped)

        # Match upstream confidence.py:203-206 EXACTLY:
        #   s1(s_inputs)[..., None, :, :] + s2(s_inputs)[..., None, :]
        #   -> s1 is [1, N, c_z], s2 is [N, 1, c_z]
        s1 = self.linear_no_bias_s1(s_inputs)
        s2 = self.linear_no_bias_s2(s_inputs)
        n_tok = int(s1.shape[-2])
        lead = tuple(int(d) for d in s1.shape)[:-2]

        # Adding a leading singleton dim before the last 2 tiled dims stays in TILE_LAYOUT directly.
        s1_3d = ttnn.reshape(s1, (*lead, 1, n_tok, self.c_z))

        s2_rm = ttnn.to_layout(s2, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(s2)
        s2_3d = ttnn.to_layout(ttnn.reshape(s2_rm, (*lead, n_tok, 1, self.c_z)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(s2_rm)

        z_init = ttnn.add(s1_3d, s2_3d)
        safe_deallocate(s1_3d, s1)
        ttnn.deallocate(s1)
        ttnn.deallocate(s2_3d)

        if use_embedding:
            z_base = ttnn.add(z_init, z_trunk)
            ttnn.deallocate(z_init)
        else:
            z_base = z_init
        return s_norm, z_base

    def forward_single_sample(
        self,
        *,
        s_trunk_norm: ttnn.Tensor,
        z_base: ttnn.Tensor,
        x_pred_rep_coords: ttnn.Tensor,
        atom_to_token_idx_ttnn: ttnn.Tensor,
        slot_plan: dict[str, Any],
        pair_mask: Optional[ttnn.Tensor] = None,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
        pair_transition_chunk_size: Optional[int] = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Run ConfidenceHead for one structure sample ``x_pred_rep_coords: [N_token, 3]``.

        Returns ``(plddt_pred [N_atom, 50], pae_pred [N, N, 64], pde_pred [N, N, 64], resolved_pred [N_atom, 2])``.
        """
        # 1. Exact FP32 pairwise representative-atom Euclidean distance & 39-bin one-hot.
        # Reuse dist_u [N, N, 1] between one-hot and linear_no_bias_d_wo_onehot, and accumulate
        # z_d1 into z_base BEFORE computing z_d2 to minimize peak DRAM at N=1218.
        dist = fp32_cdist_ttnn(x_pred_rep_coords)  # [N, N] FP32 TILE
        dist_u = _unsqueeze_last_dim_tile(dist)
        ttnn.deallocate(dist)
        dist_oh = distance_bin_one_hot_ttnn(
            dist_u,
            self.lower_bins.data,
            self.upper_bins.data,
            dist_unsqueezed=dist_u,
        )  # [N, N, 39] FP32 TILE
        d_dtype = self.linear_no_bias_d.dtype
        if d_dtype != ttnn.float32:
            dist_oh_in = ttnn.typecast(dist_oh, d_dtype)
            ttnn.deallocate(dist_oh)
            dist_oh = dist_oh_in

        z_d1 = self.linear_no_bias_d(dist_oh)
        ttnn.deallocate(dist_oh)
        z_step1 = ttnn.add(z_base, z_d1)
        ttnn.deallocate(z_d1)

        if d_dtype != ttnn.float32:
            dist_u_in = ttnn.typecast(dist_u, d_dtype)
            ttnn.deallocate(dist_u)
            dist_u = dist_u_in

        z_d2 = self.linear_no_bias_d_wo_onehot(dist_u)
        ttnn.deallocate(dist_u)

        z_in = ttnn.add(z_step1, z_d2)
        ttnn.deallocate(z_step1)
        ttnn.deallocate(z_d2)

        # 2. 4-block PairformerStack (FP32 for N <= 2560).
        # Default pair_transition_chunk_size=128 for large N in FP32 so [N, N, 4*c_z] (11.2 GB at N=1218)
        # never causes DRAM OOM.
        eff_pt_chunk = pair_transition_chunk_size
        if eff_pt_chunk is None and self.dtype == ttnn.float32 and int(z_in.shape[-2]) > 640:
            eff_pt_chunk = 128

        s_single, z_pair = self.pairformer_stack(
            s_trunk_norm,
            z_in,
            pair_mask=pair_mask,
            n_valid=n_valid,
            chunk_size=chunk_size,
            pairformer_transition_chunk_size=eff_pt_chunk,
        )
        ttnn.deallocate(z_in)

        # 3. Upcast to FP32 for output heads
        if z_pair.dtype != ttnn.float32:
            z_f32 = ttnn.typecast(z_pair, ttnn.float32)
            ttnn.deallocate(z_pair)
            z_pair = z_f32
        if s_single.dtype != ttnn.float32:
            s_f32 = ttnn.typecast(s_single, ttnn.float32)
            ttnn.deallocate(s_single)
            s_single = s_f32

        # 4. PAE & PDE heads
        pae_in = self.pae_ln(z_pair)
        pae_pred = self.linear_no_bias_pae(pae_in)
        ttnn.deallocate(pae_in)

        z_t = ttnn.permute(z_pair, (1, 0, 2), pad_value=0.0)
        z_sym = ttnn.add(z_pair, z_t)
        ttnn.deallocate(z_pair)
        ttnn.deallocate(z_t)
        pde_in = self.pde_ln(z_sym)
        ttnn.deallocate(z_sym)
        pde_pred = self.linear_no_bias_pde(pde_in)
        ttnn.deallocate(pde_in)

        # 5. pLDDT & resolved heads: if slot_plan has fused token_perm_idx_ttnn, run row-wise
        # LayerNorm at token granularity [N_tok, c_s] (~10x fewer rows!) and fuse token->atom
        # broadcast directly into the slot-bucket gather (100% mathematically identical).
        if slot_plan.get("token_perm_idx_ttnn") is not None:
            plddt_in_tok = self.plddt_ln(s_single)
            plddt_pred = indexed_slot_linear_ttnn(
                plddt_in_tok, self._plddt_slot_weights(), slot_plan, use_token_perm=True
            )
            ttnn.deallocate(plddt_in_tok)

            resolved_in_tok = self.resolved_ln(s_single)
            ttnn.deallocate(s_single)
            resolved_pred = indexed_slot_linear_ttnn(
                resolved_in_tok, self._resolved_slot_weights(), slot_plan, use_token_perm=True
            )
            ttnn.deallocate(resolved_in_tok)
        else:
            n_atom = int(slot_plan["n_atom"])
            a_atom = gather_rows_ttnn(
                atom_to_token_idx_ttnn,
                s_single,
                output_layout=ttnn.TILE_LAYOUT,
                valid_rows=n_atom,
            )
            ttnn.deallocate(s_single)

            plddt_in = self.plddt_ln(a_atom)
            plddt_pred = indexed_slot_linear_ttnn(plddt_in, self._plddt_slot_weights(), slot_plan)
            ttnn.deallocate(plddt_in)

            resolved_in = self.resolved_ln(a_atom)
            ttnn.deallocate(a_atom)
            resolved_pred = indexed_slot_linear_ttnn(resolved_in, self._resolved_slot_weights(), slot_plan)
            ttnn.deallocate(resolved_in)

        return plddt_pred, pae_pred, pde_pred, resolved_pred

    def forward(
        self,
        *,
        s_inputs: ttnn.Tensor,
        s_trunk: ttnn.Tensor,
        z_trunk: ttnn.Tensor,
        x_pred_rep_coords: ttnn.Tensor,
        atom_to_token_idx_ttnn: ttnn.Tensor,
        slot_plan: Optional[dict[str, Any]] = None,
        atom_to_tokatom_idx: Optional[torch.Tensor] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        use_embedding: bool = True,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
        pair_transition_chunk_size: Optional[int] = None,
        s_trunk_norm: Optional[ttnn.Tensor] = None,
        z_base: Optional[ttnn.Tensor] = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Run ConfidenceHead for single sample ``[N, 3]`` or multi-sample ``[S, N, 3]``."""
        owns_plan = False
        if slot_plan is None:
            assert atom_to_tokatom_idx is not None, "Either slot_plan or atom_to_tokatom_idx must be provided."
            slot_plan = build_slot_bucket_plan(
                atom_to_tokatom_idx,
                max_atoms_per_token=self.max_atoms_per_token,
                device=self.mesh_device,
            )
            owns_plan = True

        owns_trunk_prep = s_trunk_norm is None or z_base is None
        if owns_trunk_prep:
            s_trunk_norm, z_base = self.prepare_trunk_inputs(
                s_inputs, s_trunk, z_trunk, use_embedding=use_embedding
            )
        try:
            coords_shape = tuple(int(d) for d in x_pred_rep_coords.shape)
            if len(coords_shape) == 2:
                return self.forward_single_sample(
                    s_trunk_norm=s_trunk_norm,
                    z_base=z_base,
                    x_pred_rep_coords=x_pred_rep_coords,
                    atom_to_token_idx_ttnn=atom_to_token_idx_ttnn,
                    slot_plan=slot_plan,
                    pair_mask=pair_mask,
                    n_valid=n_valid,
                    chunk_size=chunk_size,
                    pair_transition_chunk_size=pair_transition_chunk_size,
                )

            if len(coords_shape) == 3:
                n_sample, n_tok, _ = coords_shape
                if n_sample == 1:
                    c_0_rm = (
                        ttnn.to_layout(x_pred_rep_coords, ttnn.ROW_MAJOR_LAYOUT)
                        if x_pred_rep_coords.layout != ttnn.ROW_MAJOR_LAYOUT
                        else x_pred_rep_coords
                    )
                    c_0 = ttnn.reshape(c_0_rm, (n_tok, 3))
                    try:
                        plddt_0, pae_0, pde_0, res_0 = self.forward_single_sample(
                            s_trunk_norm=s_trunk_norm,
                            z_base=z_base,
                            x_pred_rep_coords=c_0,
                            atom_to_token_idx_ttnn=atom_to_token_idx_ttnn,
                            slot_plan=slot_plan,
                            pair_mask=pair_mask,
                            n_valid=n_valid,
                            chunk_size=chunk_size,
                            pair_transition_chunk_size=pair_transition_chunk_size,
                        )
                    finally:
                        safe_deallocate(c_0, x_pred_rep_coords, c_0_rm)
                        safe_deallocate(c_0_rm, x_pred_rep_coords)
                    return (
                        ttnn.unsqueeze(plddt_0, 0),
                        ttnn.unsqueeze(pae_0, 0),
                        ttnn.unsqueeze(pde_0, 0),
                        ttnn.unsqueeze(res_0, 0),
                    )
                plddts, paes, pdes, resolveds = [], [], [], []
                for i in range(n_sample):
                    c_i_3d = ttnn.slice(x_pred_rep_coords, [i, 0, 0], [i + 1, n_tok, 3])
                    c_i_rm = ttnn.to_layout(c_i_3d, ttnn.ROW_MAJOR_LAYOUT) if c_i_3d.layout != ttnn.ROW_MAJOR_LAYOUT else c_i_3d
                    c_i = ttnn.reshape(c_i_rm, (n_tok, 3))
                    plddt_i, pae_i, pde_i, res_i = self.forward_single_sample(
                        s_trunk_norm=s_trunk_norm,
                        z_base=z_base,
                        x_pred_rep_coords=c_i,
                        atom_to_token_idx_ttnn=atom_to_token_idx_ttnn,
                        slot_plan=slot_plan,
                        pair_mask=pair_mask,
                        n_valid=n_valid,
                        chunk_size=chunk_size,
                        pair_transition_chunk_size=pair_transition_chunk_size,
                    )
                    safe_deallocate(c_i, x_pred_rep_coords, c_i_rm, c_i_3d)
                    safe_deallocate(c_i_rm, x_pred_rep_coords, c_i_3d)
                    safe_deallocate(c_i_3d, x_pred_rep_coords)
                    plddts.append(ttnn.unsqueeze(plddt_i, 0))
                    paes.append(ttnn.unsqueeze(pae_i, 0))
                    pdes.append(ttnn.unsqueeze(pde_i, 0))
                    resolveds.append(ttnn.unsqueeze(res_i, 0))

                plddt_all = ttnn.concat(plddts, dim=0)
                pae_all = ttnn.concat(paes, dim=0)
                pde_all = ttnn.concat(pdes, dim=0)
                res_all = ttnn.concat(resolveds, dim=0)
                for lst in (plddts, paes, pdes, resolveds):
                    for t in lst:
                        ttnn.deallocate(t)
                return plddt_all, pae_all, pde_all, res_all

            raise ValueError(f"Expected x_pred_rep_coords rank 2 or 3, got shape {coords_shape}")
        finally:
            if owns_trunk_prep:
                ttnn.deallocate(s_trunk_norm)
                ttnn.deallocate(z_base)
            if owns_plan:
                for k in ("perm_idx_ttnn", "inv_perm_idx_ttnn", "token_perm_idx_ttnn"):
                    if slot_plan.get(k) is not None:
                        ttnn.deallocate(slot_plan[k])
