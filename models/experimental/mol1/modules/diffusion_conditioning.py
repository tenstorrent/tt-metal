# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DiffusionConditioning (AF3 Algorithm 21) TTNN module for Mol-1.

Matches upstream ``mol.model.modules.diffusion.DiffusionConditioning`` exactly in FP32
with ``strict=True`` state-dict loading and row-chunked pair conditioning support so
``[N, N, 2 * c_z]`` FP32 tensors are never materialized at full scale.
"""

from __future__ import annotations

from typing import Optional

import ttnn
from models.experimental.mol1.modules.common import (
    MolLayerNormModule,
    MolLinear,
    MolTransition,
    ensure_mesh_device,
)
from models.experimental.mol1.modules.embedders import (
    TTFourierEmbedding,
    TTRelativePositionEncoding,
)
from models.experimental.mol1.ops.common import TILE_SIZE, Mol1OpPrecision, safe_deallocate
from models.tt_dit.layers.module import Module


class TTDiffusionConditioning(Module):
    """Implements upstream ``mol.model.modules.diffusion.DiffusionConditioning`` (AF3 Alg. 21).

    Exact upstream state-dict keys:
      - ``relpe.linear_no_bias.weight``
      - ``layernorm_z.weight``
      - ``linear_no_bias_z.weight``
      - ``transition_z1.*``, ``transition_z2.*``
      - ``layernorm_s.weight`` (width ``c_s + c_s_inputs = 833``)
      - ``linear_no_bias_s.weight``
      - ``fourier_embedding.w``, ``fourier_embedding.b``
      - ``layernorm_n.weight``
      - ``linear_no_bias_n.weight``
      - ``transition_s1.*``, ``transition_s2.*``
    """

    def __init__(
        self,
        sigma_data: float = 16.0,
        c_z: int = 448,
        c_s: int = 384,
        c_s_inputs: int = 449,
        c_noise_embedding: int = 256,
        *,
        r_max: int = 32,
        s_max: int = 2,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.sigma_data = float(sigma_data)
        self.c_z = int(c_z)
        self.c_s = int(c_s)
        self.c_s_inputs = int(c_s_inputs)
        self.c_noise_embedding = int(c_noise_embedding)
        self.mesh_device = mesh_device
        self.dtype = dtype

        # Lines 1-5: Pair conditioning
        self.relpe = TTRelativePositionEncoding(
            r_max=r_max,
            s_max=s_max,
            c_z=self.c_z,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        self.layernorm_z = MolLayerNormModule(
            2 * self.c_z,
            create_scale=True,
            create_offset=False,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.linear_no_bias_z = MolLinear(
            2 * self.c_z,
            self.c_z,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.transition_z1 = MolTransition(
            self.c_z,
            n=2,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.transition_z2 = MolTransition(
            self.c_z,
            n=2,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

        # Lines 6-7: Single conditioning (width c_s + c_s_inputs = 833, non-32-aligned)
        self.layernorm_s = MolLayerNormModule(
            self.c_s + self.c_s_inputs,
            create_scale=True,
            create_offset=False,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.linear_no_bias_s = MolLinear(
            self.c_s + self.c_s_inputs,
            self.c_s,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

        # Lines 8-9: Noise level Fourier embedding (always FP32 to avoid cos(2*pi*phase) BF16 aliasing)
        self.fourier_embedding = TTFourierEmbedding(
            c=self.c_noise_embedding,
            mesh_device=mesh_device,
            dtype=ttnn.float32,
        )
        self.layernorm_n = MolLayerNormModule(
            self.c_noise_embedding,
            create_scale=True,
            create_offset=False,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.linear_no_bias_n = MolLinear(
            self.c_noise_embedding,
            self.c_s,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

        # Lines 10-12: Single transitions
        self.transition_s1 = MolTransition(
            self.c_s,
            n=2,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.transition_s2 = MolTransition(
            self.c_s,
            n=2,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def _cast_to_dtype(self, x: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        if x.dtype != self.dtype:
            return ttnn.typecast(x, self.dtype), True
        return x, False

    def _process_pair_slab(
        self,
        relp_slab: ttnn.Tensor,
        z_slab: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """Run pair conditioning on a full pair tensor or a row slab ``[..., R, N, c_z]``."""
        z_in, owns_z = self._cast_to_dtype(z_slab)
        relp_in, owns_relp = self._cast_to_dtype(relp_slab)

        relp_z = self.relpe(relp_in)
        if owns_relp:
            ttnn.deallocate(relp_in)

        # c_z=448 is a multiple of 32, so TILE_LAYOUT concat along dim=-1 works directly.
        if self.c_z % TILE_SIZE == 0:
            pair_cat = ttnn.concat([z_in, relp_z], dim=-1)
        else:
            z_rm = ttnn.to_layout(z_in, ttnn.ROW_MAJOR_LAYOUT)
            relp_rm = ttnn.to_layout(relp_z, ttnn.ROW_MAJOR_LAYOUT)
            cat_rm = ttnn.concat([z_rm, relp_rm], dim=-1)
            ttnn.deallocate(z_rm)
            ttnn.deallocate(relp_rm)
            pair_cat = ttnn.to_layout(cat_rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(cat_rm)

        if owns_z:
            ttnn.deallocate(z_in)
        ttnn.deallocate(relp_z)

        pair_norm = self.layernorm_z(pair_cat)
        ttnn.deallocate(pair_cat)

        pair_z = self.linear_no_bias_z(pair_norm)
        ttnn.deallocate(pair_norm)

        t1 = self.transition_z1(pair_z)
        pair_z1 = ttnn.add(pair_z, t1)
        ttnn.deallocate(pair_z)
        ttnn.deallocate(t1)

        t2 = self.transition_z2(pair_z1)
        pair_z2 = ttnn.add(pair_z1, t2)
        ttnn.deallocate(pair_z1)
        ttnn.deallocate(t2)
        return pair_z2

    def prepare_cache(
        self,
        relp_feature: ttnn.Tensor,
        z_trunk: ttnn.Tensor,
        row_chunk_size: Optional[int] = None,
    ) -> ttnn.Tensor:
        """Compute request-constant conditioned pair tensor ``pair_z`` ``[..., N, N, c_z]``.

        When ``row_chunk_size`` is set (e.g. ``128`` for large ``N``), processes complete row
        slabs ``[..., start:end, N, c_z]`` through ``relpe -> concat -> layernorm_z ->
        linear_no_bias_z -> transition_z1 -> transition_z2`` so the full ``[N, N, 2 * c_z]``
        FP32 tensor is never materialized in DRAM.
        """
        if row_chunk_size is None:
            if len(z_trunk.shape) >= 3 and int(z_trunk.shape[-3]) > 640:
                row_chunk_size = 256
            else:
                return self._process_pair_slab(relp_feature, z_trunk)

        if isinstance(row_chunk_size, bool) or int(row_chunk_size) <= 0:
            raise ValueError(f"row_chunk_size must be a positive integer or None, got {row_chunk_size!r}")
        chunk_sz = int(row_chunk_size)

        z_shape = tuple(int(d) for d in z_trunk.shape)
        relp_shape = tuple(int(d) for d in relp_feature.shape)
        if len(z_shape) < 3:
            raise ValueError(f"z_trunk must have rank >= 3, got shape {z_shape}")
        n_token = z_shape[-3]
        if n_token <= chunk_sz:
            return self._process_pair_slab(relp_feature, z_trunk)

        chunks: list[ttnn.Tensor] = []
        for start in range(0, n_token, chunk_sz):
            end = min(start + chunk_sz, n_token)

            z_starts = [0] * len(z_shape)
            z_ends = list(z_shape)
            z_starts[-3] = start
            z_ends[-3] = end

            r_starts = [0] * len(relp_shape)
            r_ends = list(relp_shape)
            r_starts[-3] = start
            r_ends[-3] = end

            z_slab = ttnn.slice(z_trunk, z_starts, z_ends, pad_value=0.0)
            relp_slab = ttnn.slice(relp_feature, r_starts, r_ends, pad_value=0.0)

            out_slab = self._process_pair_slab(relp_slab, z_slab)
            ttnn.deallocate(z_slab)
            ttnn.deallocate(relp_slab)
            chunks.append(out_slab)

        if len(chunks) == 1:
            return chunks[0]

        result = ttnn.concat(chunks, dim=-3)
        for c in chunks:
            ttnn.deallocate(c)
        return result

    def _compute_noise_conditioning(self, t_hat_noise_level: ttnn.Tensor) -> ttnn.Tensor:
        """Compute ``linear_no_bias_n(layernorm_n(fourier_embedding(log(t / sigma_data) / 4)))``.

        Args:
            t_hat_noise_level: Noise level tensor of shape ``[..., N_sample]``.

        Returns:
            Tensor of shape ``[..., N_sample, 1, c_s]`` in TILE_LAYOUT.
        """
        t_shape = tuple(int(d) for d in t_hat_noise_level.shape)
        if t_hat_noise_level.dtype != ttnn.float32:
            t_cast, owns_t_cast = ttnn.typecast(t_hat_noise_level, ttnn.float32), True
        else:
            t_cast, owns_t_cast = t_hat_noise_level, False

        # Reshape [..., N_sample] -> [..., N_sample, 1] in TILE_LAYOUT.
        if t_cast.layout != ttnn.ROW_MAJOR_LAYOUT:
            t_rm = ttnn.to_layout(t_cast, ttnn.ROW_MAJOR_LAYOUT)
            if owns_t_cast:
                ttnn.deallocate(t_cast)
            owns_t_rm = True
        else:
            t_rm = t_cast
            owns_t_rm = owns_t_cast

        t_col_rm = ttnn.reshape(t_rm, (*t_shape, 1))
        t_col = ttnn.to_layout(t_col_rm, ttnn.TILE_LAYOUT)
        safe_deallocate(t_col_rm, t_rm)
        if owns_t_rm:
            ttnn.deallocate(t_rm)

        # t_scaled = log(t_hat_noise_level / sigma_data) / 4.0
        t_div = ttnn.multiply(t_col, 1.0 / self.sigma_data)
        ttnn.deallocate(t_col)
        t_log = ttnn.log(t_div)
        ttnn.deallocate(t_div)
        t_scaled_dirty = ttnn.multiply(t_log, 0.25)
        ttnn.deallocate(t_log)

        # Round-trip through ROW_MAJOR to strip -inf produced by log(0.0) in implicit tile padding.
        t_scaled_rm = ttnn.to_layout(t_scaled_dirty, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(t_scaled_dirty)
        t_scaled = ttnn.to_layout(t_scaled_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(t_scaled_rm)

        noise_n = self.fourier_embedding(t_scaled)  # [..., N_sample, c_noise_embedding]
        ttnn.deallocate(t_scaled)

        noise_norm = self.layernorm_n(noise_n)
        ttnn.deallocate(noise_n)

        noise_proj = self.linear_no_bias_n(noise_norm)  # [..., N_sample, c_s]
        ttnn.deallocate(noise_norm)

        # Unsqueeze dim=-2 -> [..., N_sample, 1, c_s] via ROW_MAJOR reshape -> TILE_LAYOUT.
        noise_proj_rm = ttnn.to_layout(noise_proj, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(noise_proj)
        noise_exp_rm = ttnn.reshape(noise_proj_rm, (*t_shape, 1, self.c_s))
        noise_exp = ttnn.to_layout(noise_exp_rm, ttnn.TILE_LAYOUT)
        safe_deallocate(noise_exp_rm, noise_proj_rm)
        ttnn.deallocate(noise_proj_rm)
        return noise_exp

    def prepare_single_cache(
        self,
        s_inputs: ttnn.Tensor,
        s_trunk: ttnn.Tensor,
        *,
        use_conditioning: bool = True,
    ) -> ttnn.Tensor:
        """Precompute request-constant ``linear_no_bias_s(layernorm_s(cat([s_trunk, s_inputs])))``.

        Returns ``[..., 1, N, c_s]`` in TILE_LAYOUT ready for broadcast add with noise conditioning.
        """
        s_trunk_eff = s_trunk
        owns_s_trunk_eff = False
        if not use_conditioning:
            s_trunk_eff = ttnn.zeros_like(s_trunk)
            owns_s_trunk_eff = True

        s_trunk_cast, owns_s_trunk_cast = self._cast_to_dtype(s_trunk_eff)
        s_inputs_cast, owns_s_inputs_cast = self._cast_to_dtype(s_inputs)

        if s_trunk_cast.layout != ttnn.ROW_MAJOR_LAYOUT:
            s_trunk_rm = ttnn.to_layout(s_trunk_cast, ttnn.ROW_MAJOR_LAYOUT)
            owns_s_trunk_rm = True
        else:
            s_trunk_rm = s_trunk_cast
            owns_s_trunk_rm = False

        if s_inputs_cast.layout != ttnn.ROW_MAJOR_LAYOUT:
            s_inputs_rm = ttnn.to_layout(s_inputs_cast, ttnn.ROW_MAJOR_LAYOUT)
            owns_s_inputs_rm = True
        else:
            s_inputs_rm = s_inputs_cast
            owns_s_inputs_rm = False

        single_cat_rm = ttnn.concat([s_trunk_rm, s_inputs_rm], dim=-1)
        if owns_s_trunk_rm:
            ttnn.deallocate(s_trunk_rm)
        if owns_s_inputs_rm:
            ttnn.deallocate(s_inputs_rm)
        if owns_s_trunk_cast:
            ttnn.deallocate(s_trunk_cast)
        if owns_s_inputs_cast:
            ttnn.deallocate(s_inputs_cast)
        if owns_s_trunk_eff:
            ttnn.deallocate(s_trunk_eff)

        single_cat = ttnn.to_layout(single_cat_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(single_cat_rm)

        single_norm = self.layernorm_s(single_cat)
        ttnn.deallocate(single_cat)

        single_proj = self.linear_no_bias_s(single_norm)  # [..., N, c_s]
        ttnn.deallocate(single_norm)

        s_shape = tuple(int(d) for d in single_proj.shape)
        s_lead = s_shape[:-2]
        n_tokens = s_shape[-2]
        single_exp = ttnn.reshape(single_proj, (*s_lead, 1, n_tokens, self.c_s))
        safe_deallocate(single_proj, single_exp)
        return single_exp

    def forward(
        self,
        t_hat_noise_level: ttnn.Tensor,
        relp_feature: Optional[ttnn.Tensor],
        s_inputs: ttnn.Tensor,
        s_trunk: ttnn.Tensor,
        z_trunk: Optional[ttnn.Tensor],
        pair_z: Optional[ttnn.Tensor] = None,
        single_proj: Optional[ttnn.Tensor] = None,
        use_conditioning: bool = True,
        row_chunk_size: Optional[int] = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Run DiffusionConditioning (AF3 Algorithm 21).

        Args:
            t_hat_noise_level: ``[..., N_sample]`` noise level tensor.
            relp_feature: ``[..., N, N, 139]`` relative position features (required if ``pair_z is None``).
            s_inputs: ``[..., N, c_s_inputs]`` single input embeddings (width 449).
            s_trunk: ``[..., N, c_s]`` single trunk embeddings (width 384).
            z_trunk: ``[..., N, N, c_z]`` pair trunk embeddings (required if ``pair_z is None``).
            pair_z: Optional precomputed ``[..., N, N, c_z]`` from ``prepare_cache``.
            single_proj: Optional precomputed ``[..., N, c_s]`` or ``[..., 1, N, c_s]`` from
                ``prepare_single_cache`` (constant across all 200 denoising steps).
            use_conditioning: When ``False`` and ``pair_z is None``, zeros ``s_trunk`` and ``z_trunk``
                (matches upstream ``mol/model/modules/diffusion.py:193-201``).
            row_chunk_size: Optional row chunk size forwarded to ``prepare_cache`` when ``pair_z is None``.

        Returns:
            Tuple ``(single_s, pair_z)``:
              - ``single_s``: ``[..., N_sample, N, c_s]``
              - ``pair_z``: ``[..., N, N, c_z]``
        """
        use_cond_eff = True
        if pair_z is None:
            if relp_feature is None or z_trunk is None:
                raise ValueError("relp_feature and z_trunk must be provided when pair_z is None")
            z_trunk_eff = z_trunk
            owns_z_trunk_eff = False
            if not use_conditioning:
                use_cond_eff = False
                z_trunk_eff = ttnn.zeros_like(z_trunk)
                owns_z_trunk_eff = True
            pair_z = self.prepare_cache(relp_feature, z_trunk_eff, row_chunk_size=row_chunk_size)
            if owns_z_trunk_eff:
                ttnn.deallocate(z_trunk_eff)

        # Single conditioning: [..., 1, N, c_s] (cached across all 200 steps when provided)
        owns_single_exp = False
        if single_proj is not None:
            sp_shape = tuple(int(d) for d in single_proj.shape)
            if len(sp_shape) == len(s_inputs.shape):
                single_exp = ttnn.reshape(single_proj, (*sp_shape[:-2], 1, sp_shape[-2], self.c_s))
            else:
                single_exp = single_proj
        else:
            single_exp = self.prepare_single_cache(s_inputs, s_trunk, use_conditioning=use_cond_eff)
            owns_single_exp = True

        # Noise conditioning: [..., N_sample, 1, c_s]
        noise_exp = self._compute_noise_conditioning(t_hat_noise_level)

        # Broadcast add -> [..., N_sample, N, c_s]
        single_s = ttnn.add(single_exp, noise_exp)
        if owns_single_exp:
            ttnn.deallocate(single_exp)
        elif single_exp is not single_proj:
            safe_deallocate(single_exp, single_proj)
        ttnn.deallocate(noise_exp)

        t1 = self.transition_s1(single_s)
        single_s1 = ttnn.add(single_s, t1)
        ttnn.deallocate(single_s)
        ttnn.deallocate(t1)

        t2 = self.transition_s2(single_s1)
        single_s2 = ttnn.add(single_s1, t2)
        ttnn.deallocate(single_s1)
        ttnn.deallocate(t2)

        return single_s2, pair_z
