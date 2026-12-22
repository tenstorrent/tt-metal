# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Embedders and Trunk Recycling Init TTNN modules for Mol-1.

Includes:
- ``TTRelativePositionEncoding`` (AF3 Alg. 3 linear projection)
- ``TTFourierEmbedding`` (AF3 Alg. 22 cosine noise embedding)
- ``TTTrunkRecyclingInit`` (Mol trunk initial projection + recycling updates)
"""

from __future__ import annotations

import math

import torch

import ttnn
from models.experimental.mol1.modules.common import (
    MolLayerNormModule,
    MolLinear,
    ensure_mesh_device,
)
from models.tt_dit.layers.module import Module, Parameter


class TTRelativePositionEncoding(Module):
    """Implements upstream ``mol.model.modules.embedders.RelativePositionEncoding`` (AF3 Alg. 3)."""

    def __init__(
        self,
        r_max: int = 32,
        s_max: int = 2,
        c_z: int = 448,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.r_max = int(r_max)
        self.s_max = int(s_max)
        self.c_z = int(c_z)
        self.in_features = 4 * self.r_max + 2 * self.s_max + 7  # 139 for r_max=32, s_max=2
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.linear_no_bias = MolLinear(
            self.in_features,
            self.c_z,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )

    def forward(self, relp_feature: ttnn.Tensor) -> ttnn.Tensor:
        return self.linear_no_bias(relp_feature)


class TTFourierEmbedding(Module):
    """Implements upstream ``mol.model.modules.embedders.FourierEmbedding`` (AF3 Alg. 22).

    Computes ``cos(2 * pi * (t_hat_noise_level[..., None] * w + b))``.
    Parameters ``w`` and ``b`` are stored as ``[1, c]`` FP32 TILE tensors for exact cosine eval.
    """

    def __init__(
        self,
        c: int = 256,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c = int(c)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.w = Parameter(total_shape=[1, self.c], device=mesh_device, dtype=dtype)
        self.b = Parameter(total_shape=[1, self.c], device=mesh_device, dtype=dtype)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "w" in state:
            state["w"] = state["w"].detach().reshape(1, self.c).contiguous()
        if "b" in state:
            state["b"] = state["b"].detach().reshape(1, self.c).contiguous()

    def forward(self, t_hat_noise_level: ttnn.Tensor) -> ttnn.Tensor:
        """Compute Fourier embedding for ``t_hat_noise_level`` of shape ``[..., N_sample, 1]``."""
        t_in = t_hat_noise_level
        owns_t = False
        if len(t_in.shape) == 1 or int(t_in.shape[-1]) != 1:
            t_rm = ttnn.to_layout(t_in, ttnn.ROW_MAJOR_LAYOUT) if t_in.layout != ttnn.ROW_MAJOR_LAYOUT else t_in
            t_u = ttnn.reshape(t_rm, (*tuple(int(d) for d in t_in.shape), 1))
            t_in = ttnn.to_layout(t_u, ttnn.TILE_LAYOUT)
            if t_in.layout != ttnn.ROW_MAJOR_LAYOUT and t_rm is not t_hat_noise_level:
                ttnn.deallocate(t_rm)
            owns_t = True

        tw = ttnn.multiply(t_in, self.w.data)
        if owns_t:
            ttnn.deallocate(t_in)
        twb = ttnn.add(tw, self.b.data)
        ttnn.deallocate(tw)
        phase = ttnn.multiply(twb, 2.0 * math.pi)
        ttnn.deallocate(twb)
        out = ttnn.cos(phase)
        ttnn.deallocate(phase)
        return out


class TTTrunkRecyclingInit(Module):
    """Implements upstream ``Mol`` trunk initialization & recycling layers (``mol/model/mol.py:145-165``).

    Exact upstream state-dict keys:
      - ``linear_no_bias_sinit`` (``c_s_inputs -> c_s``)
      - ``linear_no_bias_zinit1`` (``c_s -> c_z``)
      - ``linear_no_bias_zinit2`` (``c_s -> c_z``)
      - ``linear_no_bias_token_bond`` (``1 -> c_z``)
      - ``linear_no_bias_z_cycle`` (``c_z -> c_z``)
      - ``linear_no_bias_s`` (``c_s -> c_s``)
      - ``layernorm_z_cycle`` (``LayerNorm(c_z)``)
      - ``layernorm_s`` (``LayerNorm(c_s)``)
    """

    def __init__(
        self,
        c_s: int = 384,
        c_z: int = 448,
        c_s_inputs: int = 449,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_s = int(c_s)
        self.c_z = int(c_z)
        self.c_s_inputs = int(c_s_inputs)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.linear_no_bias_sinit = MolLinear(
            self.c_s_inputs, self.c_s, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision
        )
        self.linear_no_bias_zinit1 = MolLinear(
            self.c_s, self.c_z, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision
        )
        self.linear_no_bias_zinit2 = MolLinear(
            self.c_s, self.c_z, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision
        )
        self.linear_no_bias_token_bond = MolLinear(
            1, self.c_z, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision
        )
        self.linear_no_bias_z_cycle = MolLinear(
            self.c_z, self.c_z, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision
        )
        self.linear_no_bias_s = MolLinear(
            self.c_s, self.c_s, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision
        )
        self.layernorm_z_cycle = MolLayerNormModule(self.c_z, mesh_device=mesh_device, dtype=dtype)
        self.layernorm_s = MolLayerNormModule(self.c_s, mesh_device=mesh_device, dtype=dtype)

    def init_representations(
        self,
        s_inputs: ttnn.Tensor,
        relp_embed: ttnn.Tensor,
        token_bonds: ttnn.Tensor,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Compute ``(s_init [N, c_s], z_init [N, N, c_z])`` from ``s_inputs``, ``relp_embed``, ``token_bonds``."""
        s_init = self.linear_no_bias_sinit(s_inputs)
        z1 = self.linear_no_bias_zinit1(s_init)  # [N, c_z]
        z2 = self.linear_no_bias_zinit2(s_init)  # [N, c_z]

        n_tok = int(z1.shape[-2])
        lead = tuple(int(d) for d in z1.shape)[:-2]
        # Broadcast outer sum: z1[..., N, 1, c_z] + z2[..., 1, N, c_z]
        z1_rm = ttnn.to_layout(z1, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(z1)
        z1_3d = ttnn.to_layout(ttnn.reshape(z1_rm, (*lead, n_tok, 1, self.c_z)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(z1_rm)

        z2_rm = ttnn.to_layout(z2, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(z2)
        z2_3d = ttnn.to_layout(ttnn.reshape(z2_rm, (*lead, 1, n_tok, self.c_z)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(z2_rm)

        z_outer = ttnn.add(z1_3d, z2_3d)
        ttnn.deallocate(z1_3d)
        ttnn.deallocate(z2_3d)

        z_relp = ttnn.add(z_outer, relp_embed)
        ttnn.deallocate(z_outer)

        # token_bonds: [..., N, N] or [..., N, N, 1] -> [..., N, N, 1]
        tb = token_bonds
        owns_tb = False
        if int(tb.shape[-1]) != 1 or len(tb.shape) < len(z_relp.shape):
            tb_rm = ttnn.to_layout(tb, ttnn.ROW_MAJOR_LAYOUT) if tb.layout != ttnn.ROW_MAJOR_LAYOUT else tb
            tb_3d = ttnn.reshape(tb_rm, (*tuple(int(d) for d in tb.shape), 1))
            tb = ttnn.to_layout(tb_3d, ttnn.TILE_LAYOUT)
            if tb_rm is not token_bonds:
                ttnn.deallocate(tb_rm)
            owns_tb = True

        z_bond = self.linear_no_bias_token_bond(tb)
        if owns_tb:
            ttnn.deallocate(tb)

        z_init = ttnn.add(z_relp, z_bond)
        ttnn.deallocate(z_relp)
        ttnn.deallocate(z_bond)
        return s_init, z_init

    def recycle_z(self, z_init: ttnn.Tensor, z_prev: ttnn.Tensor) -> ttnn.Tensor:
        """Compute ``z_init + linear_no_bias_z_cycle(layernorm_z_cycle(z_prev))``."""
        z_ln = self.layernorm_z_cycle(z_prev)
        z_delta = self.linear_no_bias_z_cycle(z_ln)
        ttnn.deallocate(z_ln)
        out = ttnn.add(z_init, z_delta)
        ttnn.deallocate(z_delta)
        return out

    def recycle_s(self, s_init: ttnn.Tensor, s_prev: ttnn.Tensor) -> ttnn.Tensor:
        """Compute ``s_init + linear_no_bias_s(layernorm_s(s_prev))``."""
        s_ln = self.layernorm_s(s_prev)
        s_delta = self.linear_no_bias_s(s_ln)
        ttnn.deallocate(s_ln)
        out = ttnn.add(s_init, s_delta)
        ttnn.deallocate(s_delta)
        return out

    def forward(
        self,
        s_inputs: ttnn.Tensor,
        relp_embed: ttnn.Tensor,
        token_bonds: ttnn.Tensor,
        s_prev: ttnn.Tensor | None = None,
        z_prev: ttnn.Tensor | None = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        s_init, z_init = self.init_representations(s_inputs, relp_embed, token_bonds)
        if s_prev is None or z_prev is None:
            return s_init, z_init
        s_out = self.recycle_s(s_init, s_prev)
        z_out = self.recycle_z(z_init, z_prev)
        ttnn.deallocate(s_init)
        ttnn.deallocate(z_init)
        return s_out, z_out
