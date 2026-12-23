# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DiffusionModule (AF3 Algorithm 20) TTNN module for Mol-1 (lossless FP32)."""

from __future__ import annotations

import math
import os
from typing import Any, Optional, Union

import torch

import ttnn
from models.experimental.mol1.modules.atom import (
    TTAtomAttentionDecoder,
    TTAtomAttentionEncoder,
    prepare_atom_index_cache,
)
from models.experimental.mol1.modules.common import (
    MolLayerNormModule,
    MolLinear,
    ensure_mesh_device,
)
from models.experimental.mol1.modules.diffusion_conditioning import TTDiffusionConditioning
from models.experimental.mol1.modules.diffusion_transformer import (
    TTAtomCondCache,
    TTDiffusionTransformer,
    TTProjectedPairBiases,
)
from models.experimental.mol1.ops.common import Mol1OpPrecision
from models.tt_dit.layers.module import Module


def compute_sample_scales_cpu(
    t_hat_cpu: torch.Tensor,
    sigma_data: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute EDM ``(c_in, c_skip, c_out)`` broadcast tensors ``[N_sample, 1, 1]`` on CPU FP32."""
    t_f32 = t_hat_cpu.detach().cpu().to(torch.float32).reshape(-1)
    s_ratio = t_f32 / float(sigma_data)
    denom_sq = float(sigma_data) ** 2 + t_f32 * t_f32
    c_in = (1.0 / torch.sqrt(denom_sq)).reshape(-1, 1, 1).contiguous()
    c_skip = (1.0 / (1.0 + s_ratio * s_ratio)).reshape(-1, 1, 1).contiguous()
    c_out = (t_f32 / torch.sqrt(1.0 + s_ratio * s_ratio)).reshape(-1, 1, 1).contiguous()
    return c_in, c_skip, c_out


def _make_sample_scale_tensor(
    t_hat_cpu: torch.Tensor,
    sigma_data: float,
    mesh_device: ttnn.MeshDevice,
    dtype: ttnn.DataType,
) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
    """Compute EDM ``(c_in, c_skip, c_out)`` broadcast tensors ``[N_sample, 1, 1]`` in FP32 TILE."""
    c_in, c_skip, c_out = compute_sample_scales_cpu(t_hat_cpu, sigma_data)
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    return (
        ttnn.from_torch(c_in.to(torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device),
        ttnn.from_torch(c_skip.to(torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device),
        ttnn.from_torch(c_out.to(torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device),
    )


def release_diffusion_caches(caches: Optional[dict[str, Any]]) -> None:
    """Safely deallocate all device tensors and bias/cond caches returned by ``prepare_caches``."""
    if not caches:
        return
    for key in (
        "projected_pair_biases",
        "atom_encoder_pair_biases",
        "atom_decoder_pair_biases",
        "atom_encoder_cond_cache",
        "atom_decoder_cond_cache",
    ):
        obj = caches.get(key)
        if obj is not None and hasattr(obj, "deallocate"):
            try:
                obj.deallocate()
            except Exception:
                pass

    freed_addrs: set[int] = set()
    for key in (
        "pair_z_4d",
        "pair_z",
        "single_proj",
        "p_lm",
        "c_l",
        "c_l_combined",
        "p_lm_out",
    ):
        t = caches.get(key)
        if isinstance(t, ttnn.Tensor):
            try:
                if not t.is_allocated():
                    continue
                addr = int(t.buffer_address())
                if addr in freed_addrs:
                    continue
                freed_addrs.add(addr)
                ttnn.deallocate(t)
            except Exception:
                pass


class TTDiffusionModule(Module):
    """Implements upstream ``mol.model.modules.diffusion.DiffusionModule`` (AF3 Alg. 20).

    Composes:
      - ``diffusion_conditioning`` (``TTDiffusionConditioning``, FP32)
      - ``atom_attention_encoder`` (``TTAtomAttentionEncoder(has_coords=True)``, FP32)
      - ``layernorm_s`` + ``linear_no_bias_s`` (``384 -> 768``, FP32)
      - ``diffusion_transformer`` (24-block ``TTDiffusionTransformer``, FP32)
      - ``layernorm_a`` (``768``, FP32)
      - ``atom_attention_decoder`` (``TTAtomAttentionDecoder``, FP32)
      - EDM preconditioning ``c_in``, ``c_skip``, ``c_out``

    Matches upstream ``DiffusionModule.state_dict()`` 1-to-1 (``strict=True``).
    """

    def __init__(
        self,
        sigma_data: float = 16.0,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_token: int = 768,
        c_s: int = 384,
        c_z: int = 448,
        c_s_inputs: int = 449,
        atom_encoder_n_blocks: int = 3,
        atom_encoder_n_heads: int = 4,
        transformer_n_blocks: int = 24,
        transformer_n_heads: int = 16,
        atom_decoder_n_blocks: int = 3,
        atom_decoder_n_heads: int = 4,
        n_queries: int = 32,
        n_keys: int = 128,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
        residual_dtype: Optional[ttnn.DataType] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.sigma_data = float(sigma_data)
        self.c_atom = int(c_atom)
        self.c_atompair = int(c_atompair)
        self.c_token = int(c_token)
        self.c_s = int(c_s)
        self.c_z = int(c_z)
        self.c_s_inputs = int(c_s_inputs)
        self.n_queries = int(n_queries)
        self.n_keys = int(n_keys)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.residual_dtype = dtype if residual_dtype is None else residual_dtype

        self.diffusion_conditioning = TTDiffusionConditioning(
            sigma_data=self.sigma_data,
            c_z=self.c_z,
            c_s=self.c_s,
            c_s_inputs=self.c_s_inputs,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.atom_attention_encoder = TTAtomAttentionEncoder(
            has_coords=True,
            c_token=self.c_token,
            c_atom=self.c_atom,
            c_atompair=self.c_atompair,
            c_s=self.c_s,
            c_z=self.c_z,
            n_blocks=atom_encoder_n_blocks,
            n_heads=atom_encoder_n_heads,
            n_queries=self.n_queries,
            n_keys=self.n_keys,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.layernorm_s = MolLayerNormModule(
            self.c_s,
            create_scale=True,
            create_offset=False,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.linear_no_bias_s = MolLinear(
            self.c_s,
            self.c_token,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.diffusion_transformer = TTDiffusionTransformer(
            c_a=self.c_token,
            c_s=self.c_s,
            c_z=self.c_z,
            n_blocks=transformer_n_blocks,
            n_heads=transformer_n_heads,
            cross_attention_mode=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.layernorm_a = MolLayerNormModule(
            self.c_token,
            create_scale=True,
            create_offset=False,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.atom_attention_decoder = TTAtomAttentionDecoder(
            n_blocks=atom_decoder_n_blocks,
            n_heads=atom_decoder_n_heads,
            c_token=self.c_token,
            c_atom=self.c_atom,
            c_atompair=self.c_atompair,
            n_queries=self.n_queries,
            n_keys=self.n_keys,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
            coord_out_fp32=True,
        )

    def prepare_caches(
        self,
        *,
        relp_feature: ttnn.Tensor,
        z_trunk: ttnn.Tensor,
        ref_pos: ttnn.Tensor,
        ref_charge: ttnn.Tensor,
        ref_mask: ttnn.Tensor,
        ref_element: ttnn.Tensor,
        ref_atom_name_chars: ttnn.Tensor,
        atom_to_token_idx: Union[torch.Tensor, ttnn.Tensor],
        d_lm: ttnn.Tensor,
        v_lm: ttnn.Tensor,
        s_inputs: Optional[ttnn.Tensor] = None,
        s_trunk: Optional[ttnn.Tensor] = None,
        pad_info: Optional[dict[str, Any]] = None,
        index_cache: Optional[dict[str, Any]] = None,
        pair_row_chunk_size: Optional[int] = None,
        cache_step_constants: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Precompute request-constant diffusion intermediates once across all 200 steps.

        Always computes ``pair_z``, ``projected_pair_biases``, ``p_lm``, and ``c_l``.
        When ``s_inputs`` and ``s_trunk`` are provided (and ``MOL1_CACHE_DIFFUSION_STEP != "0"``),
        also precomputes:
          - ``single_proj`` (``TTDiffusionConditioning`` single projection)
          - ``c_l_combined`` & ``p_lm_out`` (``TTAtomAttentionEncoder`` trunk+pair+small_mlp)
          - ``atom_encoder_pair_biases`` & ``atom_decoder_pair_biases`` (all 6 local ``total_bias``)
          - ``atom_encoder_cond_cache`` & ``atom_decoder_cond_cache`` (all 6 constant AdaLN/gates)
        """
        pair_z = self.diffusion_conditioning.prepare_cache(
            relp_feature, z_trunk, row_chunk_size=pair_row_chunk_size
        )
        # Expand pair_z [N, N, c_z] -> [1, N, N, c_z] for DiffusionTransformer & AtomAttentionEncoder
        pair_z_4d = ttnn.unsqueeze(pair_z, 0) if len(pair_z.shape) == 3 else pair_z
        projected_pair_biases = self.diffusion_transformer.prepare_pair_biases(
            pair_z_4d, pad_and_mask=True
        )
        p_lm, c_l = self.atom_attention_encoder.prepare_cache(
            ref_pos=ref_pos,
            ref_charge=ref_charge,
            ref_mask=ref_mask,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            atom_to_token_idx=atom_to_token_idx,
            d_lm=d_lm,
            v_lm=v_lm,
            pad_info=pad_info,
            r_l=True,
            z=pair_z_4d,
            index_cache=index_cache,
        )
        caches: dict[str, Any] = {
            "pair_z": pair_z,
            "pair_z_4d": pair_z_4d,
            "projected_pair_biases": projected_pair_biases,
            "p_lm": p_lm,
            "c_l": c_l,
        }

        if cache_step_constants is None:
            cache_step_constants = os.environ.get("MOL1_CACHE_DIFFUSION_STEP", "1").strip() != "0"

        if cache_step_constants and s_inputs is not None and s_trunk is not None:
            single_proj = self.diffusion_conditioning.prepare_single_cache(s_inputs, s_trunk)
            s_trunk_3d = ttnn.unsqueeze(s_trunk, 0) if len(s_trunk.shape) == 2 else s_trunk
            c_l_combined, p_lm_out = self.atom_attention_encoder.prepare_step_cache(
                c_l=c_l,
                p_lm=p_lm,
                s=s_trunk_3d,
                atom_to_token_idx=atom_to_token_idx,
                index_cache=index_cache,
            )
            n_atom = int(c_l.shape[-2])
            atom_enc_pb = self.atom_attention_encoder.atom_transformer.prepare_local_pair_biases(
                p_lm_out, n_atom=n_atom, local_cache=index_cache
            )
            atom_dec_pb = self.atom_attention_decoder.atom_transformer.prepare_local_pair_biases(
                p_lm_out, n_atom=n_atom, local_cache=index_cache
            )
            caches["single_proj"] = single_proj
            caches["c_l_combined"] = c_l_combined
            caches["p_lm_out"] = p_lm_out
            caches["atom_encoder_pair_biases"] = atom_enc_pb
            caches["atom_decoder_pair_biases"] = atom_dec_pb
            if os.environ.get("MOL1_CACHE_ATOM_COND", "1").strip() != "0":
                caches["atom_encoder_cond_cache"] = (
                    self.atom_attention_encoder.atom_transformer.prepare_cond_cache(c_l_combined)
                )
                caches["atom_decoder_cond_cache"] = (
                    self.atom_attention_decoder.atom_transformer.prepare_cond_cache(c_l_combined)
                )

        return caches

    def f_forward(
        self,
        *,
        r_noisy: ttnn.Tensor,
        t_hat_noise_level: Union[torch.Tensor, ttnn.Tensor],
        relp_feature: Optional[ttnn.Tensor] = None,
        s_inputs: ttnn.Tensor,
        s_trunk: ttnn.Tensor,
        z_trunk: Optional[ttnn.Tensor] = None,
        atom_to_token_idx: Union[torch.Tensor, ttnn.Tensor],
        ref_pos: Optional[ttnn.Tensor] = None,
        ref_charge: Optional[ttnn.Tensor] = None,
        ref_mask: Optional[ttnn.Tensor] = None,
        ref_element: Optional[ttnn.Tensor] = None,
        ref_atom_name_chars: Optional[ttnn.Tensor] = None,
        d_lm: Optional[ttnn.Tensor] = None,
        v_lm: Optional[ttnn.Tensor] = None,
        pad_info: Optional[dict[str, Any]] = None,
        pair_z: Optional[ttnn.Tensor] = None,
        single_proj: Optional[ttnn.Tensor] = None,
        p_lm: Optional[ttnn.Tensor] = None,
        c_l: Optional[ttnn.Tensor] = None,
        c_l_combined: Optional[ttnn.Tensor] = None,
        p_lm_out: Optional[ttnn.Tensor] = None,
        projected_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_encoder_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_decoder_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_encoder_cond_cache: Optional[TTAtomCondCache] = None,
        atom_decoder_cond_cache: Optional[TTAtomCondCache] = None,
        index_cache: Optional[dict[str, Any]] = None,
        use_conditioning: bool = True,
        pair_row_chunk_size: Optional[int] = None,
    ) -> ttnn.Tensor:
        """Raw denoising network ``F_theta(c_in * x_noisy, sigma)`` (EDM eq. 7)."""
        # 1. DiffusionConditioning
        t_tt = t_hat_noise_level
        owns_t = False
        if isinstance(t_hat_noise_level, torch.Tensor):
            t_tt = ttnn.from_torch(
                t_hat_noise_level.detach().to(torch.float32).reshape(-1),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
            )
            owns_t = True

        s_single, z_pair_out = self.diffusion_conditioning(
            t_tt,
            relp_feature,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=pair_z,
            single_proj=single_proj,
            use_conditioning=use_conditioning,
            row_chunk_size=pair_row_chunk_size,
        )
        if owns_t:
            ttnn.deallocate(t_tt)
        owns_z_pair = pair_z is None

        has_step_cache = c_l_combined is not None and (p_lm_out is not None or atom_encoder_pair_biases is not None)
        s_trunk_3d = (
            None
            if has_step_cache
            else (ttnn.unsqueeze(s_trunk, 0) if len(s_trunk.shape) == 2 else s_trunk)
        )
        need_z_pair_4d = (projected_pair_biases is None) or (not has_step_cache)
        z_pair_4d = (
            (ttnn.unsqueeze(z_pair_out, 0) if len(z_pair_out.shape) == 3 else z_pair_out)
            if need_z_pair_4d
            else None
        )

        # 2. AtomAttentionEncoder
        a_token, q_skip, c_skip, p_skip = self.atom_attention_encoder(
            atom_to_token_idx=atom_to_token_idx,
            ref_pos=ref_pos,
            ref_charge=ref_charge,
            ref_mask=ref_mask,
            ref_atom_name_chars=ref_atom_name_chars,
            ref_element=ref_element,
            d_lm=d_lm,
            v_lm=v_lm,
            pad_info=pad_info,
            r_l=r_noisy,
            s=s_trunk_3d,
            z=z_pair_4d,
            p_lm=p_lm,
            c_l=c_l,
            index_cache=index_cache,
            local_cache=index_cache,
            c_l_combined=c_l_combined,
            p_lm_out=p_lm_out,
            projected_pair_biases=atom_encoder_pair_biases,
            atom_cond_cache=atom_encoder_cond_cache,
        )
        owns_c_skip = not has_step_cache
        owns_p_skip = not has_step_cache

        # 3. Token-level conditioning injection: a_token += linear_no_bias_s(layernorm_s(s_single))
        s_norm = self.layernorm_s(s_single)
        s_proj = self.linear_no_bias_s(s_norm)
        ttnn.deallocate(s_norm)
        a_in = ttnn.add(a_token, s_proj)
        ttnn.deallocate(a_token)
        ttnn.deallocate(s_proj)

        # 4. DiffusionTransformer (24 blocks; optional FP32 residual stream when diffusion_dtype=BF16)
        if self.residual_dtype != a_in.dtype:
            a_trans_in = ttnn.typecast(a_in, self.residual_dtype)
            ttnn.deallocate(a_in)
        else:
            a_trans_in = a_in
        a_trans = self.diffusion_transformer(
            a_trans_in,
            s_single,
            z=None if projected_pair_biases is not None else z_pair_4d,
            projected_pair_biases=projected_pair_biases,
        )
        ttnn.deallocate(a_trans_in)
        ttnn.deallocate(s_single)
        if owns_z_pair:
            ttnn.deallocate(z_pair_out)

        a_out = self.layernorm_a(a_trans)
        ttnn.deallocate(a_trans)

        # 5. AtomAttentionDecoder
        r_update = self.atom_attention_decoder(
            atom_to_token_idx=atom_to_token_idx,
            a=a_out,
            q_skip=q_skip,
            c_skip=c_skip,
            p_skip=None if atom_decoder_pair_biases is not None else p_skip,
            index_cache=index_cache,
            local_cache=index_cache,
            projected_pair_biases=atom_decoder_pair_biases,
            atom_cond_cache=atom_decoder_cond_cache,
        )
        ttnn.deallocate(a_out)
        ttnn.deallocate(q_skip)
        if owns_c_skip and c_skip is not None:
            ttnn.deallocate(c_skip)
        if owns_p_skip and p_skip is not None:
            ttnn.deallocate(p_skip)
        return r_update

    def forward_step_device(
        self,
        *,
        x_noisy: ttnn.Tensor,
        t_hat_noise_level: ttnn.Tensor,
        c_in: ttnn.Tensor,
        c_skip: ttnn.Tensor,
        c_out: ttnn.Tensor,
        relp_feature: Optional[ttnn.Tensor] = None,
        s_inputs: ttnn.Tensor,
        s_trunk: ttnn.Tensor,
        z_trunk: Optional[ttnn.Tensor] = None,
        atom_to_token_idx: Union[torch.Tensor, ttnn.Tensor],
        ref_pos: Optional[ttnn.Tensor] = None,
        ref_charge: Optional[ttnn.Tensor] = None,
        ref_mask: Optional[ttnn.Tensor] = None,
        ref_element: Optional[ttnn.Tensor] = None,
        ref_atom_name_chars: Optional[ttnn.Tensor] = None,
        d_lm: Optional[ttnn.Tensor] = None,
        v_lm: Optional[ttnn.Tensor] = None,
        pad_info: Optional[dict[str, Any]] = None,
        pair_z: Optional[ttnn.Tensor] = None,
        single_proj: Optional[ttnn.Tensor] = None,
        p_lm: Optional[ttnn.Tensor] = None,
        c_l: Optional[ttnn.Tensor] = None,
        c_l_combined: Optional[ttnn.Tensor] = None,
        p_lm_out: Optional[ttnn.Tensor] = None,
        projected_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_encoder_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_decoder_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_encoder_cond_cache: Optional[TTAtomCondCache] = None,
        atom_decoder_cond_cache: Optional[TTAtomCondCache] = None,
        index_cache: Optional[dict[str, Any]] = None,
        use_conditioning: bool = True,
        pair_row_chunk_size: Optional[int] = None,
    ) -> ttnn.Tensor:
        """Pure-device denoising step suitable for TTNN Trace Capture (zero host-device transfers)."""
        r_noisy = ttnn.multiply(x_noisy, c_in)
        r_update = self.f_forward(
            r_noisy=r_noisy,
            t_hat_noise_level=t_hat_noise_level,
            relp_feature=relp_feature,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            atom_to_token_idx=atom_to_token_idx,
            ref_pos=ref_pos,
            ref_charge=ref_charge,
            ref_mask=ref_mask,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            d_lm=d_lm,
            v_lm=v_lm,
            pad_info=pad_info,
            pair_z=pair_z,
            single_proj=single_proj,
            p_lm=p_lm,
            c_l=c_l,
            c_l_combined=c_l_combined,
            p_lm_out=p_lm_out,
            projected_pair_biases=projected_pair_biases,
            atom_encoder_pair_biases=atom_encoder_pair_biases,
            atom_decoder_pair_biases=atom_decoder_pair_biases,
            atom_encoder_cond_cache=atom_encoder_cond_cache,
            atom_decoder_cond_cache=atom_decoder_cond_cache,
            index_cache=index_cache,
            use_conditioning=use_conditioning,
            pair_row_chunk_size=pair_row_chunk_size,
        )
        ttnn.deallocate(r_noisy)

        skip_term = ttnn.multiply(x_noisy, c_skip)
        upd_term = ttnn.multiply(r_update, c_out)
        ttnn.deallocate(r_update)
        x_denoised = ttnn.add(skip_term, upd_term)
        ttnn.deallocate(skip_term)
        ttnn.deallocate(upd_term)
        return x_denoised

    def forward(
        self,
        *,
        x_noisy: ttnn.Tensor,
        t_hat_noise_level: torch.Tensor,
        relp_feature: Optional[ttnn.Tensor] = None,
        s_inputs: ttnn.Tensor,
        s_trunk: ttnn.Tensor,
        z_trunk: Optional[ttnn.Tensor] = None,
        atom_to_token_idx: Union[torch.Tensor, ttnn.Tensor],
        ref_pos: Optional[ttnn.Tensor] = None,
        ref_charge: Optional[ttnn.Tensor] = None,
        ref_mask: Optional[ttnn.Tensor] = None,
        ref_element: Optional[ttnn.Tensor] = None,
        ref_atom_name_chars: Optional[ttnn.Tensor] = None,
        d_lm: Optional[ttnn.Tensor] = None,
        v_lm: Optional[ttnn.Tensor] = None,
        pad_info: Optional[dict[str, Any]] = None,
        pair_z: Optional[ttnn.Tensor] = None,
        single_proj: Optional[ttnn.Tensor] = None,
        p_lm: Optional[ttnn.Tensor] = None,
        c_l: Optional[ttnn.Tensor] = None,
        c_l_combined: Optional[ttnn.Tensor] = None,
        p_lm_out: Optional[ttnn.Tensor] = None,
        projected_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_encoder_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_decoder_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_encoder_cond_cache: Optional[TTAtomCondCache] = None,
        atom_decoder_cond_cache: Optional[TTAtomCondCache] = None,
        index_cache: Optional[dict[str, Any]] = None,
        use_conditioning: bool = True,
        pair_row_chunk_size: Optional[int] = None,
    ) -> ttnn.Tensor:
        """One denoising step: ``x_noisy [S, N_atom, 3], t_hat [S] -> x_denoised [S, N_atom, 3]``."""
        # Outer EDM preconditioning & skip connection always run in FP32 to preserve Angstrom precision.
        coord_dtype = ttnn.float32
        c_in, c_skip, c_out = _make_sample_scale_tensor(
            t_hat_noise_level, self.sigma_data, self.mesh_device, coord_dtype
        )
        t_tt = (
            ttnn.from_torch(
                t_hat_noise_level.detach().to(torch.float32).reshape(-1),
                dtype=coord_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
            )
            if isinstance(t_hat_noise_level, torch.Tensor)
            else t_hat_noise_level
        )
        x_in = ttnn.typecast(x_noisy, coord_dtype) if x_noisy.dtype != coord_dtype else x_noisy
        owns_x_in = x_in is not x_noisy
        owns_t = isinstance(t_hat_noise_level, torch.Tensor)
        try:
            return self.forward_step_device(
                x_noisy=x_in,
                t_hat_noise_level=t_tt,
                c_in=c_in,
                c_skip=c_skip,
                c_out=c_out,
                relp_feature=relp_feature,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                atom_to_token_idx=atom_to_token_idx,
                ref_pos=ref_pos,
                ref_charge=ref_charge,
                ref_mask=ref_mask,
                ref_element=ref_element,
                ref_atom_name_chars=ref_atom_name_chars,
                d_lm=d_lm,
                v_lm=v_lm,
                pad_info=pad_info,
                pair_z=pair_z,
                single_proj=single_proj,
                p_lm=p_lm,
                c_l=c_l,
                c_l_combined=c_l_combined,
                p_lm_out=p_lm_out,
                projected_pair_biases=projected_pair_biases,
                atom_encoder_pair_biases=atom_encoder_pair_biases,
                atom_decoder_pair_biases=atom_decoder_pair_biases,
                atom_encoder_cond_cache=atom_encoder_cond_cache,
                atom_decoder_cond_cache=atom_decoder_cond_cache,
                index_cache=index_cache,
                use_conditioning=use_conditioning,
                pair_row_chunk_size=pair_row_chunk_size,
            )
        finally:
            if owns_x_in:
                ttnn.deallocate(x_in)
            if owns_t:
                ttnn.deallocate(t_tt)
            ttnn.deallocate(c_in)
            ttnn.deallocate(c_skip)
            ttnn.deallocate(c_out)
