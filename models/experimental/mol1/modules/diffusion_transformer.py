# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DiffusionTransformer and DiffusionTransformerBlock TTNN modules for Mol-1.

Shared by both ``DiffusionModule`` (24 global token blocks, ``c_a=768, H=16, D=48``, FP32)
and ``AtomTransformer`` (3 local 32x128 atom cross-attention blocks, ``c_a=128, H=4, D=32``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import ttnn
from models.experimental.mol1.modules.common import (
    MolAttentionPairBias,
    MolConditionedTransitionBlock,
    ensure_mesh_device,
)
from models.experimental.mol1.modules.pairformer import _residual_add_mixed
from models.experimental.mol1.ops.common import TILE_SIZE, Mol1OpPrecision, round_up_tile, safe_deallocate
from models.tt_dit.layers.module import Module, ModuleList


@dataclass(frozen=True)
class TTProjectedPairBiases:
    """Cached per-block projected pair biases ``[1, H, N, N]`` (or padded/masked ``[1, H, N_pad, N_pad]``)."""

    blocks: tuple[ttnn.Tensor, ...]
    n_valid: Optional[int] = None
    n_padded: Optional[int] = None
    is_padded_and_masked: bool = False

    def deallocate(self) -> None:
        for t in self.blocks:
            try:
                if t.is_allocated():
                    ttnn.deallocate(t)
            except Exception:
                pass


def _deallocate_nested(obj: Any) -> None:
    if isinstance(obj, ttnn.Tensor):
        try:
            if obj.is_allocated():
                ttnn.deallocate(obj)
        except Exception:
            pass
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _deallocate_nested(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            _deallocate_nested(item)


@dataclass(frozen=True)
class TTAtomCondCache:
    """Cached per-block AdaLN & output-gate tensors for constant atom conditioning ``s = c_l_combined``."""

    blocks: tuple[tuple[dict[str, Any], tuple[tuple[ttnn.Tensor, ttnn.Tensor], ttnn.Tensor]], ...]

    def deallocate(self) -> None:
        _deallocate_nested(self.blocks)


class TTDiffusionTransformerBlock(Module):
    """Implements upstream ``mol.model.modules.transformer.DiffusionTransformerBlock`` (AF3 Alg. 23)."""

    def __init__(
        self,
        c_a: int,
        c_s: int,
        c_z: int,
        n_heads: int,
        *,
        cross_attention_mode: bool = False,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_a = int(c_a)
        self.c_s = int(c_s)
        self.c_z = int(c_z)
        self.n_heads = int(n_heads)
        self.cross_attention_mode = bool(cross_attention_mode)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.attention_pair_bias = MolAttentionPairBias(
            has_s=True,
            create_offset_ln_z=False,
            n_heads=self.n_heads,
            c_a=self.c_a,
            c_s=self.c_s,
            c_z=self.c_z,
            cross_attention_mode=self.cross_attention_mode,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.conditioned_transition_block = MolConditionedTransitionBlock(
            c_a=self.c_a,
            c_s=self.c_s,
            n=2,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def prepare_block_cond(
        self, s: ttnn.Tensor
    ) -> tuple[dict[str, Any], tuple[tuple[ttnn.Tensor, ttnn.Tensor], ttnn.Tensor]]:
        """Precompute request-constant AdaLN & gate tensors for local attention + transition."""
        attn_cond = self.attention_pair_bias.prepare_local_cond(s)
        ff_cond = self.conditioned_transition_block.prepare_cond(s)
        return attn_cond, ff_cond

    def forward(
        self,
        a: ttnn.Tensor,
        s: ttnn.Tensor,
        z: Optional[ttnn.Tensor] = None,
        *,
        n_queries: Optional[int] = None,
        n_keys: Optional[int] = None,
        pair_bias: Optional[ttnn.Tensor] = None,
        n_valid: Optional[int] = None,
        local_cache: Optional[dict[str, Any]] = None,
        block_cond: Optional[tuple[dict[str, Any], tuple[tuple[ttnn.Tensor, ttnn.Tensor], ttnn.Tensor]]] = None,
        pair_bias_already_masked: bool = False,
    ) -> ttnn.Tensor:
        attn_cond = None if block_cond is None else block_cond[0]
        ff_cond = None if block_cond is None else block_cond[1]
        attn_delta = self.attention_pair_bias(
            a,
            s=s,
            z=z,
            pair_bias=pair_bias,
            n_queries=n_queries,
            n_keys=n_keys,
            n_valid=n_valid,
            local_cache=local_cache,
            precomputed_cond=attn_cond,
            pair_bias_already_masked=pair_bias_already_masked,
        )
        a_mid = _residual_add_mixed(a, attn_delta)
        ttnn.deallocate(attn_delta)

        ff_delta = self.conditioned_transition_block(a_mid, s, precomputed_cond=ff_cond)
        out = _residual_add_mixed(a_mid, ff_delta)
        ttnn.deallocate(a_mid)
        ttnn.deallocate(ff_delta)
        return out


class TTDiffusionTransformer(Module):
    """Implements upstream ``mol.model.modules.transformer.DiffusionTransformer`` (AF3 Alg. 23)."""

    def __init__(
        self,
        c_a: int,
        c_s: int,
        c_z: int,
        n_blocks: int,
        n_heads: int,
        *,
        cross_attention_mode: bool = False,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_a = int(c_a)
        self.c_s = int(c_s)
        self.c_z = int(c_z)
        self.n_blocks = int(n_blocks)
        self.n_heads = int(n_heads)
        self.cross_attention_mode = bool(cross_attention_mode)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.blocks = ModuleList(
            TTDiffusionTransformerBlock(
                c_a=self.c_a,
                c_s=self.c_s,
                c_z=self.c_z,
                n_heads=self.n_heads,
                cross_attention_mode=self.cross_attention_mode,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )
            for _ in range(self.n_blocks)
        )

    def prepare_pair_biases(
        self,
        z: ttnn.Tensor,
        *,
        pad_and_mask: bool = False,
        n_valid: Optional[int] = None,
    ) -> TTProjectedPairBiases:
        """Project request-constant pair tensor ``z`` once into per-block pair biases.

        When ``pad_and_mask=True``, each block bias is padded to ``N_pad = round_up_tile(N, 32)``
        with the key-axis ``-inf`` mask baked in once across all 200 denoising steps.
        """
        n_in = int(z.shape[-2])
        eff_valid = n_in if n_valid is None else int(n_valid)
        n_padded = round_up_tile(n_in, TILE_SIZE)
        biases = tuple(
            block.attention_pair_bias.project_pair_bias(
                z, pad_and_mask=pad_and_mask, n_valid=eff_valid
            )
            for block in self.blocks
        )
        return TTProjectedPairBiases(
            blocks=biases,
            n_valid=eff_valid if pad_and_mask else None,
            n_padded=n_padded if pad_and_mask else None,
            is_padded_and_masked=bool(pad_and_mask),
        )

    def prepare_local_pair_biases(
        self,
        z: ttnn.Tensor,
        local_mask_bias_ttnn: ttnn.Tensor,
    ) -> TTProjectedPairBiases:
        """Project request-constant local pair tensor ``z`` + ``local_mask_bias`` once per block."""
        biases = tuple(
            block.attention_pair_bias.project_local_pair_bias(z, local_mask_bias_ttnn)
            for block in self.blocks
        )
        return TTProjectedPairBiases(blocks=biases)

    def prepare_atom_cond_cache(self, s: ttnn.Tensor) -> TTAtomCondCache:
        """Precompute request-constant AdaLN & gate tensors across all local atom blocks."""
        return TTAtomCondCache(blocks=tuple(block.prepare_block_cond(s) for block in self.blocks))

    def forward(
        self,
        a: ttnn.Tensor,
        s: ttnn.Tensor,
        z: Optional[ttnn.Tensor] = None,
        *,
        n_queries: Optional[int] = None,
        n_keys: Optional[int] = None,
        projected_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_cond_cache: Optional[TTAtomCondCache] = None,
        n_valid: Optional[int] = None,
        local_cache: Optional[dict[str, Any]] = None,
    ) -> ttnn.Tensor:
        if projected_pair_biases is not None:
            if len(projected_pair_biases.blocks) != self.n_blocks:
                raise ValueError(
                    f"Expected {self.n_blocks} projected pair biases, got {len(projected_pair_biases.blocks)}"
                )
        if atom_cond_cache is not None:
            if len(atom_cond_cache.blocks) != self.n_blocks:
                raise ValueError(
                    f"Expected {self.n_blocks} atom_cond_cache entries, got {len(atom_cond_cache.blocks)}"
                )

        # When pair biases are pre-padded & pre-masked to [1, H, N_pad, N_pad], pad a and s
        # ONCE before all 24 blocks and slice ONCE after block 24. Because LayerNorm/Linear are
        # token-independent and padded key columns are masked with -inf, this is bit-exact while
        # eliminating 24x FillPad(a), 24x FillPad(pb), 24x add(pb, mask), and 24x Slice(o_concat).
        pb_masked = (
            projected_pair_biases is not None
            and projected_pair_biases.is_padded_and_masked
            and not self.cross_attention_mode
            and n_queries is None
        )
        a_in_shape = tuple(int(d) for d in a.shape)
        n_in = a_in_shape[-2]
        did_outer_pad = False
        cur = a
        s_eff = s
        eff_n_valid = n_valid
        if (
            pb_masked
            and projected_pair_biases is not None
            and projected_pair_biases.n_padded is not None
            and n_in < projected_pair_biases.n_padded
        ):
            n_pad = projected_pair_biases.n_padded
            pad_a = [(0, 0)] * (len(a_in_shape) - 2) + [(0, n_pad - n_in), (0, 0)]
            s_shape = tuple(int(d) for d in s.shape)
            pad_s = [(0, 0)] * (len(s_shape) - 2) + [(0, n_pad - n_in), (0, 0)]
            cur = ttnn.pad(a, pad_a, 0.0)
            s_eff = ttnn.pad(s, pad_s, 0.0)
            did_outer_pad = True
            eff_n_valid = n_pad

        owns_cur = False
        for i, block in enumerate(self.blocks):
            pb = None if projected_pair_biases is None else projected_pair_biases.blocks[i]
            bc = None if atom_cond_cache is None else atom_cond_cache.blocks[i]
            nxt = block(
                cur,
                s_eff,
                z,
                n_queries=n_queries,
                n_keys=n_keys,
                pair_bias=pb,
                n_valid=eff_n_valid,
                local_cache=local_cache,
                block_cond=bc,
                pair_bias_already_masked=pb_masked,
            )
            if owns_cur:
                ttnn.deallocate(cur)
            elif did_outer_pad:
                safe_deallocate(cur, a)
            cur = nxt
            owns_cur = True

        if did_outer_pad:
            safe_deallocate(s_eff, s)
            starts = [0] * len(a_in_shape)
            ends = list(a_in_shape)
            out_sliced = ttnn.slice(cur, starts, ends, pad_value=0.0)
            ttnn.deallocate(cur)
            return out_sliced
        return cur
