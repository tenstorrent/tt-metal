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
from models.tt_dit.layers.module import Module, ModuleList


@dataclass(frozen=True)
class TTProjectedPairBiases:
    """Cached per-block projected pair biases ``[1, H, N, N]`` for ``TTDiffusionTransformer``."""

    blocks: tuple[ttnn.Tensor, ...]

    def deallocate(self) -> None:
        for t in self.blocks:
            ttnn.deallocate(t)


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
        )
        self.conditioned_transition_block = MolConditionedTransitionBlock(
            c_a=self.c_a,
            c_s=self.c_s,
            n=2,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )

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
    ) -> ttnn.Tensor:
        attn_delta = self.attention_pair_bias(
            a,
            s=s,
            z=z,
            pair_bias=pair_bias,
            n_queries=n_queries,
            n_keys=n_keys,
            n_valid=n_valid,
            local_cache=local_cache,
        )
        a_mid = ttnn.add(a, attn_delta)
        ttnn.deallocate(attn_delta)

        ff_delta = self.conditioned_transition_block(a_mid, s)
        out = ttnn.add(a_mid, ff_delta)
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
            )
            for _ in range(self.n_blocks)
        )

    def prepare_pair_biases(self, z: ttnn.Tensor) -> TTProjectedPairBiases:
        """Project request-constant pair tensor ``z`` once into per-block pair biases."""
        biases = tuple(block.attention_pair_bias.project_pair_bias(z) for block in self.blocks)
        return TTProjectedPairBiases(blocks=biases)

    def forward(
        self,
        a: ttnn.Tensor,
        s: ttnn.Tensor,
        z: Optional[ttnn.Tensor] = None,
        *,
        n_queries: Optional[int] = None,
        n_keys: Optional[int] = None,
        projected_pair_biases: Optional[TTProjectedPairBiases] = None,
        n_valid: Optional[int] = None,
        local_cache: Optional[dict[str, Any]] = None,
    ) -> ttnn.Tensor:
        if projected_pair_biases is not None:
            if len(projected_pair_biases.blocks) != self.n_blocks:
                raise ValueError(
                    f"Expected {self.n_blocks} projected pair biases, got {len(projected_pair_biases.blocks)}"
                )

        cur = a
        owns_cur = False
        for i, block in enumerate(self.blocks):
            pb = None if projected_pair_biases is None else projected_pair_biases.blocks[i]
            nxt = block(
                cur,
                s,
                z,
                n_queries=n_queries,
                n_keys=n_keys,
                pair_bias=pb,
                n_valid=n_valid,
                local_cache=local_cache,
            )
            if owns_cur:
                ttnn.deallocate(cur)
            cur = nxt
            owns_cur = True
        return cur
