# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Pairformer, PairMixer, WidthAdapter, and PairformerStack TTNN modules for Mol-1.

Matches upstream ``molence/Mol-1`` (``mol/model/modules/pairformer.py``) with strict
1-to-1 ``state_dict`` key compatibility via ``models.tt_dit.layers.module.Module``:
- ``MolModuleDict``: ``Module`` container matching ``torch.nn.ModuleDict`` state keys
- ``TTPairformerBlock`` (AF3 Alg. 17: TriMulOut/In + TriAttStart/End + PairTransition + APB + SingleTransition)
- ``TTPairMixerBlock`` (Mol-1 leading block: TriMulOut/In + PairTransition + APB + SingleTransition)
- ``TTPairformerWidthAdapter`` (``pair_adapter`` linear projection between trunk widths, or identity)
- ``TTPairformerStack`` (``blocks`` ModuleList + ``adapters`` MolModuleDict at width boundaries)
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, Optional

import ttnn
from models.experimental.mol1.modules.common import (
    MolAttentionPairBias,
    MolLinear,
    MolTransition,
    MolTriangleAttention,
    MolTriangleMultiplication,
    ensure_mesh_device,
)
from models.tt_dit.layers.module import Module, ModuleList


def _as_compute_dtype(x: ttnn.Tensor, compute_dtype: ttnn.DataType) -> tuple[ttnn.Tensor, bool]:
    """Cast ``x`` to ``compute_dtype`` only when needed (zero overhead when dtypes match)."""
    if x.dtype != compute_dtype:
        return ttnn.typecast(x, compute_dtype), True
    return x, False


def _residual_add_mixed(resid: ttnn.Tensor, delta: ttnn.Tensor) -> ttnn.Tensor:
    """Compute ``resid + delta`` in ``resid.dtype`` (preserves FP32 residual streams)."""
    if delta.dtype != resid.dtype:
        d_cast = ttnn.typecast(delta, resid.dtype)
        out = ttnn.add(resid, d_cast)
        ttnn.deallocate(d_cast)
        return out
    return ttnn.add(resid, delta)


class MolModuleDict(Module):
    """``tt_dit`` Module container mirroring ``torch.nn.ModuleDict`` state-dict key layout."""

    def __init__(self, modules: Optional[Mapping[str, Module]] = None) -> None:
        super().__init__()
        if modules is not None:
            for name, module in modules.items():
                self.add_module(name, module)

    def forward(self) -> None:
        msg = "forward() should not be called on MolModuleDict. Index child modules by key instead."
        raise RuntimeError(msg)

    def __setitem__(self, name: str, module: Module) -> None:
        self.add_module(name, module)

    def __getitem__(self, name: str) -> Module:
        return self._children[name]

    def __contains__(self, name: str) -> bool:
        return name in self._children

    def __len__(self) -> int:
        return len(self._children)

    def __iter__(self) -> Iterator[str]:
        return iter(self._children)

    def keys(self):
        return self._children.keys()

    def values(self):
        return self._children.values()

    def items(self):
        return self._children.items()

    def get(self, name: str, default: Optional[Module] = None) -> Optional[Module]:
        return self._children.get(name, default)


class TTPairformerBlock(Module):
    """Implements upstream ``mol.model.modules.pairformer.PairformerBlock`` (AF3 Alg. 17).

    Note on ``tri_att_end``:
        Upstream ``PairformerBlock.__init__`` instantiates ``self.tri_att_end = TriangleAttention(...)``
        with default ``starting=True`` and transposes ``z`` (and ``pair_mask``) outside in
        ``PairformerBlock.forward`` before and after calling ``self.tri_att_end``.
        Our ``MolTriangleAttention(..., starting=False)`` performs that exact ``(1, 0, 2)``
        transpose before and after internally, so we do NOT transpose again in ``forward``.
    """

    def __init__(
        self,
        n_heads: int = 16,
        c_z: int = 128,
        c_s: int = 384,
        c_hidden_mul: int = 128,
        c_hidden_pair_att: int = 32,
        no_heads_pair: int = 4,
        num_intermediate_factor: int = 4,
        dropout: float = 0.25,
        hidden_scale_up: bool = False,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        single_dtype: Optional[ttnn.DataType] = None,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.n_heads = int(n_heads)
        self.c_z = int(c_z)
        self.c_s = int(c_s)
        self.p_drop = float(dropout)
        self.hidden_scale_up = bool(hidden_scale_up)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.single_dtype = dtype if single_dtype is None else single_dtype

        if self.hidden_scale_up:
            no_heads_pair = self.c_z // int(c_hidden_pair_att)
            c_hidden_mul = self.c_z
        self.c_hidden_mul = int(c_hidden_mul)
        self.c_hidden_pair_att = int(c_hidden_pair_att)
        self.no_heads_pair = int(no_heads_pair)
        self.num_intermediate_factor = int(num_intermediate_factor)

        self.tri_mul_out = MolTriangleMultiplication(
            c_z=self.c_z,
            c_hidden=self.c_hidden_mul,
            outgoing=True,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        self.tri_mul_in = MolTriangleMultiplication(
            c_z=self.c_z,
            c_hidden=self.c_hidden_mul,
            outgoing=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        self.tri_att_start = MolTriangleAttention(
            c_in=self.c_z,
            c_hidden=self.c_hidden_pair_att,
            no_heads=self.no_heads_pair,
            starting=True,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        # Upstream PairformerBlock transposes z & pair_mask around tri_att_end (whose internal
        # starting=True). Setting starting=False here performs that exact single transpose.
        self.tri_att_end = MolTriangleAttention(
            c_in=self.c_z,
            c_hidden=self.c_hidden_pair_att,
            no_heads=self.no_heads_pair,
            starting=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        self.pair_transition = MolTransition(
            c_in=self.c_z,
            n=self.num_intermediate_factor,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )

        if self.c_s > 0:
            self.attention_pair_bias = MolAttentionPairBias(
                has_s=False,
                create_offset_ln_z=True,
                n_heads=self.n_heads,
                c_a=self.c_s,
                c_z=self.c_z,
                cross_attention_mode=False,
                mesh_device=mesh_device,
                dtype=self.single_dtype,
                high_precision=high_precision,
            )
            self.single_transition = MolTransition(
                c_in=self.c_s,
                n=4,
                mesh_device=mesh_device,
                dtype=self.single_dtype,
                high_precision=high_precision,
            )
        else:
            self.attention_pair_bias = None
            self.single_transition = None

    def forward(
        self,
        s: Optional[ttnn.Tensor],
        z: ttnn.Tensor,
        pair_mask: Optional[ttnn.Tensor] = None,
        *,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
        pair_transition_chunk_size: Optional[int] = None,
        ccl=None,
    ) -> tuple[Optional[ttnn.Tensor], ttnn.Tensor]:
        """Run one Pairformer block on single ``s`` (optional when ``c_s==0``) and pair ``z``.

        Supports mixed-precision FP32 residual streams automatically: when ``z`` (or ``s``) is
        ``ttnn.float32`` while ``self.dtype == ttnn.bfloat16``, each sublayer receives a BF16
        input and its delta is accumulated back into the FP32 residual stream.
        """
        z_in, owns_in = _as_compute_dtype(z, self.dtype)
        tmu_out = self.tri_mul_out(z_in, n_valid=n_valid, pair_mask=pair_mask, ccl=ccl)
        if owns_in:
            ttnn.deallocate(z_in)
        z_cur = _residual_add_mixed(z, tmu_out)
        ttnn.deallocate(tmu_out)

        z_in, owns_in = _as_compute_dtype(z_cur, self.dtype)
        tmu_in = self.tri_mul_in(z_in, n_valid=n_valid, pair_mask=pair_mask, ccl=ccl)
        if owns_in:
            ttnn.deallocate(z_in)
        z_next = _residual_add_mixed(z_cur, tmu_in)
        ttnn.deallocate(tmu_in)
        ttnn.deallocate(z_cur)
        z_cur = z_next

        z_in, owns_in = _as_compute_dtype(z_cur, self.dtype)
        att_start = self.tri_att_start(z_in, n_valid=n_valid, pair_mask=pair_mask, chunk_size=chunk_size, ccl=ccl)
        if owns_in:
            ttnn.deallocate(z_in)
        z_next = _residual_add_mixed(z_cur, att_start)
        ttnn.deallocate(att_start)
        ttnn.deallocate(z_cur)
        z_cur = z_next

        z_in, owns_in = _as_compute_dtype(z_cur, self.dtype)
        att_end = self.tri_att_end(z_in, n_valid=n_valid, pair_mask=pair_mask, chunk_size=chunk_size, ccl=ccl)
        if owns_in:
            ttnn.deallocate(z_in)
        z_next = _residual_add_mixed(z_cur, att_end)
        ttnn.deallocate(att_end)
        ttnn.deallocate(z_cur)
        z_cur = z_next

        z_in, owns_in = _as_compute_dtype(z_cur, self.dtype)
        eff_pt_chunk = pair_transition_chunk_size
        if eff_pt_chunk is None and ccl is None and len(z_in.shape) >= 2 and int(z_in.shape[-2]) > 512 and self.c_z >= 320:
            eff_pt_chunk = 256
        pair_tr = self.pair_transition(z_in, chunk_size=eff_pt_chunk)
        if owns_in:
            ttnn.deallocate(z_in)
        z_out = _residual_add_mixed(z_cur, pair_tr)
        ttnn.deallocate(pair_tr)
        ttnn.deallocate(z_cur)

        s_out = s
        if self.c_s > 0:
            assert s is not None, "TTPairformerBlock with c_s > 0 requires single tensor s."
            assert self.attention_pair_bias is not None and self.single_transition is not None
            s_in, owns_s_in = _as_compute_dtype(s, self.single_dtype)
            z_apb, owns_z_apb = _as_compute_dtype(z_out, self.single_dtype)
            if ccl is not None:
                n_tok = int(s_in.shape[-2])
                pb_apb = self.attention_pair_bias.project_pair_bias_sharded(z_apb, ccl, n_tok=n_tok)
                if owns_z_apb:
                    ttnn.deallocate(z_apb)
                apb_delta = self.attention_pair_bias(s_in, s=None, pair_bias=pb_apb, n_valid=n_valid)
                ttnn.deallocate(pb_apb)
            else:
                apb_delta = self.attention_pair_bias(s_in, s=None, z=z_apb, n_valid=n_valid)
                if owns_z_apb:
                    ttnn.deallocate(z_apb)
            if owns_s_in:
                ttnn.deallocate(s_in)
            s_mid = _residual_add_mixed(s, apb_delta)
            ttnn.deallocate(apb_delta)

            s_in, owns_s_in = _as_compute_dtype(s_mid, self.single_dtype)
            st_delta = self.single_transition(s_in)
            if owns_s_in:
                ttnn.deallocate(s_in)
            s_out = _residual_add_mixed(s_mid, st_delta)
            ttnn.deallocate(st_delta)
            ttnn.deallocate(s_mid)

        return s_out, z_out


class TTPairMixerBlock(Module):
    """Implements upstream ``mol.model.modules.pairformer.PairMixerBlock`` (no triangle attention)."""

    def __init__(
        self,
        n_heads: int = 16,
        c_z: int = 128,
        c_s: int = 384,
        c_hidden_mul: int = 128,
        num_intermediate_factor: int = 4,
        dropout: float = 0.25,
        hidden_scale_up: bool = False,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        single_dtype: Optional[ttnn.DataType] = None,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.n_heads = int(n_heads)
        self.c_z = int(c_z)
        self.c_s = int(c_s)
        self.p_drop = float(dropout)
        self.hidden_scale_up = bool(hidden_scale_up)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.single_dtype = dtype if single_dtype is None else single_dtype

        if self.hidden_scale_up:
            c_hidden_mul = self.c_z
        self.c_hidden_mul = int(c_hidden_mul)
        self.num_intermediate_factor = int(num_intermediate_factor)

        self.tri_mul_out = MolTriangleMultiplication(
            c_z=self.c_z,
            c_hidden=self.c_hidden_mul,
            outgoing=True,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        self.tri_mul_in = MolTriangleMultiplication(
            c_z=self.c_z,
            c_hidden=self.c_hidden_mul,
            outgoing=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        self.pair_transition = MolTransition(
            c_in=self.c_z,
            n=self.num_intermediate_factor,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )

        if self.c_s > 0:
            self.attention_pair_bias = MolAttentionPairBias(
                has_s=False,
                create_offset_ln_z=True,
                n_heads=self.n_heads,
                c_a=self.c_s,
                c_z=self.c_z,
                cross_attention_mode=False,
                mesh_device=mesh_device,
                dtype=self.single_dtype,
                high_precision=high_precision,
            )
            self.single_transition = MolTransition(
                c_in=self.c_s,
                n=4,
                mesh_device=mesh_device,
                dtype=self.single_dtype,
                high_precision=high_precision,
            )
        else:
            self.attention_pair_bias = None
            self.single_transition = None

    def forward(
        self,
        s: Optional[ttnn.Tensor],
        z: ttnn.Tensor,
        pair_mask: Optional[ttnn.Tensor] = None,
        *,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
        pair_transition_chunk_size: Optional[int] = None,
        ccl=None,
    ) -> tuple[Optional[ttnn.Tensor], ttnn.Tensor]:
        """Run one PairMixer block (TriMulOut/In + PairTransition + optional single updates)."""
        del chunk_size
        z_in, owns_in = _as_compute_dtype(z, self.dtype)
        tmu_out = self.tri_mul_out(z_in, n_valid=n_valid, pair_mask=pair_mask, ccl=ccl)
        if owns_in:
            ttnn.deallocate(z_in)
        z_cur = _residual_add_mixed(z, tmu_out)
        ttnn.deallocate(tmu_out)

        z_in, owns_in = _as_compute_dtype(z_cur, self.dtype)
        tmu_in = self.tri_mul_in(z_in, n_valid=n_valid, pair_mask=pair_mask, ccl=ccl)
        if owns_in:
            ttnn.deallocate(z_in)
        z_next = _residual_add_mixed(z_cur, tmu_in)
        ttnn.deallocate(tmu_in)
        ttnn.deallocate(z_cur)
        z_cur = z_next

        z_in, owns_in = _as_compute_dtype(z_cur, self.dtype)
        eff_pt_chunk = pair_transition_chunk_size
        if eff_pt_chunk is None and ccl is None and len(z_in.shape) >= 2 and int(z_in.shape[-2]) > 512 and self.c_z >= 320:
            eff_pt_chunk = 256
        pair_tr = self.pair_transition(z_in, chunk_size=eff_pt_chunk)
        if owns_in:
            ttnn.deallocate(z_in)
        z_out = _residual_add_mixed(z_cur, pair_tr)
        ttnn.deallocate(pair_tr)
        ttnn.deallocate(z_cur)

        s_out = s
        if self.c_s > 0:
            assert s is not None, "TTPairMixerBlock with c_s > 0 requires single tensor s."
            assert self.attention_pair_bias is not None and self.single_transition is not None
            s_in, owns_s_in = _as_compute_dtype(s, self.single_dtype)
            z_apb, owns_z_apb = _as_compute_dtype(z_out, self.single_dtype)
            if ccl is not None:
                n_tok = int(s_in.shape[-2])
                pb_apb = self.attention_pair_bias.project_pair_bias_sharded(z_apb, ccl, n_tok=n_tok)
                if owns_z_apb:
                    ttnn.deallocate(z_apb)
                apb_delta = self.attention_pair_bias(s_in, s=None, pair_bias=pb_apb, n_valid=n_valid)
                ttnn.deallocate(pb_apb)
            else:
                apb_delta = self.attention_pair_bias(s_in, s=None, z=z_apb, n_valid=n_valid)
                if owns_z_apb:
                    ttnn.deallocate(z_apb)
            if owns_s_in:
                ttnn.deallocate(s_in)
            s_mid = _residual_add_mixed(s, apb_delta)
            ttnn.deallocate(apb_delta)

            s_in, owns_s_in = _as_compute_dtype(s_mid, self.single_dtype)
            st_delta = self.single_transition(s_in)
            if owns_s_in:
                ttnn.deallocate(s_in)
            s_out = _residual_add_mixed(s_mid, st_delta)
            ttnn.deallocate(st_delta)
            ttnn.deallocate(s_mid)

        return s_out, z_out


class TTPairformerWidthAdapter(Module):
    """Implements upstream ``mol.model.modules.pairformer.PairformerWidthAdapter``."""

    def __init__(
        self,
        c_z_in: int,
        c_z_out: int,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_z_in = int(c_z_in)
        self.c_z_out = int(c_z_out)
        self.mesh_device = mesh_device
        self.dtype = dtype

        if self.c_z_in != self.c_z_out:
            self.pair_adapter = MolLinear(
                self.c_z_in,
                self.c_z_out,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
            )
        else:
            self.pair_adapter = None

    def forward(
        self,
        s: Optional[ttnn.Tensor],
        z: ttnn.Tensor,
        **_: Any,
    ) -> tuple[Optional[ttnn.Tensor], ttnn.Tensor]:
        if self.pair_adapter is None:
            return s, z
        in_dtype = z.dtype
        z_in, owns_in = _as_compute_dtype(z, self.dtype)
        out = self.pair_adapter(z_in)
        if owns_in:
            ttnn.deallocate(z_in)
        if out.dtype != in_dtype:
            out_cast = ttnn.typecast(out, in_dtype)
            ttnn.deallocate(out)
            out = out_cast
        return s, out


class TTPairformerStack(Module):
    """Implements upstream ``mol.model.modules.pairformer.PairformerStack`` (AF3 Alg. 17 + Mol-1 PairMixer/Adapters).

    Materializes ``self.blocks`` (``ModuleList``) and ``self.adapters`` (``MolModuleDict``) with exact
    upstream keys ``before_block_{idx}`` and ``after_blocks`` only at pair-width transitions.
    """

    def __init__(
        self,
        n_blocks: int = 48,
        n_heads: int = 16,
        c_z: int = 128,
        c_s: int = 384,
        num_intermediate_factor: int = 4,
        dropout: float = 0.25,
        blocks_per_ckpt: Optional[int] = None,
        hidden_scale_up: bool = False,
        n_pairmixer_blocks: int = 0,
        c_z_pairmixer: Optional[int] = None,
        c_z_pairformer: Optional[int] = None,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        single_dtype: Optional[ttnn.DataType] = None,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        if isinstance(n_pairmixer_blocks, bool) or not isinstance(n_pairmixer_blocks, int):
            raise TypeError(
                f"n_pairmixer_blocks must be an integer, got {type(n_pairmixer_blocks).__name__}"
            )
        if not 0 <= n_pairmixer_blocks <= n_blocks:
            raise ValueError(
                "n_pairmixer_blocks must satisfy 0 <= n_pairmixer_blocks <= n_blocks, "
                f"got n_pairmixer_blocks={n_pairmixer_blocks}, n_blocks={n_blocks}"
            )

        resident_c_z = int(c_z)
        pairmixer_c_z = resident_c_z if c_z_pairmixer is None else c_z_pairmixer
        pairformer_c_z = resident_c_z if c_z_pairformer is None else c_z_pairformer
        if isinstance(pairmixer_c_z, bool) or not isinstance(pairmixer_c_z, int):
            raise TypeError(f"c_z_pairmixer must be an integer, got {type(pairmixer_c_z).__name__}")
        if isinstance(pairformer_c_z, bool) or not isinstance(pairformer_c_z, int):
            raise TypeError(f"c_z_pairformer must be an integer, got {type(pairformer_c_z).__name__}")
        if pairmixer_c_z <= 0:
            raise ValueError(f"c_z_pairmixer must be positive, got {pairmixer_c_z}")
        if pairformer_c_z <= 0:
            raise ValueError(f"c_z_pairformer must be positive, got {pairformer_c_z}")

        self.n_blocks = int(n_blocks)
        self.n_heads = int(n_heads)
        self.c_s = int(c_s)
        self.c_z = resident_c_z
        self.c_z_pairmixer = pairmixer_c_z
        self.c_z_pairformer = pairformer_c_z
        self.blocks_per_ckpt = blocks_per_ckpt
        self.n_pairmixer_blocks = int(n_pairmixer_blocks)
        self.n_pairformer_blocks = self.n_blocks - self.n_pairmixer_blocks
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.blocks = ModuleList()
        self.adapters = MolModuleDict()
        self._adapter_before_block: dict[int, str] = {}

        current_c_z = resident_c_z
        for block_idx in range(self.n_blocks):
            is_pairmixer = block_idx < self.n_pairmixer_blocks
            block_c_z = pairmixer_c_z if is_pairmixer else pairformer_c_z
            if current_c_z != block_c_z:
                adapter_name = f"before_block_{block_idx}"
                self.adapters[adapter_name] = TTPairformerWidthAdapter(
                    current_c_z,
                    block_c_z,
                    mesh_device=mesh_device,
                    dtype=dtype,
                    high_precision=high_precision,
                )
                self._adapter_before_block[block_idx] = adapter_name
                current_c_z = block_c_z

            if is_pairmixer:
                block: Module = TTPairMixerBlock(
                    n_heads=self.n_heads,
                    c_z=block_c_z,
                    c_s=self.c_s,
                    num_intermediate_factor=num_intermediate_factor,
                    dropout=dropout,
                    hidden_scale_up=hidden_scale_up,
                    mesh_device=mesh_device,
                    dtype=dtype,
                    single_dtype=single_dtype,
                    high_precision=high_precision,
                )
            else:
                block = TTPairformerBlock(
                    n_heads=self.n_heads,
                    c_z=block_c_z,
                    c_s=self.c_s,
                    num_intermediate_factor=num_intermediate_factor,
                    dropout=dropout,
                    hidden_scale_up=hidden_scale_up,
                    mesh_device=mesh_device,
                    dtype=dtype,
                    single_dtype=single_dtype,
                    high_precision=high_precision,
                )
            self.blocks.append(block)

        self._output_adapter_name: Optional[str] = None
        if current_c_z != resident_c_z:
            self._output_adapter_name = "after_blocks"
            self.adapters[self._output_adapter_name] = TTPairformerWidthAdapter(
                current_c_z,
                resident_c_z,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
            )

    def forward(
        self,
        s: Optional[ttnn.Tensor],
        z: ttnn.Tensor,
        pair_mask: Optional[ttnn.Tensor] = None,
        *,
        n_valid: Optional[int] = None,
        chunk_size: Optional[int] = None,
        pairmixer_transition_chunk_size: Optional[int] = None,
        pairformer_transition_chunk_size: Optional[int] = None,
        ccl=None,
    ) -> tuple[Optional[ttnn.Tensor], ttnn.Tensor]:
        """Run all leading PairMixer blocks, width adapters, and Pairformer blocks."""
        s_cur = s
        z_cur = z
        owns_s = False
        owns_z = False

        for block_idx, block in enumerate(self.blocks):
            adapter_name = self._adapter_before_block.get(block_idx)
            if adapter_name is not None:
                s_next, z_next = self.adapters[adapter_name](s_cur, z_cur)
                if owns_z and z_next is not z_cur:
                    ttnn.deallocate(z_cur)
                z_cur = z_next
                owns_z = z_cur is not z
                s_cur = s_next

            tr_chunk = (
                pairmixer_transition_chunk_size
                if isinstance(block, TTPairMixerBlock)
                else pairformer_transition_chunk_size
            )
            s_next, z_next = block(
                s_cur,
                z_cur,
                pair_mask=pair_mask,
                n_valid=n_valid,
                chunk_size=chunk_size,
                pair_transition_chunk_size=tr_chunk,
                ccl=ccl,
            )
            if owns_z and z_next is not z_cur:
                ttnn.deallocate(z_cur)
            z_cur = z_next
            owns_z = True

            if s_next is not s_cur:
                if owns_s and s_cur is not None:
                    ttnn.deallocate(s_cur)
                s_cur = s_next
                owns_s = s_cur is not None

        if self._output_adapter_name is not None:
            s_next, z_next = self.adapters[self._output_adapter_name](s_cur, z_cur)
            if owns_z and z_next is not z_cur:
                ttnn.deallocate(z_cur)
            z_cur = z_next
            s_cur = s_next

        return s_cur, z_cur


__all__ = [
    "MolModuleDict",
    "TTPairMixerBlock",
    "TTPairformerBlock",
    "TTPairformerStack",
    "TTPairformerWidthAdapter",
]
