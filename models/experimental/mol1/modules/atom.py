# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Atom-level and input-embedding TTNN modules for Mol-1 (mol-1-base).

Implements upstream ``molence/Mol-1`` modules with 1-to-1 ``state_dict`` key compatibility
under ``load_torch_state_dict(..., strict=True)``:
- ``TTAtomSmallMLP`` (``small_mlp.{1,3,5}.weight``)
- ``TTAtomTransformer`` (AF3 Algorithm 7, 3-block local 32x128 cross-attention)
- ``TTAtomAttentionEncoder`` (AF3 Algorithm 5, both ``has_coords=False`` BF16 and ``has_coords=True`` FP32)
- ``TTAtomAttentionDecoder`` (AF3 Algorithm 6, FP32 coordinate update decoder)
- ``TTInputFeatureEmbedder`` (AF3 Algorithm 2, BF16 449-d token input embedding)
"""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import torch

import ttnn
from models.experimental.mol1.modules.common import (
    MolLayerNormModule,
    MolLinear,
    ensure_mesh_device,
)
from models.experimental.mol1.modules.diffusion_transformer import (
    TTAtomCondCache,
    TTDiffusionTransformer,
    TTProjectedPairBiases,
)
from models.experimental.mol1.ops.atom_ops import (
    aggregate_atom_to_token_ttnn,
    build_k_trunk_indices,
    build_local_mask_bias,
    build_pair_gather_indices,
    gather_pair_embedding_in_dense_trunk_ttnn,
    gather_rows_ttnn,
    prepare_scatter_mean_tensors,
    rearrange_qk_to_dense_trunk_ttnn,
)
from models.experimental.mol1.ops.common import (
    Mol1OpPrecision,
    get_compute_kernel_config,
    safe_deallocate,
)
from models.tt_dit.layers.module import Module


# ---------------------------------------------------------------------------
# Internal layout / gather / shape helpers
# ---------------------------------------------------------------------------


def _ensure_rm_with_shape_and_dtype(
    t: ttnn.Tensor,
    target_shape: tuple[int, ...],
    dtype: ttnn.DataType,
) -> tuple[ttnn.Tensor, bool]:
    """Return a ``ROW_MAJOR_LAYOUT`` tensor of ``target_shape`` and ``dtype``.

    Returns ``(tensor_rm, owns_tensor)`` so callers can safely deallocate temporaries.
    """
    cur = t
    owns = False

    if cur.dtype != dtype:
        if cur.layout != ttnn.TILE_LAYOUT:
            tmp_tile = ttnn.to_layout(cur, ttnn.TILE_LAYOUT)
            cur = ttnn.typecast(tmp_tile, dtype)
            ttnn.deallocate(tmp_tile)
        else:
            cur = ttnn.typecast(cur, dtype)
        owns = True

    if cur.layout != ttnn.ROW_MAJOR_LAYOUT:
        nxt = ttnn.to_layout(cur, ttnn.ROW_MAJOR_LAYOUT)
        if owns:
            ttnn.deallocate(cur)
        cur = nxt
        owns = True

    if tuple(int(d) for d in cur.shape) != target_shape:
        nxt = ttnn.reshape(cur, target_shape)
        if owns:
            safe_deallocate(cur, nxt)
        cur = nxt
        owns = True

    return cur, owns


def _ensure_tile_with_shape_and_dtype(
    t: ttnn.Tensor,
    target_shape: tuple[int, ...],
    dtype: ttnn.DataType,
) -> tuple[ttnn.Tensor, bool]:
    """Return a ``TILE_LAYOUT`` tensor of ``target_shape`` and ``dtype`` safely."""
    cur_shape = tuple(int(d) for d in t.shape)
    if cur_shape == target_shape and t.layout == ttnn.TILE_LAYOUT and t.dtype == dtype:
        return t, False

    if cur_shape == target_shape:
        cur = t
        owns = False
        if cur.layout != ttnn.TILE_LAYOUT:
            cur = ttnn.to_layout(cur, ttnn.TILE_LAYOUT)
            owns = True
        if cur.dtype != dtype:
            nxt = ttnn.typecast(cur, dtype)
            if owns:
                ttnn.deallocate(cur)
            cur = nxt
            owns = True
        return cur, owns

    # If only leading dims changed (last 2 dims identical) and already TILE, reshape directly.
    if (
        t.layout == ttnn.TILE_LAYOUT
        and len(cur_shape) >= 2
        and len(target_shape) >= 2
        and cur_shape[-2:] == target_shape[-2:]
    ):
        cur = ttnn.reshape(t, target_shape)
        owns = True
        if cur.dtype != dtype:
            nxt = ttnn.typecast(cur, dtype)
            safe_deallocate(cur, t, nxt)
            cur = nxt
        return cur, owns

    rm, owns_rm = _ensure_rm_with_shape_and_dtype(t, target_shape, dtype)
    out = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
    if owns_rm:
        safe_deallocate(rm, t, out)
    return out, True


def _concat_last_dim_to_tile(
    tensors_with_shapes: list[tuple[ttnn.Tensor, tuple[int, ...]]],
    dtype: ttnn.DataType,
) -> ttnn.Tensor:
    """Concatenate tensors along ``dim=-1`` in ``ROW_MAJOR_LAYOUT`` and convert to ``TILE_LAYOUT``.

    Avoids tile-padding corruption when any input or the concatenated width is non-32-aligned
    (e.g. ``[1, 128, 256] -> 385`` or ``[384, 32, 32, 1] -> 449``).
    """
    rm_tensors: list[ttnn.Tensor] = []
    rm_owners: list[tuple[ttnn.Tensor, ttnn.Tensor, bool]] = []
    try:
        for orig, shape in tensors_with_shapes:
            rm, owns = _ensure_rm_with_shape_and_dtype(orig, shape, dtype)
            rm_tensors.append(rm)
            rm_owners.append((rm, orig, owns))
        cat_rm = ttnn.concat(rm_tensors, dim=-1)
    finally:
        for rm, orig, owns in rm_owners:
            if owns:
                safe_deallocate(rm, orig)

    out_tile = ttnn.to_layout(cat_rm, ttnn.TILE_LAYOUT)
    ttnn.deallocate(cat_rm)
    return out_tile


def _broadcast_token_to_atom_ttnn(
    x_token: ttnn.Tensor,
    atom_to_token_idx_ttnn: ttnn.Tensor,
) -> ttnn.Tensor:
    """Broadcast token tensor ``[*lead_dims, N_token, D]`` to ``[*lead_dims, N_atom, D]`` on device.

    Wraps Stage 2b's ``gather_rows_ttnn`` (which requires a 2D table) to handle arbitrary
    leading batch dimensions (e.g. ``[N_token, D]``, ``[1, N_token, D]``, ``[S, N_token, D]``)
    in both ``ttnn.bfloat16`` and ``ttnn.float32``.
    """
    x_shape = tuple(int(d) for d in x_token.shape)
    assert len(x_shape) >= 2, f"x_token must have rank >= 2 ([..., N_token, D]), got {x_shape}"
    lead_dims = x_shape[:-2]
    n_token, d = x_shape[-2], x_shape[-1]
    lead_prod = math.prod(lead_dims) if lead_dims else 1
    n_atom = int(atom_to_token_idx_ttnn.shape[-1])
    orig_layout = x_token.layout

    if len(x_shape) == 2:
        return gather_rows_ttnn(atom_to_token_idx_ttnn, x_token, output_layout=orig_layout)

    owns_rm = x_token.layout != ttnn.ROW_MAJOR_LAYOUT
    x_rm = ttnn.to_layout(x_token, ttnn.ROW_MAJOR_LAYOUT) if owns_rm else x_token

    if lead_prod == 1:
        x_2d = ttnn.reshape(x_rm, (n_token, d))
        gathered_rm = gather_rows_ttnn(
            atom_to_token_idx_ttnn,
            x_2d,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        if owns_rm:
            safe_deallocate(x_rm, x_token)
        out_rm = ttnn.reshape(gathered_rm, (*lead_dims, n_atom, d))
    else:
        # Fold batch dims onto feature width: [B, N_token, D] -> [N_token, B * D] -> ONE gather
        x_3d = ttnn.reshape(x_rm, (lead_prod, n_token, d))
        x_perm = ttnn.permute(x_3d, (1, 0, 2))
        if owns_rm:
            safe_deallocate(x_rm, x_token)
        x_2d = ttnn.reshape(x_perm, (n_token, lead_prod * d))
        gathered_rm = gather_rows_ttnn(
            atom_to_token_idx_ttnn,
            x_2d,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.deallocate(x_perm)
        g3 = ttnn.reshape(gathered_rm, (n_atom, lead_prod, d))
        p3 = ttnn.permute(g3, (1, 0, 2))
        ttnn.deallocate(gathered_rm)
        out_rm = ttnn.reshape(p3, (*lead_dims, n_atom, d))

    if orig_layout == ttnn.TILE_LAYOUT:
        out_tile = ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(out_rm)
        return out_tile
    return out_rm


def prepare_atom_index_cache(
    atom_to_token_idx: torch.Tensor,
    n_token: int,
    *,
    c_token: int,
    n_queries: int = 32,
    n_keys: int = 128,
    mesh_device: ttnn.MeshDevice,
    dtype: ttnn.DataType = ttnn.bfloat16,
    batch_dims: tuple[int, ...] = (),
    include_pair_gather: bool = True,
) -> dict[str, Any]:
    """Precompute request-constant device index/mask tensors for Atom encoder & decoder.

    Eliminates per-call CPU->device index transfers across denoising steps or warm timings.
    """
    ensure_mesh_device(mesh_device)
    idx_1d = atom_to_token_idx.detach().cpu().to(torch.int64).reshape(-1)
    n_atom = int(idx_1d.numel())

    atom_to_token_idx_ttnn = ttnn.from_torch(
        idx_1d.to(torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
    )

    k_trunk_idx_cpu, mask_trunked_cpu, pad_info = build_k_trunk_indices(
        n_atom, n_queries=n_queries, n_keys=n_keys
    )
    k_trunk_idx_ttnn = ttnn.from_torch(
        k_trunk_idx_cpu,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
    )
    local_mask_bias_ttnn = build_local_mask_bias(
        n_atom,
        n_queries=n_queries,
        n_keys=n_keys,
        device=mesh_device,
        dtype=dtype,
        neg_inf=-1e9,
    )

    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    mask_trunked_ttnn = ttnn.from_torch(
        mask_trunked_cpu.unsqueeze(-1).to(dtype=torch_dtype).contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
    )

    scatter_idx_ttnn, inv_atom_count_ttnn = prepare_scatter_mean_tensors(
        idx_1d,
        n_token=n_token,
        feat_dim=c_token,
        device=mesh_device,
        dtype=ttnn.float32,
        batch_dims=batch_dims,
    )
    scatter_zeros_rm = ttnn.zeros(
        (*batch_dims, n_token, c_token),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
    )

    cache: dict[str, Any] = {
        "n_atom": n_atom,
        "n_token": int(n_token),
        "n_trunks": int(pad_info["n_trunks"]),
        "atom_to_token_idx_ttnn": atom_to_token_idx_ttnn,
        "k_trunk_idx_ttnn": k_trunk_idx_ttnn,
        "local_mask_bias_ttnn": local_mask_bias_ttnn,
        "mask_trunked_ttnn": mask_trunked_ttnn,
        "scatter_idx_ttnn": scatter_idx_ttnn,
        "inv_atom_count_ttnn": inv_atom_count_ttnn,
        "scatter_zeros_rm": scatter_zeros_rm,
    }

    if include_pair_gather:
        flat_pair_idx_cpu, _ = build_pair_gather_indices(
            idx_1d, n_token=n_token, n_queries=n_queries, n_keys=n_keys
        )
        cache["flat_pair_idx_ttnn"] = ttnn.from_torch(
            flat_pair_idx_cpu,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
        )

    return cache


def release_atom_index_cache(cache: dict[str, Any]) -> None:
    """Deallocate all device tensors stored in a cache returned by :func:`prepare_atom_index_cache`."""
    for v in cache.values():
        if isinstance(v, ttnn.Tensor):
            try:
                if v.is_allocated():
                    ttnn.deallocate(v)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 1. TTAtomSmallMLP (exact sequential keys: "1", "3", "5")
# ---------------------------------------------------------------------------


class TTAtomSmallMLP(Module):
    """Implements upstream ``AtomAttentionEncoder.small_mlp``.

    Upstream is ``nn.Sequential(ReLU, LinearNoBias, ReLU, LinearNoBias, ReLU, LinearNoBias)``
    with state keys ``1.weight``, ``3.weight``, ``5.weight``. Registers child ``MolLinear``
    modules exclusively via ``self.add_module("1"|"3"|"5", ...)`` for 1-to-1 ``strict=True``
    state-dict loading.
    """

    def __init__(
        self,
        c_atompair: int = 16,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_atompair = int(c_atompair)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.add_module(
            "1",
            MolLinear(
                self.c_atompair,
                self.c_atompair,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                fused_activation=ttnn.UnaryOpType.RELU,
                high_precision=high_precision,
            ),
        )
        self.add_module(
            "3",
            MolLinear(
                self.c_atompair,
                self.c_atompair,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                fused_activation=ttnn.UnaryOpType.RELU,
                high_precision=high_precision,
            ),
        )
        self.add_module(
            "5",
            MolLinear(
                self.c_atompair,
                self.c_atompair,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
            ),
        )

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        h0 = ttnn.relu(x)
        h1 = self._children["1"](h0)  # includes ReLU after linear 1
        ttnn.deallocate(h0)
        h3 = self._children["3"](h1)  # includes ReLU after linear 3
        ttnn.deallocate(h1)
        out = self._children["5"](h3)
        ttnn.deallocate(h3)
        return out


# ---------------------------------------------------------------------------
# 2. TTAtomTransformer (AF3 Algorithm 7)
# ---------------------------------------------------------------------------


class TTAtomTransformer(Module):
    """Implements upstream ``mol.model.modules.transformer.AtomTransformer`` (AF3 Alg. 7).

    Wraps ``self.diffusion_transformer`` with ``cross_attention_mode=True`` and caches/reuses
    ``local_cache`` (``k_trunk_idx_ttnn``, ``local_mask_bias_ttnn``) across all blocks.
    """

    def __init__(
        self,
        c_atom: int = 128,
        c_atompair: int = 16,
        n_blocks: int = 3,
        n_heads: int = 4,
        n_queries: int = 32,
        n_keys: int = 128,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_atom = int(c_atom)
        self.c_atompair = int(c_atompair)
        self.n_blocks = int(n_blocks)
        self.n_heads = int(n_heads)
        self.n_queries = int(n_queries)
        self.n_keys = int(n_keys)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.diffusion_transformer = TTDiffusionTransformer(
            c_a=self.c_atom,
            c_s=self.c_atom,
            c_z=self.c_atompair,
            n_blocks=self.n_blocks,
            n_heads=self.n_heads,
            cross_attention_mode=True,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

        self._local_cache: dict[tuple[int, int, int], dict[str, ttnn.Tensor]] = {}
        self.register_eviction_hook(self._clear_local_cache)

    def _clear_local_cache(self) -> None:
        for entry in self._local_cache.values():
            for t in entry.values():
                if isinstance(t, ttnn.Tensor):
                    try:
                        if t.is_allocated():
                            ttnn.deallocate(t)
                    except Exception:
                        pass
        self._local_cache.clear()

    def get_local_cache(self, n_atom: int) -> dict[str, ttnn.Tensor]:
        """Return (and lazily populate) reusable ``k_trunk_idx_ttnn`` and ``local_mask_bias_ttnn``."""
        key = (int(n_atom), self.n_queries, self.n_keys)
        cached = self._local_cache.get(key)
        if cached is not None:
            return cached
        k_idx_cpu, _, _ = build_k_trunk_indices(n_atom, n_queries=self.n_queries, n_keys=self.n_keys)
        k_idx_tt = ttnn.from_torch(
            k_idx_cpu,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
        )
        l_mask_tt = build_local_mask_bias(
            n_atom,
            n_queries=self.n_queries,
            n_keys=self.n_keys,
            device=self.mesh_device,
            dtype=self.dtype,
            neg_inf=-1e9,
        )
        entry = {
            "k_trunk_idx_ttnn": k_idx_tt,
            "local_mask_bias_ttnn": l_mask_tt,
        }
        self._local_cache[key] = entry
        return entry

    def prepare_local_pair_biases(
        self,
        p: ttnn.Tensor,
        *,
        n_atom: int,
        local_cache: Optional[dict[str, Any]] = None,
    ) -> TTProjectedPairBiases:
        """Precompute constant per-block local ``total_bias`` ``[n_trunks, H, n_queries, n_keys]``."""
        if local_cache is None or local_cache.get("local_mask_bias_ttnn") is None:
            local_cache = self.get_local_cache(n_atom)
        l_mask = local_cache["local_mask_bias_ttnn"]
        return self.diffusion_transformer.prepare_local_pair_biases(p, l_mask)

    def prepare_cond_cache(self, c: ttnn.Tensor) -> TTAtomCondCache:
        """Precompute constant per-block AdaLN & output gates for constant atom conditioning ``c``."""
        return self.diffusion_transformer.prepare_atom_cond_cache(c)

    def forward(
        self,
        q: ttnn.Tensor,
        c: ttnn.Tensor,
        p: Optional[ttnn.Tensor] = None,
        *,
        local_cache: Optional[dict[str, Any]] = None,
        projected_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_cond_cache: Optional[TTAtomCondCache] = None,
    ) -> ttnn.Tensor:
        if projected_pair_biases is None:
            assert p is not None, "Either p or projected_pair_biases must be provided to TTAtomTransformer."
            p_shape = tuple(int(d) for d in p.shape)
            assert len(p_shape) >= 4, f"Expected p shape [..., n_trunks, n_queries, n_keys, c_atompair], got {p_shape}"
            assert p_shape[-3] == self.n_queries, f"Expected n_queries={self.n_queries}, got {p_shape[-3]}"
            assert p_shape[-2] == self.n_keys, f"Expected n_keys={self.n_keys}, got {p_shape[-2]}"

        n_atom = int(q.shape[-2])
        if local_cache is None or (
            local_cache.get("k_trunk_idx_ttnn") is None or local_cache.get("local_mask_bias_ttnn") is None
        ):
            local_cache = self.get_local_cache(n_atom)

        return self.diffusion_transformer(
            a=q,
            s=c,
            z=None if projected_pair_biases is not None else p,
            n_queries=self.n_queries,
            n_keys=self.n_keys,
            projected_pair_biases=projected_pair_biases,
            atom_cond_cache=atom_cond_cache,
            local_cache=local_cache,
        )


# ---------------------------------------------------------------------------
# 3. TTAtomAttentionEncoder (AF3 Algorithm 5)
# ---------------------------------------------------------------------------


class TTAtomAttentionEncoder(Module):
    """Implements upstream ``mol.model.modules.transformer.AtomAttentionEncoder`` (AF3 Alg. 5).

    Supports both:
      - ``has_coords=False`` (trunk ``InputFeatureEmbedder``, BF16, ``c_token=384``)
      - ``has_coords=True`` (``DiffusionModule``, FP32, ``c_token=768``, batched ``N_sample``)
    """

    def __init__(
        self,
        has_coords: bool,
        c_token: int,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_s: int = 384,
        c_z: int = 448,
        n_blocks: int = 3,
        n_heads: int = 4,
        n_queries: int = 32,
        n_keys: int = 128,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.has_coords = bool(has_coords)
        self.c_token = int(c_token)
        self.c_atom = int(c_atom)
        self.c_atompair = int(c_atompair)
        self.c_s = int(c_s)
        self.c_z = int(c_z)
        self.n_blocks = int(n_blocks)
        self.n_heads = int(n_heads)
        self.n_queries = int(n_queries)
        self.n_keys = int(n_keys)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.high_precision = bool(high_precision)
        self._sum_compute_config = get_compute_kernel_config(
            mesh_device, dtype, high_precision=True, packer_l1_acc=False
        )

        # ref_mask (1) + ref_element (128) + ref_atom_name_chars (4 * 64) = 385
        self.c_input_feature = 1 + 128 + 4 * 64

        # Match upstream transformer.py:840-857: keep tiny geometry/pair-init projections and
        # small_mlp (~23 KB total) in FP32 so BF16 InputFeatureEmbedder preserves full coordinate
        # precision before entering the 3-block AtomTransformer.
        geom_dtype = ttnn.float32

        self.linear_no_bias_ref_pos = MolLinear(
            3, self.c_atom, bias=False, mesh_device=mesh_device, dtype=geom_dtype, high_precision=high_precision
        )
        self.linear_no_bias_ref_charge = MolLinear(
            1, self.c_atom, bias=False, mesh_device=mesh_device, dtype=geom_dtype, high_precision=high_precision
        )
        self.linear_no_bias_f = MolLinear(
            self.c_input_feature,
            self.c_atom,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        self.linear_no_bias_d = MolLinear(
            3, self.c_atompair, bias=False, mesh_device=mesh_device, dtype=geom_dtype, high_precision=high_precision
        )
        self.linear_no_bias_invd = MolLinear(
            1, self.c_atompair, bias=False, mesh_device=mesh_device, dtype=geom_dtype, high_precision=high_precision
        )
        self.linear_no_bias_v = MolLinear(
            1, self.c_atompair, bias=False, mesh_device=mesh_device, dtype=geom_dtype, high_precision=high_precision
        )

        if self.has_coords:
            self.layernorm_s = MolLayerNormModule(
                self.c_s, mesh_device=mesh_device, dtype=dtype, create_scale=True, create_offset=False
            )
            self.linear_no_bias_s = MolLinear(
                self.c_s, self.c_atom, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision
            )
            self.layernorm_z = MolLayerNormModule(
                self.c_z, mesh_device=mesh_device, dtype=dtype, create_scale=True, create_offset=False
            )
            self.linear_no_bias_z = MolLinear(
                self.c_z,
                self.c_atompair,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
            )
            self.linear_no_bias_r = MolLinear(
                3, self.c_atom, bias=False, mesh_device=mesh_device, dtype=geom_dtype, high_precision=True
            )
        else:
            self.layernorm_s = None
            self.linear_no_bias_s = None
            self.layernorm_z = None
            self.linear_no_bias_z = None
            self.linear_no_bias_r = None

        self.linear_no_bias_cl = MolLinear(
            self.c_atom,
            self.c_atompair,
            bias=False,
            mesh_device=mesh_device,
            dtype=geom_dtype,
            high_precision=high_precision,
        )
        self.linear_no_bias_cm = MolLinear(
            self.c_atom,
            self.c_atompair,
            bias=False,
            mesh_device=mesh_device,
            dtype=geom_dtype,
            high_precision=high_precision,
        )
        self.small_mlp = TTAtomSmallMLP(
            c_atompair=self.c_atompair,
            mesh_device=mesh_device,
            dtype=geom_dtype,
            high_precision=high_precision,
        )
        self.atom_transformer = TTAtomTransformer(
            c_atom=self.c_atom,
            c_atompair=self.c_atompair,
            n_blocks=self.n_blocks,
            n_heads=self.n_heads,
            n_queries=self.n_queries,
            n_keys=self.n_keys,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.linear_no_bias_q = MolLinear(
            self.c_atom, self.c_token, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision
        )

    def _resolve_mask_trunked(
        self,
        pad_info: Optional[dict[str, Any]],
        n_atom: int,
        mask_trunked_ttnn: Optional[ttnn.Tensor],
    ) -> tuple[ttnn.Tensor, bool]:
        """Resolve ``mask_trunked`` as ``[..., n_trunks, n_queries, n_keys, 1]`` TILE tensor."""
        if mask_trunked_ttnn is not None:
            return mask_trunked_ttnn, False
        if pad_info is not None and isinstance(pad_info.get("mask_trunked_ttnn"), ttnn.Tensor):
            return pad_info["mask_trunked_ttnn"], False
        if pad_info is not None and "mask_trunked" in pad_info:
            m = pad_info["mask_trunked"]
            if isinstance(m, ttnn.Tensor):
                m_shape = tuple(int(d) for d in m.shape)
                target_shape = m_shape if m_shape[-1] == 1 else (*m_shape, 1)
                return _ensure_tile_with_shape_and_dtype(m, target_shape, self.dtype)
            # CPU torch.Tensor (bool/float)
            m_cpu = m.detach().cpu()
            if m_cpu.shape[-1] != 1:
                m_cpu = m_cpu.unsqueeze(-1)
            torch_dtype = torch.float32 if self.dtype == ttnn.float32 else torch.bfloat16
            return (
                ttnn.from_torch(
                    m_cpu.to(dtype=torch_dtype).contiguous(),
                    dtype=self.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh_device,
                ),
                True,
            )

        # Fallback: compute standard mask_trunked from n_atom
        _, mask_cpu, _ = build_k_trunk_indices(n_atom, n_queries=self.n_queries, n_keys=self.n_keys)
        torch_dtype = torch.float32 if self.dtype == ttnn.float32 else torch.bfloat16
        return (
            ttnn.from_torch(
                mask_cpu.unsqueeze(-1).to(dtype=torch_dtype).contiguous(),
                dtype=self.dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
            ),
            True,
        )

    def prepare_cache(
        self,
        ref_pos: ttnn.Tensor,
        ref_charge: ttnn.Tensor,
        ref_mask: ttnn.Tensor,
        ref_element: ttnn.Tensor,
        ref_atom_name_chars: ttnn.Tensor,
        atom_to_token_idx: Union[torch.Tensor, ttnn.Tensor],
        d_lm: ttnn.Tensor,
        v_lm: ttnn.Tensor,
        pad_info: Optional[dict[str, Any]] = None,
        r_l: Union[ttnn.Tensor, bool, None] = None,
        z: Optional[ttnn.Tensor] = None,
        *,
        index_cache: Optional[dict[str, Any]] = None,
        flat_pair_idx_ttnn: Optional[ttnn.Tensor] = None,
        mask_trunked_ttnn: Optional[ttnn.Tensor] = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Precompute request-constant ``(p_lm, c_l)`` matching upstream ``AtomAttentionEncoder.prepare_cache``."""
        if index_cache is not None:
            if flat_pair_idx_ttnn is None:
                flat_pair_idx_ttnn = index_cache.get("flat_pair_idx_ttnn")
            if mask_trunked_ttnn is None:
                mask_trunked_ttnn = index_cache.get("mask_trunked_ttnn")

        ref_pos_shape = tuple(int(d) for d in ref_pos.shape)
        batch_shape = ref_pos_shape[:-2]
        n_atom = ref_pos_shape[-2]

        # 1. c_l = linear_no_bias_ref_pos(ref_pos) + linear_no_bias_ref_charge(arcsinh(ref_charge))
        # Geometry projections run in FP32 (matching upstream precision=torch.float32).
        ref_pos_t, owns_rp = _ensure_tile_with_shape_and_dtype(ref_pos, (*batch_shape, n_atom, 3), ttnn.float32)
        c_pos = self.linear_no_bias_ref_pos(ref_pos_t)
        if owns_rp:
            safe_deallocate(ref_pos_t, ref_pos)

        ref_charge_t, owns_rc = _ensure_tile_with_shape_and_dtype(ref_charge, (*batch_shape, n_atom, 1), ttnn.float32)
        charge_asinh = ttnn.asinh(ref_charge_t)
        if owns_rc:
            safe_deallocate(ref_charge_t, ref_charge)
        c_charge = self.linear_no_bias_ref_charge(charge_asinh)
        ttnn.deallocate(charge_asinh)

        c_l = ttnn.add(c_pos, c_charge)
        ttnn.deallocate(c_pos)
        ttnn.deallocate(c_charge)

        # 2. c_l = (c_l + linear_no_bias_f(cat([ref_mask, ref_element, ref_atom_name_chars]))) * ref_mask
        f_cat = _concat_last_dim_to_tile(
            [
                (ref_mask, (*batch_shape, n_atom, 1)),
                (ref_element, (*batch_shape, n_atom, 128)),
                (ref_atom_name_chars, (*batch_shape, n_atom, 4 * 64)),
            ],
            dtype=self.dtype,
        )
        if self.dtype != ttnn.float32:
            c_f = ttnn.matmul(
                f_cat,
                self.linear_no_bias_f.weight.data,
                compute_kernel_config=self._sum_compute_config,
                dtype=ttnn.float32,
            )
        else:
            c_f = self.linear_no_bias_f(f_cat)
        ttnn.deallocate(f_cat)

        c_l_sum = ttnn.add(c_l, c_f)
        ttnn.deallocate(c_l)
        ttnn.deallocate(c_f)

        ref_mask_t, owns_rmask = _ensure_tile_with_shape_and_dtype(ref_mask, (*batch_shape, n_atom, 1), ttnn.float32)
        c_l_f32 = ttnn.multiply(c_l_sum, ref_mask_t)
        ttnn.deallocate(c_l_sum)
        if owns_rmask:
            safe_deallocate(ref_mask_t, ref_mask)
        if self.dtype != ttnn.float32:
            c_l = ttnn.typecast(c_l_f32, self.dtype)
            ttnn.deallocate(c_l_f32)
        else:
            c_l = c_l_f32

        # 3. Pairwise distance & valid mask features in FP32
        d_lm_shape = tuple(int(d) for d in d_lm.shape)
        n_trunks = d_lm_shape[-4]
        d_lm_t, owns_dlm = _ensure_tile_with_shape_and_dtype(d_lm, d_lm_shape, ttnn.float32)
        v_lm_shape = (*d_lm_shape[:-1], 1)
        v_lm_t, owns_vlm = _ensure_tile_with_shape_and_dtype(v_lm, v_lm_shape, ttnn.float32)
        mask_raw, owns_mask_raw = self._resolve_mask_trunked(pad_info, n_atom, mask_trunked_ttnn)
        if mask_raw.dtype != ttnn.float32:
            mask_t = ttnn.typecast(mask_raw, ttnn.float32)
            if owns_mask_raw:
                ttnn.deallocate(mask_raw)
            owns_mask = True
        else:
            mask_t = mask_raw
            owns_mask = owns_mask_raw

        d_proj = self.linear_no_bias_d(d_lm_t)
        dv = ttnn.multiply(d_proj, v_lm_t)
        ttnn.deallocate(d_proj)
        p_lm = ttnn.multiply(dv, mask_t)
        ttnn.deallocate(dv)
        if owns_mask:
            ttnn.deallocate(mask_t)

        # Line 5: invd = 1 / (1 + (d_lm**2).sum(dim=-1, keepdim=True)) in FP32
        d_sq = ttnn.multiply(d_lm_t, d_lm_t)
        if owns_dlm:
            safe_deallocate(d_lm_t, d_lm)
        d_sq_sum = ttnn.sum(
            d_sq,
            dim=-1,
            keepdim=True,
            compute_kernel_config=self._sum_compute_config,
        )
        ttnn.deallocate(d_sq)
        denom = ttnn.add(d_sq_sum, 1.0)
        ttnn.deallocate(d_sq_sum)
        invd = ttnn.reciprocal(denom)
        ttnn.deallocate(denom)

        invd_proj = self.linear_no_bias_invd(invd)
        ttnn.deallocate(invd)
        invd_v = ttnn.multiply(invd_proj, v_lm_t)
        ttnn.deallocate(invd_proj)
        p_lm_2 = ttnn.add(p_lm, invd_v)
        ttnn.deallocate(p_lm)
        ttnn.deallocate(invd_v)

        # Line 6: linear_no_bias_v(v_lm) (not multiplied by v_lm)
        v_proj = self.linear_no_bias_v(v_lm_t)
        if owns_vlm:
            safe_deallocate(v_lm_t, v_lm)
        p_lm = ttnn.add(p_lm_2, v_proj)
        ttnn.deallocate(p_lm_2)
        ttnn.deallocate(v_proj)

        # 4. If r_l is not None (has_coords=True / DiffusionModule): add trunk pair embedding z
        if r_l is not None:
            assert z is not None, "z must be provided when r_l is not None"
            assert self.layernorm_z is not None and self.linear_no_bias_z is not None

            z_norm = self.layernorm_z(z)
            z_proj = self.linear_no_bias_z(z_norm)
            ttnn.deallocate(z_norm)

            n_token = int(z_proj.shape[-2])
            owns_fpi = False
            fpi = flat_pair_idx_ttnn
            if fpi is None:
                assert isinstance(atom_to_token_idx, torch.Tensor), (
                    "Provide flat_pair_idx_ttnn (or index_cache) when atom_to_token_idx is a ttnn.Tensor"
                )
                fpi_cpu, _ = build_pair_gather_indices(
                    atom_to_token_idx, n_token=n_token, n_queries=self.n_queries, n_keys=self.n_keys
                )
                fpi = ttnn.from_torch(
                    fpi_cpu,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh_device,
                )
                owns_fpi = True

            try:
                z_local = gather_pair_embedding_in_dense_trunk_ttnn(
                    z_proj,
                    fpi,
                    n_trunks=n_trunks,
                    n_queries=self.n_queries,
                    n_keys=self.n_keys,
                )
            finally:
                ttnn.deallocate(z_proj)
                if owns_fpi:
                    ttnn.deallocate(fpi)

            if z_local.dtype != ttnn.float32:
                z_local_f32 = ttnn.typecast(z_local, ttnn.float32)
                ttnn.deallocate(z_local)
                z_local = z_local_f32

            # Match upstream p_lm.unsqueeze(dim=-5) + z_local:
            # p_lm: [*batch_shape, n_trunks, 32, 128, 16] -> [*batch_shape, 1, n_trunks, 32, 128, 16]
            p_shape = tuple(int(d) for d in p_lm.shape)
            p_5d_shape = (*p_shape[:-4], 1, *p_shape[-4:])
            p_lm_unsq = ttnn.reshape(p_lm, p_5d_shape)

            zl_shape = tuple(int(d) for d in z_local.shape)
            if len(zl_shape) == len(p_5d_shape) - 1:
                z_local_aligned = ttnn.reshape(z_local, (*zl_shape[:-4], 1, *zl_shape[-4:]))
            else:
                z_local_aligned = z_local

            p_lm_out = ttnn.add(p_lm_unsq, z_local_aligned)
            safe_deallocate(p_lm_unsq, p_lm, p_lm_out)
            ttnn.deallocate(p_lm)
            safe_deallocate(z_local_aligned, z_local, p_lm_out)
            ttnn.deallocate(z_local)
            p_lm = p_lm_out

        if self.dtype != ttnn.float32:
            p_lm_cast = ttnn.typecast(p_lm, self.dtype)
            ttnn.deallocate(p_lm)
            p_lm = p_lm_cast

        return p_lm, c_l

    def prepare_step_cache(
        self,
        *,
        c_l: ttnn.Tensor,
        p_lm: ttnn.Tensor,
        s: ttnn.Tensor,
        atom_to_token_idx: Union[torch.Tensor, ttnn.Tensor],
        index_cache: Optional[dict[str, Any]] = None,
        atom_to_token_idx_ttnn: Optional[ttnn.Tensor] = None,
        local_cache: Optional[dict[str, Any]] = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Precompute request-constant ``(c_l_combined, p_lm_out)`` across all 200 diffusion steps.

        Requires ``has_coords=True``. Executes the trunk-single broadcast, trunked pair sum
        ``p_lm + cl_proj + cm_proj``, and ``small_mlp`` residual once per request.
        """
        assert self.has_coords, "prepare_step_cache is only for has_coords=True (DiffusionModule)"
        assert self.layernorm_s is not None and self.linear_no_bias_s is not None

        if index_cache is not None:
            if atom_to_token_idx_ttnn is None:
                atom_to_token_idx_ttnn = index_cache.get("atom_to_token_idx_ttnn")
            if local_cache is None:
                local_cache = index_cache

        n_atom = int(c_l.shape[-2])
        if local_cache is None or (
            local_cache.get("k_trunk_idx_ttnn") is None or local_cache.get("local_mask_bias_ttnn") is None
        ):
            local_cache = self.atom_transformer.get_local_cache(n_atom)
        k_trunk_idx_ttnn = local_cache["k_trunk_idx_ttnn"]

        owns_a2t = False
        a2t_tt = atom_to_token_idx_ttnn
        if a2t_tt is None:
            if isinstance(atom_to_token_idx, ttnn.Tensor):
                a2t_tt = atom_to_token_idx
            else:
                a2t_tt = ttnn.from_torch(
                    atom_to_token_idx.detach().cpu().reshape(-1).to(torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh_device,
                )
                owns_a2t = True

        try:
            s_norm = self.layernorm_s(s)
            s_proj = self.linear_no_bias_s(s_norm)
            ttnn.deallocate(s_norm)
            s_atom = _broadcast_token_to_atom_ttnn(s_proj, a2t_tt)
            ttnn.deallocate(s_proj)

            c_shape = tuple(int(d) for d in c_l.shape)
            c_unsq = ttnn.reshape(c_l, (*c_shape[:-2], 1, c_shape[-2], c_shape[-1]))
            c_l_combined = ttnn.add(c_unsq, s_atom)
            ttnn.deallocate(s_atom)
            safe_deallocate(c_unsq, c_l, c_l_combined)

            c_l_q, c_l_k, _ = rearrange_qk_to_dense_trunk_ttnn(
                c_l_combined,
                c_l_combined,
                n_atom=n_atom,
                n_queries=self.n_queries,
                n_keys=self.n_keys,
                k_trunk_idx_ttnn=k_trunk_idx_ttnn,
                device=self.mesh_device,
            )

            c_lead = tuple(int(d) for d in c_l_combined.shape)[:-2]
            n_trunks = int(c_l_q.shape[-3])

            cl_relu_raw = ttnn.relu(c_l_q)
            safe_deallocate(c_l_q, c_l_combined)
            if cl_relu_raw.dtype != ttnn.float32:
                cl_relu = ttnn.typecast(cl_relu_raw, ttnn.float32)
                ttnn.deallocate(cl_relu_raw)
            else:
                cl_relu = cl_relu_raw
            cl_proj = self.linear_no_bias_cl(cl_relu)
            ttnn.deallocate(cl_relu)
            cl_bcast, _ = _ensure_tile_with_shape_and_dtype(
                cl_proj,
                (*c_lead, n_trunks, self.n_queries, 1, self.c_atompair),
                ttnn.float32,
            )
            safe_deallocate(cl_proj, cl_bcast)

            cm_relu_raw = ttnn.relu(c_l_k)
            safe_deallocate(c_l_k, c_l_combined)
            if cm_relu_raw.dtype != ttnn.float32:
                cm_relu = ttnn.typecast(cm_relu_raw, ttnn.float32)
                ttnn.deallocate(cm_relu_raw)
            else:
                cm_relu = cm_relu_raw
            cm_proj = self.linear_no_bias_cm(cm_relu)
            ttnn.deallocate(cm_relu)
            cm_bcast = ttnn.reshape(cm_proj, (*c_lead, n_trunks, 1, self.n_keys, self.c_atompair))

            p_work = p_lm
            owns_p_work = False
            if p_work.dtype != ttnn.float32:
                p_work = ttnn.typecast(p_work, ttnn.float32)
                owns_p_work = True
            p_lead = tuple(int(d) for d in p_work.shape)[:-4]
            if p_lead != c_lead and len(p_lead) == len(c_lead):
                rep = [
                    c_lead[i] if (p_lead[i] == 1 and c_lead[i] > 1) else 1
                    for i in range(len(p_lead))
                ] + [1, 1, 1, 1]
                if any(r > 1 for r in rep):
                    p_rep = ttnn.repeat(p_work, rep)
                    if owns_p_work:
                        ttnn.deallocate(p_work)
                    p_work = p_rep
                    owns_p_work = True

            p_plus_cl = ttnn.add(p_work, cl_bcast)
            ttnn.deallocate(cl_bcast)
            if owns_p_work:
                ttnn.deallocate(p_work)

            p_plus_cm = ttnn.add(p_plus_cl, cm_bcast)
            ttnn.deallocate(p_plus_cl)
            safe_deallocate(cm_bcast, cm_proj)
            ttnn.deallocate(cm_proj)

            mlp_delta = self.small_mlp(p_plus_cm)
            p_lm_f32 = ttnn.add(p_plus_cm, mlp_delta)
            ttnn.deallocate(p_plus_cm)
            ttnn.deallocate(mlp_delta)
            if self.dtype != ttnn.float32:
                p_lm_out = ttnn.typecast(p_lm_f32, self.dtype)
                ttnn.deallocate(p_lm_f32)
            else:
                p_lm_out = p_lm_f32

            return c_l_combined, p_lm_out
        finally:
            if owns_a2t and a2t_tt is not None:
                ttnn.deallocate(a2t_tt)

    def forward(
        self,
        atom_to_token_idx: Union[torch.Tensor, ttnn.Tensor],
        ref_pos: Optional[ttnn.Tensor] = None,
        ref_charge: Optional[ttnn.Tensor] = None,
        ref_mask: Optional[ttnn.Tensor] = None,
        ref_atom_name_chars: Optional[ttnn.Tensor] = None,
        ref_element: Optional[ttnn.Tensor] = None,
        d_lm: Optional[ttnn.Tensor] = None,
        v_lm: Optional[ttnn.Tensor] = None,
        pad_info: Optional[dict[str, Any]] = None,
        r_l: Optional[ttnn.Tensor] = None,
        s: Optional[ttnn.Tensor] = None,
        z: Optional[ttnn.Tensor] = None,
        p_lm: Optional[ttnn.Tensor] = None,
        c_l: Optional[ttnn.Tensor] = None,
        *,
        n_token: Optional[int] = None,
        index_cache: Optional[dict[str, Any]] = None,
        atom_to_token_idx_ttnn: Optional[ttnn.Tensor] = None,
        flat_pair_idx_ttnn: Optional[ttnn.Tensor] = None,
        scatter_idx_ttnn: Optional[ttnn.Tensor] = None,
        inv_atom_count_ttnn: Optional[ttnn.Tensor] = None,
        mask_trunked_ttnn: Optional[ttnn.Tensor] = None,
        local_cache: Optional[dict[str, Any]] = None,
        c_l_combined: Optional[ttnn.Tensor] = None,
        p_lm_out: Optional[ttnn.Tensor] = None,
        projected_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_cond_cache: Optional[TTAtomCondCache] = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Run ``TTAtomAttentionEncoder`` returning ``(a, q_l, c_l, p_lm)``."""
        has_step_cache = (
            c_l_combined is not None
            and (p_lm_out is not None or projected_pair_biases is not None)
        )
        if self.has_coords:
            assert r_l is not None, "r_l is required when has_coords=True"
            if not has_step_cache:
                assert s is not None, "s is required when has_coords=True"
                assert z is not None or (p_lm is not None and c_l is not None), (
                    "z (or precomputed p_lm/c_l) is required when has_coords=True"
                )

        if index_cache is not None:
            if atom_to_token_idx_ttnn is None:
                atom_to_token_idx_ttnn = index_cache.get("atom_to_token_idx_ttnn")
            if flat_pair_idx_ttnn is None:
                flat_pair_idx_ttnn = index_cache.get("flat_pair_idx_ttnn")
            if scatter_idx_ttnn is None:
                scatter_idx_ttnn = index_cache.get("scatter_idx_ttnn")
            if inv_atom_count_ttnn is None:
                inv_atom_count_ttnn = index_cache.get("inv_atom_count_ttnn")
            if mask_trunked_ttnn is None:
                mask_trunked_ttnn = index_cache.get("mask_trunked_ttnn")
            if local_cache is None:
                local_cache = index_cache
            if n_token is None and "n_token" in index_cache:
                n_token = int(index_cache["n_token"])

        owns_p_lm = False
        owns_c_l = False
        if not has_step_cache and (p_lm is None or c_l is None):
            assert (
                ref_pos is not None
                and ref_charge is not None
                and ref_mask is not None
                and ref_element is not None
                and ref_atom_name_chars is not None
                and d_lm is not None
                and v_lm is not None
            ), "All reference atom features must be provided when p_lm or c_l is None"
            p_lm, c_l = self.prepare_cache(
                ref_pos=ref_pos,
                ref_charge=ref_charge,
                ref_mask=ref_mask,
                ref_element=ref_element,
                ref_atom_name_chars=ref_atom_name_chars,
                atom_to_token_idx=atom_to_token_idx,
                d_lm=d_lm,
                v_lm=v_lm,
                pad_info=pad_info,
                r_l=r_l,
                z=z,
                flat_pair_idx_ttnn=flat_pair_idx_ttnn,
                mask_trunked_ttnn=mask_trunked_ttnn,
            )
            owns_p_lm = True
            owns_c_l = True

        n_atom = int(c_l_combined.shape[-2]) if has_step_cache else int(c_l.shape[-2])
        if n_token is None:
            if s is not None:
                n_token = int(s.shape[-2])
            elif isinstance(atom_to_token_idx, torch.Tensor):
                n_token = int(atom_to_token_idx.max().item()) + 1
            else:
                raise ValueError("Pass n_token or index_cache when atom_to_token_idx is a ttnn.Tensor and s is None")

        # Resolve local attention cache (k_trunk_idx + local_mask_bias)
        if local_cache is None or (
            local_cache.get("k_trunk_idx_ttnn") is None or local_cache.get("local_mask_bias_ttnn") is None
        ):
            local_cache = self.atom_transformer.get_local_cache(n_atom)
        k_trunk_idx_ttnn = local_cache["k_trunk_idx_ttnn"]

        # Resolve 1D atom_to_token_idx on device if needed (only when not using precomputed step cache)
        owns_a2t = False
        a2t_tt = atom_to_token_idx_ttnn
        if not has_step_cache and r_l is not None and a2t_tt is None:
            if isinstance(atom_to_token_idx, ttnn.Tensor):
                a2t_tt = atom_to_token_idx
            else:
                a2t_tt = ttnn.from_torch(
                    atom_to_token_idx.detach().cpu().reshape(-1).to(torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh_device,
                )
                owns_a2t = True

        try:
            if has_step_cache:
                assert self.linear_no_bias_r is not None
                c_l = c_l_combined
                r_in = ttnn.typecast(r_l, ttnn.float32) if r_l.dtype != ttnn.float32 else r_l
                r_proj_f32 = self.linear_no_bias_r(r_in)
                if r_in is not r_l:
                    ttnn.deallocate(r_in)
                if r_proj_f32.dtype != c_l.dtype:
                    r_proj = ttnn.typecast(r_proj_f32, c_l.dtype)
                    ttnn.deallocate(r_proj_f32)
                else:
                    r_proj = r_proj_f32
                q_in = ttnn.add(c_l, r_proj)
                ttnn.deallocate(r_proj)
                owns_q_in = True
            else:
                # 1. Add trunk single embedding s and noisy positions r_l if provided
                owns_q_in = False
                if r_l is not None:
                    assert s is not None
                    assert (
                        self.layernorm_s is not None
                        and self.linear_no_bias_s is not None
                        and self.linear_no_bias_r is not None
                    )
                    s_norm = self.layernorm_s(s)
                    s_proj = self.linear_no_bias_s(s_norm)
                    ttnn.deallocate(s_norm)
                    s_atom = _broadcast_token_to_atom_ttnn(s_proj, a2t_tt)
                    ttnn.deallocate(s_proj)

                    # c_l: [*batch, N_atom, c_atom] -> [*batch, 1, N_atom, c_atom]
                    c_shape = tuple(int(d) for d in c_l.shape)
                    c_unsq = ttnn.reshape(c_l, (*c_shape[:-2], 1, c_shape[-2], c_shape[-1]))
                    c_l_new = ttnn.add(c_unsq, s_atom)
                    ttnn.deallocate(s_atom)
                    safe_deallocate(c_unsq, c_l, c_l_new)
                    if owns_c_l:
                        ttnn.deallocate(c_l)
                    c_l = c_l_new
                    owns_c_l = True

                    r_in = ttnn.typecast(r_l, ttnn.float32) if r_l.dtype != ttnn.float32 else r_l
                    r_proj_f32 = self.linear_no_bias_r(r_in)
                    if r_in is not r_l:
                        ttnn.deallocate(r_in)
                    if r_proj_f32.dtype != c_l.dtype:
                        r_proj = ttnn.typecast(r_proj_f32, c_l.dtype)
                        ttnn.deallocate(r_proj_f32)
                    else:
                        r_proj = r_proj_f32
                    q_in = ttnn.add(c_l, r_proj)
                    ttnn.deallocate(r_proj)
                    owns_q_in = True
                else:
                    q_in = c_l
                    owns_q_in = False

                # 2. Add combined single conditioning to pair representation
                c_l_q, c_l_k, _ = rearrange_qk_to_dense_trunk_ttnn(
                    c_l,
                    c_l,
                    n_atom=n_atom,
                    n_queries=self.n_queries,
                    n_keys=self.n_keys,
                    k_trunk_idx_ttnn=k_trunk_idx_ttnn,
                    device=self.mesh_device,
                )

                # cl_term: linear_no_bias_cl(relu(c_l_q)) reshaped to [*c_lead, n_trunks, n_queries, 1, c_atompair]
                # Run pair conditioning + small_mlp in FP32 to avoid compounding BF16 rounding before AtomTransformer.
                c_lead = tuple(int(d) for d in c_l.shape)[:-2]
                n_trunks = int(c_l_q.shape[-3])

                cl_relu_raw = ttnn.relu(c_l_q)
                safe_deallocate(c_l_q, c_l, q_in)
                if cl_relu_raw.dtype != ttnn.float32:
                    cl_relu = ttnn.typecast(cl_relu_raw, ttnn.float32)
                    ttnn.deallocate(cl_relu_raw)
                else:
                    cl_relu = cl_relu_raw
                cl_proj = self.linear_no_bias_cl(cl_relu)
                ttnn.deallocate(cl_relu)
                cl_bcast, _ = _ensure_tile_with_shape_and_dtype(
                    cl_proj,
                    (*c_lead, n_trunks, self.n_queries, 1, self.c_atompair),
                    ttnn.float32,
                )
                safe_deallocate(cl_proj, cl_bcast)

                # cm_term: linear_no_bias_cm(relu(c_l_k)) reshaped to [*c_lead, n_trunks, 1, n_keys, c_atompair]
                cm_relu_raw = ttnn.relu(c_l_k)
                safe_deallocate(c_l_k, c_l, q_in)
                if cm_relu_raw.dtype != ttnn.float32:
                    cm_relu = ttnn.typecast(cm_relu_raw, ttnn.float32)
                    ttnn.deallocate(cm_relu_raw)
                else:
                    cm_relu = cm_relu_raw
                cm_proj = self.linear_no_bias_cm(cm_relu)
                ttnn.deallocate(cm_relu)
                cm_bcast = ttnn.reshape(cm_proj, (*c_lead, n_trunks, 1, self.n_keys, self.c_atompair))

                # Ensure p_lm leading batch dims match c_lead if c_lead has broadcast dim > 1 while p_lm has 1
                p_work = p_lm
                owns_p_work = owns_p_lm
                if p_work.dtype != ttnn.float32:
                    p_f32 = ttnn.typecast(p_work, ttnn.float32)
                    if owns_p_work:
                        ttnn.deallocate(p_work)
                    p_work = p_f32
                    owns_p_work = True
                p_lead = tuple(int(d) for d in p_work.shape)[:-4]
                if p_lead != c_lead and len(p_lead) == len(c_lead):
                    rep = [
                        c_lead[i] if (p_lead[i] == 1 and c_lead[i] > 1) else 1
                        for i in range(len(p_lead))
                    ] + [1, 1, 1, 1]
                    if any(r > 1 for r in rep):
                        p_rep = ttnn.repeat(p_work, rep)
                        if owns_p_work:
                            ttnn.deallocate(p_work)
                        p_work = p_rep
                        owns_p_work = True

                p_plus_cl = ttnn.add(p_work, cl_bcast)
                ttnn.deallocate(cl_bcast)
                if owns_p_work:
                    ttnn.deallocate(p_work)

                p_plus_cm = ttnn.add(p_plus_cl, cm_bcast)
                ttnn.deallocate(p_plus_cl)
                safe_deallocate(cm_bcast, cm_proj)
                ttnn.deallocate(cm_proj)

                # 3. Small MLP residual on pair activations (in FP32)
                mlp_delta = self.small_mlp(p_plus_cm)
                p_lm_f32 = ttnn.add(p_plus_cm, mlp_delta)
                ttnn.deallocate(p_plus_cm)
                ttnn.deallocate(mlp_delta)
                if self.dtype != ttnn.float32:
                    p_lm_out = ttnn.typecast(p_lm_f32, self.dtype)
                    ttnn.deallocate(p_lm_f32)
                else:
                    p_lm_out = p_lm_f32

            # 4. Cross-attention AtomTransformer
            q_l_out = self.atom_transformer(
                q_in,
                c_l,
                p_lm_out,
                local_cache=local_cache,
                projected_pair_biases=projected_pair_biases,
                atom_cond_cache=atom_cond_cache,
            )
            if owns_q_in:
                ttnn.deallocate(q_in)

            # 5. Project to c_token with ReLU and mean-aggregate atom -> token in FP32
            # Avoids BF16 intermediate truncation before ReLU and running-sum truncation in scatter_mean.
            if self.dtype != ttnn.float32:
                q_tok_lin = ttnn.matmul(
                    q_l_out,
                    self.linear_no_bias_q.weight.data,
                    compute_kernel_config=self._sum_compute_config,
                    dtype=ttnn.float32,
                )
                q_tok_f32 = ttnn.relu(q_tok_lin)
                ttnn.deallocate(q_tok_lin)
            else:
                q_tok_f32 = self.linear_no_bias_q(q_l_out, fused_activation=ttnn.UnaryOpType.RELU)
            q_lead = tuple(int(d) for d in q_tok_f32.shape)[:-2]

            owns_scatter = False
            s_idx = scatter_idx_ttnn
            inv_cnt = inv_atom_count_ttnn
            if s_idx is None or inv_cnt is None:
                assert isinstance(atom_to_token_idx, torch.Tensor), (
                    "Provide scatter_idx_ttnn & inv_atom_count_ttnn (or index_cache) when "
                    "atom_to_token_idx is a ttnn.Tensor"
                )
                s_idx, inv_cnt = prepare_scatter_mean_tensors(
                    atom_to_token_idx,
                    n_token=n_token,
                    feat_dim=self.c_token,
                    device=self.mesh_device,
                    dtype=ttnn.float32,
                    batch_dims=q_lead,
                )
                owns_scatter = True

            owns_inv_f32 = inv_cnt.dtype != ttnn.float32
            inv_cnt_f32 = ttnn.typecast(inv_cnt, ttnn.float32) if owns_inv_f32 else inv_cnt

            scatter_zeros_rm = index_cache.get("scatter_zeros_rm") if index_cache is not None else None
            try:
                a_f32 = aggregate_atom_to_token_ttnn(
                    q_tok_f32,
                    s_idx,
                    inv_cnt_f32,
                    n_token=n_token,
                    device=self.mesh_device,
                    zeros_rm=scatter_zeros_rm,
                )
                if self.dtype != ttnn.float32:
                    a = ttnn.typecast(a_f32, self.dtype)
                    ttnn.deallocate(a_f32)
                else:
                    a = a_f32
            finally:
                ttnn.deallocate(q_tok_f32)
                if owns_inv_f32:
                    ttnn.deallocate(inv_cnt_f32)
                if owns_scatter:
                    ttnn.deallocate(s_idx)
                    ttnn.deallocate(inv_cnt)

            return a, q_l_out, c_l, p_lm_out
        finally:
            if owns_a2t and a2t_tt is not None:
                ttnn.deallocate(a2t_tt)


# ---------------------------------------------------------------------------
# 4. TTAtomAttentionDecoder (AF3 Algorithm 6)
# ---------------------------------------------------------------------------


class TTAtomAttentionDecoder(Module):
    """Implements upstream ``mol.model.modules.transformer.AtomAttentionDecoder`` (AF3 Alg. 6)."""

    def __init__(
        self,
        n_blocks: int = 3,
        n_heads: int = 4,
        c_token: int = 768,
        c_atom: int = 128,
        c_atompair: int = 16,
        n_queries: int = 32,
        n_keys: int = 128,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
        coord_out_fp32: bool = False,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.n_blocks = int(n_blocks)
        self.n_heads = int(n_heads)
        self.c_token = int(c_token)
        self.c_atom = int(c_atom)
        self.c_atompair = int(c_atompair)
        self.n_queries = int(n_queries)
        self.n_keys = int(n_keys)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.coord_out_dtype = ttnn.float32 if (coord_out_fp32 or dtype == ttnn.float32) else dtype

        self.linear_no_bias_a = MolLinear(
            self.c_token,
            self.c_atom,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.layernorm_q = MolLayerNormModule(
            self.c_atom,
            mesh_device=mesh_device,
            dtype=self.coord_out_dtype,
            create_scale=True,
            create_offset=False,
        )
        self.linear_no_bias_out = MolLinear(
            self.c_atom,
            3,
            bias=False,
            mesh_device=mesh_device,
            dtype=self.coord_out_dtype,
            high_precision=True if self.coord_out_dtype == ttnn.float32 else high_precision,
        )
        self.atom_transformer = TTAtomTransformer(
            c_atom=self.c_atom,
            c_atompair=self.c_atompair,
            n_blocks=self.n_blocks,
            n_heads=self.n_heads,
            n_queries=self.n_queries,
            n_keys=self.n_keys,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def forward(
        self,
        atom_to_token_idx: Union[torch.Tensor, ttnn.Tensor],
        a: ttnn.Tensor,
        q_skip: ttnn.Tensor,
        c_skip: ttnn.Tensor,
        p_skip: Optional[ttnn.Tensor] = None,
        *,
        index_cache: Optional[dict[str, Any]] = None,
        atom_to_token_idx_ttnn: Optional[ttnn.Tensor] = None,
        local_cache: Optional[dict[str, Any]] = None,
        projected_pair_biases: Optional[TTProjectedPairBiases] = None,
        atom_cond_cache: Optional[TTAtomCondCache] = None,
    ) -> ttnn.Tensor:
        if index_cache is not None:
            if atom_to_token_idx_ttnn is None:
                atom_to_token_idx_ttnn = index_cache.get("atom_to_token_idx_ttnn")
            if local_cache is None:
                local_cache = index_cache

        owns_a2t = False
        a2t_tt = atom_to_token_idx_ttnn
        if a2t_tt is None:
            if isinstance(atom_to_token_idx, ttnn.Tensor):
                a2t_tt = atom_to_token_idx
            else:
                a2t_tt = ttnn.from_torch(
                    atom_to_token_idx.detach().cpu().reshape(-1).to(torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh_device,
                )
                owns_a2t = True

        try:
            a_in = ttnn.typecast(a, self.dtype) if a.dtype != self.dtype else a
            a_proj = self.linear_no_bias_a(a_in)
            if a_in is not a:
                ttnn.deallocate(a_in)
            a_atom = _broadcast_token_to_atom_ttnn(a_proj, a2t_tt)
            ttnn.deallocate(a_proj)

            q = ttnn.add(a_atom, q_skip)
            ttnn.deallocate(a_atom)

            q_out = self.atom_transformer(
                q,
                c_skip,
                p_skip,
                local_cache=local_cache,
                projected_pair_biases=projected_pair_biases,
                atom_cond_cache=atom_cond_cache,
            )
            ttnn.deallocate(q)

            q_norm = self.layernorm_q(q_out)
            ttnn.deallocate(q_out)

            r = self.linear_no_bias_out(q_norm)
            ttnn.deallocate(q_norm)
            return r
        finally:
            if owns_a2t and a2t_tt is not None:
                ttnn.deallocate(a2t_tt)


# ---------------------------------------------------------------------------
# 5. TTInputFeatureEmbedder (AF3 Algorithm 2)
# ---------------------------------------------------------------------------


class TTInputFeatureEmbedder(Module):
    """Implements upstream ``mol.model.modules.embedders.InputFeatureEmbedder`` (AF3 Alg. 2).

    Exact state-dict child key: ``atom_attention_encoder`` (``has_coords=False, c_token=384``).
    Concatenates ``[a (384), restype (32), profile (32), deletion_mean (1)] -> [..., N_token, 449]``
    in ``ROW_MAJOR_LAYOUT`` before converting to ``TILE_LAYOUT`` so non-32-aligned width 449
    concatenates with zero tile-padding corruption.
    """

    def __init__(
        self,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_token: int = 384,
        n_blocks: int = 3,
        n_heads: int = 4,
        n_queries: int = 32,
        n_keys: int = 128,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_atom = int(c_atom)
        self.c_atompair = int(c_atompair)
        self.c_token = int(c_token)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.atom_attention_encoder = TTAtomAttentionEncoder(
            has_coords=False,
            c_token=self.c_token,
            c_atom=self.c_atom,
            c_atompair=self.c_atompair,
            n_blocks=n_blocks,
            n_heads=n_heads,
            n_queries=n_queries,
            n_keys=n_keys,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )
        self.input_feature = {"restype": 32, "profile": 32, "deletion_mean": 1}

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        *,
        index_cache: Optional[dict[str, Any]] = None,
    ) -> ttnn.Tensor:
        restype = input_feature_dict["restype"]
        restype_shape = tuple(int(d) for d in restype.shape)
        batch_shape = restype_shape[:-1]
        n_token = restype_shape[-2]

        a, q_l, c_l, p_lm = self.atom_attention_encoder(
            input_feature_dict["atom_to_token_idx"],
            input_feature_dict["ref_pos"],
            input_feature_dict["ref_charge"],
            input_feature_dict["ref_mask"],
            input_feature_dict["ref_atom_name_chars"],
            input_feature_dict["ref_element"],
            input_feature_dict["d_lm"],
            input_feature_dict["v_lm"],
            input_feature_dict.get("pad_info"),
            n_token=n_token,
            index_cache=index_cache,
        )
        ttnn.deallocate(q_l)
        ttnn.deallocate(c_l)
        ttnn.deallocate(p_lm)

        # Concatenate [a (384), restype (32), profile (32), deletion_mean (1)] -> [*batch_shape, 449]
        # Note: batch_shape already includes N_token as its last entry (matching upstream restype.shape[:-1]).
        try:
            s_inputs = _concat_last_dim_to_tile(
                [
                    (a, (*batch_shape, self.c_token)),
                    (restype, (*batch_shape, 32)),
                    (input_feature_dict["profile"], (*batch_shape, 32)),
                    (input_feature_dict["deletion_mean"], (*batch_shape, 1)),
                ],
                dtype=self.dtype,
            )
        finally:
            ttnn.deallocate(a)
        return s_inputs
