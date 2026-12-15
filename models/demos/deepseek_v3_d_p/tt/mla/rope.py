# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from typing import NamedTuple, Optional

import torch
from transformers.configuration_utils import PretrainedConfig

import ttnn
from models.demos.deepseek_v3.reference.modeling_deepseek import DeepseekV3YarnRotaryEmbedding
from models.demos.deepseek_v3_d_p.tt.mla.utils import (
    block_cyclic_reorder,
    create_balanced_chunk_order,
    llama4_scale_host,
    reorder_tensor_chunks,
)


def get_rot_transformation_mat():
    """Generate the rotation transformation matrix for RoPE. Uses a single tile."""
    dhead = ttnn.TILE_SIZE
    rot_emb_matrix = torch.zeros(1, 1, dhead, dhead)
    rot_emb_matrix[..., torch.arange(0, dhead, 2), torch.arange(1, dhead, 2)] = 1
    rot_emb_matrix[..., torch.arange(1, dhead, 2), torch.arange(0, dhead, 2)] = -1
    return rot_emb_matrix


def get_cos_sin_matrix(hf_config, interleave: bool = True, num_positions: int | None = None):
    """Get cos and sin matrices for rotary positional embeddings.

    HuggingFace returns cos/sin in [max_seq_len, dim] with dim = [t1,..,td//2, t1,..,td//2].
    Returns cos, sin as [1, 1, num_positions or max_seq_len, dim].

    ``num_positions`` overrides how many positions the table covers (default hf_config.max_seq_len).
    It is a table LENGTH, not a rope parameter: YaRN's frequencies do not depend on it.

    interleave (which physical columns form a rotated pair):
        True  -> Meta-style duplicated pairs [t1,t1,..,td//2,td//2]; pairs (0,1),(2,3),..
                 consumed by ``rotary_embedding_llama`` + ``get_rot_transformation_mat``
                 (MLA q_pe/k_pe, and the GLM indexer).
        False -> rotate_half / half-split [t1,..,td//2, t1,..,td//2]; pairs (i, i+dim/2)
                 consumed by ``rotary_embedding_hf`` (no trans_mat) — the DeepSeek indexer.

    Tables are always pure rotations (unit modulus): ``_mscale = m(mscale)/m(mscale_all_dim)``
    is forced to 1. The YaRN mscale amplitude is applied elsewhere (the attention softmax
    scale); for every shipped config the baked factor is 1, so this is exact.
    """
    args = {
        "dim": hf_config.qk_rope_head_dim,
        "max_position_embeddings": num_positions if num_positions is not None else hf_config.max_seq_len,
        "base": hf_config.rope_theta * 1.0,
        "device": "cpu",
        "scaling_factor": hf_config.rope_scaling["factor"],
        "original_max_position_embeddings": hf_config.rope_scaling["original_max_position_embeddings"],
        "beta_fast": hf_config.rope_scaling["beta_fast"],
        "beta_slow": hf_config.rope_scaling["beta_slow"],
        "mscale": hf_config.rope_scaling["mscale"],
        "mscale_all_dim": hf_config.rope_scaling["mscale_all_dim"],
    }
    # Force _mscale = m(mscale)/m(mscale_all_dim) = 1 → pure rotations (no amplitude in
    # cos/sin). The mscale amplitude is applied in the attention softmax scale instead.
    args["mscale_all_dim"] = args["mscale"]

    reference_rope = DeepseekV3YarnRotaryEmbedding(**args)

    cos = reference_rope.cos_cached
    sin = reference_rope.sin_cached

    # HF stores [t1,..,td//2, t1,..,td//2]; take one half, then lay out per `interleave`.
    cos = cos[:, : cos.shape[1] // 2]
    sin = sin[:, : sin.shape[1] // 2]
    if interleave:
        cos = torch.stack((cos, cos), dim=-1).flatten(-2)  # [t1,t1,t2,t2,..]
        sin = torch.stack((sin, sin), dim=-1).flatten(-2)
    else:
        cos = torch.cat((cos, cos), dim=-1)  # [t1,..,td//2, t1,..,td//2]
        sin = torch.cat((sin, sin), dim=-1)

    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, max_seq_len, dim]
    sin = sin.unsqueeze(0).unsqueeze(0)  # [1, 1, max_seq_len, dim]

    return cos, sin


def interleaved_to_halfsplit_perm(rope_dim: int = 64) -> torch.Tensor:
    """Dim permutation that maps this MLA's RoPE layout to vLLM's (and back — it is
    its own structural counterpart applied to the other side).

    RoPE CONVENTION NOTE (verified vs DeepSeek-V3.2-Exp reference, layers 0/30/60).
    This MLA carries q_pe and stores k_pe in the **interleaved** layout of the
    official ``inference/model.py`` (``apply_rotary_emb(interleaved=True)``: the
    2-D rotated pairs are dims (0,1),(2,3),...). vLLM's ``DeepseekV32`` uses the HF
    **rotate_half / half-split** layout (pairs (i, i+rope_dim/2)) with projection
    weights pre-permuted to suit. The two are exactly one fixed dim permutation
    apart, so:
      * q·k — and therefore the entire MLA output — is IDENTICAL in both layouts
        (the dot product sums over the rope dims, which the permutation only
        reorders). Measured: output PCC unchanged at 0.99983 either way.
      * the stored k_pe *values* differ element-wise: a direct comparison of our
        k_pe against a vLLM-written cache reads ~0.43 PCC, while the SAME tensor
        reindexed by this permutation matches at 0.99997.

    So within our self-consistent stack the layout is irrelevant. It matters ONLY
    when interoperating with a vLLM-written KV cache (e.g. cross-stack disaggregated
    prefill/decode, or validating against vLLM's recorded k_pe): reindex the rope
    half of the cache row with ``kpe[..., interleaved_to_halfsplit_perm()]`` to put
    it in vLLM's layout (or the reverse to ingest a vLLM cache).

    Returns the index tensor p such that ``interleaved_kpe[..., p] == halfsplit_kpe``:
    p = [0, 2, 4, ..., 1, 3, 5, ...] (even dims = cos halves, then odd dims = sin).
    """
    return torch.cat([torch.arange(0, rope_dim, 2), torch.arange(1, rope_dim, 2)])


def interleaved_perm_matrix(rope_dim: int = 64) -> torch.Tensor:
    """``[rope_dim, rope_dim]`` permutation matrix that reorders a half-split rope layout into the
    interleaved one (``out = in @ P``). Purpose: run a half-split (DeepSeek) q/k through the
    interleaved-only ``rotary_embedding_indexed`` op — applied to BOTH q and k the permutation cancels
    in ``q·k`` (score/top-k unchanged), while letting the interleaved op pair the right dims with each
    frequency. Built from ``interleaved_to_halfsplit_perm`` (its inverse), the canonical convention:
    ``interleaved = halfsplit[argsort(p)]``, so ``P[argsort(p)[j], j] = 1``."""
    src = torch.argsort(interleaved_to_halfsplit_perm(rope_dim))  # out[j] = in[src[j]]
    perm = torch.zeros(rope_dim, rope_dim)
    perm[src, torch.arange(rope_dim)] = 1.0
    return perm


class ChunkMetadata(NamedTuple):
    """Per-chunk device state a captured trace reads at fixed addresses.

    Fields 0-2 are the original contract and must stay in position: the chunked ops index them, so a
    plain 3-tuple is still a valid metadata argument and every non-Mistral variant keeps passing one.

    ``llama4_scale`` is Mistral's query-temperature buffer, here because it shares that lifetime --
    allocated once, refreshed per chunk, read by a replay at a captured address. Advance all of it
    with write_chunk_metadata. Field 3 is persistent while 0-2 are per-chunk, so iterating or
    deallocating the whole tuple frees a buffer every later chunk still reads: reach for
    ``.scalars`` whenever you mean "the per-chunk state".
    """

    slot_id: ttnn.Tensor
    actual_start: ttnn.Tensor
    actual_end: ttnn.Tensor
    llama4_scale: Optional[ttnn.Tensor] = None

    @property
    def scalars(self) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """The three per-chunk scalars alone -- safe to iterate, write and deallocate."""
        return (self.slot_id, self.actual_start, self.actual_end)


def write_chunk_metadata(
    metadata: tuple,
    values: tuple,
    *,
    hf_config: PretrainedConfig,
    mesh_device: ttnn.MeshDevice,
    chunk_size_global: int,
    sp_axis: int = 0,
) -> None:
    """Advance one chunk's metadata scalars and llama4 scale buffer together.

    One function because both are per-chunk state a captured trace reads from fixed addresses, and the
    scale is silent when stale: the buffer is initialised to ones, so a missed refresh applies no
    temperature rather than failing, and the traced reference gate cannot see the difference: measured,
    it moves that gate's asserted layers from 0.989719 to 0.981986, still clear of its 0.96 bar.
    ``values`` is (slot_id, actual_start, actual_end).
    """
    assert len(values) == 3, f"expected 3 values, got {len(values)}"
    assert len(metadata) >= 3, f"metadata must carry the 3 scalar tensors, got {len(metadata)}"
    # A caller may still pass a plain 3-tuple (every variant without a query scale does).
    scalars = metadata.scalars if isinstance(metadata, ChunkMetadata) else tuple(metadata)[:3]
    for dst, val in zip(scalars, values):
        host = ttnn.from_torch(
            torch.tensor([val], dtype=torch.int64).reshape(1, 1, 1, 1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        ttnn.copy_host_to_device_tensor(host, dst)
    refresh_llama4_scale(
        getattr(metadata, "llama4_scale", None), hf_config, mesh_device, values[1], chunk_size_global, sp_axis=sp_axis
    )


def _llama4_scale_geometry(hf_config: PretrainedConfig, mesh_device: ttnn.MeshDevice, sp_axis: int):
    """(heads, width, shard_dims) for the query-scale buffer.

    The allocator and the per-chunk writer below must agree exactly -- a mismatch surfaces only as a
    copy_host_to_device_tensor failure at runtime -- so the shape contract is stated once.

    The buffer is [1, 1, S, q_lora_rank]: ttMLA applies the scale to the q_a latent after its norm,
    not to Q (see ttMLA._q_stem), so it has one head and the latent's width, which is TP-replicated.
    """
    del mesh_device  # the q_a latent is TP-replicated, so no dimension depends on the TP split
    heads_local = 1
    width = hf_config.q_lora_rank
    shard_dims = [None, None]
    shard_dims[sp_axis] = 2
    return heads_local, width, shard_dims


def _llama4_scale_host_for(
    hf_config: PretrainedConfig,
    mesh_device: ttnn.MeshDevice,
    kv_actual_isl: int,
    chunk_size_global: int,
    sp_axis: int,
) -> torch.Tensor:
    """The host query-scale tensor for one chunk offset, in the allocator's shape.

    Shared by the per-chunk writer below and RotarySetup.make_llama4_scale_buffer's populated mode --
    the seven-argument llama4_scale_host call has to agree in both, and a mismatch surfaces only as a
    copy_host_to_device_tensor failure at runtime.

    Cast to bf16 BEFORE materializing: llama4_scale_host returns an fp32 stride-0 expand of a [S]
    vector, so .contiguous() alone would write the whole tensor in fp32 and leave from_torch to
    convert it -- twice the peak for a value both callers land on device as bf16 anyway. The fp32
    computation itself is still fp32, which is what its docstring asks for.
    """
    rope_scaling = hf_config.rope_scaling
    sp = mesh_device.shape[sp_axis]
    heads_local, width, _ = _llama4_scale_geometry(hf_config, mesh_device, sp_axis)
    assert chunk_size_global % sp == 0, f"sp ({sp}) must divide chunk_size_global ({chunk_size_global})"
    return (
        llama4_scale_host(
            kv_actual_isl,
            sp,
            chunk_size_global // sp,
            heads_local,
            width,
            rope_scaling["llama_4_scaling_beta"],
            rope_scaling["original_max_position_embeddings"],
        )
        .to(torch.bfloat16)
        .contiguous()
    )


def refresh_llama4_scale(
    buf: Optional[ttnn.Tensor],
    hf_config: PretrainedConfig,
    mesh_device: ttnn.MeshDevice,
    kv_actual_isl: int,
    chunk_size_global: int,
    *,
    sp_axis: int = 0,
) -> None:
    """Rewrite the persistent query-scale buffer for one chunk. No-op when ``buf`` is None.

    Must use the same actual_start written to metadata[1]; write_chunk_metadata does both.
    """
    if buf is None:
        return
    _, _, shard_dims = _llama4_scale_geometry(hf_config, mesh_device, sp_axis)
    host = ttnn.from_torch(
        _llama4_scale_host_for(hf_config, mesh_device, kv_actual_isl, chunk_size_global, sp_axis),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape),
    )
    ttnn.copy_host_to_device_tensor(host, buf)


def identity_rope_tensors_indexed(
    mesh_device: ttnn.MeshDevice, *, sp_axis: int, chunk_size_global: int, rope_dim: int
) -> dict[str, ttnn.Tensor]:
    """cos = 1 / sin = 0 tables over one chunk slab: ``rotary_embedding_indexed`` then only does its fused concat
    and row-major write (exact for normal values at HiFi2+). Every position has the same rotation, so one slab
    serves every chunk: call it with kv_actual_global = 0 and no metadata."""
    sp = mesh_device.shape[sp_axis]
    tp = mesh_device.shape[1 - sp_axis]
    assert chunk_size_global % (ttnn.TILE_SIZE * sp * tp) == 0, (
        f"chunk_size_global ({chunk_size_global}) must be a multiple of TILE_SIZE * sp * tp "
        f"({ttnn.TILE_SIZE * sp * tp})"
    )
    shard_dims = [None, None]
    shard_dims[sp_axis] = 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)

    def table(value: float) -> ttnn.Tensor:
        return ttnn.from_torch(
            torch.full((1, 1, chunk_size_global, rope_dim), value, dtype=torch.bfloat16),
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=mapper,
        )

    trans_matrix = ttnn.from_torch(
        get_rot_transformation_mat(),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    return {"cos_matrix": table(1.0), "sin_matrix": table(0.0), "trans_matrix": trans_matrix}


class RotarySetup:
    """Rotary positional embedding setup for MLA prefill with SP sharding and balanced reordering."""

    def __init__(
        self,
        hf_config: PretrainedConfig,
        mesh_device: ttnn.MeshDevice,
        sp_axis: int = 0,
        is_balanced: bool = False,
    ):
        self.hf_config = hf_config
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.is_balanced = is_balanced
        self.sp_factor = mesh_device.shape[sp_axis]
        self.use_nope = bool(getattr(hf_config, "mla_use_nope", False))  # Kimi-K3 path: no rope

    def make_llama4_scale_buffer(
        self, chunk_size_global: int, kv_actual_isl: Optional[int] = None
    ) -> Optional[ttnn.Tensor]:
        """Allocate Mistral's persistent query-scale buffer, or None for other variants.

        Here because it is the same kind of object as cos/sin -- position-derived, SP-sharded on the
        same axis -- but NOT returned in the rope_tensors dict: everything in there is build-once
        static and this is rewritten every chunk. It belongs to ChunkMetadata. Ones-initialised so an
        unrefreshed buffer is a no-op rather than garbage.

        ``kv_actual_isl`` returns the buffer already carrying that offset's scale, in one host build
        rather than ones-then-refresh. Used for the per-offset set the traced path pre-builds (#55126).
        """
        rope_scaling = getattr(self.hf_config, "rope_scaling", None) or {}
        if rope_scaling.get("llama_4_scaling_beta") is None:
            return None
        heads_local, width, shard_dims = _llama4_scale_geometry(self.hf_config, self.mesh_device, self.sp_axis)
        host = (
            torch.ones(1, heads_local, chunk_size_global, width, dtype=torch.bfloat16)
            if kv_actual_isl is None
            else _llama4_scale_host_for(
                self.hf_config, self.mesh_device, kv_actual_isl, chunk_size_global, self.sp_axis
            )
        )
        return ttnn.from_torch(
            host,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=shard_dims, mesh_shape=self.mesh_device.shape),
        )

    def get_rope_tensors(self, seq_len: int) -> dict[str, ttnn.Tensor]:
        """Get cos, sin, and transformation matrices sharded over SP axis.

        If is_balanced, cos/sin are reordered according to balanced chunk order
        before sharding so each SP device gets rope values matching its chunk positions.

        Always Meta-style interleaved cos/sin + a trans_matrix (rotary_embedding_llama) — the
        MLA's own RoPE layout.
        """
        if self.use_nope:
            return {}  # Kimi-K3 path
        cos_matrix_torch, sin_matrix_torch = get_cos_sin_matrix(self.hf_config, interleave=True)

        assert (
            seq_len <= self.hf_config.max_seq_len
        ), f"seq_len {seq_len} must be less than or equal to max_seq_len {self.hf_config.max_seq_len}"
        cos_matrix_torch = cos_matrix_torch[..., :seq_len, :]
        sin_matrix_torch = sin_matrix_torch[..., :seq_len, :]

        if self.is_balanced:
            chunk_order = create_balanced_chunk_order(self.sp_factor)
            cos_matrix_torch = reorder_tensor_chunks(cos_matrix_torch, chunk_order, seq_dim=2)
            sin_matrix_torch = reorder_tensor_chunks(sin_matrix_torch, chunk_order, seq_dim=2)

        shard_dims = [None, None]
        shard_dims[self.sp_axis] = 2

        cos_matrix = ttnn.from_torch(
            cos_matrix_torch,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=shard_dims, mesh_shape=self.mesh_device.shape),
        )
        sin_matrix = ttnn.from_torch(
            sin_matrix_torch,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=shard_dims, mesh_shape=self.mesh_device.shape),
        )

        trans_mat_torch = get_rot_transformation_mat()
        trans_matrix = ttnn.from_torch(
            trans_mat_torch,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

        return {"cos_matrix": cos_matrix, "sin_matrix": sin_matrix, "trans_matrix": trans_matrix}

    def get_rope_tensors_indexed(
        self, cache_seq_len_global: int, chunk_size_global: int, tail_slack: bool = False
    ) -> dict[str, ttnn.Tensor]:
        """Get whole-cache cos/sin/trans matrices for the KV-pad-aware *indexed* rotated path.

        This builds the rope values for the *entire* cache once. The cos/sin are
        block-cyclic-reordered keyed by the per-chip chunk size and SP-sharded, so device ``c``'s
        contiguous shard holds -- in local-cache-row order -- the rope values for every global
        position it will ever carry. ``rotary_embedding_indexed`` then derives each chunk's start
        row in that shard on-device from a single ``kv_actual_global`` runtime arg (the same
        ``update_idxt`` math the per-chip KV-cache writer uses), so the same tensors are reused
        across all chunks and only ``kv_actual_global`` varies.

        Args:
            cache_seq_len_global: total cache length in tokens across all SP devices (the cos/sin
                cover every position the cache can hold). Per-chip shard = cache_seq_len_global // sp.
            chunk_size_global: global chunk size (one chunk across all SP devices). Per-chip chunk =
                chunk_size_global // sp_factor, which keys the block-cyclic reorder.
            tail_slack: extend the table by ONE chunk past the cache. A chunk ropes its whole padded
                slab, so a last chunk padding past the cache end would read past an exactly-sized
                table. The KV cache skips that tail instead (valid_global); the rope table, being one
                shared tensor, has to be readable.

        Constraints (mirroring the block-cyclic / cache layout):
            * ``cache_seq_len_global <= max_seq_len``
            * ``chunk_size_global % (TILE_SIZE * sp_factor) == 0``
            * ``cache_seq_len_global % chunk_size_global == 0``
        """
        if self.use_nope:
            return {}  # Kimi-K3 path
        assert not self.is_balanced, "indexed rotated rope is incompatible with is_balanced"
        sp = self.sp_factor
        assert (
            cache_seq_len_global <= self.hf_config.max_seq_len
        ), f"cache_seq_len_global ({cache_seq_len_global}) must be <= max_seq_len {self.hf_config.max_seq_len}"
        assert (
            chunk_size_global % (ttnn.TILE_SIZE * sp) == 0
        ), f"chunk_size_global ({chunk_size_global}) must be a multiple of TILE_SIZE * sp ({ttnn.TILE_SIZE * sp})"
        assert cache_seq_len_global % chunk_size_global == 0, (
            f"cache_seq_len_global ({cache_seq_len_global}) must be a multiple of "
            f"chunk_size_global ({chunk_size_global})"
        )
        chunk_local = chunk_size_global // sp
        table_seq_len = cache_seq_len_global + (chunk_size_global if tail_slack else 0)

        cos_matrix_torch, sin_matrix_torch = get_cos_sin_matrix(self.hf_config, num_positions=table_seq_len)
        cos_matrix_torch = cos_matrix_torch[..., :table_seq_len, :]
        sin_matrix_torch = sin_matrix_torch[..., :table_seq_len, :]

        # Block-cyclic reorder keyed by the per-chip chunk so a plain SP shard hands device c the
        # rope values for every global position it carries, in local-cache-row order.
        cos_matrix_torch = block_cyclic_reorder(cos_matrix_torch, chunk_local, sp, seq_dim=2)
        sin_matrix_torch = block_cyclic_reorder(sin_matrix_torch, chunk_local, sp, seq_dim=2)

        shard_dims = [None, None]
        shard_dims[self.sp_axis] = 2

        cos_matrix = ttnn.from_torch(
            cos_matrix_torch,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=shard_dims, mesh_shape=self.mesh_device.shape),
        )
        sin_matrix = ttnn.from_torch(
            sin_matrix_torch,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=shard_dims, mesh_shape=self.mesh_device.shape),
        )

        trans_mat_torch = get_rot_transformation_mat()
        trans_matrix = ttnn.from_torch(
            trans_mat_torch,
            device=self.mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

        return {"cos_matrix": cos_matrix, "sin_matrix": sin_matrix, "trans_matrix": trans_matrix}

    def write_rope_tensors_indexed(
        self,
        rope_tensors: dict,
        cache_seq_len_global: int,
        chunk_size_global: int,
        tail_slack: bool = False,
        positions: Optional[torch.Tensor] = None,
    ) -> None:
        """Rewrite, in place, the cos/sin of a table built by :meth:`get_rope_tensors_indexed` (same arguments):
        for 3-axis (M-RoPE) ``positions`` ``[3, table rows]``, or back to the one-axis table with None (Hy4 image
        prompts, #68940). The device buffers keep their addresses, so a captured trace still reads them; the trans
        matrix does not change. A text-only prompt never calls this."""
        if self.use_nope:
            return
        cos, sin = indexed_cos_sin_host(
            self.hf_config, self.sp_factor, cache_seq_len_global, chunk_size_global, tail_slack, positions=positions
        )
        shard_dims = [None, None]
        shard_dims[self.sp_axis] = 2
        mapper = ttnn.ShardTensor2dMesh(self.mesh_device, dims=shard_dims, mesh_shape=self.mesh_device.shape)
        for name, host in (("cos_matrix", cos), ("sin_matrix", sin)):
            dst = rope_tensors[name]
            src = ttnn.from_torch(host, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=mapper)
            assert tuple(src.shape) == tuple(dst.shape), (name, tuple(src.shape), tuple(dst.shape))
            ttnn.copy_host_to_device_tensor(src, dst)

    def write_rope_windows_indexed(
        self,
        rope_tensors: dict,
        cache_seq_len_global: int,
        chunk_size_global: int,
        tail_slack: bool = False,
        windows=(),
        positions: Optional[torch.Tensor] = None,
    ) -> None:
        """:meth:`write_rope_tensors_indexed` for only the chunk windows ``windows`` of the table: window ``w`` is
        sequence rows ``[w * chunk, (w + 1) * chunk)``, which the block-cyclic layout puts at local rows
        ``[w * chunk / sp, (w + 1) * chunk / sp)`` of every SP chip. Each window's rows are uploaded (``chunk`` rows
        of cos and of sin, SP-sharded) and written in place by ``ttnn.fill_cache`` at that local offset; the rest of
        the table is untouched. Same values as the whole-table write for those rows. ``positions`` ``[3, table
        rows]`` as there (only the windows' columns are read), or None for the one-axis values."""
        if self.use_nope or not windows:
            return
        chunk_local = chunk_size_global // self.sp_factor
        shard_dims = [None, None]
        shard_dims[self.sp_axis] = 2
        mapper = ttnn.ShardTensor2dMesh(self.mesh_device, dims=shard_dims, mesh_shape=self.mesh_device.shape)
        blocks = indexed_cos_sin_windows_host(
            self.hf_config, cache_seq_len_global, chunk_size_global, tail_slack, windows, positions=positions
        )
        for w, (cos, sin) in zip(windows, blocks):
            for name, host in (("cos_matrix", cos), ("sin_matrix", sin)):
                dst = rope_tensors[name]
                src = ttnn.from_torch(
                    host, device=self.mesh_device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=mapper
                )
                ttnn.fill_cache(dst, src, 0, update_idx=w * chunk_local)
                ttnn.deallocate(src)


def indexed_cos_sin_windows_host(
    hf_config: PretrainedConfig,
    cache_seq_len_global: int,
    chunk_size_global: int,
    tail_slack: bool,
    windows,
    positions: Optional[torch.Tensor] = None,
) -> list:
    """Per window ``w`` of ``windows``: the host cos/sin ``[1, 1, chunk, rope_dim]`` of sequence rows ``[w * chunk,
    (w + 1) * chunk)`` in natural order, the values :func:`indexed_cos_sin_host` puts there (an SP shard of the
    block hands chip ``c`` the rows its local window ``w`` holds)."""
    table_seq_len = cache_seq_len_global + (chunk_size_global if tail_slack else 0)
    cos, sin = get_cos_sin_matrix(hf_config, num_positions=table_seq_len)
    cos, sin = cos[..., :table_seq_len, :], sin[..., :table_seq_len, :]
    if positions is not None:
        from models.demos.deepseek_v3_d_p.tt.hy4.image_input import MROPE_SECTION, mrope_gather

        section = tuple(getattr(hf_config, "mrope_section", None) or MROPE_SECTION)
        cos, sin = mrope_gather(cos, sin, positions, interleave=True, section=section)
    out = []
    for w in windows:
        assert (
            0 <= w and (w + 1) * chunk_size_global <= table_seq_len
        ), f"window {w} outside a {table_seq_len}-row table"
        rows = slice(w * chunk_size_global, (w + 1) * chunk_size_global)
        out.append((cos[..., rows, :].contiguous(), sin[..., rows, :].contiguous()))
    return out


def indexed_cos_sin_host(
    hf_config: PretrainedConfig,
    sp: int,
    cache_seq_len_global: int,
    chunk_size_global: int,
    tail_slack: bool = False,
    positions: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The host cos/sin ``[1, 1, rows, rope_dim]`` that ``RotarySetup.get_rope_tensors_indexed`` uploads (the same
    steps: interleaved one-axis table, block-cyclic reorder for the SP shard).

    ``positions`` ``[3, rows]`` (rows = the cache plus the tail slack, natural sequence order) makes it the M-RoPE
    table (Hy4 image prompts, #68940): row ``i`` takes, per frequency, the one-axis row of that frequency's axis
    position (``tt/hy4/image_input.py`` ``mrope_gather``), before the reorder. None: the one-axis table.
    """
    chunk_local = chunk_size_global // sp
    table_seq_len = cache_seq_len_global + (chunk_size_global if tail_slack else 0)

    cos_matrix_torch, sin_matrix_torch = get_cos_sin_matrix(hf_config, num_positions=table_seq_len)
    cos_matrix_torch = cos_matrix_torch[..., :table_seq_len, :]
    sin_matrix_torch = sin_matrix_torch[..., :table_seq_len, :]

    if positions is not None:
        from models.demos.deepseek_v3_d_p.tt.hy4.image_input import MROPE_SECTION, mrope_gather

        section = tuple(getattr(hf_config, "mrope_section", None) or MROPE_SECTION)
        cos_matrix_torch, sin_matrix_torch = mrope_gather(
            cos_matrix_torch, sin_matrix_torch, positions, interleave=True, section=section
        )

    cos_matrix_torch = block_cyclic_reorder(cos_matrix_torch, chunk_local, sp, seq_dim=2)
    sin_matrix_torch = block_cyclic_reorder(sin_matrix_torch, chunk_local, sp, seq_dim=2)
    return cos_matrix_torch, sin_matrix_torch
