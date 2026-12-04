# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4 Heavily Compressed Attention (TTNN prefill).
Mirrors ``DeepseekV4Attention`` in ``reference/deepseek_v4/modeling_deepseek_v4.py``.

This file keeps the DeepSeek-V4-Flash / V4.1-Flash production prefill implementation (compressor, trace islands,
unified-cache export, shared per-layer constants), which ``tt/v4`` and ``tt/v41`` build on. Main's split of the same
code into ``compressor.py`` (``TtCompressorBase`` / ``TtHCACompressor`` / ``TtCSACompressor``) and
``v4_attention_base.py`` (``TtV4AttentionBase``, used by ``sliding_window_attention.TtSWA`` and
``compressed_sparse_attention.TtCSA``) lives alongside it unchanged; what main changed in HCA's own behaviour -- a
per-axis ``(sp, tp)`` topology tuple and the ``chunk_align`` property -- is carried here too."""

from __future__ import annotations

import os
from pathlib import Path

import torch

import ttnn


def _jw_prope_ok(t):
    import os as _os

    return (
        _os.environ.get("V41_PARTIAL_ROPE", "0") == "1"
        and t.dtype == ttnn.bfloat16
        and t.layout == ttnn.TILE_LAYOUT
        and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )
from models.common.lightweightmodule import LightweightModule
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl, resolve_per_axis_topology


def _cache_write_rows(chunk_entries: int) -> int:
    """How many cache rows one write covers: this chunk's new entries plus the 0..31 rows already sitting in
    the last tile. The cache is written a whole tile at a time, so this rounds up to whole tiles -- 64 rows
    for a 4096-token chunk, 96 for 5120."""
    return -(-(ttnn.TILE_SIZE - 1 + chunk_entries) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE


def _rope_table_tokens(max_seq_len: int, chunk_tokens: int) -> int:
    """How many token positions a rope table has to cover: the context rounded up to whole chunks, plus one
    chunk more, because the last chunk's padded slab runs past the end of the real context."""
    return -(-int(max_seq_len) // chunk_tokens) * chunk_tokens + chunk_tokens


class SharedScalar:
    """A device scalar buffer shared by several modules that push the SAME value every chunk (the chunk's kv_actual,
    a compressor's entry count), so the host writes it once per chunk instead of once per layer (63 -> 2 tiny
    blocking writes per chunk on the 43-layer model). ``value`` is the last pushed value; the modules see the same
    ``buf`` object, so the trace islands they captured read the shared buffer."""

    __slots__ = ("buf", "value")

    def __init__(self, buf):
        self.buf = buf
        self.value = None


class _TtHCABase(LightweightModule):
    _SHARED_DENSE_MASKS: dict = (
        {}
    )  # (device, chunk, cap, window, head_dim, dtype) -> (mask, mask_col, kv_pad, carry_cols)
    _SHARED_ROPE_TABLES: dict = {}  # (device, rope kind, count, stride, dtype, fingerprint) -> (cos, sin), DS4F-0295
    _SHARED_INDEX_ROWS: dict = (
        {}
    )  # (device, width) -> the compressors' fp32 column-index row w = arange(width), DS4F-0295

    """Helpers shared by the compressor and the block. Subclasses must set ``device`` / ``dtype`` /
    ``weights_dtype`` / ``memory_config`` / ``rotary_emb`` and the mesh attributes before calling these."""

    @staticmethod
    def prepare_input(hidden: torch.Tensor, sp_factor: int, compress_rate: int):
        """Pad seq up to a multiple of ``compress_rate * sp_factor`` so each SP shard holds whole
        compression windows. Must run before sharding: appending per-chip would land mid-sequence.
        Pad rows are causally masked downstream and trimmed via the returned ``seq_len_actual``."""
        seq_len_actual = hidden.shape[1]
        align = compress_rate * sp_factor
        pad = (-seq_len_actual) % align
        if pad:
            hidden = torch.nn.functional.pad(hidden, (0, 0, 0, pad))
        return hidden, seq_len_actual

    def _to_tt_linear_weight(self, weight: torch.Tensor, tp_shard_dim: int | None = None, cache_name=None):
        torch_weight = weight.detach().transpose(-2, -1).contiguous().unsqueeze(0).unsqueeze(0)
        return self._from_torch(
            torch_weight,
            mesh_mapper=self._mesh_mapper(tp_dim=tp_shard_dim),
            dtype=self.weights_dtype,
            cache_name=cache_name,
        )

    def _cache_file(self, cache_name):
        """``<weight_cache_path>/<cache_name_prefix>.<cache_name>`` when the module was given a cache dir (the
        runner's ``$PREFILL_TTNN_CACHE/.../{sp}x{tp}``), else None. ``ttnn.as_tensor`` appends dtype/layout."""
        path = getattr(self, "weight_cache_path", None)
        prefix = getattr(self, "cache_name_prefix", None)
        if cache_name is None or path is None or prefix is None:
            return None
        return str(Path(path) / f"{prefix}.{cache_name}")

    def _from_torch(
        self, x: torch.Tensor, mesh_mapper=None, dtype=None, layout=ttnn.TILE_LAYOUT, on_device=True, cache_name=None
    ):
        """Replicated across the mesh unless a mapper is given. ``on_device=False`` leaves it on host, which
        is what ``copy_host_to_device_tensor`` takes as its source. ``cache_name`` routes a weight through
        ``ttnn.as_tensor`` with a .tensorbin cache file (written on the first load, read after), so the
        checkpoint dequant + tilize is paid once per (mesh, dtype)."""
        if self.is_mesh and mesh_mapper is None:
            mesh_mapper = ttnn.ReplicateTensorToMesh(self.device)
        tiled = on_device and layout == ttnn.TILE_LAYOUT
        cache_file = self._cache_file(cache_name) if on_device else None
        if cache_file is not None:
            return ttnn.as_tensor(
                x,
                device=self.device,
                dtype=dtype or self.dtype,
                layout=layout,
                memory_config=self.memory_config if tiled else None,
                mesh_mapper=mesh_mapper,
                cache_file_name=cache_file,
            )
        return ttnn.from_torch(
            x,
            device=self.device if on_device else None,
            dtype=dtype or self.dtype,
            layout=layout,
            memory_config=self.memory_config if tiled else None,
            mesh_mapper=mesh_mapper,
        )

    def _mesh_mapper(self, sp_dim: int | None = None, tp_dim: int | None = None):
        """How one host tensor lands on the mesh: split ``sp_dim`` across the SP axis, ``tp_dim`` across the
        TP axis, replicate along whichever axis is left. Both None means fully replicated; a single device
        needs no mapper."""
        if not self.is_mesh:
            return None
        dims = [None, None]
        if sp_dim is not None and self.sp_factor > 1:
            dims[self.sp_axis] = sp_dim
        if tp_dim is not None and self.tp_factor > 1:
            dims[self.tp_axis] = tp_dim
        if dims == [None, None]:
            return ttnn.ReplicateTensorToMesh(self.device)
        return ttnn.ShardTensor2dMesh(self.device, mesh_shape=tuple(self.device.shape), dims=dims)

    @staticmethod
    def _update_in_place(persistent, new):
        """``persistent[:] = new`` on device, then free ``new``. State tensors keep ONE address for the whole
        prefill: a captured trace that read the carry / tail / priors at that address reads the right data on
        every replay, and nothing the forward frees can be recycled under a captured read (DS4F-0247)."""
        if new is persistent:
            return persistent
        ttnn.copy(new, persistent)
        ttnn.deallocate(new)
        return persistent

    def _scalar_buffer(self, dtype, shape=(1, 1, 1, 1), layout=ttnn.TILE_LAYOUT):
        """A one-element device tensor, allocated once and then overwritten by ``_push_scalar``. Values
        that change every chunk live here so forward never has to allocate."""
        return self._from_torch(torch.zeros(*shape, dtype=torch.int32), dtype=dtype, layout=layout)

    def _push_scalar(self, buf, v):
        """Overwrite an existing device buffer with one value -- the only thing forward still sends from
        host. Skipped when the buffer already holds ``v`` (the last pushed value is remembered per buffer):
        a forward re-run at the same chunk position -- a trace capture after its warm-up -- then writes
        nothing (DS4F-0247: a host write inside ``begin_trace_capture`` is fatal). A ``SharedScalar`` (one
        buffer aliased by every layer that pushes the same value each chunk: kv_actual, entry counts) remembers
        its value itself, so the first layer's push serves all of them."""
        if isinstance(buf, SharedScalar):
            if buf.value == v:
                return buf.buf
            self._write_scalar(buf.buf, v)
            buf.value = v
            return buf.buf
        pushed = self.__dict__.setdefault("_pushed_scalars", {})
        key = buf.buffer_address() if hasattr(buf, "buffer_address") else id(buf)
        if pushed.get(key) == v:
            return buf
        self._write_scalar(buf, v)
        pushed[key] = v
        return buf

    def _write_scalar(self, buf, v) -> None:
        host_dtype = torch.float32 if buf.dtype == ttnn.float32 else torch.int32
        host = self._from_torch(
            torch.full(tuple(buf.shape), v, dtype=host_dtype), dtype=buf.dtype, layout=buf.layout, on_device=False
        )
        ttnn.copy_host_to_device_tensor(host, buf)

    def _build_rope_table(self, count: int, stride: int):
        """cos/sin for every position this layer can ever rotate by, built once. forward only gathers rows
        out of it.

        Kept whole on every chip rather than split, because which rows a chip needs moves with the chunk:
        chip c reads from ``kv_actual + c*local``, which walks out of any fixed slice. A row is 128 B, so
        the table is 14 MB for a 56K-token context -- cheap enough to keep whole.

        DS4F-0295: one device copy per (device, rope kind, count, stride, dtype) serves every layer -- the layers of a
        kind rotate by the same model-level embedding, so per-layer copies were 105 identical tables (1.9 GB per chip at
        128k, 14.4 GB at 1M, INFERRED from shapes). The key carries a 3-position fingerprint of this layer's
        ``rotary_emb`` so a layer with different rope parameters never picks up another's table. Built ROW_MAJOR:
        ``ttnn.embedding`` converts a TILE weight to row-major on every call (embedding.cpp:30), i.e. a full-table
        copy per gather per chunk; a row-major weight with ``layout=TILE`` gathers straight into tiles."""
        # "compress" (yarn, theta 160000) for the HCA/CSA layers; the two sliding-window layers use "main"
        layer_type = getattr(self, "rope_layer_type", "compress")
        probe = (torch.tensor([0, 1, max(count - 1, 0)]) * stride).unsqueeze(0).to(torch.long)
        pc, ps = self.rotary_emb(torch.zeros(1), position_ids=probe, layer_type=layer_type)
        key = (id(self.device), layer_type, int(count), int(stride), str(self.dtype))
        key += (tuple(pc.flatten().tolist()), tuple(ps.flatten().tolist()))
        shared = _TtHCABase._SHARED_ROPE_TABLES.get(key)
        if shared is not None:
            return shared
        positions = (torch.arange(count) * stride).unsqueeze(0)
        cos, sin = self.rotary_emb(torch.zeros(1), position_ids=positions.to(torch.long), layer_type=layer_type)
        pair = []
        for t in (cos, sin):
            t = t.repeat_interleave(2, dim=-1)  # [1, count, rope_head_dim]
            pair.append(self._from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT))
        _TtHCABase._SHARED_ROPE_TABLES[key] = tuple(pair)
        return tuple(pair)

    def _rope_index_base(self, rows: int):
        """The gather index is ``base + c*rows + r``. This builds the constant ``c*rows + r`` half, split so
        chip c holds its own row, plus an empty buffer for ``base``. Only ``base`` moves between chunks, so
        forward pushes 4 bytes instead of computing the whole index on host."""
        const = self._from_torch(
            torch.arange(self.sp_factor * rows, dtype=torch.int32).view(self.sp_factor, rows),
            mesh_mapper=self._mesh_mapper(sp_dim=0),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        return const, self._scalar_buffer(ttnn.uint32, shape=(1, 1), layout=ttnn.ROW_MAJOR_LAYOUT)

    def _rope_index(self, index_base, base: int):
        """This chunk's gather index, built on device from the constant half plus a 4-byte base."""
        const, buf = index_base
        return ttnn.add(const, self._push_scalar(buf, base))

    def _rope_gather(self, table, index):
        """Pick this chunk's rows out of the table. ttnn.embedding looks rows up by index, so unlike
        ttnn.slice it needs no tile-aligned start -- the compressor's start ``entry_count + c*n_windows``
        rarely is one. The index is data, not part of the program, so every chunk reuses one program."""
        out = []
        for t in table:
            g = ttnn.embedding(index, t, layout=ttnn.TILE_LAYOUT, dtype=self.dtype)
            out.append(ttnn.reshape(g, [1, 1, g.shape[-2], g.shape[-1]]))
        return tuple(out)


class TtHCACompressor(_TtHCABase):
    def __init__(
        self,
        device,
        *,
        kv_proj_weight: torch.Tensor,
        gate_proj_weight: torch.Tensor,
        position_bias: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        head_dim: int,
        compress_rate: int,
        rope_head_dim: int,
        rotary_emb,
        rms_norm_eps: float = 1e-6,
        sp_axis: int = 0,
        tp_axis: int = 1,
        topology=ttnn.Topology.Linear,
        dtype=ttnn.bfloat16,
        weights_dtype=ttnn.bfloat8_b,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        weight_cache_path=None,
        cache_name_prefix=None,
    ):
        self.device = device
        self.dtype = dtype
        self.weights_dtype = weights_dtype
        self.memory_config = memory_config
        self.weight_cache_path, self.cache_name_prefix = weight_cache_path, cache_name_prefix
        self.head_dim = int(head_dim)
        self.compress_rate = int(compress_rate)
        self.rope_head_dim = int(rope_head_dim)
        self.rotary_emb = rotary_emb
        self.rms_norm_eps = float(rms_norm_eps)

        self.is_mesh = hasattr(device, "shape")
        self.sp_axis, self.tp_axis = sp_axis, tp_axis
        self.sp_factor = device.shape[sp_axis] if self.is_mesh else 1
        self.tp_factor = device.shape[tp_axis] if self.is_mesh else 1
        # A (sp, tp) tuple configures each mesh axis separately (main #56723); a scalar applies to both, which is
        # every V4 / V4.1 production caller. ``ccl_topology`` stays the TP-axis one: subclasses read it by that name.
        self.sp_ccl_topology, self.tp_ccl_topology = resolve_per_axis_topology(topology, sp_axis, tp_axis)
        self.ccl_topology = self.tp_ccl_topology
        self.tt_ccl = get_tt_ccl(device) if (self.is_mesh and (self.sp_factor > 1 or self.tp_factor > 1)) else None
        self.ccl_num_links = 2 if is_blackhole() else 1

        self.wkv = self._to_tt_linear_weight(kv_proj_weight, tp_shard_dim=2, cache_name="wkv")
        self.wgate = self._to_tt_linear_weight(gate_proj_weight, tp_shard_dim=2, cache_name="wgate")
        self.position_bias = self._from_torch(position_bias.detach().reshape(1, 1, self.compress_rate, self.head_dim))
        self.kv_norm_weight = self._from_torch(kv_norm_weight.detach().reshape(1, 1, 1, self.head_dim))
        self.trans_mat = self._from_torch(get_rot_transformation_mat())
        # All three come from alloc_tables, which every caller has to run before forward.
        self._entry_rope = None
        self._entry_index = None
        self._mask_consts = None

    def alloc_tables(self, max_seq_len: int, chunk_tokens: int, mask_width: int):
        """Build every host tensor forward would otherwise need: the rope table it gathers from, the
        constant half of the gather index, and the mask block's index vectors.

        ``mask_width`` is the compressed cache's capacity, which only the block knows -- taking it as an
        argument keeps that formula in one place. It becomes the width of the mask block forward returns."""
        tokens = _rope_table_tokens(max_seq_len, chunk_tokens)
        self._entry_rope = self._build_rope_table(-(-tokens // self.compress_rate), self.compress_rate)
        self._entry_index = self._rope_index_base(chunk_tokens // self.sp_factor // self.compress_rate)
        self._mask_consts = self._build_mask_consts(chunk_tokens, mask_width)

    @classmethod
    def from_reference(cls, device, reference, config, **kwargs) -> "TtHCACompressor":
        return cls(
            device,
            kv_proj_weight=reference.kv_proj.weight,
            gate_proj_weight=reference.gate_proj.weight,
            position_bias=reference.position_bias,
            kv_norm_weight=reference.kv_norm.weight,
            head_dim=config.head_dim,
            compress_rate=config.compress_rates["heavily_compressed_attention"],
            rope_head_dim=config.qk_rope_head_dim,
            rotary_emb=reference.rotary_emb,
            rms_norm_eps=config.rms_norm_eps,
            **kwargs,
        )

    def _build_mask_consts(self, seq_global: int, width: int):
        """The parts of the compressed mask block that never change, built once by ``alloc_tables``.

        ``thr[j] = (j+1)//rate`` counts the entries this chunk has finished by query row j; ``ic[j] = j``
        and ``w[k] = k`` are plain index vectors; ``ec`` and ``rl`` are the two numbers that change every
        chunk (entries already in the cache, real query rows). ``seq`` is not a tensor -- it records how
        many query rows these cover, which ``_mask_block`` checks its call against.

        ``thr`` and ``ic`` count GLOBAL query rows, so they are SP-sharded like the mask they feed. ``w``
        counts cache columns, which are the same on every chip, so it is replicated.

        float32 and not bfloat16: these are whole numbers up to width-1, and bfloat16 stops being exact
        above 256 -- measured, it misses 640 of 328K mask elements at 300 entries."""
        sp_mapper = self._mesh_mapper(sp_dim=2)
        rate = self.compress_rate
        # DS4F-0295: ``w`` depends only on the width and is read-only -> one copy per (device, width) for every compressor
        # (42 x [32-row padded, width] fp32 was ~1.4 GB per chip at a 1M context)
        wkey = (id(self.device), int(width))
        w = _TtHCABase._SHARED_INDEX_ROWS.get(wkey)
        if w is None:
            w = self._from_torch(torch.arange(width).float().view(1, 1, 1, width), dtype=ttnn.float32)
            _TtHCABase._SHARED_INDEX_ROWS[wkey] = w
        return {
            "seq": seq_global,
            "thr": self._from_torch(
                ((torch.arange(seq_global) + 1) // rate).float().view(1, 1, seq_global, 1),
                sp_mapper,
                dtype=ttnn.float32,
            ),
            "ic": self._from_torch(
                torch.arange(seq_global).float().view(1, 1, seq_global, 1), sp_mapper, dtype=ttnn.float32
            ),
            "w": w,
            "ec": self._scalar_buffer(ttnn.float32),
            "rl": self._scalar_buffer(ttnn.float32),
        }

    def _mask_block(self, seq: int, first_window_position: int, seq_len_actual: int, width: int | None = None):
        """The mask's compressed columns, built on device: 0 where a query may attend an entry, -inf else.

        Query row j may attend entry w while ``w < ec + thr[j]`` (both from ``_build_mask_consts``), so the
        whole block is one broadcast comparison. The zeros over older entries, the staircase over this
        chunk's, and the -inf tail over entries not written yet all come out of that single condition --
        which is what lets the width stay at the full cache capacity and the shape never change.

        ``log`` turns the 1/0 of a comparison into the 0/-inf an additive mask needs: ttnn gives
        log(1) = 0 and log(0) = -inf exactly."""
        rate = self.compress_rate
        # seq is this chip's row count; the index vectors are global and sharded, so each chip ends up
        # comparing its own rows.
        seq_global = seq * self.sp_factor
        c = self._mask_consts
        assert c is not None and c["seq"] == seq_global, (
            f"mask constants cover {None if c is None else c['seq']} query rows but this call has "
            f"{seq_global}; alloc_tables has to be given the slab forward is called with"
        )
        # DS4F-0300: ``width`` < the full capacity builds only the first ``width`` columns (the live extent): every intermediate
        # here is [rows, width] fp32 -- at a 1M capacity and an 8192 chunk the full-width block was 1.1 GB per chip per call
        w = c["w"]
        sliced = width is not None and int(width) < int(w.shape[-1])
        if sliced:
            w = ttnn.slice(w, [0, 0, 0, 0], [1, 1, 1, int(width)])
        within = ttnn.lt(w, ttnn.add(c["thr"], self._push_scalar(c["ec"], first_window_position // rate)))
        if sliced:
            ttnn.deallocate(w)
        live = ttnn.lt(c["ic"], self._push_scalar(c["rl"], seq_len_actual))  # pad query rows attend nothing
        return ttnn.typecast(ttnn.log(ttnn.multiply(within, live)), self.dtype)

    def forward(
        self,
        hidden_states,
        seq_len_actual: int | None = None,
        first_window_position: int = 0,
    ):
        """[B, 1, S_pad/sp, hidden/tp] -> compressed_kv [B, 1, S_pad/compress_rate, head_dim] (replicated),
        plus the mask's compressed columns [B, 1, S_pad, mask_width].

        ``seq_len_actual`` is the real pre-pad length (``None`` = the whole padded slab).
        ``first_window_position`` is the global token position of this call's first window; without it a
        later chunk would rotate its entries as if the sequence restarted.

        The output width follows the padded tensor, not the real length -- trailing pad-derived entries
        are left in so the shape stays fixed across chunks. The caller tracks how many are real and the
        mask -infs the rest."""
        input_shape = tuple(hidden_states.shape)
        if len(input_shape) != 4 or input_shape[1] != 1:
            raise ValueError(f"Expected hidden_states shape [B, 1, S, hidden], got {input_shape}")
        batch, seq_len = input_shape[0], input_shape[2]
        if seq_len_actual is None:
            seq_len_actual = seq_len * self.sp_factor

        kv = ttnn.linear(hidden_states, self.wkv, memory_config=self.memory_config)
        gate = ttnn.linear(hidden_states, self.wgate, memory_config=self.memory_config)

        # Row-parallel weights leave a partial sum on every chip -> TP all-reduce (RS + AG).
        if self.tp_factor > 1:
            for name in ("kv", "gate"):
                t = kv if name == "kv" else gate
                t = ttnn.experimental.reduce_scatter_minimal_async(
                    t,
                    persistent_output_buffers=None,
                    dim=3,
                    multi_device_global_semaphore=self.tt_ccl.get_and_cycle_rs_semaphore_handles(
                        cluster_axis=self.tp_axis
                    ),
                    barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                    num_links=self.ccl_num_links,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    topology=self.ccl_topology,
                    cluster_axis=self.tp_axis,
                )
                t = ttnn.experimental.all_gather_async(
                    t,
                    dim=3,
                    multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(
                        cluster_axis=self.tp_axis
                    ),
                    barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                    num_links=self.ccl_num_links,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    topology=self.ccl_topology,
                    cluster_axis=self.tp_axis,
                )
                if name == "kv":
                    kv = t
                else:
                    gate = t

        n_windows = seq_len // self.compress_rate  # windows this chip owns
        t_real = seq_len_actual // self.compress_rate
        # prepare_input pads the sequence to a multiple of compress_rate * sp_factor, so every chip is
        # left with at least one whole window. Asserted and not handled: the empty-slab branch this
        # replaces was the last thing building a host tensor inside forward.
        assert n_windows > 0, (
            f"each chip needs at least one whole compression window: {seq_len} rows is under "
            f"compress_rate {self.compress_rate}; run prepare_input on the hidden states first"
        )
        gate = ttnn.reshape(gate, [batch, n_windows, self.compress_rate, self.head_dim])
        gate = ttnn.add(gate, self.position_bias)
        weights = ttnn.softmax(gate, dim=2, numeric_stable=True)

        kv = ttnn.reshape(kv, [batch, n_windows, self.compress_rate, self.head_dim])
        pooled = ttnn.sum(ttnn.multiply(kv, weights), dim=2)

        compressed = ttnn.reshape(pooled, [batch, 1, n_windows, self.head_dim])
        compressed = ttnn.rms_norm(compressed, weight=self.kv_norm_weight, epsilon=self.rms_norm_eps)

        nope_dim = self.head_dim - self.rope_head_dim
        nope = ttnn.slice(compressed, [0, 0, 0, 0], [batch, 1, n_windows, nope_dim])
        rope = ttnn.slice(compressed, [0, 0, 0, nope_dim], [batch, 1, n_windows, self.head_dim])
        # Index is in ENTRIES: table row k carries position k*compress_rate, so the window's position
        # has to be divided back down.
        idx = self._rope_index(self._entry_index, first_window_position // self.compress_rate)
        cos, sin = self._rope_gather(self._entry_rope, idx)
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, sin, self.trans_mat, is_decode_mode=False)
        compressed_kv = ttnn.concat([nope, rope], dim=-1)

        if self.sp_factor > 1:
            compressed_kv = ttnn.experimental.all_gather_async(
                compressed_kv,
                dim=2,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.sp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.sp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.sp_ccl_topology,
                cluster_axis=self.sp_axis,
            )

        # Spans the whole cache, not just this call's entries: the queries can see earlier chunks' too,
        # and a fixed width is what keeps the shape constant.
        mask_block = None
        if seq_len_actual > 1 and t_real > 0:
            mask_block = self._mask_block(seq_len, first_window_position, seq_len_actual)

        return compressed_kv, mask_block


class TtHCAState:
    """Chunked-prefill state, owned by the caller and passed to ``TtHCA.forward``.

    The device tensors keep a FIXED shape for the whole prefill and only their contents advance --
    that is what lets one compiled program serve every chunk. The counters say how much is real;
    the attention mask -infs the rest."""

    def __init__(self, compressed_kv, sliding_carry, tail, max_seq_len):
        self.compressed_kv = compressed_kv  # [B, 1, compressed_capacity, head_dim]
        self.sliding_carry = sliding_carry  # [B, 1, sliding_window, head_dim]
        # The cache's last tile is usually only partly filled. Its entries sit here, right-aligned, so the
        # next write can place them and the new entries with a single shift.
        self.tail = tail  # [B, 1, TILE_SIZE, head_dim]
        self.max_seq_len = int(max_seq_len)
        self.entry_count = 0
        self.kv_actual = 0


class TtHCA(_TtHCABase):
    """HCA block: query/kv stems + compressor + attention core + grouped output projection.

    Block I/O is ``[B, 1, S/sp, hidden/tp]``, so layers chain without a reshard.

    ``compressor=None`` is the SLIDING-WINDOW layer (V4-Flash layers 0 and 1): the same stems, window carry,
    sinks, un-rope and o-projection with no compressed entries -- keys are ``[carry | chunk | pad]``, the carry
    index steps by TILE instead of the compression rate, rope type ``rope_layer_type`` (``"main"`` for SWA)."""

    def __init__(
        self,
        device,
        *,
        compressor: TtHCACompressor | None,
        q_a_proj_weight: torch.Tensor,
        q_a_norm_weight: torch.Tensor,
        q_b_proj_weight: torch.Tensor,
        kv_proj_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        sinks: torch.Tensor,
        o_a_proj_weight: torch.Tensor,
        o_b_proj_weight: torch.Tensor,
        rotary_emb,
        num_heads: int,
        head_dim: int,
        rope_head_dim: int,
        sliding_window: int,
        o_groups: int,
        rms_norm_eps: float = 1e-6,
        sp_axis: int = 0,
        tp_axis: int = 1,
        topology=ttnn.Topology.Linear,
        dtype=ttnn.bfloat16,
        weights_dtype=ttnn.bfloat8_b,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        rope_layer_type: str = "compress",
        weight_cache_path=None,
        cache_name_prefix=None,
    ):
        self.device = device
        self.dtype = dtype
        self.weights_dtype = weights_dtype
        self.memory_config = memory_config
        self.weight_cache_path, self.cache_name_prefix = weight_cache_path, cache_name_prefix
        self.rope_layer_type = str(rope_layer_type)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.rope_head_dim = int(rope_head_dim)
        self.sliding_window = int(sliding_window)
        self.scaling = self.head_dim**-0.5
        self.rotary_emb = rotary_emb
        self.rms_norm_eps = float(rms_norm_eps)
        self.compressor = compressor

        self.is_mesh = hasattr(device, "shape")
        self.sp_axis, self.tp_axis = sp_axis, tp_axis
        self.sp_factor = device.shape[sp_axis] if self.is_mesh else 1
        self.tp_factor = device.shape[tp_axis] if self.is_mesh else 1
        # q/kv/o-proj collectives ride the TP axis, the sliding_kv all-gather rides SP (main #56723/#57195): a
        # (sp, tp) tuple splits them, a scalar -- every V4 / V4.1 production caller -- applies to both.
        self.sp_ccl_topology, self.tp_ccl_topology = resolve_per_axis_topology(topology, sp_axis, tp_axis)
        self.tt_ccl = get_tt_ccl(device) if (self.is_mesh and (self.sp_factor > 1 or self.tp_factor > 1)) else None
        self.ccl_num_links = 2 if is_blackhole() else 1

        # Pre-divided by scale: SDPA scales BOTH QK and the sink internally, the reference scales only
        # QK -- dividing here cancels the kernel's extra multiply. TP-sharded to match the query heads.
        sinks_host = sinks.detach().reshape(1, self.num_heads, 1, 1) / self.scaling
        self.sinks_sdpa = self._from_torch(sinks_host, mesh_mapper=self._mesh_mapper(tp_dim=1))
        self._sinks_over_scale_host = sinks_host.reshape(-1).float().clone()  # all heads; CSA path A's sink column

        self.wq_a = self._to_tt_linear_weight(q_a_proj_weight, tp_shard_dim=2, cache_name="wq_a")
        self.wq_b = self._to_tt_linear_weight(q_b_proj_weight, tp_shard_dim=3, cache_name="wq_b")
        self.q_a_norm_weight = self._from_torch(q_a_norm_weight.detach().reshape(1, 1, 1, -1))
        self.q_b_norm_weight = self._from_torch(torch.ones(1, 1, 1, self.head_dim))
        self.wkv = self._to_tt_linear_weight(kv_proj_weight, tp_shard_dim=2, cache_name="wkv")
        self.kv_norm_weight = self._from_torch(kv_norm_weight.detach().reshape(1, 1, 1, self.head_dim))

        # o_a_proj is block-diagonal over o_groups. Groups partition the heads, so a TP chip owns whole
        # groups: keep it as ONE batched weight sharded on the group axis and run a single batched
        # matmul -- each chip applies only its own groups, no collective
        self.o_groups = int(o_groups)
        in_per_group = self.num_heads * self.head_dim // self.o_groups
        o_a_grouped = o_a_proj_weight.detach().view(self.o_groups, -1, in_per_group).transpose(1, 2).unsqueeze(0)
        self.wo_a = self._from_torch(
            o_a_grouped, mesh_mapper=self._mesh_mapper(tp_dim=1), dtype=self.weights_dtype, cache_name="wo_a"
        )
        self.wo_b = self._to_tt_linear_weight(o_b_proj_weight, tp_shard_dim=2, cache_name="wo_b")

        self.trans_mat = self._from_torch(get_rot_transformation_mat())
        # Everything below comes from alloc_state, which every caller has to run before forward.
        self._shift_cache = {}
        self._take_cache = {}
        self._carry_index = {}
        self._ring_select_cache = {}  # (r, a, E_prev % 128) -> one-hot [128, 256] selecting + rotating the ring rows
        self._ring_merge = {}  # (r, E_prev % 128) -> one-hot [128, 256] for a final chunk shorter than a window
        self._ring_window_index = {}  # a -> device start/end for the 256-row slab window
        self._slab_rope = None
        self._slab_index = None
        self._mask = None  # persistent additive mask; forward overwrites only the moving columns
        self._mask_col = None
        self._carry_cols = None
        self._kv_pad = None  # zero rows that bring Sk up to a tile multiple

    def _build_masks(self, seq_global: int, cap: int):
        """The persistent additive mask over the key layout ``[carry | chunk | compressed | pad]``. Carry,
        chunk and pad columns are the same for every chunk and are written here; forward overwrites only
        the compressed columns, always at the same offset, so nothing recompiles.

        The carry columns come in two versions because the first chunk has no history: its carry holds
        zeros for positions that do not exist yet, so those columns must be -inf. Nothing else differs --
        in ``allowed = (j >= 0) & (j <= i) & (i - j < sw)`` the offset kv_actual cancels out of the last
        two conditions.

        Built from four small index vectors, so no large host tensor is created. They are float32 for the
        reason ``_build_mask_consts`` gives."""
        carry, sw = self.sliding_window, self.sliding_window
        raw = carry + seq_global
        sk_pad = -(-(raw + cap) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        # The dense-path mask, kv pad and carry columns depend only on (chunk, cap, window, head_dim, dtype) and their
        # per-chunk content only on the slot's counters, which every layer of a kind shares -> one set per (device, key)
        # for all 21 CSA / 20 HCA layers (at chunk 10240 and 128k the CSA mask alone is 125 MB per layer; DS4F-0260: the
        # 43-layer run hit 32.2 of 32.6 GB DRAM per chip). Each layer's forward re-writes the same columns (idempotent).
        key = (id(self.device), int(seq_global), int(cap), int(carry), int(self.head_dim), str(self.dtype))
        shared = _TtHCABase._SHARED_DENSE_MASKS.get(key)
        if shared is not None:
            self._mask, self._mask_col, self._kv_pad, self._carry_cols = shared
            return
        sp_mapper = self._mesh_mapper(sp_dim=2)

        ic = self._from_torch(torch.arange(seq_global).float().view(1, 1, seq_global, 1), sp_mapper, dtype=ttnn.float32)
        ic_lo = self._from_torch(
            (torch.arange(seq_global) - sw).float().view(1, 1, seq_global, 1), sp_mapper, dtype=ttnn.float32
        )
        jc = self._from_torch((torch.arange(raw) - carry).float().view(1, 1, 1, raw), dtype=ttnn.float32)

        # j <= i  and  i - j < sw, both with kv_actual cancelled
        sliding = ttnn.typecast(ttnn.log(ttnn.multiply(ttnn.le(jc, ic), ttnn.gt(jc, ic_lo))), self.dtype)

        zero_seq = ttnn.multiply(ic, 0.0)
        parts = [sliding]
        if cap:
            blank = ttnn.typecast(
                ttnn.add(zero_seq, self._from_torch(torch.zeros(1, 1, 1, cap), dtype=ttnn.float32)), self.dtype
            )
            parts.append(blank)
        pad_w = sk_pad - raw - cap
        if pad_w:
            parts.append(
                ttnn.typecast(
                    ttnn.log(ttnn.add(zero_seq, self._from_torch(torch.zeros(1, 1, 1, pad_w), dtype=ttnn.float32))),
                    self.dtype,
                )
            )
        self._mask = ttnn.concat(parts, dim=3)
        self._mask_col = raw
        # SDPA pads a non-tile-multiple Sk with zeros, and a supplied mask reads those columns as 0, which
        # means "attend". So the kv side gets real zero rows and the mask -infs their columns.
        sk = raw + cap
        self._kv_pad = self._from_torch(torch.zeros(1, 1, sk_pad - sk, self.head_dim)) if sk_pad > sk else None

        # Both versions of the [seq, carry] slab are kept and forward writes the right one. Keeping a
        # second full mask instead cost 1.1 ms on device for the same information.
        self._carry_cols = {
            False: ttnn.slice(sliding, [0, 0, 0, 0], [1, 1, sliding.shape[2], carry]),
            True: ttnn.typecast(
                ttnn.log(ttnn.multiply(zero_seq, self._from_torch(torch.zeros(1, 1, 1, carry), dtype=ttnn.float32))),
                self.dtype,
            ),
        }
        _TtHCABase._SHARED_DENSE_MASKS[key] = (self._mask, self._mask_col, self._kv_pad, self._carry_cols)

    def alloc_state(
        self, max_seq_len: int, batch: int = 1, chunk_tokens: int | None = None, slot: int = 0
    ) -> TtHCAState:
        """Size the state once for the longest context this layer will serve, so its shape is fixed for
        every chunk. ``max_seq_len`` is the longest context to serve, ``chunk_tokens`` the slab width
        forward will be called with (defaults to one chunk).
        Contents start zeroed and nothing is read before it is written -- the mask -infs everything past
        ``entry_count`` / ``kv_actual``, including chunk 0's empty carry.

        Every host tensor this layer will ever need is built here, which is what leaves forward with none.
        So the caller has to own the state: a prefill of one chunk allocates the same way a long one
        does."""
        chunk = chunk_tokens or max_seq_len
        if self.compressor is None:
            # Sliding-window layer: no entries, keys are [carry | chunk | pad]; every chip's share of the slab
            # only has to be tile-aligned.
            align = ttnn.TILE_SIZE * self.sp_factor
            assert chunk % align == 0, f"the slab is {chunk} wide, not a multiple of TILE * sp_factor ({align})"
            self._build_carry_index(chunk)
            self._build_masks(chunk, 0)
            self._slab_rope = self._build_rope_table(_rope_table_tokens(max_seq_len, chunk), 1)
            self._slab_index = self._rope_index_base(chunk // self.sp_factor)
            self.precreate_ring_consts(int(chunk))
            return TtHCAState(
                compressed_kv=None,
                sliding_carry=self._from_torch(torch.zeros(batch, 1, self.sliding_window, self.head_dim)),
                tail=None,
                max_seq_len=max_seq_len,
            )
        entries = -(-int(max_seq_len) // self.compressor.compress_rate)
        capacity = -(-entries // ttnn.TILE_SIZE) * ttnn.TILE_SIZE  # cache writes land on tile boundaries
        # A write always rewrites whole tiles, so the last one can reach past the entries themselves.
        # ``chunk_tokens`` sizes that headroom.
        align = self.compressor.compress_rate * self.sp_factor
        assert chunk % align == 0, (
            f"the slab is {chunk} wide, which is not a multiple of compress_rate * sp_factor "
            f"({self.compressor.compress_rate} * {self.sp_factor} = {align}); every chip's share of it has "
            f"to end on a compression-window boundary. prepare_input rounds a raw prompt up to that."
        )
        width = -(-int(chunk) // self.compressor.compress_rate)
        capacity += _cache_write_rows(width)
        # Every one-hot the write can ever need: with chunks of differing real length r_e reaches every
        # value, so the whole TILE_SIZE set is built.
        self._build_tail_tile_matrices(width)
        self._build_carry_index(chunk)
        self._build_masks(chunk, capacity)
        self.compressor.alloc_tables(max_seq_len, chunk, capacity)

        # One rope table per state, so forward only gathers. This one has a row per TOKEN; the compressor
        # builds its own, with a row per ENTRY.
        self._slab_rope = self._build_rope_table(_rope_table_tokens(max_seq_len, chunk), 1)
        self._slab_index = self._rope_index_base(chunk // self.sp_factor)
        self.precreate_ring_consts(int(chunk))
        return TtHCAState(
            compressed_kv=self._from_torch(torch.zeros(batch, 1, capacity, self.head_dim)),
            sliding_carry=self._from_torch(torch.zeros(batch, 1, self.sliding_window, self.head_dim)),
            tail=self._from_torch(torch.zeros(batch, 1, ttnn.TILE_SIZE, self.head_dim)),
            max_seq_len=max_seq_len,
        )

    @classmethod
    def from_reference(cls, device, reference, config, rotary_emb=None, **kwargs) -> "TtHCA":
        """``reference`` is a ``DeepseekV4Attention``. A sliding-window layer (``reference.compressor is None``)
        has no rotary embedding of its own -- pass the model-level ``DeepseekV4RotaryEmbedding`` as
        ``rotary_emb``; it is rotated with ``layer_type="main"``."""
        if reference.compressor is None:
            assert rotary_emb is not None, "a sliding-window layer needs the model-level rotary_emb"
            compressor = None
            kwargs.setdefault("rope_layer_type", "main")
        else:
            # Forward the mesh/CCL config so the compressor rides the same SP/TP axes as the block.
            compressor_keys = ("sp_axis", "tp_axis", "topology", "dtype", "weights_dtype", "memory_config")
            compressor = TtHCACompressor.from_reference(
                device, reference.compressor, config, **{k: kwargs[k] for k in compressor_keys if k in kwargs}
            )
            rotary_emb = reference.compressor.rotary_emb
        return cls(
            device,
            compressor=compressor,
            q_a_proj_weight=reference.q_a_proj.weight,
            q_a_norm_weight=reference.q_a_norm.weight,
            q_b_proj_weight=reference.q_b_proj.weight,
            kv_proj_weight=reference.kv_proj.weight,
            kv_norm_weight=reference.kv_norm.weight,
            sinks=reference.sinks,
            o_a_proj_weight=reference.o_a_proj.weight,
            o_b_proj_weight=reference.o_b_proj.weight,
            rotary_emb=rotary_emb,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            rope_head_dim=config.qk_rope_head_dim,
            sliding_window=config.sliding_window,
            o_groups=config.o_groups,
            rms_norm_eps=config.rms_norm_eps,
            **kwargs,
        )

    def _q_stem(self, hidden_states, cos, sin, return_latent: bool = False):
        """[B, 1, S/sp, hidden/tp] -> q [B, num_heads/tp, S/sp, head_dim]. ``cos``/``sin`` cover the padded
        slab and are built once per call: both stems and the output un-rope want the same rotation, and
        building it again costs ~2.9 ms of host time."""
        input_shape = tuple(hidden_states.shape)
        if len(input_shape) != 4 or input_shape[1] != 1:
            raise ValueError(f"Expected hidden_states shape [B, 1, S, hidden], got {input_shape}")
        batch, seq_len = input_shape[0], input_shape[2]
        num_heads_local = self.num_heads // self.tp_factor

        q = ttnn.linear(hidden_states, self.wq_a, memory_config=self.memory_config)

        # Row-parallel -> partial sums; all-reduce rebuilds the full q_lora, replicated across TP.
        if self.tp_factor > 1:
            q = ttnn.experimental.reduce_scatter_minimal_async(
                q,
                persistent_output_buffers=None,
                dim=3,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.tp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.tp_ccl_topology,
                cluster_axis=self.tp_axis,
            )
            q = ttnn.experimental.all_gather_async(
                q,
                dim=3,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.tp_ccl_topology,
                cluster_axis=self.tp_axis,
            )

        q = ttnn.rms_norm(q, weight=self.q_a_norm_weight, epsilon=self.rms_norm_eps)
        latent = q  # q_a_norm(q_a_proj(h)), TP-replicated: the CSA indexer's q_b input as well
        q = ttnn.linear(q, self.wq_b, memory_config=self.memory_config)

        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            q,
            num_heads=num_heads_local,
            num_kv_heads=0,
            transpose_k_heads=False,
            memory_config=self.memory_config,
        )
        q = ttnn.rms_norm(q, weight=self.q_b_norm_weight, epsilon=self.rms_norm_eps)

        nope_dim = self.head_dim - self.rope_head_dim
        nope = ttnn.slice(q, [0, 0, 0, 0], [batch, num_heads_local, seq_len, nope_dim])
        rope = ttnn.slice(q, [0, 0, 0, nope_dim], [batch, num_heads_local, seq_len, self.head_dim])
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, sin, self.trans_mat, is_decode_mode=False)
        q = ttnn.concat([nope, rope], dim=-1)
        return (q, latent) if return_latent else q

    def _kv_stem(self, hidden_states, cos, sin):
        """[B, 1, S/sp, hidden/tp] -> single-head sliding_kv [B, 1, S/sp, head_dim], TP-replicated.
        K == V in V4. Returns the full S; the sliding-window truncation is a chunked-prefill concern."""
        input_shape = tuple(hidden_states.shape)
        if len(input_shape) != 4 or input_shape[1] != 1:
            raise ValueError(f"Expected hidden_states shape [B, 1, S, hidden], got {input_shape}")
        batch, seq_len = input_shape[0], input_shape[2]

        kv = ttnn.linear(hidden_states, self.wkv, memory_config=self.memory_config)

        # kv_proj is contraction(row)-parallel like wq_a -> partial-sum single-head KV; TP all-reduce
        # (reduce_scatter + all_gather) rebuilds the full head_dim, replicated across TP.
        if self.tp_factor > 1:
            kv = ttnn.experimental.reduce_scatter_minimal_async(
                kv,
                persistent_output_buffers=None,
                dim=3,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.tp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.tp_ccl_topology,
                cluster_axis=self.tp_axis,
            )
            kv = ttnn.experimental.all_gather_async(
                kv,
                dim=3,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.tp_ccl_topology,
                cluster_axis=self.tp_axis,
            )

        kv = ttnn.rms_norm(kv, weight=self.kv_norm_weight, epsilon=self.rms_norm_eps)

        nope_dim = self.head_dim - self.rope_head_dim
        nope = ttnn.slice(kv, [0, 0, 0, 0], [batch, 1, seq_len, nope_dim])
        rope = ttnn.slice(kv, [0, 0, 0, nope_dim], [batch, 1, seq_len, self.head_dim])
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, sin, self.trans_mat, is_decode_mode=False)
        return ttnn.concat([nope, rope], dim=-1)

    def _attention(
        self,
        q,
        sliding_kv,
        compressed_kv,
        mask_block,
        cos,
        sin,
        carry,
        kv_actual: int,
        real_len: int,
    ):
        """SP-gathers sliding_kv to full S, concats ``[carry | sliding | compressed | pad]``, runs
        per-chip SDPA, then undoes V's RoPE. ``carry`` is the previous chunk's raw KV tail, zeros on the
        first chunk; ``kv_actual`` the global position of this chunk's first query.

        Returns ``(attn, next_carry)``. The carry can only be taken here: before the gather those rows
        live on the last SP chip alone."""
        batch, seq_local = q.shape[0], q.shape[2]
        seq_len = seq_local * self.sp_factor  # global query/main-key length
        num_heads_local = self.num_heads // self.tp_factor

        local_kv = sliding_kv  # jw: this chip's own rows, before the gather (V41_SWA_NATIVE)
        # Per-chip SDPA needs every key on every chip; compressed_kv is already replicated.
        if self.sp_factor > 1:
            sliding_kv = ttnn.experimental.all_gather_async(
                sliding_kv,
                dim=2,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.sp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.sp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.sp_ccl_topology,
                cluster_axis=self.sp_axis,
            )

        # The next chunk's sliding window reaches back into this one, so the carry has to be this chunk's
        # last REAL keys -- rows [real_len - sliding_window, real_len) -- not the last rows of the padded
        # slab, which differ as soon as real_len < seq_len. A plain slice cannot do it: its start value is
        # part of the program, so every new real_len would compile another
        # one. Taking the start from a device tensor keeps only its shape in the program, so one program
        # serves every offset -- measured on 8x4 as +1 program on the first call and +0 after.
        #
        # Taken on the last chunk too, whose carry nobody reads: skipping it saves one op out of ~100.
        start, end = self._carry_index[self._carry_key(real_len)]
        next_carry = ttnn.slice(sliding_kv, start, end, slice_dim=2, num_devices=seq_len // self.sliding_window)

        attn = None
        if compressed_kv is None and kv_actual != 0 and os.environ.get("V41_SWA_NATIVE", "0") == "1":
            # jw: sliding-only layer past chunk 0 -- each chip's 128-key halo + its own rows, native causal
            # sliding-window SDPA (K loop bounded to the window) instead of every chunk key behind a band mask
            sw = self.sliding_window
            key = (int(seq_local), int(seq_len), int(num_heads_local))
            if getattr(self, "_jw_swa", None) is None or self._jw_swa[0] != key:
                starts = torch.tensor(
                    [v for d in range(self.sp_factor) for v in (0, 0, d * seq_local, 0)], dtype=torch.int32
                )
                ends = torch.tensor(
                    [v for d in range(self.sp_factor) for v in (1, 1, d * seq_local + sw, self.head_dim)],
                    dtype=torch.int32,
                )
                mm = self._mesh_mapper(sp_dim=0)
                hb = tuple(
                    self._from_torch(t, mesh_mapper=mm, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                    for t in (starts, ends)
                )
                zq = self._from_torch(torch.zeros(batch, num_heads_local, sw, self.head_dim), dtype=q.dtype)
                self._jw_swa = (key, hb, zq)
            _, (hs, he), zq = self._jw_swa
            hist = ttnn.concat([carry, sliding_kv], dim=2)
            halo = ttnn.slice(hist, hs, he, slice_dim=2, num_devices=(sw + seq_len) // sw)
            ttnn.deallocate(hist)
            kv_l = ttnn.concat([halo, local_kv], dim=2)
            ttnn.deallocate(halo)
            qp = ttnn.concat([zq, q], dim=2)
            attn_p = ttnn.transformer.scaled_dot_product_attention(
                qp,
                kv_l,
                kv_l,
                is_causal=True,
                sliding_window_size=sw,
                scale=self.scaling,
                attention_sink=self.sinks_sdpa,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
                    q_chunk_size=128,
                    k_chunk_size=128,
                    exp_approx_mode=False,
                ),
            )
            ttnn.deallocate(qp)
            ttnn.deallocate(kv_l)
            attn = ttnn.slice(attn_p, [0, 0, sw, 0], [batch, num_heads_local, sw + seq_local, self.head_dim])
            ttnn.deallocate(attn_p)
        if attn is None:
            # Pad Sk to a multiple of 32 by hand: SDPA would pad it with zeros, and the mask reads its own pad
            # columns as "attend", which would pollute the softmax. The mask -infs the columns added here.
            parts = [carry, sliding_kv]
            live = compressed_kv is not None and int(compressed_kv.shape[2]) < self._mask.shape[3] - self._mask_col - (
                0 if self._kv_pad is None else int(self._kv_pad.shape[2])
            )
            if compressed_kv is not None:
                parts.append(compressed_kv)
            if self._kv_pad is not None and not live:
                parts.append(self._kv_pad)
            kv = ttnn.concat(parts, dim=2)

            # Only the compressed columns move between chunks, and always over the same column range, so the
            # mask is built once and this overwrites that range in place. The offset is part of the program,
            # but it never changes, so one program serves every chunk. LIVE EXTENT (DS4F-0252): when the caller
            # passes fewer compressed rows than the capacity (a tile multiple, so no pad is needed), the mask is
            # sliced to the same width -- one program per distinct width, compiled once, and the SDPA / masks cost
            # what the position needs instead of what the max context would.
            width = self._mask_col + int(compressed_kv.shape[2]) if live else int(self._mask.shape[3])
            carry_cols = self._carry_cols[kv_actual == 0]
            if mask_block is not None and os.environ.get("PREFILL_MASK_CONCAT", "1") == "1":
                # DS41F-0064: compose [carry | static chunk columns | mask_block | static tail] in one concat. A TILE-interleaved
                # slice_write converts its WHOLE output to ROW_MAJOR and back (slice_write.cpp), i.e. two full-mask layout round
                # trips per chunk; at ~400k columns (V4.1 ratio 2, 782k positions) those programs no longer fit in L1. Every
                # non-static column is rewritten each call (the block spans the whole compressed region), so the persistent
                # mask stays static and the values are the in-place version's.
                c, mc, bw = int(carry_cols.shape[3]), int(self._mask_col), int(mask_block.shape[3])
                rows = int(self._mask.shape[2])
                dram = ttnn.DRAM_MEMORY_CONFIG
                static = []
                parts = [carry_cols]
                if mc > c:
                    static.append(ttnn.slice(self._mask, [0, 0, 0, c], [batch, 1, rows, mc], memory_config=dram))
                    parts.append(static[-1])
                parts.append(mask_block)
                if mc + bw < width:
                    static.append(ttnn.slice(self._mask, [0, 0, 0, mc + bw], [batch, 1, rows, width], memory_config=dram))
                    parts.append(static[-1])
                mask = ttnn.concat(parts, dim=3, memory_config=dram)
                for t in static:
                    ttnn.deallocate(t)
            else:
                mask = self._mask
                if live:
                    mask = ttnn.slice(self._mask, [0, 0, 0, 0], [self._mask.shape[0], 1, self._mask.shape[2], width])
                rows = mask.shape[2]
                ttnn.experimental.slice_write(
                    carry_cols, mask, start=[0, 0, 0, 0], end=[batch, 1, rows, carry_cols.shape[3]], step=[1, 1, 1, 1]
                )
                if mask_block is not None:
                    ttnn.experimental.slice_write(
                        mask_block,
                        mask,
                        start=[0, 0, 0, self._mask_col],
                        end=[batch, 1, rows, self._mask_col + mask_block.shape[3]],
                        step=[1, 1, 1, 1],
                    )

            attn = ttnn.transformer.scaled_dot_product_attention(
                q,
                kv,
                kv,
                attn_mask=mask,
                is_causal=False,
                scale=self.scaling,
                attention_sink=self.sinks_sdpa,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
                    q_chunk_size=128,
                    k_chunk_size=128,
                    exp_approx_mode=False,
                ),
            )

        nope_dim = self.head_dim - self.rope_head_dim
        if _jw_prope_ok(attn):  # jw: in-place un-RoPE on the rope tiles only (bit-identical)
            from models.demos.deepseek_v3_d_p.tt.v41.jw_prope import partial_rope_

            return partial_rope_(attn, cos, ttnn.neg(sin), self.trans_mat), next_carry, sliding_kv
        nope = ttnn.slice(attn, [0, 0, 0, 0], [batch, num_heads_local, seq_local, nope_dim])
        rope = ttnn.slice(attn, [0, 0, 0, nope_dim], [batch, num_heads_local, seq_local, self.head_dim])
        # Undoing V's RoPE is the same rotation with the sign of sin flipped, so cos is reused and the
        # negation is one op on device instead of another host build.
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, ttnn.neg(sin), self.trans_mat, is_decode_mode=False)
        return ttnn.concat([nope, rope], dim=-1), next_carry, sliding_kv

    def _write_compressed(self, state, new_entries, n_new):
        """Append this call's entries to the cache at row ``state.entry_count``.

        One entry is one row, so the offset advances by ``chunk/compress_rate`` per chunk -- a multiple of
        TILE_SIZE only for chunks of 4096 tokens. ``fill_cache_for_user_`` needs that alignment
        which a 5120-token chunk does not give it, so the write goes through ``_write_tail_tile`` instead.

        The whole padded width is written, not just the real entries, so the width is the same for every
        chunk; the mask -infs everything past ``total_entries`` anyway."""
        width = new_entries.shape[2]
        tile_start = (state.entry_count // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        write_end = tile_start + _cache_write_rows(width)
        assert write_end <= state.compressed_kv.shape[2], (
            f"compressed cache full: writing rows [{tile_start}, {write_end}) exceeds capacity "
            f"{state.compressed_kv.shape[2]}; allocate the state with a larger max_seq_len"
        )
        return self._write_tail_tile(state, new_entries, width, n_new)

    def _write_tail_tile(self, state, new_entries, width, n_new):
        """fill_cache leaves update_idx out of its program but needs it tile-aligned, so this writes at the
        tile boundary below entry_count and supplies that whole tile -- the entries already in it come from
        ``state.tail``.

        The tail being right-aligned is what makes one shift enough: it and ``new_entries`` then sit in
        ``src`` under the same rule, so placing them is a single shift by ``TILE_SIZE - r_e``.

        The shift is a matmul against a one-hot matrix and not a slice: a slice's offset becomes part of
        its program, a matmul carries it as data."""
        tile = ttnn.TILE_SIZE
        f, r_e = divmod(state.entry_count, tile)
        shift, take = self._tail_tile_matrices(r_e, width, n_new)

        src = ttnn.concat([state.tail, new_entries], dim=2)  # [B, 1, tile + width, head_dim]
        merged = ttnn.matmul(shift, src, memory_config=self.memory_config)
        ttnn.kv_cache.fill_cache_for_user_(state.compressed_kv, merged, 0, update_idx=f * tile)
        self._update_in_place(state.tail, ttnn.matmul(take, merged, memory_config=self.memory_config))
        return merged, f * tile

    def _build_tail_tile_matrices(self, width):
        """Every one-hot pair the write can need, for one slab width. Called from alloc_state and never
        from forward, because a pair costs ~0.9 ms of host time to build. The whole set is 768 KB a chip."""
        tile, buf = ttnn.TILE_SIZE, _cache_write_rows(width)
        for r_e in range(tile):
            # merged row i takes src row i + (tile - r_e); rows past the entries stay zero, so nothing
            # reads past src.
            rows = torch.arange(r_e + width)
            shift = torch.zeros(1, 1, buf, tile + width)
            shift[0, 0, rows, rows + (tile - r_e)] = 1.0
            self._shift_cache[(r_e, width)] = self._from_torch(shift)

        # The take matrix is keyed on r_e + n_new and not r_e + width: the whole padded width is written,
        # but entry_count only advances by the real entries. Rows before the tile's first live entry stay
        # zero, so the next chunk's shift skips them by construction instead of having to mask them.
        for s in range(tile + width):
            rows = torch.arange(tile - s % tile, tile)
            take = torch.zeros(1, 1, tile, buf)
            take[0, 0, rows, rows + s - tile] = 1.0
            self._take_cache[s] = self._from_torch(take)

    @property
    def chunk_align(self) -> int:
        """Token granularity of a non-final chunk's real length for the carry index (main's ``TtHCA.chunk_align``):
        one compression window for HCA, one TILE for a sliding-window layer or a CSA subclass."""
        return self._carry_step()

    def _carry_key(self, real_len):
        """The carry index is tabulated per whole compression window. A ragged chunk rounds down, which is
        safe because only the final chunk may be ragged and nothing reads its carry."""
        step = self._carry_step()
        return max(self.sliding_window, (int(real_len) // step) * step)

    def _carry_step(self) -> int:
        """Carry index granularity: one compression window for HCA (rate 128 = the window), one TILE otherwise
        (no compressor, or CSA's rate 4 -- the tensor-indexed slice honours 32-aligned starts, DS4F-0243)."""
        if self.compressor is not None and self.compressor.compress_rate % self.sliding_window == 0:
            return self.compressor.compress_rate
        return ttnn.TILE_SIZE

    def _build_carry_index(self, chunk_tokens):
        """start/end index tensors for the carry slice, one pair per real_len a chunk can have. Built here
        because forward must build no host tensors; each pair is 8 uint32s."""
        sw = self.sliding_window
        assert sw % ttnn.TILE_SIZE == 0, f"sliding_window {sw} must be a multiple of {ttnn.TILE_SIZE}"
        # HCA: one whole window per step (rate 128 = the window). SWA / CSA: the carry start real_len - sw only
        # has to be tile-aligned, so tabulate per TILE from one full window up (a shorter non-final chunk is
        # rejected by forward).
        rate = self._carry_step()

        def idx(vals):
            return self._from_torch(
                torch.tensor(vals, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )

        for real_len in range(sw, int(chunk_tokens) + 1, rate):
            self._carry_index[real_len] = (idx([0, 0, real_len - sw, 0]), idx([1, 1, real_len, self.head_dim]))

    def _tail_tile_matrices(self, r_e, width, n_new):
        """Lookup only. A miss means alloc_state was given a different chunk width, and building one here
        would put host work back into forward."""
        shift = self._shift_cache.get((r_e, width))
        take = self._take_cache.get(r_e + n_new)
        assert shift is not None and take is not None, (
            f"no tail-tile one-hot for (r_e={r_e}, width={width}, n_new={n_new}); alloc_state built widths "
            f"{sorted({w for _, w in self._shift_cache})} -- pass chunk_tokens matching the slab width"
        )
        return shift, take

    def _o_proj(self, attn):
        """[B, num_heads/tp, S/sp, head_dim] -> [B, 1, S/sp, hidden/tp], the block's own input layout."""
        batch, _, seq_len, _ = attn.shape
        in_per_group = self.num_heads * self.head_dim // self.o_groups
        groups_local = self.o_groups // self.tp_factor

        x = ttnn.reshape(attn, [groups_local, attn.shape[1] // groups_local, seq_len, self.head_dim])
        x = ttnn.experimental.nlp_concat_heads(x, memory_config=self.memory_config)
        x = ttnn.reshape(x, [batch, groups_local, seq_len, in_per_group])

        grouped = ttnn.linear(x, self.wo_a, memory_config=self.memory_config)  # [B, groups_local, S, o_lora_rank]
        o_lora_rank = grouped.shape[-1]
        grouped = ttnn.concat(
            [ttnn.slice(grouped, [0, g, 0, 0], [batch, g + 1, seq_len, o_lora_rank]) for g in range(groups_local)],
            dim=-1,
        )  # [B, 1, S, groups_local*o_lora_rank]

        out = ttnn.linear(grouped, self.wo_b, memory_config=self.memory_config)  # partial-sum [B,1,S,hidden]

        # Reduce-scatter, not a full all-reduce: it both sums the partials and slices to hidden/tp,
        # which is already the layout the next block wants.
        if self.tp_factor > 1:
            out = ttnn.experimental.reduce_scatter_minimal_async(
                out,
                persistent_output_buffers=None,
                dim=3,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.tp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.tp_ccl_topology,
                cluster_axis=self.tp_axis,
            )
        return out

    def forward(
        self,
        hidden_states,
        seq_len_actual: int | None = None,
        *,
        state: TtHCAState,
        export=None,
    ):
        """One chunk: [B, 1, S_pad/sp, hidden/tp] in and out; the caller keeps the first S_real rows.

        ``seq_len_actual`` is the chunk's real pre-pad length. Where the chunk sits in the sequence comes
        from ``state``, which ``alloc_state`` builds and this advances in place -- a prefill of one chunk
        passes a state too, so there is no second path through here.

        ``export=(cache, batch_idx)`` additionally mirrors this chunk into the engine-owned UNIFIED cache of
        the prefill <-> decode contract (``tt/v4/kv_contract.py``): the compressed entries land at rows
        ``128 + entry`` and, after every chunk, the last 128 real tokens' K rows land in rows ``[0, 128)`` in
        ring order (row = token % 128). The module keeps reading its own working copies; the unified cache is
        the migration copy. ``cache`` is TILE with the contract's dtype (bfp8), batch ``slot * L + layer``."""
        batch = hidden_states.shape[0]
        seq_pad_global = hidden_states.shape[2] * self.sp_factor
        real_len = seq_pad_global if seq_len_actual is None else seq_len_actual

        assert batch == 1, f"HCA prefill expects batch 1, got {batch}"

        if self.compressor is None:
            return self._forward_sliding(hidden_states, real_len, state, export)
        compress_rate = self.compressor.compress_rate

        # A chunk shorter than one compression window adds no entries; it can only be the FINAL chunk of a prompt
        # (the next call would trip the kv_actual % compress_rate assert below). Attention still runs over the
        # window carry, this chunk's keys and every entry written so far.
        short_final = real_len < compress_rate

        n_new = real_len // compress_rate
        total_entries = state.entry_count + n_new
        assert state.kv_actual + real_len <= state.max_seq_len, (
            f"context longer than the state was allocated for: {state.kv_actual + real_len} tokens > "
            f"max_seq_len {state.max_seq_len}"
        )
        # Checked on tokens and not on entry_count, where a dropped partial window is invisible: 4097
        # tokens still gives 32 entries, and the next chunk would start at the wrong position.
        #
        # A non-final chunk ending mid-window would strand those leftover tokens -- they never join a
        # compression window -- and push the next chunk off the 128-token grid the compressor assumes.
        assert state.kv_actual % compress_rate == 0, (
            f"cannot append after a chunk with {state.kv_actual % compress_rate} leftover tokens; only "
            f"the final chunk may be ragged, non-final chunks must be a multiple of {compress_rate}"
        )

        # One rotation for the whole padded slab, shared by both stems and the output un-rope.
        cos, sin = self._rope_gather(self._slab_rope, self._rope_index(self._slab_index, state.kv_actual))
        q = self._q_stem(hidden_states, cos, sin)
        sliding_kv = self._kv_stem(hidden_states, cos, sin)
        if short_final:
            # no new entries: the mask's compressed columns = every existing entry visible, pad rows attend nothing
            mask_block = self.compressor._mask_block(
                hidden_states.shape[2], state.entry_count * compress_rate, real_len
            )
        else:
            new_entries, mask_block = self.compressor(
                hidden_states,
                seq_len_actual=seq_len_actual,
                first_window_position=state.entry_count * compress_rate,
            )
            # Attention then reads the WHOLE cache every chunk, so its shape stays constant and the mask
            # -infs everything past total_entries.
            merged, tile_start = self._write_compressed(state, new_entries, n_new)
            if export is not None:
                self._export_entries(export, merged, tile_start)

        attn, next_carry, slab = self._attention(
            q,
            sliding_kv,
            state.compressed_kv,
            mask_block,
            cos,
            sin,
            carry=state.sliding_carry,
            kv_actual=state.kv_actual,
            real_len=real_len,
        )

        if export is not None:
            self._export_ring(export, slab, state.sliding_carry, state.kv_actual, real_len)
        state.entry_count = total_entries
        state.kv_actual += real_len
        self._update_in_place(state.sliding_carry, next_carry)
        return self._o_proj(attn)

    # ---- trace islands (the CSA path-A3 pattern, DS4F-0246: the galaxy is host-issue bound) ---------------------
    # A1 = rope gather + q / kv stems + compressor (entries, mask block); eager glue = the position-dependent tail-tile
    # write of the entries into the working cache + their mirror into the unified cache; A2 = SP gather, carry slice,
    # dense SDPA over [carry | chunk | every entry column] (static: the full capacity, masked by the compressor's
    # block), un-rope, o-proj, the export's ring rows; eager epilogue = ring write + counters + carry copy.
    def traceable(self) -> bool:
        if self.compressor is None:  # sliding-window layer: stems + window attention, no entries
            return os.environ.get("PREFILL_SWA_ISLANDS", "1") == "1"
        return os.environ.get("PREFILL_HCA_ISLANDS", "1") == "1"

    def trace_ready(self, state) -> bool:
        """Chunk 0 stays eager: it masks the (still empty) carry columns; the islands are captured with them visible."""
        return int(state.kv_actual) > 0

    def prepare_chunk(self, state, real_len: int) -> None:
        """Eager, before the islands replay: this chunk's position scalars into the buffers the captured ops read
        (value-cached, so the capture that follows a matching prepare writes nothing from host)."""
        c = self.compressor
        self._push_scalar(self._slab_index[1], int(state.kv_actual))
        if c is not None:
            c._push_scalar(c._entry_index[1], int(state.entry_count))  # == first_window_position // rate
            c._push_scalar(c._mask_consts["ec"], int(state.entry_count))
            c._push_scalar(c._mask_consts["rl"], int(real_len))

    def forward_pre(self, hidden_states, state, real_len: int):
        cos, sin = self._rope_gather(self._slab_rope, self._rope_index(self._slab_index, int(state.kv_actual)))
        q = self._q_stem(hidden_states, cos, sin)
        sliding_kv = self._kv_stem(hidden_states, cos, sin)
        if self.compressor is None:
            return q, sliding_kv, None, None, cos, sin
        rate = self.compressor.compress_rate
        assert real_len % rate == 0 and real_len >= rate, real_len
        new_entries, mask_block = self.compressor(
            hidden_states, seq_len_actual=real_len, first_window_position=int(state.entry_count) * rate
        )
        return q, sliding_kv, new_entries, mask_block, cos, sin

    # DS4F-0271 (launch 20/21c audit): a ragged FINAL chunk on the islands computes the padded chunk's entries; without this,
    # the rows past ceil(real_len / 128) -- real-text pad tokens -- were written to the working cache and EXPORTED (the migration
    # copies the whole HCA extent). One persistent [1, 1, chunk_entries, 1] 0/1 row mask per (device, width), pushed per chunk
    # (value-cached), multiplied in EAGERLY here only when the chunk is ragged (full chunks pay nothing).
    _SHARED_ENTRY_MASK: dict = {}

    def _entry_row_mask(self, width: int):
        key = (id(self.device), int(width))
        ent = TtHCA._SHARED_ENTRY_MASK.get(key)
        if ent is None:
            buf = self._from_torch(torch.ones(1, 1, int(width), 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ent = SharedScalar(buf)
            ent.value = int(width)
            TtHCA._SHARED_ENTRY_MASK[key] = ent
        return ent

    def _masked_entries(self, new_entries, n_new: int):
        width = int(new_entries.shape[2])
        if int(n_new) >= width:
            return new_entries
        ent = self._entry_row_mask(width)
        if ent.value != int(n_new):
            t = torch.zeros(1, 1, width, 1)
            t[:, :, : int(n_new)] = 1.0
            host = self._from_torch(t, dtype=ent.buf.dtype, layout=ent.buf.layout, on_device=False)
            ttnn.copy_host_to_device_tensor(host, ent.buf)
            ent.value = int(n_new)
        m = ent.buf if ent.buf.dtype == new_entries.dtype else ttnn.typecast(ent.buf, new_entries.dtype)
        return ttnn.multiply(new_entries, m)

    def glue_chunk(self, state, outs, real_len: int, export=None) -> None:
        if self.compressor is None:
            return
        _q, _kv, new_entries, _m, _c, _s = outs
        n_new = real_len // self.compressor.compress_rate
        new_entries = self._masked_entries(new_entries, n_new)
        merged, tile_start = self._write_compressed(state, new_entries, n_new)
        if export is not None:
            self._export_entries(export, merged, tile_start)

    # DS4F-0300: a second A2 island per slot replays chunk 0 (PREFILL_TRACED_CHUNK0=1): the same core with the carry
    # columns -inf (the slab's carry rows are the previous request's tail, which chunk 0 must not see)
    supports_chunk0_island = True

    def forward_attn(self, hidden_states, outs, state, real_len: int, chunk0: bool = False):
        q, sliding_kv, _e, mask_block, cos, sin = outs
        attn, next_carry, slab = self._attention(
            q,
            sliding_kv,
            None if self.compressor is None else state.compressed_kv,
            mask_block,
            cos,
            sin,
            carry=state.sliding_carry,
            kv_actual=0 if chunk0 else 1,  # 1: never chunk 0 (trace_ready), the carry columns are visible
            real_len=real_len,
        )
        y = self._o_proj(attn)
        ring = self._ring_rows(slab, state.sliding_carry, 0, real_len)  # k_prev = 0: chunk starts are window-aligned
        dt = self._export_dtype()
        if ring.dtype != dt:
            ring = ttnn.typecast(ring, dt)
        return y, next_carry, ring, slab  # slab: the ragged-chunk epilogue re-derives the ring from it (DS4F-0268)

    def epilogue_chunk(self, state, outs, a2, export, real_len: int) -> None:
        _y, next_carry, ring, slab = a2[:4]
        if export is not None:
            cache, batch_idx = export
            if int(real_len) < int(slab.shape[2]):
                # ragged FINAL chunk run through the full-chunk islands (DS4F-0268): the captured ring holds the padded
                # chunk's last 128 rows; the real ones are rows [real_len - 128, real_len) of the gathered slab
                # (k_prev = 0: chunk starts are window-aligned), built here with transient constants
                ring = self._ring_rows(slab, state.sliding_carry, 0, int(real_len), transient=True)
                if ring.dtype != cache.dtype:
                    ring = ttnn.typecast(ring, cache.dtype)
            assert ring.dtype == cache.dtype, (ring.dtype, cache.dtype)
            ttnn.kv_cache.fill_cache_for_user_(cache, ring, int(batch_idx), update_idx=0)
        if self.compressor is not None:
            state.entry_count += real_len // self.compressor.compress_rate
        state.kv_actual += real_len
        ttnn.copy(next_carry, state.sliding_carry)  # NOT _update_in_place: next_carry is an island output

    def _export_dtype(self):
        from models.demos.deepseek_v3_d_p.tt.v4 import kv_contract as kc

        tag = kc.spec("swa_window" if self.compressor is None else "hca_unified").dtype_tag
        return {"bf16_rm": ttnn.bfloat16, "bfp8_tile": ttnn.bfloat8_b, "bfp4_tile": ttnn.bfloat4_b}[tag]

    # ---- export into the unified (migration) cache ------------------------------------------------------------
    def _export_entries(self, export, merged, tile_start: int):
        """Mirror the tile-aligned block the working cache just received into the unified cache at row
        ``128 + tile_start`` (rows [0, 128) are the window ring)."""
        cache, batch_idx = export
        row = self.sliding_window + int(tile_start)
        assert (
            row + merged.shape[2] <= cache.shape[2]
        ), f"unified cache too small: writing rows [{row}, {row + merged.shape[2]}) into {cache.shape[2]} rows"
        block = merged if merged.dtype == cache.dtype else ttnn.typecast(merged, cache.dtype)
        ttnn.kv_cache.fill_cache_for_user_(cache, block, int(batch_idx), update_idx=row)

    def precreate_ring_consts(self, chunk: int) -> None:
        """Build the export ring's one-hot select matrix and slab-window index pair for a full chunk (k_prev = 0) at
        allocation time: created lazily on the first export they could otherwise be allocated after a trace capture
        and be overwritten by that trace's replay (DS4F-0262 class)."""
        if self.compressor is not None:
            self._entry_row_mask(int(chunk) // self.compressor.compress_rate)  # DS4F-0271: the ragged-chunk entry mask
        sw = self.sliding_window
        if chunk < sw:
            return
        a = min(((chunk - sw) // sw) * sw, chunk - 2 * sw)
        if a < 0:
            return
        self._ring_select(chunk, a, 0, precreate=True)

        def idx(vals):
            return self._from_torch(
                torch.tensor(vals, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )

        # every 128-aligned 256-row window start a ragged final chunk can ask for (DS4F-0268: the traced path derives
        # that chunk's ring eagerly after the islands, so the index pair must exist BEFORE any capture)
        for a_any in range(0, chunk - 2 * sw + 1, sw):
            if int(a_any) not in self._ring_window_index:
                self._ring_window_index[int(a_any)] = (
                    idx([0, 0, a_any, 0]),
                    idx([1, 1, a_any + 2 * sw, self.head_dim]),
                )

    def _ring_select(self, r: int, a: int, k_prev: int, precreate: bool = False):
        """``(m, owned)``: one-hot [128, 256] ``m`` that, from a slab window of 256 rows starting at slab row ``a``
        (token E_prev + a), picks the rows of tokens [E-128, E) (slab rows [r-128, r), E = E_prev + r) into ring order
        (row = token % 128; only k_prev = E_prev % 128 matters). Only ``precreate_ring_consts`` (allocation time, before
        any trace capture) stores into the cache; every other key is built TRANSIENT (``owned``: the caller deallocates
        it). DS4F-0271: this used to cache on first use, so the 1k prompt's eager chunk 0 cached key (1024, 896, 0)
        AFTER the islands were captured, replays overwrote it (DS4F-0262 class), and the 16k prompt's ragged tail (real
        length 1024, same key) got the stale tensor back -- and then deallocated it while it was still cached."""
        key = (int(r), int(a), int(k_prev))
        m = self._ring_select_cache.get(key)
        if m is not None:
            return m, False
        sw = self.sliding_window
        S = torch.zeros(1, 1, sw, 2 * sw)
        for i in range(r - sw, r):
            S[0, 0, (k_prev + i) % sw, i - a] = 1.0
        m = self._from_torch(S)
        if precreate:
            self._ring_select_cache[key] = m
            return m, False
        return m, True

    def _ring_merge_matrix(self, r: int, k_prev: int):
        """``(m, owned=True)``: one-hot [128, 256] for a final chunk shorter than a window: x = [prev carry (tokens
        [E_prev-128, E_prev)) | slab head (tokens E_prev..E_prev+127)], ring row t % 128 takes x row t - E_prev + 128
        for t in [E_prev + r - 128, E_prev + r). Only k_prev = E_prev % 128 matters. Always TRANSIENT: it is only ever
        needed after the captures (see ``_ring_select``)."""
        sw = self.sliding_window
        S = torch.zeros(1, 1, sw, 2 * sw)
        for i in range(sw):
            t_rel = k_prev + r - sw + i  # token minus (E_prev - k_prev): only its residue mod 128 matters
            S[0, 0, t_rel % sw, r + i] = 1.0
        return self._from_torch(S), True

    def _slab_window(self, slab, a: int):
        """Rows [a, a + 256) of the SP-gathered slab, the start carried as a device tensor (MEASURED 2026-09-24: this
        slice form rounds the start down to a tile and returns rows / num_devices rows, so ``a`` is a multiple of 128
        and the slab a multiple of 256 rows)."""
        sw = self.sliding_window
        rows = int(slab.shape[2])
        assert rows % (2 * sw) == 0, f"the slab ({rows} rows) must be a multiple of {2 * sw} rows for the export window"
        pair = self._ring_window_index.get(int(a))
        if pair is None:

            def idx(vals):
                return self._from_torch(
                    torch.tensor(vals, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
                )

            pair = self._ring_window_index[int(a)] = (idx([0, 0, a, 0]), idx([1, 1, a + 2 * sw, self.head_dim]))
        return ttnn.slice(slab, pair[0], pair[1], slice_dim=2, num_devices=rows // (2 * sw))

    def _ring_rows(self, slab, prev_carry, kv_actual_before: int, real_len: int, transient: bool = False):
        """The last 128 REAL tokens' K rows (tokens [E-128, E), E = kv_actual_before + real_len) in ring order
        (row = token % 128), as a [1, 1, 128, head_dim] TILE tensor in the module dtype. A one-hot that was not
        precreated is built for this call only and freed (``_ring_select``); ``transient`` is kept for the callers'
        readability (the eager re-derivation of a ragged final chunk's ring, DS4F-0268) and changes nothing."""
        sw = self.sliding_window
        k_prev = int(kv_actual_before) % sw
        if real_len >= sw:
            rows = int(slab.shape[2])
            a = min(((real_len - sw) // sw) * sw, rows - 2 * sw)  # 256-row window containing slab rows [r-128, r)
            assert 0 <= a and a + 2 * sw <= rows and a <= real_len - sw and real_len <= a + 2 * sw
            sel, owned = self._ring_select(real_len, a, k_prev)
            out = ttnn.matmul(sel, self._slab_window(slab, a), memory_config=self.memory_config)
            if owned:
                ttnn.deallocate(sel)
            return out
        head = ttnn.slice(slab, [0, 0, 0, 0], [1, 1, sw, self.head_dim])
        x = ttnn.concat([prev_carry, head], dim=2)  # [1, 1, 256, head_dim]
        mm, owned = self._ring_merge_matrix(real_len, k_prev)
        out = ttnn.matmul(mm, x, memory_config=self.memory_config)
        if owned:
            ttnn.deallocate(mm)
        return out

    def _export_ring(self, export, slab, prev_carry, kv_actual_before: int, real_len: int):
        """Write the window ring into rows [0, 128) of a TILE unified cache (HCA / SWA kinds)."""
        cache, batch_idx = export
        ring = self._ring_rows(slab, prev_carry, kv_actual_before, real_len)
        if ring.dtype != cache.dtype:
            ring = ttnn.typecast(ring, cache.dtype)
        ttnn.kv_cache.fill_cache_for_user_(cache, ring, int(batch_idx), update_idx=0)

    def _forward_sliding(self, hidden_states, real_len: int, state: TtHCAState, export=None):
        """The sliding-window layer's chunk: stems, window attention over ``[carry | chunk | pad]`` with the
        sinks, un-rope, o-projection. No entries, no cache write."""
        assert real_len >= 1, f"empty chunk (real_len {real_len})"
        assert state.kv_actual + real_len <= state.max_seq_len, (
            f"context longer than the state was allocated for: {state.kv_actual + real_len} tokens > "
            f"max_seq_len {state.max_seq_len}"
        )
        # The carry index is tabulated from one full window up in TILE steps (see _build_carry_index), so a
        # NON-final chunk must be at least one window long and tile-aligned; only the final chunk may be ragged.
        assert state.kv_actual % ttnn.TILE_SIZE == 0, (
            f"cannot append after a chunk with {state.kv_actual % ttnn.TILE_SIZE} leftover tokens; only the final "
            f"chunk may be ragged, non-final chunks must be a multiple of {ttnn.TILE_SIZE}"
        )
        cos, sin = self._rope_gather(self._slab_rope, self._rope_index(self._slab_index, state.kv_actual))
        q = self._q_stem(hidden_states, cos, sin)
        sliding_kv = self._kv_stem(hidden_states, cos, sin)
        attn, next_carry, slab = self._attention(
            q, sliding_kv, None, None, cos, sin, carry=state.sliding_carry, kv_actual=state.kv_actual, real_len=real_len
        )
        if export is not None:
            self._export_ring(export, slab, state.sliding_carry, state.kv_actual, real_len)
        state.kv_actual += real_len
        self._update_in_place(state.sliding_carry, next_carry)
        return self._o_proj(attn)
