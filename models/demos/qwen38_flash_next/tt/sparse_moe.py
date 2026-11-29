# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sparse routed experts for Flash-Next prefill, built directly on the TTNN prefill MoE ops
(ttnn.experimental.deepseek_prefill; no model code of another model is used): each local expert runs only on the
tokens routed to it, instead of every local expert on every dispatched row as in Qwen38MoE._routed_partial.

Pipeline per mesh column (dispatch group = the column's 8 chips, axis 0), for N tokens per row:
  masked_bincount + offset_cumsum -> dispatch into per-expert regions of a flat buffer ->
  unified_routed_expert_moe (gate/up/SiLU/down per local expert, routed rows only) -> combine back to [N, k, H] ->
  post_combine_reduce (routing-weighted sum over k, skipping experts of other columns) -> [1, 1, N, H] partial.
The partial has the same meaning as the dense path's: summed over the 4 columns (Qwen38MoE's all_reduce) it is the
routed-expert output.

Expert numbering. The ops' combine derives a chip's experts from a column-major numbering (column c, row r, local
slot j hold expert c * rows * epd + r * epd + j; called DeepSeek ids here, after the op family), while Flash-Next
places expert e row-major (device e // epd = r * cols + c, slot e % epd). The router's Flash-Next ids are mapped to
DeepSeek ids on device (to_deepseek_ids); each device keeps the same experts in the same slots. Routing itself is
the dense path's, so both paths pick the same experts (a router with permuted columns would break bf16 top-k ties
differently).
"""


import torch

import ttnn

# masked_bincount needs a multiple of 64 tokens per chip; other token counts stay dense.
SPARSE_TOKEN_MULTIPLE = 64
# Fewest tokens per row that take the sparse experts (QWEN38_SPARSE_MIN_TOKENS overrides it, tt/run_config.py). Each
# local expert's unified_routed_expert_moe program costs ~60-80 us of device time at 512-2048 tokens per row (16 per
# chip: ~1.0-1.2 ms per layer; ~150 us before TEN-93 skipped the expert kernel's all-padding down block), while the
# dense experts grow ~23 us per token. The full model gains nothing measurable from a lower threshold: with the row
# split on, TTFT at 256 / 512 / 1024 is within run-to-run spread (~1%) at batch 32 ISL 8192 and batch 1 ISL 32768, as
# the eager prefill is bound by host dispatch (~70 us per op), and at 512 the logits drift further from the dense path
# (PCC 0.93), while sparse beats dense by 44% TTFT at 1920 (PCC 0.95): sparse from 1024.
SPARSE_MIN_TOKENS_PER_ROW = 16 * SPARSE_TOKEN_MULTIPLE

# Bound the per-launch Fabric-2D dispatch L1 scratch requirement.
# Larger routed inputs are processed in independent token chunks.
FABRIC2D_MAX_TOKENS_PER_PASS = 4096


def takes_sparse_path(n, min_tokens=SPARSE_MIN_TOKENS_PER_ROW):
    """Use sparse experts above the threshold, padding unaligned inputs."""
    return n >= min_tokens


def padded_sparse_tokens(n):
    """Return the token count rounded up to the sparse kernel alignment.

    Unaligned sparse inputs are padded before dispatch, and their
    outputs are sliced back to the original token count.
    """
    if n < 0:
        raise ValueError("Token count must be non-negative")
    return ((n + SPARSE_TOKEN_MULTIPLE - 1) // SPARSE_TOKEN_MULTIPLE) * SPARSE_TOKEN_MULTIPLE


def fabric2d_pass_tokens(n):
    """Padded capacity required by the largest physical dispatch pass."""
    return min(
        padded_sparse_tokens(n),
        FABRIC2D_MAX_TOKENS_PER_PASS,
    )


def sparse_padding_plan(n):
    """Return (valid_tokens, padded_tokens, padding_tokens).

    The padded range must be excluded from expert routing before
    enabling non-aligned sparse execution.
    """
    padded = padded_sparse_tokens(n)
    return n, padded, padded - n


# Dispatch / combine metadata per token: [source chip, token index, top-k slot].
METADATA_LEN = 3
# Fabric links for dispatch / combine along the column. The dispatch splits experts over its sender cores with a
# power-of-two mask, so 1, 2 or 4.
NUM_LINKS = 2
# Dispatch / combine topology along the column: Ring, as DeepSeek runs them on FABRIC_2D_TORUS_XY (tests/conftest.py
# "torus-xy-8x4"). Linear on the torus deadlocked the dispatch's fabric sends on Galaxy.
TOPOLOGY = ttnn.Topology.Ring
# Fabric-2D dispatch: pages one forwarding channel holds (a pipeline depth; any value is deadlock-free). On Galaxy,
# 512 experts, 1024-2048 tokens per row: 32 is ~30% slower, 128 within ~1% of 64.
DISPATCH_FWD_VC_PAGES = 64
# Fabric-2D combine: divisor on its forwarding region against the dense one (DRAM vs throughput; any value is
# deadlock-free). 4, 8 and 16 run equally fast at the sizes above, so take the smallest region.
COMBINE_FWD_REDUCTION = 16
# Forwarding metadata the fabric-2D ops add to a token's (last) packet (dispatch_fabric2d FWD_EXTRA_BYTES,
# combine_fabric2d FORWARDING_METADATA_SIZE in their kernel interfaces).
FABRIC2D_FORWARDING_METADATA_BYTES = 64
# Fabric payloads are sized in bfp8 tiles (32 x 32 bytes + 64 exponent bytes): the 2D default is 4 (4352 B), the
# Blackhole router accepts up to 14 (15232 B; set_fabric_config rejects more when the mesh opens).
BFP8_TILE_BYTES = 1088
# The fabric-2D ops send a whole token (hidden 2560 bf16 = 5120 B) plus the forwarding metadata in one packet
# (fabric2d_min_payload_bytes: 5184 B), more than the 4352 B default. 8 bfp8 tiles, the size measured on Galaxy.
FABRIC2D_MAX_PAYLOAD_BYTES = 8 * BFP8_TILE_BYTES


def fabric2d_min_payload_bytes(hidden):
    """Smallest fabric payload that carries a bf16 token of `hidden` plus the fabric-2D forwarding metadata. Both ops
    also check this against the fabric when they first run."""
    return hidden * 2 + FABRIC2D_FORWARDING_METADATA_BYTES


def fabric2d_router_config():
    """FabricRouterConfig for a mesh that runs the fabric-2D dispatch / combine (pass to ttnn.set_fabric_config, or as
    device_params["fabric_router_config"] in tests). It raises the payload of every fabric packet, so it applies to all
    collectives while the mesh is open."""
    config = ttnn.FabricRouterConfig()
    config.max_packet_payload_size_bytes = FABRIC2D_MAX_PAYLOAD_BYTES
    return config


def deepseek_expert_ids(rows, cols, experts_per_device):
    """[E] int64: DeepSeek (column-major) id of the slot that holds Flash-Next expert e (row-major placement)."""
    e = torch.arange(rows * cols * experts_per_device)
    device, slot = e // experts_per_device, e % experts_per_device
    r, c = device // cols, device % cols
    return c * rows * experts_per_device + r * experts_per_device + slot


def expert_dispatch_table(n_experts, rows, cols):
    """[cols, E + 1] int32: the dispatch / masked_bincount / post_combine_reduce table in DeepSeek ids. Column c
    serves DeepSeek ids [c * rows * epd, (c + 1) * rows * epd); id d sits on row (d - c * rows * epd) // epd of it.
    -1 marks experts outside the column and the trailing padding-sentinel column (the ops' expert id E)."""
    per_column = n_experts // cols
    per_device = per_column // rows
    table = torch.full((cols, n_experts + 1), -1, dtype=torch.int32)
    for c in range(cols):
        local = torch.arange(per_column)
        table[c, c * per_column + local] = (local // per_device).to(torch.int32)
    return table


def global_expert_id_table(rows, cols, experts_per_device):
    """[cols, rows, epd] int32: DeepSeek id of the expert in (column, row, local slot) (unified_routed_expert_moe)."""
    return torch.arange(rows * cols * experts_per_device, dtype=torch.int32).reshape(cols, rows, experts_per_device)


def _log2(value, what):
    if value <= 0 or value & (value - 1):
        raise ValueError(f"{what} {value} is not a power of two")
    return value.bit_length() - 1


def to_deepseek_ids(indices, rows, cols, experts_per_device, ops=ttnn):
    """Flash-Next expert ids (uint16, any shape) -> their DeepSeek ids (deepseek_expert_ids), with shifts and masks:
    slot j = e % epd, device e // epd = r * cols + c, DeepSeek id = c * rows * epd + r * epd + j. rows, cols and epd
    must be powers of two. ops: the module providing the bitwise ops (ttnn on device; torch-compatible for tests)."""
    slot_bits, col_bits, row_bits = (
        _log2(experts_per_device, "experts per device"),
        _log2(cols, "mesh columns"),
        _log2(rows, "mesh rows"),
    )
    slot = ops.bitwise_and(indices, experts_per_device - 1)
    device = ops.bitwise_right_shift(indices, slot_bits)
    row = ops.bitwise_right_shift(device, col_bits)
    col = ops.bitwise_and(device, cols - 1)
    ops.deallocate(device)
    row_part = ops.bitwise_left_shift(row, slot_bits)
    col_part = ops.bitwise_left_shift(col, row_bits + slot_bits)
    ops.deallocate(row)
    ops.deallocate(col)
    row_slot = ops.bitwise_or(row_part, slot)
    ops.deallocate(row_part)
    ops.deallocate(slot)
    out = ops.bitwise_or(col_part, row_slot)
    ops.deallocate(col_part)
    ops.deallocate(row_slot)
    return out


def pad_sparse_expert_indices(indices, n, padded_n, n_experts):
    """Right-pad converted DeepSeek expert IDs with sentinel E."""
    if n < 0 or padded_n < n or padded_n % SPARSE_TOKEN_MULTIPLE:
        raise ValueError("Invalid padded sparse token count")

    if padded_n == n:
        return indices

    padding = ((0, 0), (0, 0), (0, padded_n - n), (0, 0))

    return ttnn.pad(
        indices,
        padding,
        value=n_experts,
    )


def pad_sparse_inputs(x, weights, n, padded_n):
    """Right-pad sparse MoE hidden states and routing weights.

    x:       [1, 1, N, H]
    weights: [1, 1, N, top_k]
    """
    if padded_n < n or padded_n % SPARSE_TOKEN_MULTIPLE:
        raise ValueError("Invalid padded sparse token count")

    if padded_n == n:
        return x, weights

    padding = ((0, 0), (0, 0), (0, padded_n - n), (0, 0))

    x_padded = ttnn.pad(x, padding, value=0.0)
    weights_padded = ttnn.pad(weights, padding, value=0.0)

    return x_padded, weights_padded


def dispatch_buffer_rows(rows, n, top_k, experts_per_device):
    """Dispatch buffer rows per chip that hold the worst-case routing, so no routed row is ever dropped. A token
    picks each expert at most once, so a chip receives at most rows * n * min(top_k, experts_per_device) rows from
    its dispatch group (every token of the column routed to this chip's experts). offset_cumsum starts every
    expert's region on a tile row, adding at most TILE_HEIGHT - 1 padding rows per local expert.

    A smaller buffer is not safe: dispatch drops the rows past it, but unified_routed_expert_moe and combine still
    get the full counts and region offsets, so the expert op reads past the buffer and the dropped tokens' combine
    slots are never written. DRAM per chip: rows * n * min(top_k, epd) rows of 2 * H bytes (bf16 dispatch buffer)
    plus ~H bytes (bf8 expert output), e.g. ~0.65 GB at n = 1024 and ~1.3 GB at n = 2048 for Flash-Next (k = 10,
    epd = 16, H = 2560)."""
    return rows * n * min(top_k, experts_per_device) + experts_per_device * ttnn.TILE_SIZE


class Fabric2dBuffers:
    """The DRAM buffers the fabric-2D dispatch and combine relay tokens through (dispatch: forwarding and staging;
    combine: forwarding), sized for `tokens` per mesh row. Left to the ops, every cached program (one per token count)
    allocates and keeps its own until the program cache is cleared. One set serves every MoE layer of a model (the
    layers run one after another) and every token count up to `tokens` (the ops use only a buffer's first pages), so
    the model allocates it once (for_config) and passes it to every layer. Never moved: cached programs and captured
    traces keep its addresses. Per chip at 4096 tokens per row (Flash-Next: hidden 2560, top-k 10, 16 experts per
    chip): dispatch staging ~21 MB, combine forwarding ~66 MB, dispatch forwarding small and fixed."""

    def __init__(self, mesh, hidden, experts_per_device, top_k, tokens):
        ops = ttnn.experimental.deepseek_prefill
        self.hidden, self.experts_per_device, self.top_k, self.tokens = hidden, experts_per_device, top_k, tokens
        self.dispatch_forwarding, self.dispatch_staging = ops.dispatch_fabric2d_buffers(
            mesh,
            emb_dim=hidden,
            seq_len_per_chip=tokens,
            cluster_axis=0,
            num_links=NUM_LINKS,
            fwd_vc_pages=DISPATCH_FWD_VC_PAGES,
        )
        self.combine_forwarding = ops.combine_fabric2d_buffers(
            mesh,
            emb_dim=hidden,
            seq_len_per_chip=tokens,
            experts_per_chip=experts_per_device,
            num_experts_per_tok=top_k,
            cluster_axis=0,
            num_links=NUM_LINKS,
            fwd_reduction=COMBINE_FWD_REDUCTION,
        )

    @classmethod
    def for_config(cls, mesh, cfg):
        """The shared set for the MoE layers of cfg (MoEConfig), or None when they do not run the fabric-2D sparse path
        or the largest token count is not known (cfg.sparse_max_tokens; each layer then sizes its own on first use)."""
        if not (cfg.sparse_prefill and cfg.sparse_fabric2d and cfg.sparse_max_tokens is not None):
            return None
        rows, cols = mesh.shape
        return cls(
            mesh,
            cfg.hidden,
            cfg.n_experts // (rows * cols),
            cfg.top_k,
            fabric2d_pass_tokens(cfg.sparse_max_tokens),
        )

    @property
    def tensors(self):
        return (self.dispatch_forwarding, self.dispatch_staging, self.combine_forwarding)

    def check_tokens(self, n):
        """Refuses n tokens per row the buffers were not allocated for: reallocating them would move buffers that
        cached programs or a captured trace may still point at."""
        if n > self.tokens:
            raise ValueError(
                f"{n} tokens per row exceed the {self.tokens} the fabric-2D buffers were allocated for "
                f"(MoEConfig.sparse_max_tokens)"
            )

    def deallocate(self):
        """Frees the buffers. Release every captured trace that recorded a dispatch / combine with them first: a replay
        would write freed (possibly reused) DRAM. Cached programs need no release: they take the buffers as tensor
        arguments and rebind the addresses on every launch, so the next call simply passes another set. The model never
        calls this: its set lives as long as the model (freed when the mesh closes, after its traces)."""
        for tensor in self.tensors:
            ttnn.deallocate(tensor)


class SparseRoutedExperts:
    def __init__(self, mesh, cfg, w_gate, w_up, w_down, compute_kernel_config, fabric2d_buffers=None):
        """The dense path's expert weights, shared rather than copied: w_gate / w_up [1, 1, H, epd * I] per device (a
        device's experts side by side, local slot j in columns j*I:(j+1)*I) and w_down [1, epd, I, H];
        unified_routed_expert_moe reads local slot j from them (packed_experts). fabric2d_buffers: the model's shared
        Fabric2dBuffers (None: this module allocates its own, for cfg.sparse_max_tokens or on first use)."""
        rows, cols = mesh.shape
        if cfg.ep_axis != 0:
            raise ValueError("the sparse prefill MoE dispatches along mesh axis 0")
        self.mesh = mesh
        self.cfg = cfg
        self.rows, self.cols = rows, cols
        self.experts_per_device = cfg.n_experts // (rows * cols)
        self.w_gate, self.w_up, self.w_down = w_gate, w_up, w_down
        self.compute_kernel_config = compute_kernel_config

        # Column c's slice of the table on every chip of that column: [1, E + 1] per device.
        self.dispatch_table = ttnn.from_torch(
            expert_dispatch_table(cfg.n_experts, rows, cols),
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            dtype=ttnn.int32,
        )
        # Chip (r, c) gets the DeepSeek ids of its own slots: [cols, rows, epd] sharded rows on mesh axis 0, columns
        # on mesh axis 1 -> [epd] per device.
        global_ids = ttnn.from_torch(
            global_expert_id_table(rows, cols, self.experts_per_device),
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(1, 0)),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            dtype=ttnn.uint32,
        )
        self.global_expert_ids = ttnn.squeeze(ttnn.squeeze(global_ids, 0), 0)
        # The fabric-2D dispatch / combine buffers (Fabric2dBuffers): the model's shared set, else this module's own.
        self.fabric2d_buffers = None
        self._owns_fabric2d_buffers = False
        if cfg.sparse_fabric2d:
            payload = ttnn.get_tt_fabric_max_payload_size_bytes()
            if payload < fabric2d_min_payload_bytes(cfg.hidden):
                raise ValueError(
                    f"the fabric-2D dispatch / combine need a fabric payload of at least "
                    f"{fabric2d_min_payload_bytes(cfg.hidden)} B, the mesh's is {payload} B: set the fabric config with "
                    f"router_config=fabric2d_router_config() before opening the mesh"
                )
            if fabric2d_buffers is not None:
                shape = (fabric2d_buffers.hidden, fabric2d_buffers.experts_per_device, fabric2d_buffers.top_k)
                if shape != (cfg.hidden, self.experts_per_device, cfg.top_k):
                    raise ValueError(
                        f"shared fabric-2D buffers for (hidden, experts per device, top-k) {shape}, this MoE has "
                        f"{(cfg.hidden, self.experts_per_device, cfg.top_k)}"
                    )
                self.fabric2d_buffers = fabric2d_buffers
            elif cfg.sparse_max_tokens is not None:
                self._allocate_fabric2d_buffers(fabric2d_pass_tokens(cfg.sparse_max_tokens))

    def _allocate_fabric2d_buffers(self, n):
        self.fabric2d_buffers = Fabric2dBuffers(self.mesh, self.cfg.hidden, self.experts_per_device, self.cfg.top_k, n)
        self._owns_fabric2d_buffers = True

    def check_tokens(self, n):
        """Refuses n tokens per row that the fabric-2D buffers were not allocated for (Fabric2dBuffers.check_tokens)."""
        if self.fabric2d_buffers is not None:
            self.fabric2d_buffers.check_tokens(n)

    def check_request_tokens(self, n):
        """Validate physical capacity before routing a logical request."""
        if self.cfg.sparse_fabric2d:
            self.check_tokens(fabric2d_pass_tokens(n))
        else:
            self.check_tokens(n)

    def _fabric2d_buffers_for(self, n):
        if self.fabric2d_buffers is None:  # no sparse_max_tokens: sized by the first call
            self._allocate_fabric2d_buffers(n)
        self.check_tokens(n)
        return self.fabric2d_buffers

    def deallocate(self):
        """Frees this module's persistent device tensors (the expert weights belong to Qwen38MoE; shared fabric-2D
        buffers to the model)."""
        for tensor in (self.dispatch_table, self.global_expert_ids):
            ttnn.deallocate(tensor)
        if self._owns_fabric2d_buffers:
            self.fabric2d_buffers.deallocate()
        self.fabric2d_buffers = None
        self._owns_fabric2d_buffers = False

    def supports(self, n):
        return takes_sparse_path(n, self.cfg.sparse_min_tokens)

    def routed_partial(self, x, fn_indices, weights):
        """Compute routed experts, bounding Fabric-2D dispatch scratch."""
        n = x.shape[-2]

        if not self.cfg.sparse_fabric2d or n <= FABRIC2D_MAX_TOKENS_PER_PASS:
            return self._routed_partial_single(x, fn_indices, weights)

        # Allocate or validate the largest physical pass before
        # creating chunk tensors. Every chunk reuses these buffers.
        self._fabric2d_buffers_for(fabric2d_pass_tokens(n))

        parts = []

        try:
            for start in range(0, n, FABRIC2D_MAX_TOKENS_PER_PASS):
                end = min(start + FABRIC2D_MAX_TOKENS_PER_PASS, n)
                inputs = []

                try:
                    for tensor in (x, fn_indices, weights):
                        chunk = ttnn.slice(
                            tensor,
                            (0, 0, start, 0),
                            (1, 1, end, tensor.shape[-1]),
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        inputs.append(chunk)

                    parts.append(self._routed_partial_single(*inputs))

                finally:
                    for tensor in inputs:
                        ttnn.deallocate(tensor, force=False)

            return ttnn.concat(
                parts,
                dim=2,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        finally:
            for part in parts:
                ttnn.deallocate(part, force=False)

    def _routed_partial_single(self, x, fn_indices, weights):
        """x [1,1,N,H] TILE, fn_indices [1,1,N,k] uint16 (Flash-Next ids, Qwen38MoE.route), weights [1,1,N,k] bf16
        -> [1,1,N,H] TILE partial of this column's experts."""
        cfg = self.cfg
        n, k = x.shape[-2], cfg.top_k
        epd, ops = self.experts_per_device, ttnn.experimental.deepseek_prefill
        indices = to_deepseek_ids(fn_indices, self.rows, self.cols, epd)

        original_n = n
        padded_n = padded_sparse_tokens(n)

        # x and weights belong to the caller. In particular, moe.forward()
        # still needs the original x for the shared-expert branch.
        padded_x = None
        padded_weights = None

        if padded_n != n:
            padded_x, padded_weights = pad_sparse_inputs(x, weights, n, padded_n)
            indices_padded = pad_sparse_expert_indices(indices, n, padded_n, cfg.n_experts)

            # Use padded tensors locally without taking ownership
            # of the caller's original input buffers.
            x = padded_x
            weights = padded_weights

            # Padding may share the original device allocation.
            ttnn.deallocate(indices, force=False)
            indices = indices_padded
            n = padded_n

        # Per-expert token counts of this chip, then the column's dispatch offsets, total counts and region offsets.
        histograms = ops.masked_bincount(ttnn.reshape(indices, (n, k)), self.dispatch_table, cfg.n_experts, k)
        offsets, counts, region_offsets, all_offsets = ops.offset_cumsum(
            histograms, cluster_axis=0, num_links=NUM_LINKS, experts_per_chip=epd, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(histograms)
        # The fabric-2D dispatch reads its inputs by page index from other chips: they must be interleaved in DRAM.
        inputs_memory_config = ttnn.DRAM_MEMORY_CONFIG if cfg.sparse_fabric2d else None
        idx_rm = ttnn.to_layout(
            ttnn.reshape(indices, (1, n, k)), ttnn.ROW_MAJOR_LAYOUT, memory_config=inputs_memory_config
        )
        ttnn.deallocate(indices)
        w_rm = ttnn.reshape(ttnn.to_layout(weights, ttnn.ROW_MAJOR_LAYOUT), (1, 1, n, k, 1))

        buffer_rows = dispatch_buffer_rows(self.rows, n, k, epd)
        if cfg.sparse_fabric2d:
            buffers = self._fabric2d_buffers_for(n)
            # The model's MoE input is already DRAM interleaved (ttnn's default); L1 or sharded inputs get a copy.
            x_config = x.memory_config()
            x_in_dram = (
                x_config.buffer_type == ttnn.BufferType.DRAM
                and x_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            )
            x_dram = x if x_in_dram else ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
            dispatched, metadata = ops.dispatch_fabric2d(
                ttnn.reshape(x_dram, (1, n, cfg.hidden)),
                idx_rm,
                all_offsets,  # every source chip's offsets: a relaying chip sizes the runs of other chips' tokens
                self.dispatch_table,
                counts,
                region_offsets,
                experts_per_chip=epd,
                num_routed_experts=cfg.n_experts,
                num_experts_per_tok=k,
                metadata_len=METADATA_LEN,
                max_dispatch_buffer_token_size=buffer_rows,
                seq_len_per_chip=n,
                cluster_axis=0,
                num_links=NUM_LINKS,
                fwd_vc_pages=DISPATCH_FWD_VC_PAGES,
                topology=TOPOLOGY,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                forwarding_buffer=buffers.dispatch_forwarding,
                staging_buffer=buffers.dispatch_staging,
            )
            if not x_in_dram:
                ttnn.deallocate(x_dram)
        else:
            dispatched, metadata = ops.dispatch(
                input_tensor=ttnn.reshape(x, (1, n, cfg.hidden)),
                indices_tensor=idx_rm,
                expert_offsets_tensor=offsets,
                expert_dispatch_table_tensor=self.dispatch_table,
                dispatch_group_size=self.rows,
                experts_per_chip=epd,
                num_routed_experts=cfg.n_experts,
                num_experts_per_tok=k,
                metadata_len=METADATA_LEN,
                max_dispatch_buffer_token_size=buffer_rows,
                cluster_axis=0,
                num_links=NUM_LINKS,
                topology=TOPOLOGY,
            )  # [1, 1, buffer_rows, H] ROW_MAJOR: per-expert regions of routed rows
        ttnn.deallocate(offsets)
        expert_out = ops.unified_routed_expert_moe(
            ttnn.squeeze(ttnn.squeeze(dispatched, 0), 0),
            region_offsets,
            counts,
            self.global_expert_ids,
            [self.w_gate],
            [self.w_up],
            [self.w_down],
            max_dispatched_tokens_per_expert=self.rows * n,
            compute_kernel_config=self.compute_kernel_config,
            activation=ttnn.RoutedExpertActivation.Silu,
            packed_experts=epd,
        )  # [buffer_rows, H] TILE bf8
        ttnn.deallocate(dispatched)
        if cfg.sparse_fabric2d:
            # Never zeroes its output either; slots it does not write are skipped by post_combine_reduce, as below.
            combined = ops.combine_fabric2d(
                ttnn.unsqueeze(ttnn.unsqueeze(expert_out, 0), 0),
                metadata,
                expert_token_counts=counts,
                expert_region_offsets=region_offsets,
                expert_offsets=all_offsets,
                experts_per_chip=epd,
                num_experts_per_tok=k,
                seq_len_per_chip=n,
                cluster_axis=0,
                num_links=NUM_LINKS,
                fwd_reduction=COMBINE_FWD_REDUCTION,
                topology=TOPOLOGY,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                forwarding_buffer=buffers.combine_forwarding,
            )
        else:
            combined = ops.combine(
                ttnn.unsqueeze(ttnn.unsqueeze(expert_out, 0), 0),
                metadata,
                counts,
                region_offsets,
                dispatch_group_size=self.rows,
                experts_per_chip=epd,
                num_experts_per_tok=k,
                seq_len_per_chip=n,
                cluster_axis=0,
                num_links=NUM_LINKS,
                topology=TOPOLOGY,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                init_zeros=False,  # slots of other columns' experts are skipped by post_combine_reduce
            )
        ttnn.deallocate(expert_out)
        ttnn.deallocate(all_offsets)
        ttnn.deallocate(metadata)
        ttnn.deallocate(counts)
        ttnn.deallocate(region_offsets)

        partial = ops.post_combine_reduce(
            combined,  # [1, 1, N, k, H] ROW_MAJOR
            w_rm,
            idx_rm,
            self.dispatch_table,
            expert_dim=3,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            batch_reader=cfg.batch_post_combine,
        )  # [1, 1, N, H] TILE
        ttnn.deallocate(combined)
        ttnn.deallocate(w_rm)
        ttnn.deallocate(idx_rm)

        if padded_n != original_n:
            # Padding may alias caller-owned buffers. Do not force
            # deallocation while other references remain live.
            ttnn.deallocate(padded_x, force=False)
            ttnn.deallocate(padded_weights, force=False)

            result = ttnn.slice(
                partial,
                (0, 0, 0, 0),
                (1, 1, original_n, cfg.hidden),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(partial, force=False)
            return result

        return partial
