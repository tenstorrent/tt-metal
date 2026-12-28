# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Scalar-gated multi-update KDA with one query and several key/value updates per token."""

import math

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.tt.kda.config import (
    KDA_CHUNK_SIZE,
    kimi_k3_program_config,
    preparation_bytes,
    tuned_projection_matmul_configs,
)
from models.demos.deepseek_v3_d_p.tt.kda.kda import (
    _HistoryExchange,
    _largest_divisor_at_most,
    tp_gather_matmul_kwargs,
    tp_gather_projection,
)
from models.demos.deepseek_v3_d_p.tt.kda.recurrence import KDARecurrence
from models.demos.deepseek_v3_d_p.tt.kda.relay_chunk_scan import RawOutput
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaContractGeometry, KdaStates, device_scalar
from models.demos.deepseek_v3_d_p.tt.kda.state_contract import KDA_CONVOLUTION_PAGE_CHANNELS
from models.demos.deepseek_v3_d_p.tt.projections import hifi4_fp32_config, output_projection, tp_weight

PREPARATION_L1_MASK = 0x7F ^ (1 << 5)  # All terms except final_decay.
_TILE = ttnn.TILE_SIZE


def gate_and_norm(output, projected, gamma, *, eps, updates, gate_column_offset=0):
    """Use the last update, then SiLU gating and head-wise RMSNorm. Return token-major rows."""
    return ttnn.experimental.kda.sigmoid_gated_rms_norm(
        output,
        projected,
        gamma,
        num_heads=gamma.shape[0],
        epsilon=eps,
        compute_kernel_config=hifi4_fp32_config(output.device()),
        output_dtype=ttnn.bfloat16,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        gate_column_offset=gate_column_offset,
        silu_gate=True,
        gate_before_norm=True,
        input_row_stride=updates,
        input_row_offset=updates - 1,
    )


def _columns(x, first, width):
    return ttnn.slice(x, [0, 0, first], [1, x.shape[1], first + width])


def _owner_index(geo):
    """[SP, TP, lane] to global head. The sentinel selects the appended zero head."""
    indices = torch.full((geo.sequence_parallel_size, geo.tensor_parallel_size, geo.stored_heads), geo.num_heads)
    for h in range(geo.num_heads):
        indices[geo.head_owner(h)] = h
    return indices


def _channels(x, updates, width):
    # [SP, TP, head, step*width, ...] -> [TP, SP, step*head*width, ...].
    return x.unflatten(3, (updates, width)).transpose(2, 3).transpose(0, 1).flatten(2, 4)


def _group_heads(t, heads, indices):
    """Use the same padded SP / TP head order for the projection and convolution."""
    t = t.reshape(heads, -1, *t.shape[1:])
    return torch.cat([t, torch.zeros_like(t[:1])])[indices]


def _gate_groups(geo, columns):
    """Use vacant Q and K head lanes for the scalar and output gates when they fit.

    SP owners with fewer live heads come last. The last lane in each of their K
    groups has zero convolution taps and no exported history. The final Q lane
    can hold the decay and beta tiles. Otherwise append all auxiliary columns as usual.
    """
    group = geo.stored_heads * geo.head_dim
    heads = geo.stored_heads * geo.sequence_parallel_size
    steps = geo.updates_per_token
    groups, extra = divmod(heads * geo.value_dim, geo.head_dim)
    if extra or columns % group or (steps + 1) * _TILE > geo.head_dim or groups > (heads - geo.local_heads) * steps:
        return None
    end = (1 + steps) * geo.sequence_parallel_size
    return slice(end - groups, end)


def multi_update_bounds(mesh, slot, start, end, updates, metadata=None):
    """Share one set of device scalars across all recurrent layers of a chunk."""
    if metadata is None:
        return tuple(device_scalar(mesh, n) for n in (slot, start, end, start * updates, end * updates))
    # Replay rewrites these scalars in place. Keep the convolution in token
    # units and expand only the scan bounds, without a host read.
    slot, start, end = metadata
    return slot, start, end, ttnn.multiply(start, updates), ttnn.multiply(end, updates)


class TtMultiUpdateKDA:
    """TP-fused projection, causal convolution and the shared KDA recurrence and relay."""

    def __init__(
        self, mesh, w, geo: KdaContractGeometry, *, chunk_size, max_seq_len, eps, decay_lower_bound, cache_prefix=None
    ):
        self.mesh, self.eps = mesh, eps
        self.rows, self.depth = chunk_size, max_seq_len
        self.decay_lower_bound = decay_lower_bound
        sp, tp = geo.sequence_parallel_size, geo.tensor_parallel_size
        heads = sp * geo.stored_heads
        if tuple(mesh.shape) != (sp, tp) or geo.sequence_parallel_axis != 0 or chunk_size % (sp * KDA_CHUNK_SIZE):
            raise ValueError("Expected SP rows and TP columns with whole KDA chunks")
        if geo.updates_per_token < 2 or heads > _TILE or geo.value_dim > geo.head_dim:
            raise ValueError("Multi-update KDA needs one scalar tile across the padded heads and V <= K")
        self.local_rows = chunk_size // sp
        self.updates = updates = geo.updates_per_token
        hidden = w["attention.wq.weight"].shape[1]
        self.local_hidden = hidden // tp
        key, value = geo.head_dim, geo.value_dim
        widths = (key, updates * key, updates * value)
        self.conv_widths = tuple(n * heads for n in widths)
        self.gate_width = heads * value
        grid = mesh.compute_with_storage_grid_size()
        compute_grid = ttnn.CoreCoord(min(11, grid.x), grid.y)
        multiple = compute_grid.x * 3 * _TILE
        width = sum(self.conv_widths)
        self.gate_groups = _gate_groups(geo, math.ceil(width / multiple) * multiple)
        self.group_width, self.key_dim = geo.stored_heads * key, key
        if self.gate_groups is None:
            self.decay_offset = width + self.gate_width
            width = self.decay_offset + (1 + updates) * _TILE
        else:
            self.decay_offset = self.conv_widths[0] - key
        self.beta_offset = self.decay_offset + _TILE
        projected = math.ceil(width / multiple) * multiple
        indices = _owner_index(geo)
        self.conv_program = ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=KDA_CONVOLUTION_PAGE_CHANNELS)

        def put(name, x, dim=0, dtype=ttnn.bfloat16, preprocess=None):
            return tp_weight(
                mesh,
                x.contiguous() if preprocess is None else x,
                dim,
                dtype=dtype,
                preprocess=preprocess,
                cache_file=f"{cache_prefix}.{name}" if cache_prefix else None,
            )

        def group(t):
            return _group_heads(t, geo.num_heads, indices)

        def per_head(name):
            return group(w["attention." + name])

        def qkv(q, k, v):
            return torch.cat(
                [
                    _channels(t, n, width).flatten(1, 2)
                    for t, n, width in ((q, 1, key), (k, updates, key), (v, updates, value))
                ],
                1,
            )

        def scalars(x):
            # One aligned tile for decay, then one tile per update for beta.
            return torch.nn.functional.pad(x.permute(1, 3, 0, 2, 4).flatten(2, 3), (0, 0, 0, _TILE - heads)).flatten(
                1, 2
            )

        def project(q):
            activations = qkv(group(q), per_head("wk.weight"), per_head("wv.weight"))
            gate = _channels(per_head("wo_gate.weight"), 1, value).flatten(1, 2)
            decay, beta = scalars(per_head("w_decay.weight")), scalars(per_head("w_beta.weight"))
            if self.gate_groups is None:
                packed = torch.cat([activations, gate, decay, beta], 1)
            else:
                packed = activations
                packed[:, self.decay_offset : self.beta_offset] = decay
                packed[:, self.beta_offset : self.beta_offset + updates * _TILE] = beta
                qk = packed[:, : sum(self.conv_widths[:2])].view(tp, -1, geo.stored_heads, key, hidden)
                qk[:, self.gate_groups, -1] = gate.reshape(tp, -1, key, hidden)
            padded = torch.nn.functional.pad(packed, (0, 0, 0, projected - width))
            return padded.reshape(-1, hidden).T.contiguous()

        name = "input_padded" if self.gate_groups is None else "input_inactive_heads"
        self.main = put(name, w["attention.wq.weight"], 1, ttnn.bfloat8_b, project)
        self.out = put(
            "out",
            w["attention.wo.weight"],
            2,
            ttnn.bfloat8_b,
            lambda t: _channels(group(t.T), 1, value).reshape(-1, hidden)[None, None].contiguous(),
        )
        conv = qkv(*[group(t) for t in w["conv_w"].split([geo.num_heads * n for n in widths])])
        self.taps = [
            ttnn.reshape(put(f"conv_{i}", t[:, None, :]), (1, 1, sum(self.conv_widths)))
            for i, t in enumerate(conv.unbind(-1))
        ]
        self.gamma = ttnn.reshape(put("gamma", per_head("o_norm.weight").transpose(0, 1)), (heads, 1, value))

        def vector(name, v):
            padded = torch.nn.functional.pad(v.transpose(0, 1).reshape(tp, 1, heads), (0, _TILE - heads))
            return ttnn.reshape(put(name, padded, dtype=ttnn.float32), (1, 1, _TILE))

        self.scale = vector("scale", -torch.exp(per_head("decay.A_log").float()))
        self.bias = vector("bias", per_head("decay.dt_bias").float())
        cfg = kimi_k3_program_config(active_seq_len_local=self.local_rows, tp_ccl_topology=ttnn.Topology.Ring)
        self.main_cfg = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=cfg.input_projection_math_fidelity,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
            math_approx_mode=False,
        )
        self.out_fidelity = cfg.output_projection_math_fidelity
        self.out = ttnn.reshape(self.out, (self.out.shape[2], self.out.shape[3]))
        # The gate and four scalar tiles are part of the same TP gather and matmul.
        program, _ = tuned_projection_matmul_configs(
            compute_grid,
            self.local_rows,
            self.main.shape[-1],
            self.out.shape[0],
            self.out.shape[1],
            weight_dtype=self.main.dtype,
        )
        if program is None:
            raise ValueError("Multi-update projections need whole blocks on the KDA matmul grid")
        self._tp_gather_kwargs = tp_gather_matmul_kwargs(
            mesh,
            self.local_rows,
            self.main.shape[0],
            program,
            program.compute_with_storage_grid_size,
            ttnn.Topology.Ring,
            1,
            2,
            k_block=_largest_divisor_at_most(self.local_hidden // _TILE, compute_grid.x),
        )
        self.conv_cfg = hifi4_fp32_config(mesh)
        self.exchange = _HistoryExchange.shared(mesh, sum(self.conv_widths))
        # The recurrence pads V to K for square transitions. Spill final_decay and
        # reserve only the L1 bytes the input projection will not release.
        on_chip = preparation_bytes(
            heads, updates * self.local_rows // KDA_CHUNK_SIZE, key, key, output_mask=PREPARATION_L1_MASK
        )
        keep_terms = (grid.x, grid.y) == (12, 10) and on_chip <= grid.x * grid.y * 336 * 1024
        self.reserve_tiles = max(0, on_chip // (2 * _TILE * _TILE) - self.local_rows * projected // (_TILE * _TILE))
        self.scan = KDARecurrence(
            mesh,
            cfg.recurrence,
            sequence_parallel_axis=0,
            sequence_sharded=True,
            local_rows=updates * self.local_rows,
            heads=heads,
            key_dim=key,
            value_dim=value,
            preparation_l1_mask=PREPARATION_L1_MASK if keep_terms else 0,
            updates_per_token=updates,
            heads_per_group=geo.stored_heads,
            # One entry and final state per core leaves room for a packed residual during preparation.
            heads_per_relay_core=1 if keep_terms else 2,
        )
        self.raw = RawOutput(heads, value, ttnn.L1_MEMORY_CONFIG)

    def _extract_gate(self, main):
        if self.gate_groups is None:
            return ttnn.slice(
                main,
                [0, 0, sum(self.conv_widths)],
                [1, self.local_rows, self.decay_offset],
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        # View each tile row as groups of heads without moving its tiles.
        # Slicing the last lane across consecutive groups restores gate order.
        rows = self.local_rows // _TILE
        groups, width = self.gate_groups, self.group_width
        by_group = ttnn.experimental.view(main, [rows, main.shape[-1] // width, _TILE, width])
        tiles = ttnn.slice(
            by_group,
            [0, groups.start, 0, width - self.key_dim],
            [rows, groups.stop, _TILE, width],
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        return ttnn.experimental.view(tiles, [1, self.local_rows, self.gate_width])

    def prepare(self, q, k, v, projected):
        dt = ttnn.add(ttnn.typecast(_columns(projected, self.decay_offset, _TILE), ttnn.float32), self.bias)
        decay = ttnn.clamp(ttnn.multiply(self.scale, ttnn.softplus(dt)), min=self.decay_lower_bound)
        # Direct prep reads one gate tile per head. Keep the small
        # decay tensor in L1 to avoid rereading the DRAM tile for each head.
        decay = ttnn.typecast(decay, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        beta = _columns(projected, self.beta_offset, self.updates * _TILE)
        # Shared KDA uses the scaled device bounds to mask the actual tail on each rank.
        return dict(q=q, k=k, v=v, gate=decay, beta=beta)

    def forward_slot(self, x, state: KdaStates, *, layer, slot, start, length=None, bounds=None, state_only=False):
        """Advance the valid prefix of one physical chunk. A fresh slot ignores all prior contents."""
        length = self.rows if length is None else length
        if start < 0 or start % CHUNK_START_ALIGN or not 0 < length <= self.rows or start + length > self.depth:
            raise ValueError("Invalid multi-update KDA prefix or live length")
        if bounds is None:
            bounds = multi_update_bounds(self.mesh, slot, start, start + length, self.updates)
        index, conv_start, conv_end, scan_start, scan_end = bounds
        entry = state.entry(index, layer)
        # Reserve before the history exchange barrier. A peer may enter the relay before this rank.
        self.scan.reserve_affine_relay()
        main = tp_gather_projection(
            ttnn.reshape(x, (1, self.local_rows, self.local_hidden)), self.main, self.main_cfg, self._tp_gather_kwargs
        )
        reservation = None
        if self.scan.preparation_l1_mask and self.reserve_tiles:
            reservation = ttnn.empty(
                (1, 1, _TILE, _TILE * self.reserve_tiles),
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        q, k, v, _ = ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry(
            main,
            entry.convolution.slab,
            *self.taps,
            *self.conv_widths,
            actual_start=conv_start,
            actual_end=conv_end,
            exchange_buffer=self.exchange.buffer,
            exchange_semaphores=self.exchange.semaphores,
            **entry.convolution.op_kwargs(),
            page_channels=KDA_CONVOLUTION_PAGE_CHANNELS,
            sequence_parallel_axis=0,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=self.conv_cfg,
            program_config=self.conv_program,
        )
        inputs = self.prepare(q, k, v, main)
        extract = reservation is not None or self.gate_groups is not None
        if not state_only:
            gate = self._extract_gate(main) if extract else main
        if extract:
            ttnn.deallocate(main)
        if reservation is not None:
            ttnn.deallocate(reservation)
        result = self.scan(
            **inputs,
            actual_start=scan_start,
            actual_end=scan_end,
            initial_state=entry.recurrent,
            beta_logits_column_offset=0,
            output_norm=self.raw,
            release_inputs=True,
            release_beta=True,
        )
        if state_only:
            # Keep the K3.1 recurrence and distributed relay unchanged. No
            # output rows are consumed after the final serving state write.
            return None
        y = gate_and_norm(
            result.output,
            gate,
            self.gamma,
            eps=self.eps,
            updates=self.updates,
            gate_column_offset=0 if extract else sum(self.conv_widths),
        )
        return output_projection(ttnn.reshape(y, (1, 1, self.local_rows, self.gate_width)), self.out, self.out_fidelity)
