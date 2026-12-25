# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sequence-parallel Flash GDP sharing Kimi's history exchange and recurrent relay."""

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.tt.kda.config import kimi_k3_program_config, tuned_projection_matmul_configs
from models.demos.deepseek_v3_d_p.tt.kda.kda import _HistoryExchange
from models.demos.deepseek_v3_d_p.tt.kda.recurrence import KDARecurrence
from models.demos.deepseek_v3_d_p.tt.kda.relay_chunk_scan import RawOutput, SlabEntry
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import device_scalar

from .gdp import STEPS, gate_and_norm
from .norm import compute_config
from .projections import GatheredProjection640, output_projection
from .scan_pack import ScanPacker
from .stage import CHUNK, DEPTH

_Q, _K, _V = 1536, 4608, 2304  # 12 padded heads, one Q and three K/V updates.
_CONV_WIDTH = _Q + _K + _V
_GATE_OFFSET = 10 * (128 + 3 * 128 + 3 * 64)
_DECAY_OFFSET = _GATE_OFFSET + 12 * 64
_BETA_OFFSET = _DECAY_OFFSET + 32
_ZERO_OFFSET = _BETA_OFFSET + 3 * 32
# 24 output tiles per core on the shared projection's 11-column compute grid.
_PROJECTED_WIDTH = 11 * 24 * 32
PREPARATION_L1_MASK = 0x7F ^ (1 << 5)  # All terms except final_decay.


def _columns(x, first, width):
    return ttnn.slice(x, [0, 0, first], [1, x.shape[1], first + width])


def _owner_index(layout):
    # Physical order [SP,TP,lane]. Sentinel 40 maps to a zero head.
    indices = torch.full((4, 4, 3), 40)
    for h in range(40):
        indices[layout.head_owner(h)] = h
    return indices


def _group(t, indices):
    t = t.reshape(40, -1, *t.shape[1:])
    return torch.cat([t, torch.zeros_like(t[:1])])[indices]


def _channels(x, updates, width):
    # [SP, TP, head, step*width, ...] -> [TP, SP, step*head*width, ...].
    return x.reshape(4, 4, 3, updates, width, *x.shape[4:]).transpose(2, 3).transpose(0, 1).flatten(2, 4)


def _projection_tiles(indices):
    """Pack the ten live Q/K/V heads. Convolution and history retain the 3-lane SP order."""
    live = indices[:, 0, :] != 40
    valid = torch.cat(
        [
            live[:, None, :].expand(-1, updates, -1).flatten().repeat_interleave(width // 32)
            for updates, width in ((1, 128), (3, 128), (3, 64))
        ]
    )
    if int(valid.sum()) * 32 != _GATE_OFFSET or not torch.equal(indices != 40, live[:, None, :].expand_as(indices)):
        raise ValueError("The projected head order must agree across TP columns")
    # Refer to the zero-filled end of the projection for the two absent
    # lanes. This preserves the history exchange and the live slot layout.
    tiles = torch.where(valid, valid.cumsum(0) - 1, _ZERO_OFFSET // 32 + torch.arange(len(valid)) % 4)
    return valid.repeat_interleave(32), tiles.tolist()


class FlashGDP:
    """One rotated or aligned chunk. Consume one TP slice per rank and gather inside the projection."""

    def __init__(self, mesh, w, layout, *, eps=1e-5, placement="standard", direct_prep=False, compact_state=False):
        self.mesh = mesh
        self.eps = eps
        self.rows = layout.blk * 4
        if tuple(mesh.shape) != (4, 4) or self.rows != CHUNK:
            raise ValueError("Flash GDP expects one 4x4 stage and a 2560-token chunk")
        indices = _owner_index(layout)

        def put(x, dims, dtype=ttnn.bfloat16):
            return ttnn.from_torch(
                x.contiguous(),
                device=mesh,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=dims),
            )

        def per_head(key):
            return _group(w["attention." + key], indices)

        def projection(x):
            return put(x.reshape(-1, 5632).T[None, None], (None, 3), ttnn.bfloat8_b)

        def qkv(q, k, v):
            # Slab pages are contiguous per SP owner within Q, K and V independently.
            return torch.cat(
                [
                    _channels(q, 1, 128).flatten(1, 2),
                    _channels(k, 3, 128).flatten(1, 2),
                    _channels(v, 3, 64).flatten(1, 2),
                ],
                1,
            )

        gate = _channels(per_head("wo_gate.weight"), 1, 64).flatten(1, 2)
        activations = qkv(*[per_head(n + ".weight") for n in ("wq", "wk", "wv")])

        def scalars(x):
            # One aligned tile for decay, then three update-major tiles for beta.
            return torch.nn.functional.pad(x.permute(1, 3, 0, 2, 4).flatten(2, 3), (0, 0, 0, 20)).flatten(1, 2)

        keep, columns = _projection_tiles(indices)
        self.conv_program = ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=64, input_tile_indices=columns)
        project_rows = torch.cat(
            [activations[:, keep], gate, scalars(per_head("w_decay.weight")), scalars(per_head("w_beta.weight"))], 1
        )
        self.main = projection(torch.nn.functional.pad(project_rows, (0, 0, 0, _PROJECTED_WIDTH - _ZERO_OFFSET)))
        self.out = put(
            _channels(_group(w["attention.wo.weight"].T, indices), 1, 64).reshape(-1, 5632)[None, None],
            (None, 2),
            ttnn.bfloat8_b,
        )
        conv = qkv(*[_group(t, indices) for t in w["conv_w"].split([5120, 15360, 7680])])
        self.taps = [ttnn.reshape(put(t[:, None, :], (None, 0)), (1, 1, _CONV_WIDTH)) for t in conv.unbind(-1)]
        self.gamma = ttnn.reshape(put(per_head("o_norm.weight").transpose(0, 1), (None, 0)), (12, 1, 64))

        def vector(v):
            return ttnn.reshape(
                put(torch.nn.functional.pad(v.transpose(0, 1).reshape(4, 1, 12), (0, 20)), (None, 0), ttnn.float32),
                (1, 1, 32),
            )

        self.scale = vector(-torch.exp(per_head("decay.A_log").float()))
        self.bias = vector(per_head("decay.dt_bias").float())
        # Index of the transient one-entry slabs. The live slot is selected by GdpSlabs.
        self.origin = device_scalar(mesh, 0)
        cfg = kimi_k3_program_config(active_seq_len_local=640, tp_ccl_topology=ttnn.Topology.Ring)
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
        self.main_program, _ = tuned_projection_matmul_configs(
            ttnn.CoreCoord(11, 10),
            640,
            self.main.shape[-1],
            self.out.shape[0],
            self.out.shape[1],
            weight_dtype=self.main.dtype,
        )
        self.project = GatheredProjection640(mesh, self.main, self.main_program, self.main_cfg, dtype=ttnn.bfloat16)
        self.conv_cfg = compute_config(mesh)
        self.pack = None if direct_prep else ScanPacker(mesh, 640)
        self.exchange = _HistoryExchange.shared(mesh, _CONV_WIDTH)
        # On 12x10 Blackhole keep six terms in L1. The FP32 V and K terms take
        # 96 KiB each, the BF16 K and Q terms 48 each and intra and T_inv 24
        # each. Spilling final_decay leaves room for the scan's circular buffers.
        grid = mesh.compute_with_storage_grid_size()
        keep_terms = (grid.x, grid.y) == (12, 10)
        if placement not in ("standard", "single", "resident") or (placement != "standard" and not keep_terms):
            raise ValueError("The single-head and resident GDP placements require a 12x10 worker grid")
        # With one head per relay core, the two FP32 landing slots take 128 KiB
        # per core instead of 256. Keep the same six correction cores per head.
        # The last preparation result (final_decay) needs another 48 KiB.
        self.placement = placement
        self.compact_state = compact_state
        mask = 0x7F if placement == "resident" else PREPARATION_L1_MASK
        self.scan = KDARecurrence(
            mesh,
            cfg.recurrence,
            sequence_parallel_axis=0,
            sequence_sharded=True,
            local_rows=STEPS * 640,
            heads=12,
            key_dim=128,
            value_dim=128,
            preparation_l1_mask=mask if keep_terms else 0,
            compact_gdp=direct_prep,
            heads_per_relay_core=2 if placement == "standard" else 1,
        )
        self.raw = RawOutput(12, 64, ttnn.L1_MEMORY_CONFIG)

    def prepare(self, q, k, v, projected):
        dt = ttnn.add(ttnn.typecast(_columns(projected, _DECAY_OFFSET, 32), ttnn.float32), self.bias)
        decay = ttnn.clamp(ttnn.multiply(self.scale, ttnn.softplus(dt)), min=-20.0)
        # Direct prep reads one gate tile per head. Keep the small
        # decay tensor in L1 to avoid reading the DRAM tile twelve times.
        decay = ttnn.typecast(
            decay,
            ttnn.bfloat16,
            memory_config=ttnn.L1_MEMORY_CONFIG if self.scan.compact_gdp else ttnn.DRAM_MEMORY_CONFIG,
        )
        beta = _columns(projected, _BETA_OFFSET, 96)
        # Shared KDA uses the scaled device bounds to mask the actual tail on each rank.
        if self.scan.compact_gdp:
            return dict(q=q, k=k, v=v, gate=decay, beta=beta)
        return self.pack(q, k, v, decay, beta, 640)

    def forward_slot(self, x, state, *, layer, slot, start, length=None, record=None, state_only=False):
        """Advance the valid prefix of one physical chunk. A fresh slot ignores all prior contents."""
        length = self.rows if length is None else length
        if start < 0 or start % CHUNK_START_ALIGN or not 0 < length <= self.rows or start + length > DEPTH:
            raise ValueError("Invalid Flash GDP prefix or live length")
        history, carry, conv_start, conv_end, scan_start, scan_end = state.gdp.read_for_relay(
            layer, slot, start, start + length, record
        )
        # Each column of E @ carry is independent. A raw relay may send
        # just the 64 live columns while still reducing over all 128 K rows.
        initial = carry if self.compact_state else ttnn.pad(carry, [(0, 0), (0, 0), (0, 0), (0, 64)], 0.0)
        # Reserve before the history exchange barrier. A peer may enter the relay before this rank.
        self.scan.reserve_affine_relay()
        main = self.project(x)
        reservation = None
        if self.scan.preparation_l1_mask:
            # Leave one contiguous region for the KDA results. The projection
            # frees 88 KiB/core. The convolution also frees 88 unless KDA
            # consumes it directly, in which case it stays live through prep.
            terms_kib = 384 if self.scan.preparation_l1_mask == 0x7F else 336
            tiles = (terms_kib - (88 if self.scan.compact_gdp else 176)) * 120 // 2
            reservation = ttnn.empty(
                (1, 1, 32, 32 * tiles),
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        q, k, v, taps = ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry(
            main,
            history,
            *self.taps,
            _Q,
            _K,
            _V,
            actual_start=conv_start,
            actual_end=conv_end,
            exchange_buffer=self.exchange.buffer,
            exchange_semaphores=self.exchange.semaphores,
            slab_index=self.origin,
            page_channels=64,
            sequence_parallel_axis=0,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=self.conv_cfg,
            program_config=self.conv_program,
        )
        inputs = self.prepare(q, k, v, main)
        if not self.scan.compact_gdp:
            for temp in (q, k, v):
                ttnn.deallocate(temp)
        if reservation is not None:
            if not state_only:
                gate = ttnn.slice(
                    main, [0, 0, _GATE_OFFSET], [1, 640, _GATE_OFFSET + 768], memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
            ttnn.deallocate(main)
            ttnn.deallocate(reservation)
        else:
            gate = main
        result = self.scan(
            **inputs,
            actual_start=scan_start,
            actual_end=scan_end,
            initial_state=SlabEntry(initial, self.origin),
            beta_logits_column_offset=0,
            output_norm=self.raw,
            release_inputs=True,
            release_beta=True,
        )
        carry = result.final_state
        if not self.compact_state:
            carry = ttnn.slice(carry, [0, 0, 0, 0], [1, 3, 128, 64])
        state.gdp.publish_taps(layer, slot, carry, taps, record)
        if state_only:
            # Keep the K3.1 recurrence and distributed relay unchanged. No
            # output rows are consumed after the final serving state write.
            return None
        y = gate_and_norm(
            result.output,
            gate,
            self.gamma,
            eps=self.eps,
            gate_column_offset=0 if reservation is not None else _GATE_OFFSET,
        )
        return output_projection(ttnn.reshape(y, (1, 1, 640, 768)), self.out, self.out_fidelity)
