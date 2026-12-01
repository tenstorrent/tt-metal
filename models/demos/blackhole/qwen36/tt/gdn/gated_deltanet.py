# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.5-9B Gated DeltaNet layer — composes config/weights/state/prefill/decode.

Wraps the experimental ``gated_deltanet_forward_ttnn()`` and the on-device GDN prefill
kernel into a module that manages weight tensors, recurrent state, and conv state.
"""
import os

import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.gdn.config import GDNConfig
from models.demos.blackhole.qwen36.tt.gdn.decode import recurrent_forward
from models.demos.blackhole.qwen36.tt.gdn.weights import load_gdn_weights


def step_op_enabled(config):
    """QWEN35_P150_GDN_STEP_OP (default on): single-P150 2B / 4B decode through ttnn.experimental.kda.gdn_decode_step
    (conv + gating + recurrence + gated norm in one op). 0 keeps the multi-op decode."""
    return (
        config.split_conv_state
        and config.conv_kernel_size == 4
        and os.environ.get("QWEN35_P150_GDN_STEP_OP", "1") == "1"
        and hasattr(getattr(ttnn.experimental, "kda", None), "gdn_decode_step")
    )


class Qwen36GatedDeltaNet:
    """Gated DeltaNet (linear attention) layer for Qwen3.5-9B.

    Maintains fixed-size recurrent state [B, H, K, V] that replaces the KV cache.
    Also maintains conv states [B, kernel_size-1, D] for causal conv1d history.
    Supports two modes:
      - "recurrent": single-token decode (T=1), O(1) memory
      - "chunk": multi-token prefill (T>1), chunked parallel processing
    """

    def __init__(self, mesh_device, config: GDNConfig, state_dict, tensor_cache_path=None):
        self.device = mesh_device
        self.cfg = config

        # Mirror config-derived scalar dims so the forward bodies read them directly.
        self.num_heads = config.num_heads
        self.num_v_heads = config.num_v_heads
        self.head_k_dim = config.head_k_dim
        self.head_v_dim = config.head_v_dim
        self.conv_kernel_size = config.conv_kernel_size
        self.norm_eps = config.norm_eps
        self.long_prefill_chunk_size = config.long_prefill_chunk_size

        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        self.weights = load_gdn_weights(mesh_device, config, state_dict, tensor_cache_path)
        w = self.weights
        self.decode_program_configs = {
            name: pc
            for name, pc in (
                ("mega", tpc.matmul_1d_decode_progcfg_for(mesh_device, w.mega_fused_weight, config.decode_in_cores)),
                ("o", tpc.matmul_1d_decode_progcfg_for(mesh_device, w.o_proj_weight, config.decode_o_cores)),
            )
            if pc is not None
        }

        # Persistent B=1 state, updated in place so trace-baked addresses stay valid.
        # DRAM, not L1: any persistent L1 buffer clashes with a prefill program's circular buffers.
        def zeros(shape):
            return ttnn.zeros(
                shape,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        rec_shape = [1, self.num_v_heads, self.head_k_dim, self.head_v_dim]
        conv_shape = [1, self.conv_kernel_size - 1, config.q_dim + config.k_dim + config.v_dim]
        self.recurrent_state = zeros(rec_shape)
        self.fused_conv_state = zeros(conv_shape)
        self._zero_recurrent = zeros(rec_shape)
        self._zero_conv = zeros(conv_shape)
        # Decode reads/shifts these rows; prefill still writes fused_conv_state, then decode.py re-syncs them.
        row_shape = [1, 1, conv_shape[-1]]
        self.conv_state_rows = [zeros(row_shape) for _ in range(conv_shape[1])] if config.split_conv_state else None
        self._zero_conv_row = zeros(row_shape) if config.split_conv_state else None
        self.step = self._init_step_op(state_dict) if step_op_enabled(config) else None

    def _init_step_op(self, sd):
        """gdn_decode_step inputs: the [q|k|v|z|a|b] projection, packed conv taps, fp32 gates, and the fp32 state +
        packed conv history the op updates in place (decode only reads these; prefill writes the bf16 state and
        the RM conv history, which sync_step_state converts)."""
        from models.demos.blackhole.qwen36.tt.gdn.tp import pack_head_tiles

        Nk, Nv, Dk, Dv, K = self.num_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim, self.conv_kernel_size
        dev, dram = self.device, ttnn.DRAM_MEMORY_CONFIG

        def put(t, dtype, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=dram)

        proj = torch.cat(
            [sd["qkv_proj.weight"], sd["in_proj_z.weight"], sd["in_proj_a.weight"], sd["in_proj_b.weight"]], dim=0
        )
        proj_w = put(proj.T.contiguous(), ttnn.bfloat8_b)
        conv = torch.cat([sd["q_conv.weight"], sd["k_conv.weight"], sd["v_conv.weight"]], dim=0).float()
        taps = pack_head_tiles([conv[:, 0, j] for j in range(K)], Nv, Nk, Dk, Dv, both_parities=True)

        # RM history [K-1, C] viewed as [(K-1) * cpr, 32] (+ a zero row) -> packed tiles: tile (h, s) row 2c holds
        # chunk c of [q_hk | k_hk | v_h] of history row s - 1 (s = 1..K-1; slot 0 and the odd rows stay zero).
        rf, qn, vn = Nv // Nk, Dk // 32, Dv // 32
        cpr, kd32 = (2 * Nk * Dk + Nv * Dv) // 32, Nk * Dk // 32

        def rm_chunk(h, c):
            hk = h // rf
            if c < qn:
                return hk * qn + c
            if c < 2 * qn:
                return kd32 + hk * qn + (c - qn)
            return 2 * kd32 + h * vn + (c - 2 * qn)

        to_packed = torch.full((Nv, 4, 32), (K - 1) * cpr, dtype=torch.int32)
        for h in range(Nv):
            for sl in range(1, K):
                for c in range(2 * qn + vn):
                    to_packed[h, sl, 2 * c] = (sl - 1) * cpr + rm_chunk(h, c)

        return {
            "proj": proj_w,
            "proj_pc": tpc.matmul_1d_decode_progcfg_for(dev, proj_w, self.cfg.decode_in_cores),
            "qkvz_dim": 2 * Nk * Dk + 2 * Nv * Dv,
            "taps": put(taps, ttnn.bfloat16),
            "dt_bias": put(sd["dt_bias"].float().reshape(1, 1, -1), ttnn.float32),
            "neg_A": put(-torch.exp(sd["A_log"].float()).reshape(1, 1, -1), ttnn.float32),
            "norm_w": put(sd["norm.weight"].reshape(-1).to(torch.bfloat16), ttnn.bfloat16),
            "state": ttnn.zeros([1, Nv, Dk, Dv], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dram),
            "hist": ttnn.zeros([1, Nv, 4, 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dram),
            "to_packed": put(to_packed.reshape(1, -1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "zero_row": put(torch.zeros(1, 32, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            "cpr": cpr,
            "fp32_state": os.environ.get("QWEN36_GDN_STEP_FP32_STATE", "1") == "1",
        }

    def sync_step_state(self):
        """bf16 recurrent state + RM conv history (as prefill / a restore leaves them) -> the op's fp32 state and packed
        history. Device ops only, so a traced prefill captures it too."""
        s = self.step
        st = ttnn.typecast(self.recurrent_state, ttnn.float32)
        ttnn.copy(st, s["state"])
        ttnn.deallocate(st)
        rm = ttnn.to_layout(self.fused_conv_state, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rows = ttnn.reshape(rm, ((self.conv_kernel_size - 1) * s["cpr"], 32))
        rows = ttnn.concat([rows, s["zero_row"]], dim=0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(rm)
        packed = ttnn.embedding(s["to_packed"], rows, layout=ttnn.TILE_LAYOUT)
        ttnn.deallocate(rows)
        packed = ttnn.reshape(packed, (1, self.num_v_heads, 4, 32, 32))
        ttnn.copy(packed, s["hist"])
        ttnn.deallocate(packed)

    def _forward_step_op(self, x):
        """B=1 decode: [q|k|v|z|a|b] projection, then one gdn_decode_step (updates the fp32 state and packed history
        in place), then o_proj."""
        s, mc = self.step, ttnn.L1_MEMORY_CONFIG
        ckc = self.compute_kernel_config_decode
        x_il = ttnn.to_memory_config(x, mc) if x.is_sharded() else x
        proj = ttnn.linear(x_il, s["proj"], compute_kernel_config=ckc, program_config=s["proj_pc"], memory_config=mc)
        if x_il is not x:
            ttnn.deallocate(x_il)
        assert proj.shape[-2] == 1, f"single-device gdn_decode_step is B=1, got {proj.shape[-2]} rows"
        proj3 = ttnn.reshape(proj, (1, 1, proj.shape[-1]))
        o = ttnn.experimental.kda.gdn_decode_step(
            proj3,
            s["dt_bias"],
            s["neg_A"],
            s["state"],
            s["norm_w"],
            self.num_v_heads,
            self.num_heads,
            self.head_k_dim,
            self.head_v_dim,
            scale=self.head_k_dim**-0.5,
            memory_config=mc,
            output_dtype=ttnn.bfloat16,
            conv_hist=s["hist"],
            conv_taps=s["taps"],
            qkvz_dim=s["qkvz_dim"],
            fast_mode=True,
            fp32_state=s["fp32_state"],
        )
        ttnn.deallocate(proj)
        o = ttnn.reshape(o, [x.shape[i] for i in range(len(x.shape) - 1)] + [o.shape[-1]])
        out = ttnn.linear(
            o,
            self.weights.o_proj_weight,
            compute_kernel_config=ckc,
            program_config=self.decode_program_configs.get("o"),
            memory_config=mc,
        )
        ttnn.deallocate(o)
        return out

    def forward(self, x, mode="recurrent", chunk_size=None, valid_len=None):
        if mode == "recurrent" and self.step is not None:
            return self._forward_step_op(x)
        return recurrent_forward(self, x, mode=mode, chunk_size=chunk_size, valid_len=valid_len)

    def reset_state_inplace(self):
        """Zero the state in place for a new sequence."""
        ttnn.copy(self._zero_recurrent, self.recurrent_state)
        ttnn.copy(self._zero_conv, self.fused_conv_state)
        for row in self.conv_state_rows or ():
            ttnn.copy(self._zero_conv_row, row)
        if self.step is not None:
            self.sync_step_state()
