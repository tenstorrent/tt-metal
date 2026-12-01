# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner DiT modules (SandAI-org/MAGI-2-preview @ f68a0f9, `inference/model/magi2_refiner.py`): attention
(GQA 32:8, 3D block-window attention on `sparse_ring_sdpa`, output gate), dense swiglu7 MLP, one transformer layer.
The adapters are the preview's (`transformer_magi2.PreAdapter` / `PostAdapter` with width 4096).

Rows are the device rows of `ops_magi2.RefinerWindowLayout` (each 8x4x4 window in two 64-token blocks, the text tail in
its own blocks, zero padding rows), sharded over the sequence-parallel axis; every op except attention is per row, so
the whole layer runs in that order. Heads over the tensor-parallel axis: 8 q and 2 kv heads per device.

Precision follows the reference: attention input and output bf16, q / k norm and RoPE fp32, the MLP's output rounded
to bf16 then added in fp32; the residual is fp32 from layer 0's MLP on (bf16 + fp32 in torch).
"""

from __future__ import annotations

import ttnn

from ....layers.module import Module
from .layers_magi2 import (
    MagiLinear,
    MeshLayout,
    MultiModalityRMSNorm,
    PartialRope,
    deinterleave_perm,
    head_gate_expand,
    hifi4,
    merge_heads,
    sdpa_setup,
    split_heads,
    swiglu7,
    to_bf16,
    to_f32,
)
from .ops_magi2 import SPARSE_BLOCK, refiner_window_attention

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 4096, 128, 32, 8
INTERMEDIATE = int(HIDDEN * 4 * 2 / 3) // 4 * 4  # 10920
MM_LAYERS = (0, 1, 28, 29)


class RefinerAttention(Module):
    def __init__(self, layout: MeshLayout, *, num_modality: int, k_chunk: int, worker=None, heads_per_call: int = 4):
        """`heads_per_call`: q heads per sparse_ring_sdpa call (its routing must be uploaded for that many heads);
        stage 1b validated the op with 4."""
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.heads_per_call = heads_per_call
        self.hq, self.hkv = Q_HEADS // layout.tp, KV_HEADS // layout.tp
        dev = layout.mesh_device
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=dev)
        self.linear_qkv = MagiLinear(HIDDEN, (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM, layout=layout, mode="col",
                                     num_modality=num_modality,
                                     segments=[Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM])  # fmt: skip
        self.linear_g = MagiLinear(HIDDEN, Q_HEADS, layout=layout, mode="col", num_modality=num_modality)
        self.linear_proj = MagiLinear(Q_HEADS * HEAD_DIM, HIDDEN, layout=layout, mode="row", num_modality=num_modality)
        self.q_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        self.k_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        expand = head_gate_expand(self.linear_g.local_out, HEAD_DIM, layout)
        self.gate_expand = ttnn.slice(expand, [0, 0, 0, 0], [1, 1, self.linear_g.local_out, self.hq * HEAD_DIM])
        self.program_config, self.sdpa_compute, self.ccl_offset = sdpa_setup(
            dev, q_chunk=SPARSE_BLOCK, k_chunk=k_chunk, reserve="column", worker=worker
        )
        self.compute = hifi4(dev)

    def forward(self, x, rope: PartialRope, masks, routing: dict, logical_n: int) -> ttnn.Tensor:
        """x [1, 1, R, 4096] (fp32 or bf16 residual) -> [1, 1, R, 4096] bf16."""
        m = masks if self.num_modality > 1 else None
        x = to_bf16(self.pre_norm(x, m))
        g = self.linear_g(x, m)
        qkv = self.linear_qkv(x, m)
        r = qkv.shape[2]
        wq, wk = self.hq * HEAD_DIM, self.hkv * HEAD_DIM
        q = split_heads(ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, r, wq]), self.hq, HEAD_DIM)
        k = split_heads(ttnn.slice(qkv, [0, 0, 0, wq], [1, 1, r, wq + wk]), self.hkv, HEAD_DIM)
        v = split_heads(ttnn.slice(qkv, [0, 0, 0, wq + wk], [1, 1, r, wq + 2 * wk]), self.hkv, HEAD_DIM)
        q = to_bf16(rope(self.q_norm(q, m)))
        k = to_bf16(rope(self.k_norm(k, m)))
        hc, group = self.heads_per_call, self.hq // self.hkv
        outs = []
        for a in range(0, self.hq, hc):
            qa = ttnn.slice(q, [0, a, 0, 0], [1, a + hc, r, HEAD_DIM]) if hc < self.hq else q
            ka, va = (ttnn.slice(t, [0, a // group, 0, 0], [1, (a + hc) // group, r, HEAD_DIM]) if hc < self.hq else t
                      for t in (k, v))  # fmt: skip
            outs.append(refiner_window_attention(
                qa, ka, va, routing, ccl_manager=self.layout.ccl_manager, sp_axis=self.layout.sp_axis,
                logical_n=logical_n, program_config=self.program_config, compute_kernel_config=self.sdpa_compute,
                ccl_core_grid_offset=self.ccl_offset,
            ))  # fmt: skip
        out = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)
        gate = ttnn.matmul(g, self.gate_expand, dtype=ttnn.float32, compute_kernel_config=self.compute)
        out = to_bf16(ttnn.multiply(to_f32(merge_heads(out)), ttnn.sigmoid(gate)))
        return to_bf16(self.layout.all_reduce(self.linear_proj(out, m)))


class RefinerMLP(Module):
    """swiglu7 MLP, intermediate 10920 (2730 per device, zero-padded to 2752)."""

    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=layout.mesh_device)
        self.up_gate_proj = MagiLinear(HIDDEN, 2 * INTERMEDIATE, layout=layout, mode="col", num_modality=num_modality,
                                       segments=[INTERMEDIATE] * 2, out_perm=deinterleave_perm(2 * INTERMEDIATE))  # fmt: skip
        self.down_proj = MagiLinear(INTERMEDIATE, HIDDEN, layout=layout, mode="row", num_modality=num_modality)

    def forward(self, x, masks) -> ttnn.Tensor:
        """-> [1, 1, R, 4096] fp32 holding bf16 values (the reference's down_proj(..).to(float32))."""
        m = masks if self.num_modality > 1 else None
        x = to_bf16(self.pre_norm(x, m))
        h = self.up_gate_proj(x, m)
        half = h.shape[-1] // 2
        g = ttnn.slice(h, [0, 0, 0, 0], [1, 1, h.shape[2], half])
        u = ttnn.slice(h, [0, 0, 0, half], [1, 1, h.shape[2], 2 * half])
        h = to_bf16(swiglu7(to_bf16(g), to_bf16(u)))
        return to_f32(to_bf16(self.layout.all_reduce(self.down_proj(h, m))))


class RefinerLayer(Module):
    """`TransformerLayer` (no post norms): h += attention(h); h += mlp(h)."""

    def __init__(self, layout: MeshLayout, layer_idx: int, *, k_chunk: int, worker=None):
        super().__init__()
        nm = 3 if layer_idx in MM_LAYERS else 1
        self.attention = RefinerAttention(layout, num_modality=nm, k_chunk=k_chunk, worker=worker)
        self.mlp = RefinerMLP(layout, num_modality=nm)

    def forward(self, x, rope, masks, routing, logical_n) -> ttnn.Tensor:
        """x [1, 1, R, 4096] bf16 (layer 0 input) or fp32 -> fp32."""
        attn = self.attention(x, rope, masks, routing, logical_n)
        h = ttnn.add(to_f32(x), to_f32(attn))
        if x.dtype == ttnn.bfloat16:  # bf16 + bf16 stays bf16 in torch
            h = to_f32(to_bf16(h))
        return ttnn.add(h, self.mlp(h, masks))
