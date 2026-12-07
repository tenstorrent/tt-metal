# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview DiT multi-head MoE layer (SandAI-org/MAGI-2-preview @ f68a0f9, `MultiHeadMoELayer` and
`CoreMultiHeadMoE` of `inference/model/magi2_preview.py`).

12 heads x 256 experts (256 -> 1280 -> 256, swiglu7), sigmoid router with expert bias, top-6, L1-normalised, x4.9,
beside a shared expert and a per-modality shared expert (1280 each). Mesh: heads over TP (3 per device), each head's
experts over SP (32 per device, plus a copy of the previous SP device's 32 for balancing, see ring2.py). Per call
every device:
  1. routes its own rows: router scores on the matrix unit at fp32 accuracy (router_kernel.router_scores), top-6, and
     the normalised weights packed with the expert ids (a36_kernels.route_weights);
  2. all-gathers its head group's x rows and packed routing over SP;
  3. builds the routing index of the experts that run on it this call (ring2.routing_index);
  4. runs those experts on their rows (ttnn.experimental.deepseek_prefill.per_core_routed_expert_moe);
  5. sums each (head, row)'s expert outputs times its routing weights (ring2.combine) and reduce-scatters over SP.
The layer output is one matmul over [MoE heads | shared hidden | modality-masked hidden] (K-concatenated) and the
stacked merge / shared fc2 / modality fc2 weights, summed over TP.
"""

from __future__ import annotations

import torch

import ttnn

from ....layers.module import Module, Parameter
from . import ring2
from .a36_kernels import route_weights
from .eltwise_kernel import moe_kcat
from .layers_magi2 import (
    MagiLinear,
    MeshLayout,
    MultiModalityRMSNorm,
    all_gather,
    deinterleave_perm,
    reduce_scatter,
    swiglu7_halves,
    to_bf16,
)
from .router_kernel import gate_pieces, router_scores

HIDDEN = 3072
EXPERT_BLOCK = 128  # hidden columns per gate / up weight block of the expert op (contiguous per expert)


def _compute_config(device, fidelity) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


class CoreMultiHeadMoE(Module):
    """The routed experts of one MoE layer: 12 heads x 256 experts. Weights load as the reference's (router gate,
    expert bias, W_gate / W_up / W_down); the expert op's layout (own and previous SP group per head, gate / up
    blocked) and the router's gate pieces are derived on device by `prepare`."""

    def __init__(self, layout: MeshLayout, *, num_heads: int = 12, num_experts: int = 256, d: int = 256,
                 inter: int = 1280, top_k: int = 6, route_scale: float = 4.9):  # fmt: skip
        super().__init__()
        self.layout = layout
        self.num_heads, self.num_experts, self.d, self.inter = num_heads, num_experts, d, inter
        self.top_k, self.route_scale = top_k, route_scale
        assert num_heads % layout.tp == 0 and num_experts == ring2.SLOTS // 2 * layout.sp, (num_heads, num_experts)
        assert inter % EXPERT_BLOCK == 0
        self.local_heads, self.local_experts = num_heads // layout.tp, num_experts // layout.sp
        dev, ta, sa = layout.mesh_device, layout.tp_axis, layout.sp_axis
        # gate [H, d, E] per head group; expert weights row-major [H, E * d, I] (gate, up, and down transposed),
        # experts over SP
        self.gate = Parameter(total_shape=[num_heads, d, num_experts], mesh_axes=[ta, None, None], device=dev,
                              dtype=ttnn.float32)  # fmt: skip
        self.expert_bias = Parameter(total_shape=[num_heads, 1, num_experts], mesh_axes=[ta, None, None],
                                     device=dev, dtype=ttnn.float32)  # fmt: skip
        rm = dict(mesh_axes=[ta, sa, None], device=dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.w_gate = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        self.w_up = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        self.w_down_t = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        self.expert_compute = _compute_config(dev, ttnn.MathFidelity.HiFi2)
        self.expert_dtype = ttnn.bfloat16
        self._experts: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor] | None = None
        self._gate_pieces: ttnn.Tensor | None = None
        self._dev_info: ttnn.Tensor | None = None
        self._expert_ids: ttnn.Tensor | None = None
        self.last_indices: ttnn.Tensor | None = None  # the last call's top-k expert ids [1, hl, R, k] (tests)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        h, e, d, i = self.num_heads, self.num_experts, self.d, self.inter
        if "gate" in state:
            state["gate"] = state["gate"].float().view(h, e, d).transpose(1, 2).contiguous()
        if "router.expert_bias" in state:
            state["expert_bias"] = state.pop("router.expert_bias").float().view(h, 1, e)
        state.pop("router.expert_bias_ema", None)
        for name, key in (("W_gate", "w_gate"), ("W_up", "w_up")):
            if name in state:  # [H*E, d, I] -> [H, E*d, I]
                state[key] = state.pop(name).reshape(h, e * d, i)
        if "W_down" in state:  # [H*E, I, d] -> [H, E*d, I] (transposed)
            state["w_down_t"] = state.pop("W_down").view(h, e, i, d).transpose(2, 3).reshape(h, e * d, i)

    @property
    def prepared(self) -> bool:
        """Every derived tensor exists: a forward then makes no host transfer or new persistent tensor (traceable)."""
        return self._experts is not None and self._gate_pieces is not None

    def prepare(self) -> None:
        """Derives the expert op's weights, the router's gate pieces and the ring tables from the loaded weights
        (once; the first forward does it otherwise)."""
        if self._experts is None:
            self._experts = self._expert_weights()
        if self._gate_pieces is None:
            self._gate_pieces = gate_pieces(self.gate.data)
        if self._dev_info is None:
            g2 = self.local_heads * ring2.SLOTS
            self._dev_info = ring2.device_info(self.layout)
            self._expert_ids = self.layout.replicated(torch.arange(g2, dtype=torch.int32).view(1, g2),
                                                      dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip

    def _expert_weights(self) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Per head this device's 32 experts then the previous SP device's 32 (local expert h * 64 + j): gate / up
        blocked [hl * 64, I / B, d, B], down [hl * 64, I, d], TILE in `expert_dtype` (exact copies of the weights)."""
        hl, ec, d, inter = self.local_heads, self.local_experts, self.d, self.inter
        g2 = hl * ring2.SLOTS
        out = []
        for k, w in enumerate((self.w_gate, self.w_up, self.w_down_t)):
            prev = ring2.prev_group_weights(self.layout, w.data, hl, ec, d)
            both = ttnn.concat([ttnn.reshape(w.data, [hl, ec * d, inter]), prev], dim=1)  # [hl, 64 d, I] row-major
            ttnn.deallocate(prev)
            if k < 2:
                blocked = ttnn.permute(ttnn.reshape(both, [g2, d, inter // EXPERT_BLOCK, EXPERT_BLOCK]), (0, 2, 1, 3))
                t = ttnn.to_layout(blocked, ttnn.TILE_LAYOUT)
                ttnn.deallocate(blocked)
            else:  # w_down_t holds down transposed: [g2, d, I] -> [g2, I, d]
                dt = ttnn.to_layout(ttnn.reshape(both, [g2, d, inter]), ttnn.TILE_LAYOUT)
                t = ttnn.transpose(dt, -2, -1)
                ttnn.deallocate(dt)
            ttnn.deallocate(both)
            if self.expert_dtype != ttnn.bfloat16:
                t8 = ttnn.typecast(t, self.expert_dtype)
                ttnn.deallocate(t)
                t = t8
            out.append(t)
        return tuple(out)

    def set_low_precision(self) -> None:
        """The low-precision configuration: routed experts at LoFi with bfloat8_b weights (fp32 accumulation kept)."""
        self.expert_compute = _compute_config(self.layout.mesh_device, ttnn.MathFidelity.LoFi)
        if self.expert_dtype == ttnn.bfloat8_b:
            return
        self.expert_dtype = ttnn.bfloat8_b
        if self._experts is not None:
            old, self._experts = self._experts, tuple(ttnn.typecast(t, ttnn.bfloat8_b) for t in self._experts)
            for t in old:
                ttnn.deallocate(t)

    def deallocate_weights(self) -> None:
        for t in (*(self._experts or ()), self._gate_pieces):
            if t is not None:
                ttnn.deallocate(t)
        self._experts = self._gate_pieces = None
        super().deallocate_weights()

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, 1, R, hl * d] bf16 (this device's head group of the split linear's output) -> [1, hl, R, d] bf16: per
        (head, row) the routed experts' outputs summed with their routing weights."""
        lay, hl, d, k = self.layout, self.local_heads, self.d, self.top_k
        self.prepare()
        x_heads = ttnn.experimental.nlp_create_qkv_heads(x, num_heads=hl, num_kv_heads=0, transpose_k_heads=False)[0]
        bias = ttnn.reshape(self.expert_bias.data, [1, hl, 1, self.num_experts])
        scores, biased = router_scores(x_heads, self._gate_pieces, bias)
        _, indices = ttnn.topk(biased, k=k, dim=-1, sorted=True)
        self.last_indices = indices
        packed = route_weights(scores, indices, k, self.route_scale, mode=3, pack=True)  # [1, hl, R, 2k] bf16
        ccl, sa = lay.ccl_manager, lay.sp_axis
        x_all = all_gather(ccl, x_heads, dim=2, mesh_axis=sa, use_hyperparams=True)
        r2_all = all_gather(ccl, packed, dim=2, mesh_axis=sa, use_hyperparams=True)
        ttnn.deallocate(packed)
        n = x_all.shape[2]
        index = ring2.routing_index(r2_all, self._dev_info, k, lay.sp)
        x_rm = ttnn.to_layout(ttnn.reshape(x_all, [hl * n, d]), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(x_all)
        gate, up, down = self._experts
        y = ttnn.experimental.deepseek_prefill.per_core_routed_expert_moe(
            x_rm, index.offsets, index.counts, self._expert_ids, gate, up, down, n,
            compute_kernel_config=self.expert_compute, activation=ttnn.RoutedExpertActivation.SwiGluOai,
            x_row_index=index.x_row_index,
        )  # fmt: skip
        ttnn.deallocate(x_rm)
        combined = ring2.combine(y, r2_all, index, k, lay.sp)
        for t in (y, r2_all):
            ttnn.deallocate(t)
        index.deallocate()
        return reduce_scatter(ccl, ttnn.reshape(combined, [1, hl, n, d]), dim=2, mesh_axis=sa)


class MultiHeadMoELayer(Module):
    """`MultiHeadMoELayer`: pre-norm (3 modalities), split linear -> multi-head MoE -> merge linear, plus a shared
    expert (1280) and a per-modality shared expert (1280), swiglu7 over both."""

    def __init__(self, layout: MeshLayout, *, shared: int = 1280, **moe_kwargs):
        super().__init__()
        self.layout, self.shared = layout, shared
        dev = layout.mesh_device
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=3, mesh_device=dev)
        self.split_linear = MagiLinear(HIDDEN, HIDDEN, layout=layout, mode="col")
        self.split_linear.set_router_input()
        self.merge_linear = MagiLinear(HIDDEN, HIDDEN, layout=layout, mode="row")
        self.moe_mlp = CoreMultiHeadMoE(layout, **moe_kwargs)
        kw = dict(layout=layout, mode="col", segments=[shared] * 2, out_perm=deinterleave_perm(2 * shared))
        self.shared_expert_fc1 = MagiLinear(HIDDEN, 2 * shared, num_modality=1, **kw)
        self.modality_specific_shared_expert_fc1 = MagiLinear(HIDDEN, 2 * shared, num_modality=3, **kw)
        self.shared_expert_fc2 = MagiLinear(shared, HIDDEN, layout=layout, mode="row")
        self.modality_specific_shared_expert_fc2 = MagiLinear(shared, HIDDEN, layout=layout, mode="row", num_modality=3)
        self._sum_w: tuple[tuple, ttnn.Tensor] | None = None

    def _sum_weight(self) -> ttnn.Tensor:
        """[merge; shared fc2; modality fc2 (K-concatenated)] stacked along K: [768 + 320 + 3 * 320, 3072] per device,
        made on device from the current weights (again after the low-precision configuration retypes them); the
        modality fc2's own K-concatenated copy is dropped (DRAM)."""
        mod = self.modality_specific_shared_expert_fc2
        ws = (self.merge_linear.weight.data, self.shared_expert_fc2.weight.data, mod.weight.data)
        if self._sum_w is None or any(a is not b for a, b in zip(self._sum_w[0], ws)):
            if self._sum_w is not None:
                ttnn.deallocate(self._sum_w[1])
            kc = MagiLinear.kcat_blocks(ws[2], mod.num_modality)
            self._sum_w = (ws, ttnn.concat([ws[0], ws[1], kc], dim=0))
            ttnn.deallocate(kc)
            if getattr(mod, "_kcat", None) is not None:
                ttnn.deallocate(mod._kcat[1])
                mod._kcat = None
        return self._sum_w[1]

    def deallocate_weights(self) -> None:
        if self._sum_w is not None:
            ttnn.deallocate(self._sum_w[1])
            self._sum_w = None
        super().deallocate_weights()

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor], *, normed: bool = False) -> ttnn.Tensor:
        """x [1, 1, R, 3072] bf16 -> [1, 1, R, 3072] bf16; `masks` with their bf16 copies (layers_magi2.modality_masks).
        `normed`: x is already pre_norm's bf16 output (row-split residual)."""
        norm = x if normed else self.pre_norm.fused(x, masks, dtype=ttnn.bfloat16)
        heads = self.moe_mlp(self.split_linear(norm))  # [1, hl, R, 256]
        x1 = swiglu7_halves(self.shared_expert_fc1(norm))
        x2 = swiglu7_halves(self.modality_specific_shared_expert_fc1(norm, masks))
        xc = moe_kcat(heads, x1, x2, list(masks)[:3])
        out = self.layout.matmul_sum(xc, self._sum_weight(), self.merge_linear.compute)
        ttnn.deallocate(xc)
        return to_bf16(out)
