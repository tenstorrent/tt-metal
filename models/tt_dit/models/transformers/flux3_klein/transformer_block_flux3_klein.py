# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

import ttnn
from models.common.utility_functions import is_blackhole

from ....blocks.attention_opt import Attention
from ....layers.linear import ColParallelLinear, RowParallelLinear
from ....layers.module import Module
from ....layers.normalization import DistributedLayerNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....pipelines.flux3_klein.packing import TEXT_BUCKETS
from ....utils.tensor import prepare_weight_for_concatenated_input

HIDDEN = 3072
HEADS = 24
HEAD_DIM = 128
MLP_RATIO = 3

# Wormhole ring SDPA (q_chunk, k_chunk) by the attention's padded global length, swept on a 4x8 Galaxy
# (test_ring_sdpa_sweep_flux3_klein.py). The best q chunk depends on how evenly q chunks x 6 local heads divide over
# 64 cores, so entries are per swept length (image only, image + 512 text); other 4096x4096 lengths take (96, 512)
# and everything else (128, 512). q > 160 does not fit WH L1 at 4096x4096.
_WH_4K_IMAGE = 65536
_WH_4K_LENGTHS = {_WH_4K_IMAGE} | {_WH_4K_IMAGE + text + cond for text in TEXT_BUCKETS for cond in (0, 4096, 16384)}
_WH_SWEPT_CHUNKS = {65536: (160, 512), 16384: (256, 256), 4096: (128, 256)}
WH_RING_SDPA_CHUNKS = {
    -1: (128, 512),
    **{n: (96, 512) for n in sorted(_WH_4K_LENGTHS)},
    **{n + t: c for n, c in _WH_SWEPT_CHUNKS.items() for t in (0, TEXT_BUCKETS[0])},
}


class Flux3KleinTransformerBlock(Module):
    """Single-stream block: one LayerNorm modulated by (shift, scale + 1), QKV + SwiGLU MLP from the same input,
    and one output projection over [attn | mlp] gated back into the residual."""

    def __init__(
        self,
        *,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
    ) -> None:
        super().__init__()

        tp_axis = parallel_config.tensor_parallel.mesh_axis
        mlp_hidden_dim = MLP_RATIO * HIDDEN
        fsdp_mesh_axis = parallel_config.sequence_parallel.mesh_axis if is_fsdp else None

        self.attn = Attention(
            query_dim=HIDDEN,
            head_dim=HEAD_DIM,
            heads=HEADS,
            out_dim=HIDDEN,
            added_kv_proj_dim=0,
            pre_only=True,
            proj_bias=False,
            eps=1e-6,
            mesh_device=device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            padding_config=None,
            use_spatial_weights_for_prompt=True,
            per_head_norm=True,
            is_fsdp=is_fsdp,
            shard_prompt=False,
            ring_sdpa_q_chunk_max=128,
            ring_sdpa_exp_approx=True,
            sdpa_fp32_dest_acc=True,
        )
        if not is_blackhole():
            key = (False, parallel_config.sequence_parallel.factor, parallel_config.tensor_parallel.factor)
            self.attn.ring_sdpa_chunk_size_map = {**Attention.ring_sdpa_chunk_size_map, key: WH_RING_SDPA_CHUNKS}
            self.attn.ring_sdpa_q_chunk_max = None

        self.norm = DistributedLayerNorm(
            HIDDEN,
            norm_eps=1e-6,
            norm_elementwise_affine=False,
            bias=False,
            mesh_axis=tp_axis,
            mesh_device=device,
            ccl_manager=ccl_manager,
        )
        self.proj_mlp = ColParallelLinear(
            HIDDEN,
            mlp_hidden_dim,
            bias=False,
            activation_fn="swiglu",
            mesh_device=device,
            mesh_axis=tp_axis,
            fsdp_mesh_axis=fsdp_mesh_axis,
            ccl_manager=ccl_manager,
        )
        self.proj_out = RowParallelLinear(
            HIDDEN + mlp_hidden_dim,
            HIDDEN,
            bias=False,
            mesh_device=device,
            mesh_axis=tp_axis,
            ccl_manager=ccl_manager,
            fsdp_mesh_axis=fsdp_mesh_axis,
        )

        self._mlp_hidden_dim = mlp_hidden_dim
        self._tp_factor = parallel_config.tensor_parallel.factor
        self._ccl_manager = ccl_manager
        self._parallel_config = parallel_config
        self._mesh_device = device

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for src, dst in (("q_proj", "attn.to_q"), ("k_proj", "attn.to_k"), ("v_proj", "attn.to_v")):
            state[f"{dst}.weight"] = state.pop(f"{src}.weight")
        for src, dst in (
            ("norm.query_norm.scale", "attn.norm_q.weight"),
            ("norm.key_norm.scale", "attn.norm_k.weight"),
        ):
            state[dst] = state.pop(src)
        w = state.pop("mlp_in.weight")
        state["proj_mlp.weight"] = torch.roll(w, shifts=w.shape[0] // 2, dims=0)
        state["proj_out.weight"] = prepare_weight_for_concatenated_input(
            torch.cat([state.pop("attn_out.weight"), state.pop("mlp_out.weight")], dim=1),
            [HIDDEN, self._mlp_hidden_dim],
            device_count=self._tp_factor,
        )

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        rope: tuple[ttnn.Tensor, ttnn.Tensor],
        mod: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor],
        logical_length: int | ttnn.Tensor,
    ) -> ttnn.Tensor:
        shift, scale_plus_one, gate = mod
        x_norm = ttnn.squeeze(self.norm(ttnn.unsqueeze(x, 0), dynamic_weight=scale_plus_one, dynamic_bias=shift), 0)
        attn, _ = self.attn.forward(sequence_1=x_norm, sequence_1_rope=rope, sequence_1_length=logical_length)
        mlp = self.proj_mlp(
            x_norm,
            parallel_config=self._parallel_config,
            use_heuristic_mmcfg=True,
            core_grid=Attention.get_core_grid(x_norm.shape[-2], self._mesh_device.compute_with_storage_grid_size()),
        )
        if self._ccl_manager.topology == ttnn.Topology.Ring:
            return self.proj_out.forward_fused_addcmul([attn, mlp], x, gate, scalar=1.0)
        return ttnn.addcmul(x, self.proj_out([attn, mlp]), gate)
