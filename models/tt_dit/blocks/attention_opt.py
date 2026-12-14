# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole

from ..layers.linear import ColParallelLinear
from ..layers.module import Module, Parameter, UnregisteredModule
from ..layers.normalization import DistributedRMSNorm
from ..utils.matmul import get_agmm_matmul_config, get_matmul_config, get_matmul_core_grid
from ..utils.mochi import get_rot_transformation_mat
from ..utils.padding import PaddingConfig, pad_weight_tensor
from ..utils.substate import pop_substate
from ..utils.tensor import from_torch

if TYPE_CHECKING:
    pass

    from ..parallel.config import DiTParallelConfig
    from ..parallel.manager import CCLManager


# Best compute core grid per shape from flux2 dual-grid sweep (2026-05-27).
# See flux2_dual_grid_mm_sweep.md "Best grid per shape".
_FLUX2_MATMUL_CORE_GRIDS: dict[tuple[int, int, int], tuple[int, int]] = {
    (1024, 128, 768): ttnn.CoreCoord(11, 10),
    (512, 15360, 768): ttnn.CoreCoord(12, 9),
    (1024, 6144, 768): ttnn.CoreCoord(11, 10),
    (512, 6144, 768): ttnn.CoreCoord(12, 9),
    (1024, 6144, 4608): ttnn.CoreCoord(12, 9),
    (512, 6144, 4608): ttnn.CoreCoord(12, 9),
    (1024, 6144, 2304): ttnn.CoreCoord(12, 9),
    (512, 6144, 2304): ttnn.CoreCoord(12, 9),
}


def total_sequence_length_tensor(count: int, mesh_device: ttnn.MeshDevice, *, on_host: bool = False) -> ttnn.Tensor:
    """Return the token count as the one-element uint32 tensor, replicated on
    the mesh, that the ring SDPA reads at run time. With ``on_host``, return it
    on the host, for use as a trace input."""
    return from_torch(
        torch.tensor([count], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        on_host=on_host,
    )


# adapted from https://github.com/huggingface/diffusers/blob/v0.31.0/src/diffusers/models/attention_processor.py
class Attention(Module):
    # SDPA chunk sizes keyed by (is_blackhole, sp_factor, tp_factor). Resolution priority for
    # non-ring: caller overrides > class map > constructor args > class default.
    sdpa_chunk_size_map: dict[tuple, tuple[int, int]] = {}
    default_sdpa_chunk_size: tuple[int, int] = (128, 512)

    ring_sdpa_chunk_size_map: dict[tuple, tuple[int, int]] = {
        # -1 is the default resolution.
        (False, 2, 4): {-1: (256, 256)},
        (False, 8, 4): {-1: (256, 256)},
        (True, 2, 2): {-1: (128, 512)},
        (True, 4, 8): {
            -1: (256, 512),  # default
            4096: (128, 256),  # 1024×1024  — 18.0% util (ring_sdpa_sweep.md)
            4608: (128, 256),  # 1024×1024  — 18.0% util (ring_sdpa_sweep.md)
            4096 * 4: (256, 512),  # 2048×2048  — 55.4% util (ring_sdpa_sweep_2048.md)
            (4096 + 128) * 4: (256, 512),  # 2048×2048  — 55.4% util (ring_sdpa_sweep_2048.md)
            4096 * 4: (256, 512),  # 2048×2048  — 55.4% util (ring_sdpa_sweep_2048.md)
            4096 * 16: (192, 512),  # 4096×4096  — 67.4% util (ring_sdpa_sweep_4096.md)
        },
        (True, 8, 4): {
            -1: (256, 512),  # default
            16384: (320, 384),  # 2048×2048  — 43.3% util (ring_sdpa_sweep_8x4_2048.md)
            65536: (256, 512),  # 4096×4096  — 65.7% util (ring_sdpa_sweep_8x4_4096.md)
        },
    }
    default_ring_sdpa_chunk_size: tuple[int, int] = {-1: (256, 256)}
    # Ring SDPA writes the heads side by side, so concatenate_heads is a reshape (self-attention only)
    ring_sdpa_concat_heads: bool = False
    # Ring SDPA reads V in the QKV projection's [1, 1, N, H * D] layout, so V needs no head split (self-attention only)
    ring_sdpa_v_in_row: bool = False
    # dtype of the ring SDPA's Q, K and V (None: as produced); the op takes one dtype for all three. bfloat8_b halves
    # the bytes of the fused K / V all-gather. Self-attention ring path with V in row only
    ring_sdpa_qkv_dtype: ttnn.DataType | None = None

    def __init__(
        self,
        *,
        query_dim: int,
        head_dim: int,
        heads: int,
        out_dim: int,
        added_kv_proj_dim: int,
        context_pre_only: bool = False,
        pre_only: bool = False,
        use_spatial_weights_for_prompt: bool = False,
        context_head_scaling: bool = False,
        proj_bias: bool = True,
        eps: float,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager | None,
        parallel_config: DiTParallelConfig,
        padding_config: PaddingConfig | None,
        k_chunk_size: int | None = None,
        q_chunk_size: int | None = None,
        sdpa_chunk_size_overrides: dict | None = None,
        per_head_norm: bool = False,
        is_fsdp: bool = False,
        shard_prompt: bool = False,
        ring_sdpa_q_chunk_max: int | None = None,
        ring_sdpa_k_chunk_max: int | None = None,
        ring_sdpa_exp_approx: bool = False,
        sdpa_fp32_dest_acc: bool = False,
        row_capacity: int | None = None,
        row_independent_matmul_config: bool = False,
    ) -> None:
        """`row_independent_matmul_config` gives the `sequence_1` projections
        one matmul config for every row count (see `get_matmul_config`), for a
        stream whose row count follows the input size.

        `row_capacity` is the largest per-device row count of `sequence_1` (a
        multiple of 32). With it, the Q/K norms and the head split and merge
        take the row count at run time, so one program serves every row count up
        to it; None keeps one program per row count. Ring SDPA then takes the
        token count at run time too, where the rows per device are whole tiles
        (see `_ring_sdpa_dynamic`); with a sharded prompt, `row_capacity` must
        also hold the prompt's shard, which ring SDPA folds into the sequence.
        """
        super().__init__()

        self.head_dim = head_dim
        self.row_capacity = row_capacity
        self.pre_only = pre_only
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config
        self.shard_prompt = shard_prompt
        self.ring_sdpa_q_chunk_max = ring_sdpa_q_chunk_max
        self.ring_sdpa_k_chunk_max = ring_sdpa_k_chunk_max
        self.ring_sdpa_exp_approx = ring_sdpa_exp_approx
        self.padding_config = padding_config
        self.use_spatial_weights_for_prompt = use_spatial_weights_for_prompt
        # True = per-head RMS (head_dim divisor, stats stay local); False = global RMS over
        # padded_inner_dim (AG of stats).
        self.per_head_norm = per_head_norm

        self.padded_heads = padding_config.target_heads if padding_config is not None else heads
        self.n_local_heads = self.padded_heads // self.parallel_config.tensor_parallel.factor

        tp_axis = parallel_config.tensor_parallel.mesh_axis
        padded_inner_dim = head_dim * self.padded_heads

        # FSDP: shard weights on sequence parallel axis to reduce memory
        fsdp_mesh_axis = parallel_config.sequence_parallel.mesh_axis if is_fsdp else None

        common_args = dict(mesh_device=mesh_device, ccl_manager=ccl_manager, fsdp_mesh_axis=fsdp_mesh_axis)

        full_grid = self.mesh_device.compute_with_storage_grid_size()

        # Reserve last row for CCL.
        self.sdpa_worker_grid = (full_grid.x, full_grid.y - 1)

        chunk_lookup = {**self.sdpa_chunk_size_map, **(sdpa_chunk_size_overrides or {})}
        resolved_q_chunk, resolved_k_chunk = chunk_lookup.get(
            (
                is_blackhole(),
                parallel_config.sequence_parallel.factor,
                parallel_config.tensor_parallel.factor,
            ),
            (
                q_chunk_size if q_chunk_size is not None else self.default_sdpa_chunk_size[0],
                k_chunk_size if k_chunk_size is not None else self.default_sdpa_chunk_size[1],
            ),
        )

        self.sdpa_program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.sdpa_worker_grid,
            q_chunk_size=resolved_q_chunk,
            k_chunk_size=resolved_k_chunk,
            exp_approx_mode=False,  # NOTE: False is more correct
            min_blocked_pack_tiles=2,
        )

        self.ring_sdpa_program_config = {}
        self.sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=sdpa_fp32_dest_acc,
        )
        self.mm_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        # chunks=3 splits QKV inside minimal_matmul_split (faster than matmul + ttnn.chunk).
        self.to_qkv = ColParallelLinear(
            query_dim,
            3 * padded_inner_dim,
            bias=proj_bias,
            mesh_axis=tp_axis,
            chunks=3,
            row_independent_matmul_config=row_independent_matmul_config,
            **common_args,
        )

        # Fuses head-split + RMSNorm + RoPE. Weight is tiled per-head → [padded_inner_dim] in
        # _prepare_torch_state.
        self.norm_q = DistributedRMSNorm(
            embedding_dim=padded_inner_dim,
            norm_eps=eps,
            mesh_axis=tp_axis,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
        )
        self.norm_k = DistributedRMSNorm(
            embedding_dim=padded_inner_dim,
            norm_eps=eps,
            mesh_axis=tp_axis,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
        )

        self.to_out = (
            ColParallelLinear(
                padded_inner_dim,
                out_dim,
                bias=proj_bias,
                mesh_axis=tp_axis,
                row_independent_matmul_config=row_independent_matmul_config,
                **common_args,
            )
            if not self.pre_only
            else None
        )

        if use_spatial_weights_for_prompt:
            self.add_qkv_proj = UnregisteredModule(self.to_qkv)
            self.norm_added_q = UnregisteredModule(self.norm_q)
            self.norm_added_k = UnregisteredModule(self.norm_k)
            self.to_add_out = UnregisteredModule(self.to_out) if self.to_out is not None else None
        elif added_kv_proj_dim > 0:
            self.add_qkv_proj = ColParallelLinear(
                added_kv_proj_dim, 3 * padded_inner_dim, bias=proj_bias, mesh_axis=tp_axis, chunks=3, **common_args
            )

            self.norm_added_q = DistributedRMSNorm(
                embedding_dim=padded_inner_dim,
                norm_eps=eps,
                mesh_axis=tp_axis,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
            )
            self.norm_added_k = DistributedRMSNorm(
                embedding_dim=padded_inner_dim,
                norm_eps=eps,
                mesh_axis=tp_axis,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
            )

            self.to_add_out = (
                ColParallelLinear(padded_inner_dim, out_dim, bias=proj_bias, mesh_axis=tp_axis, **common_args)
                if not context_pre_only
                else None
            )
        else:
            self.add_qkv_proj = None
            self.norm_added_q = None
            self.norm_added_k = None
            self.to_add_out = None

        self.context_head_factors = (
            Parameter(total_shape=[self.padded_heads, 1, 1], device=mesh_device, mesh_axes=[tp_axis, None, None])
            if context_head_scaling and self.add_qkv_proj is not None
            else None
        )

        assert not (use_spatial_weights_for_prompt and context_head_scaling), (
            "context_head_scaling is not supported with use_spatial_weights_for_prompt=True "
            "(concatenated path keeps q/k/v combined; per-head scaling on add_q is never applied)"
        )

        # Empty joint input for ring SDPA when there is no prompt stream.
        self.dummy_joint_input = ttnn.zeros(
            [1, self.n_local_heads, 0, self.head_dim],
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
        )
        self._dummy_joint_inputs = {ttnn.bfloat16: self.dummy_joint_input}

        self.trans_mat = ttnn.from_torch(
            get_rot_transformation_mat(),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )

    @staticmethod
    def get_core_grid(M, full_grid) -> ttnn.CoreCoord:
        if M <= 1152:
            return ttnn.CoreCoord(full_grid.x, full_grid.y - 2)
        else:
            return ttnn.CoreCoord(full_grid.x, full_grid.y - 1)

    def get_ring_sdpa_program_config(self, per_device_seq_len: int) -> ttnn.SDPAProgramConfig:
        if per_device_seq_len not in self.ring_sdpa_program_config:
            device_parallel_key = (
                is_blackhole(),
                self.parallel_config.sequence_parallel.factor,
                self.parallel_config.tensor_parallel.factor,
            )
            ring_chunk_size = self.ring_sdpa_chunk_size_map.get(device_parallel_key, self.default_ring_sdpa_chunk_size)
            if per_device_seq_len in ring_chunk_size:
                ring_chunk_size = ring_chunk_size[per_device_seq_len]
            else:
                logger.warning(
                    f"No ring SDPA chunk size found for resolution {per_device_seq_len}, using default {ring_chunk_size[-1]}"
                )
                ring_chunk_size = ring_chunk_size[-1]
            q_chunk_size, k_chunk_size = ring_chunk_size
            if self.ring_sdpa_q_chunk_max is not None:
                q_chunk_size = min(q_chunk_size, self.ring_sdpa_q_chunk_max)
            if self.ring_sdpa_k_chunk_max is not None:
                k_chunk_size = min(k_chunk_size, self.ring_sdpa_k_chunk_max)

            self.ring_sdpa_program_config[per_device_seq_len] = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.get_ring_sdpa_core_grid(per_device_seq_len),
                q_chunk_size=q_chunk_size,
                k_chunk_size=k_chunk_size,
                exp_approx_mode=self.ring_sdpa_exp_approx,
                min_blocked_pack_tiles=2,
            )
        return self.ring_sdpa_program_config[per_device_seq_len]

    def get_ring_sdpa_core_grid(self, resolved_seq_len: int) -> ttnn.CoreCoord:
        full_grid = self.mesh_device.compute_with_storage_grid_size()
        if resolved_seq_len == 4096:
            return (full_grid.x, full_grid.y - 5)
        elif resolved_seq_len == 4608:
            return (full_grid.x, full_grid.y - 5)
        elif resolved_seq_len == 4096 * 4:
            return (full_grid.x, full_grid.y - 1)
        elif resolved_seq_len == (4096 + 128) * 4:
            return (full_grid.x, full_grid.y - 1)
        elif resolved_seq_len == 4096 * 16:
            return (full_grid.x, full_grid.y - 1)
        else:
            return (full_grid.x, full_grid.y - 1)

    def _ring_sdpa_dynamic(
        self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, *, logical_n: ttnn.Tensor
    ) -> ttnn.Tensor:
        """Run ring SDPA without a joint stream, with the token count given at
        run time.

        `dynamic_local_n` leaves the rows per device out of the program, so one
        program serves every token count up to `row_capacity` rows per device.
        `logical_n` is the token count as a one-element uint32 device tensor
        (`total_sequence_length_tensor`). Its masks cover only the global tail,
        so the rows per device must be whole tiles, all real but the tail of the
        last device. The program config and the gather buffers are the same for
        every token count.
        """
        sp_axis = self.parallel_config.sequence_parallel.mesh_axis
        capacity = self.row_capacity * self.parallel_config.sequence_parallel.factor
        grid = self.get_ring_sdpa_core_grid(-1)
        out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            q,
            k,
            v,
            None,
            None,
            None,
            persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, sp_axis, capacity=capacity),
            persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, sp_axis, capacity=capacity),
            joint_strategy="rear",
            logical_n=logical_n,
            program_config=self.get_ring_sdpa_program_config(-1),
            compute_kernel_config=self.sdpa_compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
            num_links=self.ccl_manager.num_links,
            cluster_axis=sp_axis,
            mesh_device=self.mesh_device,
            topology=self.ccl_manager.topology,
            subdevice_id=self.ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(0, grid[1]),
            dynamic_local_n=True,
        )
        return out

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        weight, bias = self._reshape_and_merge_qkv(
            pop_substate(state, "to_q"),
            pop_substate(state, "to_k"),
            pop_substate(state, "to_v"),
        )
        if weight is not None:
            state["to_qkv.weight"] = weight
        if bias is not None:
            state["to_qkv.bias"] = bias

        weight, bias = self._reshape_and_merge_qkv(
            pop_substate(state, "add_q_proj"),
            pop_substate(state, "add_k_proj"),
            pop_substate(state, "add_v_proj"),
        )
        if weight is not None:
            state["add_qkv_proj.weight"] = weight
        if bias is not None:
            state["add_qkv_proj.bias"] = bias

        if "to_out.0.weight" in state:
            state["to_out.weight"] = state.pop("to_out.0.weight")
        if "to_out.0.bias" in state:
            state["to_out.bias"] = state.pop("to_out.0.bias")

        if self.padding_config is not None:
            if "to_out.weight" in state:
                weight = state["to_out.weight"].T
                weight = pad_weight_tensor(weight, self.padding_config, pad_input_dim=True)
                state["to_out.weight"] = weight.T
            if "to_add_out.weight" in state:
                weight = state["to_add_out.weight"].T
                weight = pad_weight_tensor(weight, self.padding_config, pad_input_dim=True)
                state["to_add_out.weight"] = weight.T

        if "context_head_factors" in state:
            factors = state["context_head_factors"]
            if self.padding_config is not None:
                pad = (0, self.padding_config.head_padding)
                factors = torch.nn.functional.pad(factors, pad)
            state["context_head_factors"] = factors.reshape([-1, 1, 1])

        # HF stores per-head weight [head_dim]; DistributedRMSNorm expects [padded_inner_dim].
        for key in ["norm_q.weight", "norm_k.weight", "norm_added_q.weight", "norm_added_k.weight"]:
            if key in state and state[key].shape[0] == self.head_dim:
                state[key] = state[key].repeat(self.padded_heads)

    def _reshape_and_merge_qkv(
        self,
        q_state: dict[str, torch.Tensor],
        k_state: dict[str, torch.Tensor],
        v_state: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        # Rearrange QKV projections such column-fracturing shards the heads
        def _merge_tensors(q, k, v):
            n_dev = self.parallel_config.tensor_parallel.factor
            q, k, v = q.T, k.T, v.T
            # Pad QKV weights and biases to match the padded heads
            if self.padding_config is not None:
                q = pad_weight_tensor(q, self.padding_config, pad_output_dim=True)
                k = pad_weight_tensor(k, self.padding_config, pad_output_dim=True)
                v = pad_weight_tensor(v, self.padding_config, pad_output_dim=True)
            q = q.reshape(q.shape[0], n_dev, self.n_local_heads, self.head_dim)
            k = k.reshape(k.shape[0], n_dev, self.n_local_heads, self.head_dim)
            v = v.reshape(v.shape[0], n_dev, self.n_local_heads, self.head_dim)
            qkv = torch.cat([q, k, v], dim=2)
            qkv = qkv.reshape(qkv.shape[0], 3 * self.padded_heads * self.head_dim)
            qkv = qkv.T
            return qkv

        if "weight" in q_state and "weight" in k_state and "weight" in v_state:
            weight = _merge_tensors(q_state["weight"], k_state["weight"], v_state["weight"])
        else:
            weight = None

        if "bias" in q_state and "bias" in k_state and "bias" in v_state:
            bias = _merge_tensors(
                q_state["bias"].unsqueeze(-1), k_state["bias"].unsqueeze(-1), v_state["bias"].unsqueeze(-1)
            )
            bias = bias.squeeze(-1)
        else:
            bias = None

        return weight, bias

    def _to_out_fused_addcmul(
        self,
        x: ttnn.Tensor,
        addcmul_residual: ttnn.Tensor | None,
        addcmul_gate: ttnn.Tensor | None,
        to_out_module: ColParallelLinear,
        parallel_config,
        tp_axis: int | None = None,
    ) -> ttnn.Tensor:
        """Fused projection + addcmul: output = residual + proj(x) * gate.

        Ring (parallel_config, tp>1): all_gather_minimal_matmul_async fuses AG+matmul+addcmul.
        Linear (parallel_config=None): gathers x on tp_axis if K-dim mismatches, then
        dit_minimal_matmul_addcmul_fused.
        """
        if (
            to_out_module.fsdp_mesh_axis is not None
            and to_out_module.mesh_device.shape[to_out_module.fsdp_mesh_axis] > 1
        ):
            unsqueezed_weight = ttnn.unsqueeze_to_4D(to_out_module.weight.data)
            weight = self.ccl_manager.all_gather_persistent_buffer(
                unsqueezed_weight, dim=2, mesh_axis=to_out_module.fsdp_mesh_axis
            )
            weight = ttnn.reshape(weight, (weight.shape[-2], weight.shape[-1]))
        else:
            weight = to_out_module.weight.data

        bias = to_out_module.bias.data if to_out_module.bias is not None else None

        if parallel_config is not None and parallel_config.tensor_parallel.factor > 1:
            M = x.padded_shape[-2]
            K = weight.padded_shape[-2]
            N = weight.padded_shape[-1]
            full_grid = self.mesh_device.compute_with_storage_grid_size()
            core_grid = self.get_core_grid(M, full_grid)
            # core_grid = _FLUX2_MATMUL_CORE_GRIDS.get((M, K, N)) or ttnn.CoreCoord(full_grid.x, full_grid.y - 1)
            # print(f"Using core grid {core_grid} for matmul config (M, K, N) = ({M}, {K}, {N})", flush=True)
            matmul_config = get_agmm_matmul_config(
                M, K, N, core_grid, use_heuristic=True, num_k_shards=self.parallel_config.tensor_parallel.factor
            )

            ag_persistent_buffer = self.ccl_manager.get_ag_ping_pong_buffer(
                x.shape, -1, parallel_config.tensor_parallel.mesh_axis, dtype=x.get_dtype(), rows=self.row_capacity
            )
            ag_global_semaphores = self.ccl_manager.get_ag_ping_pong_semaphore(
                parallel_config.tensor_parallel.mesh_axis
            )
            return ttnn.experimental.all_gather_minimal_matmul_async(
                input_tensor=x,
                weight_tensor=weight,
                bias_tensor=bias,
                config=matmul_config,
                compute_kernel_config=self.mm_compute_kernel_config,
                persistent_output_buffer=ag_persistent_buffer,
                multi_device_global_semaphore=ag_global_semaphores,
                num_links=self.ccl_manager.num_links,
                topology=self.ccl_manager.axis_topology(parallel_config.tensor_parallel.mesh_axis),
                cluster_axis=parallel_config.tensor_parallel.mesh_axis,
                barrier_semaphore=None,
                force_transpose=True,
                num_workers_per_link=full_grid.x // self.ccl_manager.num_links,
                num_buffers_per_channel=48 if not is_blackhole() else 24,
                scalar=1.0,
                addcmul_input_tensor1=addcmul_residual,
                addcmul_input_tensor2=addcmul_gate,
            )[0]
        else:
            if tp_axis is not None and x.padded_shape[-1] != weight.padded_shape[-2]:
                x = self.ccl_manager.all_gather_persistent_buffer(x, dim=-1, mesh_axis=tp_axis, use_hyperparams=True)
            M = x.padded_shape[-2]
            K = x.padded_shape[-1]
            N = weight.padded_shape[-1]
            # core_grid = _FLUX2_MATMUL_CORE_GRIDS.get((M, K, N)) or self.mesh_device.compute_with_storage_grid_size()
            # core_grid = self.mesh_device.compute_with_storage_grid_size()
            core_grid = get_matmul_core_grid(self.mesh_device)
            matmul_config = get_matmul_config(
                M, K, N, core_grid, use_heuristic=True, num_k_shards=self.parallel_config.tensor_parallel.factor
            )
            return ttnn.experimental.dit_minimal_matmul_addcmul_fused(
                x,
                weight,
                1.0,
                addcmul_residual,
                addcmul_gate,
                bias_tensor=bias,
                config=matmul_config,
                compute_kernel_config=self.mm_compute_kernel_config,
            )

    def _project_out(
        self,
        input: ttnn.Tensor,
        proj_op: ColParallelLinear | None,
        addcmul_residual: ttnn.Tensor | None,
        addcmul_gate: ttnn.Tensor | None,
        is_ring: bool,
        tp_axis: int,
    ) -> ttnn.Tensor:
        """Project with optional fused addcmul. Returns input unchanged if proj_op is None."""
        if input is None or proj_op is None:
            return input
        return self._to_out_fused_addcmul(
            input,
            addcmul_residual,
            addcmul_gate,
            proj_op,
            self.parallel_config if is_ring else None,
            None if is_ring else tp_axis,
        )

    def forward(
        self,
        *,
        sequence_1: ttnn.Tensor,
        sequence_1_length: int | ttnn.Tensor,
        sequence_2: ttnn.Tensor | None = None,
        sequence_2_length: int = 0,
        sequence_1_rope: tuple[ttnn.Tensor, ttnn.Tensor] | None = None,
        sequence_2_rope: tuple[ttnn.Tensor, ttnn.Tensor] | None = None,
        addcmul_spatial_residual: ttnn.Tensor | None = None,
        addcmul_spatial_gate: ttnn.Tensor | None = None,
        addcmul_prompt_residual: ttnn.Tensor | None = None,
        addcmul_prompt_gate: ttnn.Tensor | None = None,
        total_sequence_length: ttnn.Tensor | None = None,
        precomputed_qkv_flat: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor] | None = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """Forward with optional fused to_out + addcmul.

        Ring callers pass spatial/prompt fractured on TP (fused AG+matmul inside);
        on Linear the projections gather fractured input. addcmul_*_residual+gate fuse the
        out projection's residual+gate when both are provided. With
        `row_capacity`, `total_sequence_length` holds the attended token count
        (sequence_1_length, plus sequence_2_length with a prompt projection) as a
        `total_sequence_length_tensor`, for the ring SDPA that takes the token
        count at run time; without it, that SDPA builds one for this call, so a
        traced caller must pass it. ``precomputed_qkv_flat`` is sequence_1's
        (q, k, v) from a caller that fused the projection into another op; to_qkv is skipped.
        """

        assert len(sequence_1.shape) == 3
        if sequence_2 is not None:
            assert len(sequence_2.shape) == 3
        for t in sequence_1_rope or ():
            assert len(t.shape) == 4, f"rope tensors must be pre-shaped to (1, 1, seq, head_dim), got {t.shape}"
        for t in sequence_2_rope or ():
            assert len(t.shape) == 4, f"rope tensors must be pre-shaped to (1, 1, seq, head_dim), got {t.shape}"

        sp_axis = self.parallel_config.sequence_parallel.mesh_axis

        shard_prompt = self.shard_prompt and self.parallel_config.sequence_parallel.factor > 1

        runtime_rows = self.row_capacity is not None

        def _split_heads(x: ttnn.Tensor) -> ttnn.Tensor:
            # V only — Q/K head-split is fused inside DistributedRMSNorm.
            out, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                ttnn.unsqueeze(x, 0),
                num_heads=self.n_local_heads,
                num_kv_heads=0,
                transpose_k_heads=False,
                runtime_rows=runtime_rows,
            )
            return out

        # Sequence 1 processing Typically spatial or spatial+prompt.
        if precomputed_qkv_flat is not None:
            q_flat_c, k_flat_c, v_flat_c = precomputed_qkv_flat
        else:
            q_flat_c, k_flat_c, v_flat_c = self.to_qkv(
                sequence_1,
                compute_kernel_config=self.mm_compute_kernel_config,
                parallel_config=self.parallel_config,
                core_grid=self.get_core_grid(sequence_1.shape[-2], self.mesh_device.compute_with_storage_grid_size()),
                use_heuristic_mmcfg=True,
                persistent_buffer_rows=self.row_capacity,
            )

        # Combined RoPE: concat spatial and prompt tensors along the seq dim (dim=2).
        sequence_1_cos, sequence_1_sin = sequence_1_rope
        trans_mat = self.trans_mat if sequence_1_rope is not None else None

        # Single norm_q/norm_k/v on the full combined [spatial+prompt] shard.
        qkv_dtype = self.ring_sdpa_qkv_dtype
        norm_dtype = {} if qkv_dtype is None else {"dtype": qkv_dtype}
        q = self.norm_q(
            ttnn.unsqueeze(q_flat_c, 0),
            num_heads_per_device=self.n_local_heads,
            rope_cos=sequence_1_cos,
            rope_sin=sequence_1_sin,
            trans_mat=trans_mat,
            per_head_norm=self.per_head_norm,
            row_capacity=self.row_capacity,
            **norm_dtype,
        )

        k = self.norm_k(
            ttnn.unsqueeze(k_flat_c, 0),
            num_heads_per_device=self.n_local_heads,
            rope_cos=sequence_1_cos,
            rope_sin=sequence_1_sin,
            trans_mat=trans_mat,
            per_head_norm=self.per_head_norm,
            row_capacity=self.row_capacity,
            **norm_dtype,
        )

        # V in the QKV layout [1, 1, M_s+M_p, H * D]; split into heads below unless the ring SDPA reads it in row
        v_rows = ttnn.unsqueeze(v_flat_c, 0)

        # No joint stream — dummies handled in the post-processing block below.
        add_q = add_k = add_v = self.dummy_joint_input
        persistent_joint_k = persistent_joint_v = None

        if self.add_qkv_proj is not None and sequence_2 is not None:
            # Rope tensors arrive pre-shaped as (1, 1, seq, head_dim); no per-call reshape needed.
            prompt_cos = sequence_2_rope[0] if sequence_2_rope is not None else None
            prompt_sin = sequence_2_rope[1] if sequence_2_rope is not None else None
            prompt_trans_mat = self.trans_mat if sequence_2_rope is not None else None

            add_q_flat, add_k_flat, add_v_flat = self.add_qkv_proj(
                sequence_2,
                compute_kernel_config=self.mm_compute_kernel_config,
                parallel_config=self.parallel_config,
                core_grid=self.get_core_grid(sequence_2.shape[-2], self.mesh_device.compute_with_storage_grid_size()),
                use_heuristic_mmcfg=True,
            )
            add_q = self.norm_added_q(
                ttnn.unsqueeze(add_q_flat, 0),
                num_heads_per_device=self.n_local_heads,
                rope_cos=prompt_cos,
                rope_sin=prompt_sin,
                trans_mat=prompt_trans_mat,
                per_head_norm=self.per_head_norm,
            )
            add_k = self.norm_added_k(
                ttnn.unsqueeze(add_k_flat, 0),
                num_heads_per_device=self.n_local_heads,
                rope_cos=prompt_cos,
                rope_sin=prompt_sin,
                trans_mat=prompt_trans_mat,
                per_head_norm=self.per_head_norm,
            )
            add_v = _split_heads(add_v_flat)

            if self.context_head_factors is not None:
                add_q = add_q * self.context_head_factors.data

            if shard_prompt:
                persistent_joint_k = self.ccl_manager.get_ag_ping_pong_buffer(add_k.shape, 2, sp_axis)
                persistent_joint_v = self.ccl_manager.get_ag_ping_pong_buffer(add_v.shape, 2, sp_axis)

        has_prompt = self.add_qkv_proj is not None and sequence_2 is not None

        def _whole_tiles(*tensors: ttnn.Tensor) -> bool:
            return all(t.shape[2] == t.padded_shape[2] for t in tensors)

        # A replicated prompt, folded here or concatenated by the single blocks,
        # would repeat its keys on every device.
        # A tensor sequence_1_length (a caller's own run-time length) takes the
        # sequence-parallel path below.
        dynamic_sdpa = (
            runtime_rows
            and not isinstance(sequence_1_length, ttnn.Tensor)
            and shard_prompt
            and _whole_tiles(q, k, v_rows)
            and (not has_prompt or _whole_tiles(add_q, add_k, add_v))
        )

        ring_self = not dynamic_sdpa and self.parallel_config.sequence_parallel.factor > 1 and int(add_q.shape[2]) == 0
        concat_out = self.ring_sdpa_concat_heads and ring_self
        v_in_row = self.ring_sdpa_v_in_row and ring_self
        v = v_rows if v_in_row else _split_heads(v_flat_c)  # [1, H, M_s+M_p, D] unless in row
        if qkv_dtype is not None:
            if not v_in_row:
                raise ValueError("ring_sdpa_qkv_dtype needs the self-attention ring SDPA with V in row")
            if v.get_dtype() != qkv_dtype:
                v = ttnn.typecast(v, qkv_dtype)
            if qkv_dtype not in self._dummy_joint_inputs:
                self._dummy_joint_inputs[qkv_dtype] = ttnn.typecast(self.dummy_joint_input, qkv_dtype)
            add_q = add_k = add_v = self._dummy_joint_inputs[qkv_dtype]

        if dynamic_sdpa and total_sequence_length is None:
            count = sequence_1_length + sequence_2_length if has_prompt else sequence_1_length
            total_sequence_length = total_sequence_length_tensor(count, self.mesh_device)

        if dynamic_sdpa and has_prompt:
            # Attention is the same for any order of the keys, so the prompt
            # shard is folded in front of each device's spatial shard; with
            # whole tiles per device, nothing needs masking. runtime_shapes
            # keeps one concat program for every spatial row count.
            prompt_rows = add_q.shape[2]
            out = self._ring_sdpa_dynamic(
                ttnn.concat([add_q, q], dim=2, runtime_shapes=True),
                ttnn.concat([add_k, k], dim=2, runtime_shapes=True),
                ttnn.concat([add_v, v], dim=2, runtime_shapes=True),
                logical_n=total_sequence_length,
            )
            heads, rows, head_dim = out.shape[1], out.shape[2], out.shape[3]
            sequence_2 = ttnn.slice(out, [0, 0, 0, 0], [1, heads, prompt_rows, head_dim])
            spatial = ttnn.slice(out, [0, 0, prompt_rows, 0], [1, heads, rows, head_dim])
            ttnn.deallocate(out)
        elif dynamic_sdpa:
            spatial = self._ring_sdpa_dynamic(q, k, v, logical_n=total_sequence_length)
            sequence_2 = None
        elif self.parallel_config.sequence_parallel.factor > 1:
            config_length = (
                sequence_1.shape[1] * self.parallel_config.sequence_parallel.factor
                if isinstance(sequence_1_length, ttnn.Tensor)
                else sequence_1_length
            )
            spatial, sequence_2, _lse = ttnn.transformer.ring_joint_scaled_dot_product_attention(
                q,
                k,
                v,
                add_q,
                add_k,
                add_v,
                persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(
                    k.shape, 2, self.parallel_config.sequence_parallel.mesh_axis, dtype=k.get_dtype()
                ),
                persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(
                    v.shape, 2, self.parallel_config.sequence_parallel.mesh_axis, dtype=v.get_dtype()
                ),
                joint_strategy="rear",
                logical_n=sequence_1_length,
                logical_l=sequence_2_length,
                program_config=self.get_ring_sdpa_program_config(config_length),
                compute_kernel_config=self.sdpa_compute_kernel_config,
                dim=2,
                multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(
                    self.parallel_config.sequence_parallel.mesh_axis
                ),
                num_links=self.ccl_manager.num_links,
                cluster_axis=self.parallel_config.sequence_parallel.mesh_axis,
                mesh_device=self.mesh_device,
                topology=self.ccl_manager.topology,
                subdevice_id=self.ccl_manager.ccl_sub_device_id,
                ccl_core_grid_offset=(0, self.get_ring_sdpa_core_grid(config_length)[1]),
                persistent_output_buffer_joint_k=persistent_joint_k,
                persistent_output_buffer_joint_v=persistent_joint_v,
                output_concat_heads=concat_out,
                v_heads_in_row=v_in_row,
            )
        else:
            assert (
                not isinstance(sequence_1_length, ttnn.Tensor) and sequence_1_length == q.shape[2]
            ), "sequence_1_length must be an int equal to the sequence length without sequence parallelism"

            spatial, sequence_2 = ttnn.transformer.joint_scaled_dot_product_attention(
                q,
                k,
                v,
                add_q,
                add_k,
                add_v,
                joint_strategy="rear",
                program_config=self.sdpa_program_config,
                compute_kernel_config=self.sdpa_compute_kernel_config,
            )

        if concat_out:  # [B, 1, N, H * D] -> [B, N, H * D]
            spatial = ttnn.reshape(spatial, (spatial.shape[0], spatial.shape[2], spatial.shape[3]))
        else:
            spatial = ttnn.transformer.concatenate_heads(spatial, runtime_rows=runtime_rows)
        if self.to_out is not None:
            spatial = self.to_out(
                x=spatial,
                addcmul_a=addcmul_spatial_residual,
                addcmul_b=addcmul_spatial_gate,
                parallel_config=self.parallel_config,
                core_grid=self.get_core_grid(spatial.shape[-2], self.mesh_device.compute_with_storage_grid_size()),
                persistent_buffer_rows=self.row_capacity,
            )

        if sequence_2 is not None and sequence_2.shape[2] > 0:
            sequence_2 = ttnn.transformer.concatenate_heads(sequence_2, runtime_rows=runtime_rows)
            if self.to_add_out is not None:
                sequence_2 = self.to_add_out(
                    x=sequence_2,
                    addcmul_a=addcmul_prompt_residual,
                    addcmul_b=addcmul_prompt_gate,
                    parallel_config=self.parallel_config,
                    core_grid=self.get_core_grid(
                        sequence_2.shape[-2], self.mesh_device.compute_with_storage_grid_size()
                    ),
                )

        return spatial, sequence_2

    @classmethod
    def spatial_sequence_padding_length(cls, *, length: int, sp_factor: int, k_chunk_size: int = 512) -> int:
        if sp_factor == 1:
            return 0

        divisor = k_chunk_size * sp_factor
        return -length % divisor

    @classmethod
    def pad_spatial_sequence(cls, x: torch.Tensor, /, *, sp_factor: int, k_chunk_size: int = 512) -> torch.Tensor:
        padding_len = cls.spatial_sequence_padding_length(
            length=x.shape[-2], sp_factor=sp_factor, k_chunk_size=k_chunk_size
        )
        return torch.nn.functional.pad(x, (0, 0, 0, padding_len))
