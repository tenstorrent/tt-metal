# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

import ttnn
from models.common.utility_functions import is_blackhole

from ....layers.linear import ColParallelLinear, LoRAColParallelLinear
from ....layers.module import Module
from ....layers.normalization import DistributedRMSNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....utils.matmul import get_matmul_config
from ....utils.substate import pop_substate, rename_substate
from ....utils.tensor import bf16_tensor


class WanAttention(Module):
    # Map from (is_blackhole, sp_factor, tp_factor) -> (q_chunk_size, k_chunk_size)
    sdpa_chunk_size_map = {
        (False, 2, 4): (256, 256),
        (False, 8, 4): (256, 256),
        (True, 2, 2): (128, 512),
        (True, 8, 4): (288, 512),
        (True, 32, 4): (224, 512),
    }
    default_sdpa_chunk_size = (256, 256)

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        qk_norm: bool = True,
        eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager | None = None,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
        is_self: bool = True,
        sdpa_chunk_size_overrides: dict | None = None,
        lora_enabled: bool = False,
        row_capacity: int | None = None,
    ) -> None:
        """`row_capacity` is the maximum number of rows per device of the spatial input (a multiple of
        32). If set, the norms, head split and merge, gathers and both attentions take the row count
        at run time, so one program and one set of buffers serve all row counts up to it. The
        self-attention then needs `N` as a device tensor. If None, programs are created per row
        count."""
        super().__init__()

        assert dim % num_heads == 0
        self.row_capacity = row_capacity
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps

        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config
        self.is_self = is_self

        self.n_local_heads = self.num_heads // self.parallel_config.tensor_parallel.factor

        fsdp_mesh_axis = self.parallel_config.sequence_parallel.mesh_axis if is_fsdp else None

        rms_kwargs = {
            "embedding_dim": dim,
            "norm_eps": eps,
            "norm_elementwise_affine": True,
            "bias": False,
            "mesh_device": mesh_device,
            "mesh_axis": parallel_config.tensor_parallel.mesh_axis,
            "ccl_manager": ccl_manager,
        }

        # In cross-attention, the keys come from the prompt, which has a fixed length.
        self.norm_q = DistributedRMSNorm(**rms_kwargs, row_capacity=row_capacity)
        self.norm_k = DistributedRMSNorm(**rms_kwargs, row_capacity=row_capacity if is_self else None)

        col_parallel_kwargs = {
            "bias": True,
            "mesh_device": mesh_device,
            "mesh_axis": parallel_config.tensor_parallel.mesh_axis,
            "fsdp_mesh_axis": fsdp_mesh_axis,
            "ccl_manager": ccl_manager,
        }
        ColCls = LoRAColParallelLinear if lora_enabled else ColParallelLinear

        if is_self:
            # Fused QKV for self-attention: single matmul split into 3 outputs
            self.to_qkv = ColCls(
                dim,
                3 * dim,
                chunks=3,
                **col_parallel_kwargs,
            )
        else:
            # Cross-attention: Q from spatial, K/V from prompt
            self.to_q = ColCls(dim, dim, **col_parallel_kwargs)
            # Fused KV: single matmul split into 2 outputs
            self.to_kv = ColCls(
                dim,
                2 * dim,
                chunks=2,
                **col_parallel_kwargs,
            )

        self.to_out = ColCls(
            dim,
            dim,
            bias=True,
            mesh_device=mesh_device,
            mesh_axis=parallel_config.tensor_parallel.mesh_axis,
            fsdp_mesh_axis=fsdp_mesh_axis,
            ccl_manager=ccl_manager,
        )

        self.dummy_joint_input = bf16_tensor(torch.zeros((1, self.n_local_heads, 0, self.head_dim)), device=mesh_device)

        full_grid = self.mesh_device.compute_with_storage_grid_size()
        self.sdpa_program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=full_grid,
            q_chunk_size=256,
            k_chunk_size=256,
            exp_approx_mode=False,  # NOTE: False is more correct
            min_blocked_pack_tiles=2,
        )

        self.sdpa_worker_grid = (full_grid.x - 1, full_grid.y)  # Reserve last column for CCL
        chunk_lookup = {**self.sdpa_chunk_size_map, **(sdpa_chunk_size_overrides or {})}
        ring_sdpa_chunk_size = chunk_lookup.get(
            (
                is_blackhole(),
                self.parallel_config.sequence_parallel.factor,
                self.parallel_config.tensor_parallel.factor,
            ),
            self.default_sdpa_chunk_size,
        )

        self.ring_sdpa_program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.sdpa_worker_grid,
            q_chunk_size=ring_sdpa_chunk_size[0],
            k_chunk_size=ring_sdpa_chunk_size[1],
            exp_approx_mode=False,  # NOTE: False is more correct
            min_blocked_pack_tiles=2,
        )

        # exp_ring_joint_sdpa runs Ring only; an SP axis that doesn't ring uses ring_joint_sdpa.
        self.use_exp_ring_sdpa = (
            self.parallel_config.tensor_parallel.factor == 4
            and self.parallel_config.sequence_parallel.factor == 32
            and self.ccl_manager.get_topology(self.parallel_config.sequence_parallel.mesh_axis) == ttnn.Topology.Ring
        )

        if self.use_exp_ring_sdpa:
            self.exp_ring_sdpa_program_config = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=full_grid,
                q_chunk_size=ring_sdpa_chunk_size[0],
                k_chunk_size=ring_sdpa_chunk_size[1],
                exp_approx_mode=False,
                min_blocked_pack_tiles=2,
            )

        self.sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,  # NOTE: Set to True if there's a correctness issue
        )
        # SDPA supports runtime sequence lengths only with fp32 accumulation.
        self.sdpa_runtime_seq_len_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )

        self.rope_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        device_grid = self.mesh_device.compute_with_storage_grid_size()
        self.core_grid = ttnn.CoreGrid(x=device_grid.x, y=device_grid.y)

        self.mm_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "to_out.0", "to_out")

        def _interleave_heads(tensors: list[torch.Tensor]):
            """Interleave weight/bias tensors so column-parallel fracturing assigns correct heads per device.

            Each tensor has out-dim = num_heads * head_dim.  We interleave them on the heads
            axis so that after TP column-sharding each device gets the right heads from every tensor.

            Args:
                tensors: list of tensors in [out, in] PyTorch convention (or [out, 1] for bias).
            Returns:
                Merged tensor in [out, in] PyTorch convention.
            """
            n_dev = self.parallel_config.tensor_parallel.factor
            # Transpose to [in, out]
            tensors = [t.T for t in tensors]
            # Reshape out dim to [in, n_dev, n_local_heads, head_dim]
            tensors = [t.reshape(t.shape[0], n_dev, self.n_local_heads, self.head_dim) for t in tensors]
            # Concatenate on the heads dim so each device shard gets its own heads from every tensor
            merged = torch.cat(tensors, dim=2)  # [in, n_dev, len(tensors)*n_local_heads, head_dim]
            merged = merged.reshape(merged.shape[0], len(tensors) * self.num_heads * self.head_dim)
            # Transpose back to [out, in] PyTorch convention
            return merged.T

        if self.is_self:
            # Merge separate to_q, to_k, to_v weights into fused to_qkv
            q_state = pop_substate(state, "to_q")
            k_state = pop_substate(state, "to_k")
            v_state = pop_substate(state, "to_v")

            state["to_qkv.weight"] = _interleave_heads([q_state["weight"], k_state["weight"], v_state["weight"]])
            if "bias" in q_state:
                bias = _interleave_heads(
                    [q_state["bias"].unsqueeze(-1), k_state["bias"].unsqueeze(-1), v_state["bias"].unsqueeze(-1)]
                )
                state["to_qkv.bias"] = bias.squeeze(-1)
        else:
            # Merge separate to_k, to_v weights into fused to_kv
            k_state = pop_substate(state, "to_k")
            v_state = pop_substate(state, "to_v")

            state["to_kv.weight"] = _interleave_heads([k_state["weight"], v_state["weight"]])
            if "bias" in k_state:
                bias = _interleave_heads([k_state["bias"].unsqueeze(-1), v_state["bias"].unsqueeze(-1)])
                state["to_kv.bias"] = bias.squeeze(-1)

    def _gather_tp(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Gathers `x` on the TP axis along its last dim."""
        tp_axis = self.parallel_config.tensor_parallel.mesh_axis
        if self.row_capacity is None:
            return self.ccl_manager.all_gather_persistent_buffer(x, dim=3, mesh_axis=tp_axis)
        # Not the persistent-buffer gather: it returns its buffer as the output, so it would need a
        # buffer pair per row count.
        return self.ccl_manager.all_gather(
            x, dim=3, mesh_axis=tp_axis, use_hyperparams=True, hyperparam_rows=self.row_capacity
        )

    def _to_out_fused_addcmul(
        self,
        x: ttnn.Tensor,
        addcmul_residual: ttnn.Tensor,
        addcmul_gate: ttnn.Tensor,
        compute_kernel_config=None,
        parallel_config=None,
        dtype=None,
    ) -> ttnn.Tensor:
        """Fused to_out projection + addcmul: output = residual + (matmul(x, W) + bias) * gate."""
        to_out = self.to_out

        # Reads to_out.weight.data directly, so runtime-mode LoRA (which keeps
        # the delta in self._runtime_A/B) would silently no-op. Fuse mode is
        # fine — the delta lives in weight.data.
        if getattr(to_out, "lora_mode", None) == "runtime" and getattr(to_out, "is_lora_active", False):
            raise RuntimeError(
                "runtime LoRA mode is incompatible with WanAttention._to_out_fused_addcmul; "
                "construct to_out with lora_mode='fuse'"
            )

        # Handle FSDP weight gathering (mirrors ColParallelLinear.forward)
        if to_out.fsdp_mesh_axis is not None and to_out.mesh_device.shape[to_out.fsdp_mesh_axis] > 1:
            unsqueezed_weight = ttnn.unsqueeze_to_4D(to_out.weight.data)
            weight = self.ccl_manager.all_gather_persistent_buffer(
                unsqueezed_weight, dim=2, mesh_axis=to_out.fsdp_mesh_axis
            )
            weight = ttnn.reshape(weight, (weight.shape[-2], weight.shape[-1]))
        else:
            weight = to_out.weight.data

        if parallel_config is not None and parallel_config.tensor_parallel.factor > 1:
            M, K, N = self.row_capacity or x.padded_shape[-2], weight.padded_shape[-2], weight.padded_shape[-1]
            full_grid = self.mesh_device.compute_with_storage_grid_size()
            core_grid = ttnn.CoreCoord(full_grid.x, full_grid.y - 1)
            matmul_config = get_matmul_config(M, K, N, core_grid)

            ag_persistent_buffer = self.ccl_manager.get_ag_ping_pong_buffer(
                x.shape, 3, parallel_config.tensor_parallel.mesh_axis, dtype=x.get_dtype(), rows=self.row_capacity
            )
            ag_global_semaphores = self.ccl_manager.get_ag_ping_pong_semaphore(
                parallel_config.tensor_parallel.mesh_axis
            )
            output = ttnn.experimental.all_gather_minimal_matmul_async(
                input_tensor=x,
                weight_tensor=weight,
                bias_tensor=to_out.bias.data if to_out.bias is not None else None,
                config=matmul_config,
                compute_kernel_config=compute_kernel_config or to_out.compute_config,
                persistent_output_buffer=ag_persistent_buffer,
                multi_device_global_semaphore=ag_global_semaphores,
                num_links=self.ccl_manager.num_links,
                topology=self.ccl_manager.get_topology(parallel_config.tensor_parallel.mesh_axis),
                cluster_axis=parallel_config.tensor_parallel.mesh_axis,
                barrier_semaphore=None,
                force_transpose=True,
                num_workers_per_link=full_grid.x // self.ccl_manager.num_links,
                num_buffers_per_channel=48 if not is_blackhole() else 24,
                scalar=1.0,
                addcmul_input_tensor1=addcmul_residual,
                addcmul_input_tensor2=addcmul_gate,
                dtype=dtype,
            )[0]
        else:
            M, K, N_out = self.row_capacity or x.padded_shape[-2], x.padded_shape[-1], weight.padded_shape[-1]
            core_grid = self.mesh_device.compute_with_storage_grid_size()
            matmul_config = get_matmul_config(M, K, N_out, core_grid)

            output = ttnn.experimental.dit_minimal_matmul_addcmul_fused(
                x,
                weight,
                1.0,  # scalar
                addcmul_residual,
                addcmul_gate,
                bias_tensor=to_out.bias.data if to_out.bias is not None else None,
                config=matmul_config,
                compute_kernel_config=compute_kernel_config or to_out.compute_config,
                dtype=dtype,
            )
        return output

    def forward(
        self,
        spatial_1BND: ttnn.Tensor,
        N: int | ttnn.Tensor,
        prompt_1BLP: ttnn.Tensor | None = None,
        cross_attn_mask: ttnn.Tensor | None = None,
        rope_cos: ttnn.Tensor | None = None,
        rope_sin: ttnn.Tensor | None = None,
        trans_mat: ttnn.Tensor | None = None,
        addcmul_residual: ttnn.Tensor | None = None,
        addcmul_gate: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """
        spatial_1BND: fractured N on SP, fracturd D on TP
        prompt_1BLP: replicated on SP, replicated D on TP (optional)
        cross_attn_mask: (optional, cross-attn only) mask for SDPA, shape [B|1, nqh|1, Sq, Sk].
            Must be TILE layout, bf16/bfp8/bfp4 dtype, on device in DRAM.
        rope_cos: fractured on SP, TP
        rope_sin: fractured on SP, TP
        trans_mat: replicated
        addcmul_residual: (optional) residual tensor for fused matmul+addcmul (self-attn only)
        addcmul_gate: (optional) gate tensor for fused matmul+addcmul (self-attn only)

        If prompt_1BLP is not provided, run self-attention.
        Otherwise, run cross-attention on prompt.

        When addcmul_residual and addcmul_gate are both provided (self-attention only),
        the to_out projection and residual addcmul are fused into a single op:
            output = addcmul_residual + to_out(attn_output) * addcmul_gate

        Outputs:
        spatial_1BND: fractured N on SP, fractured D on TP
        """

        if rope_cos is not None:
            # If ROPE is given, this is self-attention
            assert rope_sin is not None
            assert trans_mat is not None
            assert prompt_1BLP is None

        use_nonfused_agmm = (self.ccl_manager.topology == ttnn.Topology.Linear) and (
            self.parallel_config.tensor_parallel.factor > 1
        )
        if use_nonfused_agmm:
            spatial_1BND = self._gather_tp(spatial_1BND)

        runtime_rows = self.row_capacity is not None
        if self.is_self:
            # Fused QKV matmul with split output for self-attention
            q_1BNF, k_1BNF, v_1BNF = self.to_qkv(
                spatial_1BND,
                compute_kernel_config=self.mm_compute_kernel_config,
                parallel_config=None if use_nonfused_agmm else self.parallel_config,
                persistent_buffer_rows=self.row_capacity,
                config_rows=self.row_capacity,
            )
        else:
            # Cross-attention: Q from spatial, fused KV from prompt
            assert prompt_1BLP is not None
            kv_input = prompt_1BLP
            q_1BNF = self.to_q(
                spatial_1BND,
                compute_kernel_config=self.mm_compute_kernel_config,
                parallel_config=None if use_nonfused_agmm else self.parallel_config,
                persistent_buffer_rows=self.row_capacity,
                config_rows=self.row_capacity,
            )
            k_1BNF, v_1BNF = self.to_kv(kv_input, compute_kernel_config=self.mm_compute_kernel_config)

        # Set norm output dtype to the input dtype required for ring self-attn.
        sdpa_input_dtype = getattr(self, "_sdpa_input_dtype", None)
        use_ring_sdpa = self.parallel_config.sequence_parallel.factor > 1
        norm_output_dtype = sdpa_input_dtype if (use_ring_sdpa and prompt_1BLP is None) else None

        # Norm spatial before splitting heads
        q_BHNE = self.norm_q(
            q_1BNF,
            num_heads_per_device=self.n_local_heads,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            trans_mat=trans_mat,
            dtype=norm_output_dtype,
        )
        k_BHNE = self.norm_k(
            k_1BNF,
            num_heads_per_device=self.n_local_heads,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            trans_mat=trans_mat,
            dtype=norm_output_dtype,
        )

        def create_heads(inp):
            out, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                inp,
                num_heads=self.n_local_heads,
                num_kv_heads=0,
                transpose_k_heads=False,
                runtime_rows=runtime_rows and self.is_self,
            )
            return out

        v_BHNE = create_heads(v_1BNF)

        if prompt_1BLP is None:
            # Self attention
            if self.parallel_config.sequence_parallel.factor > 1:
                # Q and K already cast by norm kernel; cast V and dummy joint inputs to match
                dummy_joint = self.dummy_joint_input
                if sdpa_input_dtype is not None:
                    if v_BHNE.dtype != sdpa_input_dtype:
                        v_BHNE = ttnn.typecast(v_BHNE, sdpa_input_dtype, runtime_rows=runtime_rows)
                    if dummy_joint.dtype != sdpa_input_dtype:
                        dummy_joint = ttnn.typecast(dummy_joint, sdpa_input_dtype)

                # HACK: pass null joint inputs to take advantage of ring attention, even though this is self-attention.
                if runtime_rows:
                    spatial_BHNE = self._ring_sdpa_dynamic(q_BHNE, k_BHNE, v_BHNE, logical_n=N)
                elif self.use_exp_ring_sdpa:
                    spatial_BHNE, prompt_BHLE, _lse = ttnn.transformer.exp_ring_joint_scaled_dot_product_attention(
                        q_BHNE,
                        k_BHNE,
                        v_BHNE,
                        dummy_joint,
                        dummy_joint,
                        dummy_joint,
                        persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(
                            k_BHNE.shape, 2, self.parallel_config.sequence_parallel.mesh_axis, dtype=k_BHNE.dtype
                        ),
                        persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(
                            v_BHNE.shape, 2, self.parallel_config.sequence_parallel.mesh_axis, dtype=v_BHNE.dtype
                        ),
                        joint_strategy="rear",
                        logical_n=N,
                        program_config=self.exp_ring_sdpa_program_config,
                        compute_kernel_config=self.sdpa_compute_kernel_config,
                        dim=2,
                        multi_device_global_semaphore=self.ccl_manager.get_exp_ring_ping_pong_semaphore(
                            self.parallel_config.sequence_parallel.mesh_axis
                        ),
                        num_links=self.ccl_manager.num_links,
                        cluster_axis=self.parallel_config.sequence_parallel.mesh_axis,
                        mesh_device=self.mesh_device,
                        topology=self.ccl_manager.get_topology(self.parallel_config.sequence_parallel.mesh_axis),
                        subdevice_id=self.ccl_manager.ccl_sub_device_id,
                        num_workers_per_link=5,
                        num_buffers_per_channel=32,
                    )
                else:
                    spatial_BHNE, prompt_BHLE, _lse = ttnn.transformer.ring_joint_scaled_dot_product_attention(
                        q_BHNE,
                        k_BHNE,
                        v_BHNE,
                        dummy_joint,
                        dummy_joint,
                        dummy_joint,
                        persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(
                            k_BHNE.shape, 2, self.parallel_config.sequence_parallel.mesh_axis, dtype=k_BHNE.dtype
                        ),
                        persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(
                            v_BHNE.shape, 2, self.parallel_config.sequence_parallel.mesh_axis, dtype=v_BHNE.dtype
                        ),
                        joint_strategy="rear",
                        logical_n=N,
                        program_config=self.ring_sdpa_program_config,
                        compute_kernel_config=self.sdpa_compute_kernel_config,
                        dim=2,
                        multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(
                            self.parallel_config.sequence_parallel.mesh_axis
                        ),
                        num_links=self.ccl_manager.num_links,
                        cluster_axis=self.parallel_config.sequence_parallel.mesh_axis,
                        mesh_device=self.mesh_device,
                        topology=self.ccl_manager.get_topology(self.parallel_config.sequence_parallel.mesh_axis),
                        subdevice_id=self.ccl_manager.ccl_sub_device_id,
                        ccl_core_grid_offset=(self.sdpa_worker_grid[0], 0),
                        use_column_major_ccl=True,
                    )
            else:
                spatial_BHNE = ttnn.transformer.scaled_dot_product_attention(
                    q_BHNE,
                    k_BHNE,
                    v_BHNE,
                    is_causal=False,
                    program_config=self.sdpa_program_config,
                    compute_kernel_config=self._sdpa_compute_kernel_config(runtime_rows),
                    runtime_seq_len=runtime_rows,
                )
        else:
            # Cross attention
            assert not (runtime_rows and cross_attn_mask is not None), "row_capacity takes no cross_attn_mask"
            spatial_BHNE = ttnn.transformer.scaled_dot_product_attention(
                q_BHNE,
                k_BHNE,
                v_BHNE,
                is_causal=False,
                attn_mask=cross_attn_mask,
                program_config=self.sdpa_program_config,
                compute_kernel_config=self._sdpa_compute_kernel_config(runtime_rows),
                runtime_seq_len=runtime_rows,
            )

        spatial_1BND = ttnn.transformer.concatenate_heads(spatial_BHNE, runtime_rows=runtime_rows)
        spatial_1BND = ttnn.unsqueeze(spatial_1BND, 0)

        if use_nonfused_agmm:
            # Gather spatial on TP axis before projection
            spatial_1BND = self._gather_tp(spatial_1BND)

        if addcmul_residual is not None and addcmul_gate is not None:
            # Fused to_out projection + addcmul (self-attention only)
            spatial_1BND = self._to_out_fused_addcmul(
                spatial_1BND,
                addcmul_residual,
                addcmul_gate,
                compute_kernel_config=self.mm_compute_kernel_config,
                parallel_config=None if use_nonfused_agmm else self.parallel_config,
            )
        else:
            spatial_1BND = self.to_out(
                spatial_1BND,
                compute_kernel_config=self.mm_compute_kernel_config,
                parallel_config=None if use_nonfused_agmm else self.parallel_config,
                persistent_buffer_rows=self.row_capacity,
                config_rows=self.row_capacity,
            )

        return spatial_1BND

    def _sdpa_compute_kernel_config(self, runtime_seq_len: bool) -> ttnn.DeviceComputeKernelConfig:
        return self.sdpa_runtime_seq_len_compute_kernel_config if runtime_seq_len else self.sdpa_compute_kernel_config

    def _ring_sdpa_dynamic(
        self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, *, logical_n: ttnn.Tensor
    ) -> ttnn.Tensor:
        """Ring self-attention with the token count passed at run time.

        With `dynamic_local_n`, the rows per device are not part of the program, so one program and
        one pair of K/V gather buffers serve all token counts up to `row_capacity` rows per device.
        `logical_n` is the token count as a one-element uint32 device tensor. Each device holds whole
        tiles of rows; only the tail of the last device is padding.
        """
        sp_axis = self.parallel_config.sequence_parallel.mesh_axis
        capacity = self.row_capacity * self.parallel_config.sequence_parallel.factor
        out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            q,
            k,
            v,
            None,
            None,
            None,
            persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(
                k.shape, 2, sp_axis, dtype=k.dtype, capacity=capacity
            ),
            persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(
                v.shape, 2, sp_axis, dtype=v.dtype, capacity=capacity
            ),
            joint_strategy="rear",
            logical_n=logical_n,
            program_config=self.ring_sdpa_program_config,
            compute_kernel_config=self.sdpa_compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
            num_links=self.ccl_manager.num_links,
            cluster_axis=sp_axis,
            mesh_device=self.mesh_device,
            topology=self.ccl_manager.topology,
            subdevice_id=self.ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(self.sdpa_worker_grid[0], 0),
            use_column_major_ccl=True,
            dynamic_local_n=True,
        )
        return out
