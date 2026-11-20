# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Attention: `MoonViTEncoderLayer.attention_qkvpacked` in the reference.

wqkv, written as three tensors q, k, v (`minimal_matmul_split`) -> each split into 12 heads of 128 on its
own (`nlp_create_qkv_heads` with no KV heads) -> RoPE on q and k (`rotary_embedding_llama`, see
`rope.py`) -> non-causal ring attention over the sequence split along `sp_axis`
(`ring_joint_scaled_dot_product_attention`, `logical_n` masking the padding) -> merge heads
(`nlp_concat_heads`) -> wo. Scale is `head_dim ** -0.5`.

Splitting q, k and v separately lets the q and k heads go to L1, where RoPE reads them and writes its
output to DRAM for the ring attention, instead of a DRAM round trip between the head split and RoPE.
v's heads go straight to DRAM. The outputs are the same as splitting the fused qkv tensor.

`logical_n` is a device tensor ([1, 1, 1, 1] uint32), not an int. As an int the op compiles it
into the kernel and its program cache key, so every image size would build new programs and could
not replay one trace. The tensor is read on device each call.

The ring attention runs on all but the last column of the worker grid; the last column runs the
K/V all-gather that feeds it (`ccl_core_grid_offset`, column-major CCL cores). Q chunks of 192 rows
and K chunks of 512, picked by sweeping both on a LoudBox ring at production shapes, with real patch
counts from 1,024 to 67,320. Both divide every chip's share of the padded sequence. With fp32
accumulation, K chunks of 512 fit a Blackhole core's L1 only with Q chunks of at most 192 rows, and K
chunks of 1024 do not fit with any Q chunk size swept.
"""

from __future__ import annotations

import ttnn

from .linear import Linear
from .model_config import WO_BLOCKS, WQKV_SPLIT_BLOCKS, MoonViTConfig, VisionParallel, sdpa_kernel_config
from .module import Module
from .rope import RopeTensors

Q_CHUNK_SIZE = 192
K_CHUNK_SIZE = 512


class TT_Vision_Attention(Module):
    def __init__(
        self,
        config: MoonViTConfig,
        *,
        mesh_device: ttnn.MeshDevice,
        parallel: VisionParallel,
        compute_kernel_config,
        ccl_slot: int = 0,
    ) -> None:
        """`compute_kernel_config` is for wqkv and wo; the attention op uses `sdpa_kernel_config`. `ccl_slot`
        picks the ring attention semaphores and K/V gather buffers (`ccl.ccl_slot_for_layer`)."""
        super().__init__()
        self.config = config
        self.mesh_device = mesh_device
        self.parallel = parallel
        self.ccl_slot = ccl_slot
        self.scale = config.head_dim**-0.5
        kwargs = dict(bias=config.attn_bias, mesh_device=mesh_device, compute_kernel_config=compute_kernel_config)
        self.wqkv = Linear(
            config.hidden_size,
            3 * config.qkv_hidden_size,
            blocks=WQKV_SPLIT_BLOCKS,
            output_chunks=3,  # q, k, v
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **kwargs,
        )
        # fp32 out: added to the fp32 residual stream (vision_block.py). L1 out: the residual add reads it
        # right after.
        self.wo = Linear(
            config.qkv_hidden_size,
            config.hidden_size,
            output_dtype=ttnn.float32,
            blocks=WO_BLOCKS,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            **kwargs,
        )
        # Built on the first forward: they read the device, and construction stays device-free
        # (test_module.py builds the tree on a stand-in device).
        self._sdpa_compute_kernel_config = None
        self._program_config: ttnn.SDPAProgramConfig | None = None
        self._ccl_core_grid_offset: ttnn.CoreCoord | None = None

    def _sdpa_grid(self) -> tuple[ttnn.SDPAProgramConfig, ttnn.CoreCoord]:
        """The SDPA program config on every worker column but the last, and the offset of that last
        column, where the K/V all-gather runs."""
        if self._program_config is None:
            self._sdpa_compute_kernel_config = sdpa_kernel_config(self.mesh_device)
            grid = self.mesh_device.compute_with_storage_grid_size()
            self._ccl_core_grid_offset = ttnn.CoreCoord(grid.x - 1, 0)
            self._program_config = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x - 1, grid.y),
                q_chunk_size=Q_CHUNK_SIZE,
                k_chunk_size=K_CHUNK_SIZE,
                exp_approx_mode=True,
            )
        return self._program_config, self._ccl_core_grid_offset

    def forward(self, x: ttnn.Tensor, rope: RopeTensors, logical_n: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, rows, hidden_size] -> the same shape, fp32 in L1; rows are this device's shard of the padded,
        window-ordered sequence. `logical_n` holds the real (unpadded) patch count.

        `x` is freed once wqkv has read it: the caller hands it over. It may be in L1, and the ring attention
        needs nearly all of each core's L1 for its circular buffers, so nothing of this layer stays in L1 while
        it runs."""
        if not self.parallel.sp:
            raise ValueError("TT_Vision_Attention needs the sequence split over a ring (sp_factor > 1)")
        q_lin, k_lin, v_lin = self.wqkv(x)  # each [1, 1, rows, qkv_hidden_size], DRAM
        ttnn.deallocate(x)

        # The cos and sin tables are copied to L1 for the two RoPE calls and freed before the ring attention.
        cos = ttnn.to_memory_config(rope.cos, ttnn.L1_MEMORY_CONFIG)
        sin = ttnn.to_memory_config(rope.sin, ttnn.L1_MEMORY_CONFIG)
        rotated = []
        for lin in (q_lin, k_lin):
            heads = self._heads(lin, ttnn.L1_MEMORY_CONFIG)
            rotated.append(
                ttnn.experimental.rotary_embedding_llama(
                    heads, cos, sin, rope.trans_mat, is_decode_mode=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
            )
            ttnn.deallocate(heads)
        q_rot, k_rot = rotated
        ttnn.deallocate(cos)
        ttnn.deallocate(sin)
        v = self._heads(v_lin, ttnn.DRAM_MEMORY_CONFIG)

        attn = self._ring_attention(q_rot, k_rot, v, logical_n)
        ttnn.deallocate(q_rot)
        ttnn.deallocate(k_rot)
        ttnn.deallocate(v)

        merged = ttnn.experimental.nlp_concat_heads(attn, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [1, 1, rows, qkv]
        ttnn.deallocate(attn)
        out = self.wo(merged)
        ttnn.deallocate(merged)
        return out

    def _heads(self, x: ttnn.Tensor, memory_config: ttnn.MemoryConfig) -> ttnn.Tensor:
        """[1, 1, rows, qkv_hidden_size] -> [1, heads, rows, head_dim] in `memory_config`. Frees `x`."""
        heads, *empty = ttnn.experimental.nlp_create_qkv_heads(
            x,
            num_heads=self.config.num_attention_heads,
            num_kv_heads=0,  # heads of x alone; the K and V outputs are empty
            transpose_k_heads=False,
            memory_config=memory_config,
        )
        ttnn.deallocate(x)
        for tensor in empty:
            ttnn.deallocate(tensor)
        return heads

    def _ring_attention(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, logical_n: ttnn.Tensor) -> ttnn.Tensor:
        """Non-causal attention of the local Q rows over the whole ring's K and V, padding masked."""
        ccl = self.parallel.ccl
        sp_axis = self.parallel.sp_axis
        program_config, ccl_core_grid_offset = self._sdpa_grid()
        k_buffer, v_buffer = ccl.ring_attention_buffers(self.ccl_slot, k.shape, 2, sp_axis)
        out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            q,
            k,
            v,
            persistent_output_buffer_k=k_buffer,
            persistent_output_buffer_v=v_buffer,
            joint_strategy="rear",
            logical_n=logical_n,
            program_config=program_config,
            scale=self.scale,
            compute_kernel_config=self._sdpa_compute_kernel_config,
            # Ring joint SDPA ignores compute_kernel_config: FP32 accumulation is the ACCURATE recipe.
            precision=ttnn.SDPAPrecision.ACCURATE
            if self._sdpa_compute_kernel_config is not None and self._sdpa_compute_kernel_config.fp32_dest_acc_en
            else None,
            dim=2,
            multi_device_global_semaphore=ccl.ring_attention_semaphores(self.ccl_slot),
            num_links=ccl.num_links,
            cluster_axis=sp_axis,
            mesh_device=self.mesh_device,
            topology=ccl.topology,
            subdevice_id=ccl.sub_device_id,
            ccl_core_grid_offset=ccl_core_grid_offset,
            use_column_major_ccl=True,
            is_causal=False,
            is_balanced=False,
        )
        return out
