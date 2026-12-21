# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill attention: GQA 64 q / 8 kv heads, head_dim 128, per-head QK RMSNorm, no biases, no sinks.

The mesh is GPT-OSS prefill's: TP=8 on the columns (8 q heads and the 1 kv head they share per chip) and
SP=4 on the rows. The fused ``wqkv`` is regrouped per chip so a column slice holds its 8 q heads, then its
k head, then its v head. Sliding layers (window 512) apply interleaved RoPE after the norms; global layers
use no position embedding and full causal attention. K (after norm and RoPE) and V go into the block-cyclic
SP cache, and every chunk attends through the cache-backed ring SDPA, which carries the sliding halo across
chips and chunks. The chunk's cache slot and start position are device scalars (``ChunkMetadata``) that RoPE,
the cache write and the ring SDPA read on device, so one captured trace replays every chunk of every slot. With the
bounded cache the local layers keep only two chunks in circular slabs, which the ring SDPA reads through the host's
slot and start, so that cache runs eager. With a paged pool (``GptOssKVCache.paged``) a global layer writes the
chunk whole into the block the runtime bound (device scalars ``block_id`` / ``block_start``) and the ring SDPA reads
the slot's blocks through the device page table, both trace-safe.

The input arrives TP-sharded on hidden. Its TP all-gather runs inside the QKV matmul
(``all_gather_minimal_matmul_async``, as DeepSeek V3's dense FFN gathers into gate|up), so the matmul starts on the
local shard while the peers' shards arrive. Its gather buffer and semaphores are shared per mesh and built at
construction, before any trace capture.
"""

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.kda import tp_gather_resources
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata
from models.demos.deepseek_v3_d_p.tt.tt_ffn import (
    FUSED_GATE_UP_K_BLOCKS,
    FUSED_GATE_UP_M_BLOCK,
    FUSED_GATE_UP_MAX_N_BLOCK,
    FUSED_GATE_UP_MUX_BUFFERS,
)
from models.demos.gpt_oss_d_p.tt.attention.dense_sp import dense_sp_attention
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import GptOssKVCache
from models.demos.gpt_oss_d_p.tt.attention.operations import apply_rope, concat_heads, split_qkv_heads_prefill
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

SDPA_CHUNK = 128
# Sliding attention takes only 128-token key chunks.
GLOBAL_SDPA_K_CHUNK = 1024
# 54 packed units fill two 5-row key bands.
GLOBAL_SDPA_Q_CHUNK = 192
# ring_joint::kKSplitMaxCount.
SDPA_MAX_K_SPLITS = 4


def _norm_weight(weight: torch.Tensor) -> torch.Tensor:
    return weight.float().reshape(1, 1, 1, -1)


def sdpa_program_config(mesh_device, is_global, local_heads, seq_len_per_chip):
    """Ring SDPA config: 128-token chunks on sliding layers, packed key bands on global ones."""
    grid = mesh_device.compute_with_storage_grid_size()
    # One column stays free for the ring CCL workers.
    sdpa_grid = ttnn.CoreCoord(grid.x - 1, grid.y)
    q_chunk, k_chunk, k_splits = SDPA_CHUNK, SDPA_CHUNK, 1
    if is_global:
        q_chunk, k_chunk = GLOBAL_SDPA_Q_CHUNK, GLOBAL_SDPA_K_CHUNK
        # Key bands of whole rows of units packing the heads' Q rows.
        units = -(-local_heads * seq_len_per_chip // q_chunk)
        k_splits = min(sdpa_grid.y // -(-units // sdpa_grid.x), SDPA_MAX_K_SPLITS)
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=sdpa_grid,
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        k_splits=k_splits,
        exp_approx_mode=False,
    )


class ErgoAttention:
    def __init__(
        self, mesh_device, config, state_dict, layer_idx, ccl_manager, mesh_config, seq_len_per_chip, cache_path
    ):
        self.mesh_device = mesh_device
        self.config = config
        self.layer_idx = layer_idx
        self.ccl = ccl_manager
        self.mesh_config = mesh_config
        self.is_global = config.is_global(layer_idx)
        self.sliding_window = None if self.is_global else config.sliding_window
        tp = mesh_config.tp
        hd = config.head_dim
        q_heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
        assert kv_heads == tp, f"one kv head per TP chip: {kv_heads} kv heads, TP={tp}"
        self.local_heads = q_heads // tp

        wqkv = wo = q_norm = k_norm = None
        if state_dict:
            w = state_dict["attention.wqkv.weight"]
            q, k, v = w.split([q_heads * hd, kv_heads * hd, kv_heads * hd], dim=0)
            per_chip = [torch.cat([q.chunk(tp)[c], k.chunk(tp)[c], v.chunk(tp)[c]], dim=0).T for c in range(tp)]
            wqkv = torch.cat(per_chip, dim=-1)[None, None]
            wo = state_dict["attention.wo.weight"].T.contiguous()[None, None]
            q_norm = _norm_weight(state_dict["attention.q_norm.weight"])
            k_norm = _norm_weight(state_dict["attention.k_norm.weight"])

        self.wqkv = ttnn.as_tensor(
            wqkv,
            device=mesh_device,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mesh_config.column_parallel(mesh_device),
            cache_file_name=get_cache_file_name(cache_path, "wqkv"),
        )
        wo = ttnn.as_tensor(
            wo,
            device=mesh_device,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mesh_config.row_parallel(mesh_device),
            cache_file_name=get_cache_file_name(cache_path, "wo"),
        )
        # The fused Wo takes a (K, N) weight.
        self.wo = ttnn.reshape(wo, (wo.shape[-2], wo.shape[-1]))
        self.q_norm, self.k_norm = (
            ttnn.as_tensor(
                t,
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_file_name=get_cache_file_name(cache_path, name),
            )
            for t, name in ((q_norm, "q_norm"), (k_norm, "k_norm"))
        )
        self.norm_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        self.sdpa_program = sdpa_program_config(mesh_device, self.is_global, self.local_heads, seq_len_per_chip)
        grid = mesh_device.compute_with_storage_grid_size()
        self.sdpa_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
        )
        # HiFi3 + fp32 dest: wqkv feeds the KV cache.
        self.qkv_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.wo_compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2)
        # The gather's fabric muxes take the last column.
        qkv_grid = ttnn.CoreCoord(grid.x - 1, grid.y)
        local_k_tiles = config.hidden_size // tp // ttnn.TILE_SIZE
        core_n_tiles = -(-self.wqkv.shape[-1] // ttnn.TILE_SIZE // qkv_grid.x)
        n_block = next(b for b in range(min(core_n_tiles, FUSED_GATE_UP_MAX_N_BLOCK), 0, -1) if core_n_tiles % b == 0)
        links = max(1, min(ccl_manager.num_links, qkv_grid.y // 2))
        self.qkv_gather = dict(
            tp_gather_resources(mesh_device, seq_len_per_chip, config.hidden_size),
            config=ttnn.MinimalMatmulConfig(
                M_block_size=min(FUSED_GATE_UP_M_BLOCK, -(-seq_len_per_chip // ttnn.TILE_SIZE // qkv_grid.y)),
                K_block_size=next(b for b in FUSED_GATE_UP_K_BLOCKS if local_k_tiles % b == 0),
                N_block_size=n_block,
                subblock_h=1,
                subblock_w=next(w for w in (4, 3, 2, 1) if n_block % w == 0),
                compute_with_storage_grid_size=qkv_grid,
            ),
            compute_kernel_config=self.qkv_compute,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            topology=ccl_manager.topology,
            cluster_axis=mesh_config.tp_axis,
            num_links=links,
            num_workers_per_link=-(-qkv_grid.y // links),
            num_buffers_per_channel=FUSED_GATE_UP_MUX_BUFFERS,
            force_transpose=False,
            use_mcast=True,
        )

    def __call__(
        self,
        x,
        rope_mats,
        transformation_mat,
        kv_cache: GptOssKVCache,
        metadata: ChunkMetadata,
        cache_layer: int,
        slot_start: tuple[int, int],
    ) -> ttnn.Tensor:
        """One TP-sharded SP chunk ``x`` [1, 1, chunk/SP, hidden/TP] -> attention output, reduce-scattered over TP."""
        seq_local = x.shape[-2]
        sp = self.mesh_config.sp
        axis = self.mesh_config.sp_axis
        xqkv = ttnn.experimental.all_gather_minimal_matmul_async(
            input_tensor=x, weight_tensor=self.wqkv, **self.qkv_gather
        )[0]
        q, k, v = split_qkv_heads_prefill(xqkv, self.local_heads, 1)
        xqkv.deallocate(True)
        q_normed = ttnn.rms_norm(
            q, weight=self.q_norm, epsilon=self.config.rms_norm_eps, compute_kernel_config=self.norm_compute
        )
        k_normed = ttnn.rms_norm(
            k, weight=self.k_norm, epsilon=self.config.rms_norm_eps, compute_kernel_config=self.norm_compute
        )
        q.deallocate(True)
        k.deallocate(True)
        q, k = q_normed, k_normed
        if not self.is_global:
            start = metadata.actual_start
            q_rot = apply_rope(q, rope_mats, transformation_mat, kv_actual_global=start, cluster_axis=axis)
            k_rot = apply_rope(k, rope_mats, transformation_mat, kv_actual_global=start, cluster_axis=axis)
            q.deallocate(True)
            k.deallocate(True)
            q, k = q_rot, k_rot

        circular = kv_cache.bounded_sliding and not self.is_global
        # Paged global layers write the chunk whole into its block and read through the page table.
        paged = kv_cache.paged and self.is_global
        if kv_cache.bounded_sliding:
            _, layer, num_layers = kv_cache.layer_map[cache_layer]
        else:
            layer, num_layers = cache_layer, kv_cache.num_layers
        cache_k, cache_v = (kv_cache.k_sliding, kv_cache.v_sliding) if circular else (kv_cache.k, kv_cache.v)
        for cache, part in ((cache_k, k), (cache_v, v)):
            cache_chunk = ttnn.typecast(part, cache.dtype)
            part.deallocate(True)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache,
                cache_chunk,
                slot_idx=kv_cache.block_id if paged else metadata.slot_id,
                kv_actual_global=kv_cache.block_start if paged else metadata.actual_start,
                layer_idx=layer,
                num_layers=num_layers,
                cluster_axis=axis,
            )
            cache_chunk.deallocate(True)
        if circular:
            # Circular reads take host ints only.
            slot, start = slot_start
            read = dict(
                kv_actual=start,
                logical_n=start + seq_local * sp,
                cache_global=kv_cache.sliding_capacity,
                circular_kv_cache=True,
                slot_idx=slot * num_layers + layer,
                layer_idx=0,
                num_layers=1,
            )
        else:
            capacity = kv_cache.max_seq_len
            assert capacity > seq_local * sp, "the cache-backed ring SDPA needs a cache longer than one chunk"
            read = dict(
                kv_actual=metadata.actual_start,
                logical_n=capacity,
                cache_global=capacity,
                slot_idx=metadata.slot_id,
                layer_idx=layer,
                num_layers=num_layers,
                page_table=kv_cache.page_table if paged else None,
            )
        out = dense_sp_attention(
            q,
            cache_k,
            cache_v,
            n_kv=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            mesh_device=self.mesh_device,
            ccl_manager=self.ccl,
            program_config=self.sdpa_program,
            compute_kernel_config=self.sdpa_compute,
            scale=self.config.head_dim**-0.5,
            cluster_axis=axis,
            sliding_window_size=self.sliding_window,
            **read,
        )
        q.deallocate(True)
        heads = concat_heads(out)
        out.deallocate(True)
        out = ttnn.experimental.matmul_reduce_scatter_prefill(
            heads,
            self.wo,
            cluster_axis=self.mesh_config.tp_axis,
            scatter_dim=-1,
            topology=self.ccl.topology,
            num_links=self.ccl.num_links,
            compute_kernel_config=self.wo_compute,
            use_column_major_ccl=True,
        )
        heads.deallocate(True)
        return out
