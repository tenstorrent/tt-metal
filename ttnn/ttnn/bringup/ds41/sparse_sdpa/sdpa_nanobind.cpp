// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_nanobind.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "sparse_sdpa.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::bringup::ds41 {

void bind_sdpa(nb::module_& mod) {
    nb::enum_<ttnn::transformer::bringup::ds41::SparseKVFormat>(mod, "SparseKVFormat")
        .value("BF16", ttnn::transformer::bringup::ds41::SparseKVFormat::BF16)
        .value("FP8_E4M3", ttnn::transformer::bringup::ds41::SparseKVFormat::FP8_E4M3)
        .value("SCALED_FP8", ttnn::transformer::bringup::ds41::SparseKVFormat::SCALED_FP8)
        .value("ROW_BFP4", ttnn::transformer::bringup::ds41::SparseKVFormat::ROW_BFP4)
        .value("ROW_BFP8", ttnn::transformer::bringup::ds41::SparseKVFormat::ROW_BFP8);

    ttnn::bind_function<"sparse_sdpa", "ttnn.bringup.ds41.">(
        mod,
        R"doc(
        Sparse MLA prefill (DeepSeek DSA), Blackhole single-chip. softmax(Q@Kᵀ·scale masked)@V over the
        top-k selected latents per query token; V = kv[..., :v_dim]. Masking is baked into `indices`
        (0xFFFFFFFF = masked; sentinels are a contiguous tail). Inputs are ROW-MAJOR DRAM-interleaved.
        K_DIM (the q/kv head dim) is taken from the tensors.

        Args:
            q (ttnn.Tensor):       [1, H, S, K_DIM] bf16 or fp8_e4m3 (H a multiple of 32)
            kv (ttnn.Tensor):      [1, 1, T, K_DIM] bf16/raw fp8, or one packed scaled-FP8 row per token;
                                   interpretation is selected only by `kv_format`, never inferred from width.
                                   The packed DSA row is [512 FP8 | 4 FP32 scales | 64 BF16 RoPE] = 656 bytes.
                                   Every scale must be a power of two from 2^-23 to 2^7: per_token_cast_to_fp8
                                   with round_scale_to_power_of_two=True, every 128-column block's max abs value at
                                   most 448 * 2^7 = 57344. The op does not check this; other scales give
                                   incorrect output.
                                   When cache_batch_idx is set, B may exceed 1 and kv may be ND-sharded.
            indices (ttnn.Tensor): [1, 1, S, TOPK] uint32
            v_dim (int):           width of V (leading v_dim cols of the K_DIM-wide cache); the output width.

        Keyword args:
            kv_format (SparseKVFormat): explicit physical/logical format of `kv`.
            attention_sink (ttnn.Tensor, optional): [1, 1, 1, H] unpadded interleaved ROW_MAJOR BF16
                tensor in DRAM. One scalar per head, shared across tokens. As in classic SDPA, the sink
                is multiplied by scale and contributes only to the softmax denominator. DeepSeek-V4
                sinks are already scaled logits: pass (model_sink / scale).reshape(1, 1, 1, H)
                (scale != 0) to contribute exp(model_sink). Defaults to None.
            scale (float, optional): defaults to K_DIM**-0.5.
            k_chunk_size (int): defaults to 128 (must divide TOPK, multiple of 32).
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional).
            cache_batch_idx (int, optional): select the batch slot of a shared [B, 1, T, K_DIM] kv cache.
                It is a dynamic runtime arg, so changing the slot does not recompile. Changing T also reuses the
                program for a plain interleaved cache, but recompiles for sharded or block-cyclic caches.
            block_cyclic_sp_axis (int, optional): when set (with block_cyclic_chunk_local), `indices` are NATURAL
                token positions and kv is stored block-cyclic across an SP-sharded cache; the kernel remaps each
                index natural->physical page on the fly (no host reorder needed). This is the MESH axis the cache
                was striped over: `sp` is read from the mesh shape on that axis (the op derives it, so it cannot
                disagree with the device). T % sp == 0 required. Both must be set together.
            block_cyclic_chunk_local (int, optional): the per-shard chunk length (chunk_size_global / sp).
                Required iff block_cyclic_sp_axis is set. Cross-checked against q's per-chip seq length: must be
                q_isl or tp*q_isl (tp = mesh_size/sp) — the only two values it can legally take.
            block_cyclic_cache_tp_sharded (bool): True = the cache is striped across ALL sp*tp devices (linear chip =
                sp_coord*tp + tp_coord), so stripes = sp*tp and per-stripe chunk = block_cyclic_chunk_local/tp.
            sub_core_grids (ttnn.CoreRangeSet, optional): restrict work to these cores (default: all cores of the
                first subdevice). Part of the program-cache key.
            memory_config (ttnn.MemoryConfig, optional): interleaved output in DRAM (default) or L1.
            kv_window (ttnn.Tensor, optional): kv_format ROW_BFP4 only (bring-up fork option): [1, 1, Tw, K_DIM] bf16
                ROW_MAJOR rows read by the first k_chunk of each index row; kv then holds bfloat4_b row records
                [B, 1, T, 320] uint8 (K_DIM 512; ttnn.bringup.ds41.ckv_bfp4) read by the rest. Or [1, 1, Tw, 576] uint8
                bfloat8_b row records (ttnn.bringup.ds41.ckv_bfp4(dtype=ttnn.bfloat8_b)), read into bfloat8_b K tiles.
                kv_format ROW_BFP8 (fork option, a window-only layer): kv [1, 1, T, 576] uint8 bfloat8_b row records,
                TOPK == k_chunk_size, no kv_window.
            max_grid (ttnn.CoreCoord, optional): bring-up fork option, default None (the worker grid as above). The
                op runs on the worker grid's cores inside the rectangle (0, 0) .. (max_grid.x - 1, max_grid.y - 1)
                (a Galaxy matmul op's 110-core cap, deepseek_v41_flash_d_p FIX.15): the same program as
                sub_core_grids = those cores.
            kv_lanes (list[ttnn.Tensor], optional), kv_lane_of_chip (list[int], optional): bring-up fork option
                (deepseek_v41_flash_d_p PB.3A, packed prefill), default None (the source program). Each device reads
                its own kv: kv_lanes[kv_lane_of_chip[c]], c its row-major chip index (r * mesh columns + col); every
                lane tensor has kv's shape, dtype and memory config; kv is then ignored. One program per device.
            kv_lane_map_runtime (bool): bring-up fork option (deepseek_v41_flash_d_p PB.9G, chip-aligned packed lanes;
                needs kv_lanes), default False (kv_lane_of_chip is part of the program's key). True: the lane map is a
                runtime value (each device's kv re-bound to its lane's tensor every call): any map reuses the program.
            kv_staging (bool): bring-up fork option (deepseek_v41_flash_d_p SP.2, an A/B switch), default True (the
                plan stages the hot KV blocks where it pays: scaled FP8 rows, ROW_BFP4 records). False: no staging.
        Returns:
            ttnn.Tensor: [1, H, S, v_dim] ROW-MAJOR, interleaved, bf16 (for bf16 and fp8 q).
        )doc",
        &ttnn::transformer::bringup::ds41::sparse_sdpa,
        nb::arg("q").noconvert(),
        nb::arg("kv").noconvert(),
        nb::arg("indices").noconvert(),
        nb::arg("v_dim"),
        nb::kw_only(),
        nb::arg("kv_format"),
        nb::arg("scale") = nb::none(),
        nb::arg("k_chunk_size") = 128,
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("cache_batch_idx") = nb::none(),
        nb::arg("block_cyclic_sp_axis") = nb::none(),
        nb::arg("block_cyclic_chunk_local") = nb::none(),
        nb::arg("block_cyclic_cache_tp_sharded") = false,
        nb::arg("attention_sink") = nb::none(),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("kv_window") = nb::none(),
        nb::arg("max_grid") = nb::none(),
        nb::arg("kv_lanes") = nb::none(),
        nb::arg("kv_lane_of_chip") = nb::none(),
        nb::arg("kv_lane_map_runtime") = false,
        nb::arg("kv_staging") = true);
}

}  // namespace ttnn::operations::bringup::ds41
