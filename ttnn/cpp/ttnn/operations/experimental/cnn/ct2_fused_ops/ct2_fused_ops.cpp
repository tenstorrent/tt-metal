// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_fused_ops.hpp"
#include "device/ct2_fused_ops_device_operation.hpp"
#include <cstring>
#include <span>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_coord.hpp>

namespace ttnn::experimental {

ttnn::Tensor ct2_swiglu(
    const Tensor& g_raw,
    const Tensor& u,
    bool fused_gu,
    bool out_bfp8,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& bias_g,
    const std::optional<Tensor>& bias_u,
    bool mul_only) {
    auto mem_cfg = memory_config.value_or(g_raw.memory_config());
    return ttnn::prim::ct2_swiglu(g_raw, u, fused_gu, out_bfp8, in_place, mem_cfg, bias_g, bias_u, mul_only);
}

ttnn::Tensor ct2_glu_mask(
    const Tensor& a,
    const Tensor& b_raw,
    const Tensor& lengths,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t len_offset,
    bool fused_ab,
    const std::optional<MemoryConfig>& memory_config) {
    auto mem_cfg = memory_config.value_or(a.memory_config());
    return ttnn::prim::ct2_glu_mask(a, b_raw, lengths, batch_size, seq_len, len_offset, fused_ab, mem_cfg);
}

ttnn::Tensor ct2_add_rms_norm(
    const Tensor& x,
    const Tensor& delta,
    const Tensor& weight,
    float eps,
    bool out_bfp8,
    const std::optional<MemoryConfig>& memory_config) {
    auto mem_cfg = memory_config.value_or(x.memory_config());
    return ttnn::prim::ct2_add_rms_norm(x, delta, weight, eps, out_bfp8, mem_cfg);
}

ttnn::Tensor ct2_sub_dw1(
    const Tensor& input,
    const Tensor& lengths,
    const Tensor& w_packed,
    const Tensor& e_sel,
    const Tensor& pw1_w,
    const Tensor& pw1_b,
    uint32_t batch_size,
    uint32_t input_height,
    const std::optional<MemoryConfig>& memory_config) {
    auto mem_cfg = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    return ttnn::prim::ct2_sub_dw1(input, lengths, w_packed, e_sel, pw1_w, pw1_b, batch_size, input_height, mem_cfg);
}

ttnn::Tensor ct2_scatter_kv(const Tensor& src, const Tensor& dst, const Tensor& slots) {
    return ttnn::prim::ct2_scatter_kv(src, dst, slots);
}

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> ct2_qkv_norm_rope(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    float eps,
    bool out_bfp8,
    const std::optional<MemoryConfig>& memory_config) {
    auto mem_cfg = memory_config.value_or(qkv.memory_config());
    return ttnn::prim::ct2_qkv_norm_rope(
        qkv, qn_w, kn_w, cos, sin, trans_mat, batch_size, num_heads, seq_len, eps, out_bfp8, mem_cfg);
}

std::vector<ttnn::Tensor> ct2_dec_qkv_norm_rope_shard(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    bool use_rope,
    float eps,
    const MemoryConfig& memory_config,
    const std::optional<Tensor>& self_k_cache,
    const std::optional<Tensor>& self_v_cache,
    const std::optional<Tensor>& cur_pos) {
    return ttnn::prim::ct2_dec_qkv_norm_rope_shard(
        qkv, qn_w, kn_w, cos, sin, trans_mat, batch_size, num_heads, num_kv_heads, use_rope, eps, memory_config,
        self_k_cache, self_v_cache, cur_pos);
}

ttnn::Tensor ct2_dec_concat_heads(
    const Tensor& attn,
    uint32_t batch_size,
    uint32_t num_heads,
    const std::optional<MemoryConfig>& memory_config) {
    auto mem_cfg = memory_config.value_or(attn.memory_config());
    return ttnn::prim::ct2_dec_concat_heads(attn, batch_size, num_heads, mem_cfg);
}

std::tuple<ttnn::Tensor, ttnn::Tensor> ct2_cross_kv_norm_scatter(
    const Tensor& kv,
    const Tensor& k_norm_w,
    const Tensor& slots,
    const Tensor& cross_k_cache,
    const Tensor& cross_v_cache,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    float eps,
    const std::optional<MemoryConfig>& memory_config) {
    auto mem_cfg = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    return ttnn::prim::ct2_cross_kv_norm_scatter(
        kv, k_norm_w, slots, cross_k_cache, cross_v_cache, batch_size, num_heads, seq_len, eps, mem_cfg);
}

ttnn::Tensor ct2_argmax_feedback(
    const Tensor& logits,
    const Tensor& toks_out,
    const Tensor& cur_pos,
    const Tensor& rope_idx,
    const Tensor& row_indices,
    uint32_t batch_size,
    bool update_pos,
    bool use_row_indices) {
    return ttnn::prim::ct2_argmax_feedback(
        logits, toks_out, cur_pos, rope_idx, row_indices, batch_size, update_pos, use_row_indices);
}

ttnn::Tensor ct2_enc_concat_heads(
    const Tensor& attn, const std::optional<MemoryConfig>& memory_config) {
    auto mem_cfg = memory_config.value_or(attn.memory_config());
    return ttnn::prim::ct2_enc_concat_heads(attn, mem_cfg);
}

ttnn::Tensor ct2_build_enc_masks(
    const Tensor& lengths,
    const Tensor& row_mask,
    const Tensor& attn_mask_small,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t len_offset) {
    return ttnn::prim::ct2_build_enc_masks(lengths, row_mask, attn_mask_small, batch_size, seq_len, len_offset);
}

std::vector<ttnn::Tensor> ct2_pf_qkv_norm_rope_scatter(
    const Tensor& qkv,
    const Tensor& qn_w,
    const Tensor& kn_w,
    const Tensor& cos,
    const Tensor& sin,
    const Tensor& trans_mat,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    bool use_rope,
    float eps,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& slots,
    const std::optional<Tensor>& self_k_cache,
    const std::optional<Tensor>& self_v_cache) {
    auto mem_cfg = memory_config.value_or(qkv.memory_config());
    return ttnn::prim::ct2_pf_qkv_norm_rope_scatter(
        qkv, qn_w, kn_w, cos, sin, trans_mat, batch_size, num_heads, num_kv_heads, use_rope, eps, mem_cfg,
        slots, self_k_cache, self_v_cache);
}

std::vector<uint32_t> ct2_read_u32_direct(const Tensor& tensor) {
    const auto& mesh_buf = tensor.device_storage().get_mesh_buffer();
    auto* dev_buf = mesh_buf.get_device_buffer(tt::tt_metal::distributed::MeshCoordinate(0, 0));
    TT_FATAL(dev_buf != nullptr, "ct2_read_u32_direct: device buffer at (0, 0) is null");
    std::vector<uint32_t> out;
    tt::tt_metal::detail::ReadFromBuffer(*dev_buf, out);
    return out;
}

void ct2_write_host_direct(uint64_t src_ptr, size_t num_bytes, const Tensor& dst_tensor, uint32_t cq_id) {
    const auto& mesh_buf = dst_tensor.device_storage().get_mesh_buffer();
    TT_FATAL(num_bytes == mesh_buf.size(), "ct2_write_host_direct: {} != {}", num_bytes, mesh_buf.size());
    auto* mesh_dev = mesh_buf.device();
    auto& cq = mesh_dev->mesh_command_queue(cq_id);
    cq.enqueue_write_shard_to_sub_grid(
        mesh_buf,
        reinterpret_cast<const void*>(src_ptr),
        tt::tt_metal::distributed::MeshCoordinateRange(mesh_dev->shape()),
        /*blocking=*/false);
}

void ct2_write_host_pcie(uint64_t src_ptr, size_t num_bytes, const Tensor& dst_tensor) {
    const auto& mesh_buf = dst_tensor.device_storage().get_mesh_buffer();
    TT_FATAL(num_bytes == mesh_buf.size(), "ct2_write_host_pcie: {} != {}", num_bytes, mesh_buf.size());
    auto* dev_buf = mesh_buf.get_device_buffer(tt::tt_metal::distributed::MeshCoordinate(0, 0));
    TT_FATAL(dev_buf != nullptr, "ct2_write_host_pcie: device buffer at (0, 0) is null");
    const uint8_t* src = reinterpret_cast<const uint8_t*>(src_ptr);
    auto* device = dev_buf->device();
    const size_t page_size = dev_buf->page_size();
    const size_t aligned_page_size = dev_buf->aligned_page_size();
    const size_t num_pages = dev_buf->num_pages();
    const size_t num_banks = device->allocator()->get_num_banks(dev_buf->buffer_type());
    if (dev_buf->is_dram() &&
        dev_buf->buffer_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
        page_size == aligned_page_size &&
        num_pages >= 2 * num_banks) {
        // Bank-coalesced UMD PCIe DRAM writes: 8 contiguous channel writes instead of 2240 per-page writes,
        // completely bypassing CQ0 so H2D uploads overlap 100% with active trace execution on another buffer!
        const size_t max_bank_pages = (num_pages + num_banks - 1) / num_banks;
        thread_local std::vector<uint8_t> bank_buf;
        if (bank_buf.size() < max_bank_pages * page_size) {
            bank_buf.resize(max_bank_pages * page_size);
        }
        const uint32_t base_addr = static_cast<uint32_t>(dev_buf->address());
        for (size_t b = 0; b < num_banks; ++b) {
            size_t count = 0;
            for (size_t p = b; p < num_pages; p += num_banks) {
                std::memcpy(bank_buf.data() + count * page_size, src + p * page_size, page_size);
                ++count;
            }
            if (count > 0) {
                tt::tt_metal::detail::WriteToDeviceDRAMChannel(
                    device,
                    static_cast<int>(b),
                    base_addr,
                    std::span<const uint8_t>(bank_buf.data(), count * page_size));
            }
        }
        return;
    }
    tt::tt_metal::detail::WriteToBuffer(*dev_buf, ttsl::Span<const uint8_t>(src, num_bytes));
}

ttnn::Tensor ct2_sdpa_decode(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    const Tensor& cur_pos,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    float scale,
    uint32_t k_chunk_size,
    const std::optional<MemoryConfig>& memory_config) {
    auto mem_cfg = memory_config.value_or(ttnn::L1_MEMORY_CONFIG);
    return ttnn::prim::ct2_sdpa_decode(
        q, k_cache, v_cache, cur_pos, batch_size, num_heads, num_kv_heads, scale, k_chunk_size, mem_cfg);
}

}  // namespace ttnn::experimental
