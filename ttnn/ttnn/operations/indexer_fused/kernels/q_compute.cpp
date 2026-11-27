// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q compute: q block = qr (Rb x Kt_q) @ wq_b columns (Kt_q x C), K-blocked by kb_q, packer L1 accumulation into
// the DEST-width interm CB, final pack to bf8.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_qr_block = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wqb_block = get_compile_time_arg_val(1);
    constexpr uint32_t cb_q_interm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_q_out = get_compile_time_arg_val(3);
    constexpr uint32_t Rb = get_compile_time_arg_val(4);
    constexpr uint32_t C = get_compile_time_arg_val(5);
    constexpr uint32_t kb_q = get_compile_time_arg_val(6);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t sb_h = get_compile_time_arg_val(8);
    constexpr uint32_t sb_w = get_compile_time_arg_val(9);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qr_block, cb_wqb_block, cb_q_out);

    DeviceZoneScopedN("q_mm");
    CircularBuffer in0(cb_qr_block), in1(cb_wqb_block), out(cb_q_out);
    CircularBuffer interm(num_k_blocks > 1 ? cb_q_interm : cb_q_out);
    ckl::matmul_block<false, true, ckl::LastBlockTarget::Out>(
        in0, in1, out, interm, ckl::MatmulBlockShape::of(Rb / sb_h, C / sb_w, sb_h, sb_w, kb_q, num_k_blocks));
}
