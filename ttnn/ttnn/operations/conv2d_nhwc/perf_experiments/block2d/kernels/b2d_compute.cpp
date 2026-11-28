// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// block2d bench — compute. One whole-K block per core: out[mr x nbc] = A[mr x kt] * W[kt x nbc],
// matmul_block helper (no raw LLK), TileRowMajor output so the writer drains one tile-row at a time.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t fuse_relu = get_named_compile_time_arg_val("fuse_relu");
    constexpr uint32_t a_staged = get_named_compile_time_arg_val("a_staged");
    constexpr uint32_t sk = get_named_compile_time_arg_val("sk");
    constexpr uint32_t nx = get_named_compile_time_arg_val("nx");

    const uint32_t mr = get_arg_val<uint32_t>(0);
    const uint32_t nbc = get_arg_val<uint32_t>(1);
    const uint32_t sb_h = get_arg_val<uint32_t>(2);
    const uint32_t sb_w = get_arg_val<uint32_t>(3);
    if (mr == 0 || nbc == 0) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_w, cb_out);
    {
        MaybeDeviceZoneScope("b2d_wait_inputs");
        cb_wait_front(cb_a, a_staged ? mr * sk * nx : mr * kt);
        cb_wait_front(cb_w, kt * nbc);
    }
    MaybeDeviceZoneScope("b2d_matmul");
    if constexpr (a_staged) {
        // Raw-LLK bypass of compute_kernel_lib::matmul_block (capability): the helper reads in0 at consecutive
        // tile indices (in0_index++ per K step) from a row-major [m][k] block. Here A is staged per peer shard
        // ([c'][i][kl], one NoC transfer per peer instead of one per (row, peer)), so K step k of row i is
        // tile (k / sk) * mr * sk + i * sk + k % sk. Wanted: an in0 index functor on the helper.
        reconfig_data_format(cb_w, cb_a);
        ckernel::matmul_block_init(cb_a, cb_w, false, sb_w, 1, kt);
        pack_reconfig_data_format(cb_out);
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::zero());
        }
        const uint32_t nsb_count = nbc / sb_w;
        for (uint32_t i = 0; i < mr; ++i) {
            cb_reserve_back(cb_out, nbc);
            for (uint32_t nsb = 0; nsb < nsb_count; ++nsb) {
                const uint32_t n0 = nsb * sb_w;
                tile_regs_acquire();
                uint32_t w_idx = n0;
                for (uint32_t k = 0; k < kt; ++k) {
                    const uint32_t blk = k / sk;
                    const uint32_t a_idx = blk * mr * sk + i * sk + (k - blk * sk);
                    ckernel::matmul_block(cb_a, cb_w, a_idx, w_idx, 0, false, sb_w, 1, kt);
                    w_idx += nbc;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < sb_w; ++d) {
                    pack_tile<true>(d, cb_out, n0 + d);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, nbc);
        }
        if constexpr (fuse_relu) {
            pack_relu_config(ReluConfig::none());
        }
        cb_pop_front(cb_a, mr * sk * nx);
        cb_pop_front(cb_w, kt * nbc);
        return;
    }
    CircularBuffer a_buf(cb_a);
    CircularBuffer w_buf(cb_w);
    CircularBuffer o_buf(cb_out);
    using namespace compute_kernel_lib;
    const auto shape = MatmulBlockShape::of(mr / sb_h, nbc / sb_w, sb_h, sb_w, kt, 1);
    if constexpr (fuse_relu) {
        matmul_block<false, false, LastBlockTarget::OutWithRelu, OutputCBLayout::TileRowMajor>(
            a_buf, w_buf, o_buf, o_buf, shape, NoPostCompute{}, NoPreKBlock{}, nbc);
    } else {
        matmul_block<false, false, LastBlockTarget::Out, OutputCBLayout::TileRowMajor>(
            a_buf, w_buf, o_buf, o_buf, shape, NoPostCompute{}, NoPreKBlock{}, nbc);
    }
}
