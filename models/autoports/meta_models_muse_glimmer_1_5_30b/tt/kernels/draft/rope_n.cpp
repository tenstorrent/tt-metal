// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// RoPE core, NCRISC (NoC1): rows of the two 1024-entry tables for the verified positions (set 0, for the strips) and the block's (set 1,
// for the prep cores); an idle row takes position 0.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
void kernel_main() {
    const uint32_t n = d::launch(), tab_a = get_arg_val<uint32_t>(0), tab_b = get_arg_val<uint32_t>(1);
    const auto ta = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), tab_a, 512);
    const auto tb = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), tab_b, 512);
    d::await_inputs(n);
    for (uint32_t s = STAGE_A ? 0 : 1; s < 1 + STAGE_B; ++s) {
        const uint32_t tmp = d::addrp(d::R_TMP);
        for (uint32_t p = 0; p < d::PIECES; ++p) {
            const uint32_t tab = d::addrp(d::R_TAB + (s * d::PIECES + p) * 16);
            for (uint32_t r = 0; r < d::T; ++r) {
                const int32_t v = d::input(s, p * d::T + r);
                const uint32_t at = v < 0 ? 0 : v;
                noc_async_read(ta.get_noc_addr(at >> 10), tmp + 1024 * r, 512);
                noc_async_read(tb.get_noc_addr(at & 1023), tmp + 1024 * r + 512, 512);
            }
            noc_async_read_barrier();
            for (uint32_t r = 0; r < d::T; ++r) {
                for (uint32_t i = 0; i < 16; ++i) {  // cos A, sin A, cos B, sin B: 4 face rows each
                    noc_async_read(get_noc_addr(tmp + 1024 * r + 64 * i), tab + i * d::TP16 + 64 * r, 64);
                }
            }
            noc_async_read_barrier();
        }
        d::push(d::T_EV);
        d::take(d::T_OUT);
        const uint32_t a = 2 + 9 * s, cores = get_arg_val<uint32_t>(a + 8), src = d::addrp(d::R_OUT) + s * 4 * d::TB32;
        const uint32_t dst = s ? d::addrp(d::P_ROPE) : d::addr(d::ROPE), f = SYNC + 16 * d::F_ROPE;
        *d::word(d::F_ROPE) = n;
        for (uint32_t i = 0; i < (s ? 1 : 2); ++i) {
            const uint64_t box = get_noc_multicast_addr(get_arg_val<uint32_t>(a + 4 * i), get_arg_val<uint32_t>(a + 4 * i + 1),
                                                        get_arg_val<uint32_t>(a + 4 * i + 2), get_arg_val<uint32_t>(a + 4 * i + 3), 0);
            noc_async_write_multicast(src, box | dst, 4 * d::TB32, cores);
            noc_semaphore_set_multicast(f, box | f, cores);
        }
        noc_async_writes_flushed();
    }
    noc_async_full_barrier();
}
