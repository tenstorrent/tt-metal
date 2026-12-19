// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 row modality codes (mhc_boundary.mhc_row_codes), one data-movement kernel: per row tile r of the M fp32
// [.., R, 1] row masks, the 32 rows' codes (the mask k nonzero in that row, the last such k; M for none:
// reader_norm_apply.cpp's rule) as uint32 to row-major page r of the codes tensor [RT, 32].

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t FP = 4096;
}  // namespace

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr auto m0_args = TensorAccessorArgs<2>();
    constexpr auto m1_args = TensorAccessorArgs<m0_args.next_compile_time_args_offset()>();
    constexpr auto m2_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<m2_args.next_compile_time_args_offset()>();
    const auto s_m0 = TensorAccessor(m0_args, get_common_arg_val<uint32_t>(0));
    const auto s_m1 = TensorAccessor(m1_args, get_common_arg_val<uint32_t>(1));
    const auto s_m2 = TensorAccessor(m2_args, get_common_arg_val<uint32_t>(2));
    const auto s_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(3));
    const auto [start, count] = core_work();

    Noc noc;
    CircularBuffer c(cb);
    c.reserve_back(M + 1);  // private scratch: the mask tiles, the codes
    const uint32_t base = get_write_ptr(cb);
    volatile tt_l1_ptr uint32_t* codes = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + M * FP);
    for (uint32_t r = start; r < start + count; ++r) {
        noc.async_read(s_m0, c, FP, {.page_id = r}, {.offset_bytes = 0});
        if constexpr (M > 1) {
            noc.async_read(s_m1, c, FP, {.page_id = r}, {.offset_bytes = FP});
        }
        if constexpr (M > 2) {
            noc.async_read(s_m2, c, FP, {.page_id = r}, {.offset_bytes = 2 * FP});
        }
        noc.async_read_barrier();
        for (uint32_t t = 0; t < 32; ++t) {
            uint32_t cd = M;
            for (uint32_t k = 0; k < M; ++k) {
                volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + k * FP);
                if ((mk[tile_word(t, 0)] & 0x7FFFFFFFu) != 0) {
                    cd = k;
                }
            }
            codes[t] = cd;
        }
        noc_async_write(base + M * FP, s_out.get_noc_addr(r), 128);
        noc_async_write_barrier();
    }
}
