// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC statistics (mhc_stats.py), split K: core (q, j) owns K chunk q (KC column tiles of the streams, the
// same KC rows of phi) and the row tiles r = j, j + J, ... Reads its phi chunk once (KC x WT fp32 tiles, page
// k * WT + w), then per row tile the KC bf16 stream tiles (page r * KT + q * KC + k).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t s_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t phi_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t cb_s = get_compile_time_arg_val(0);
    constexpr uint32_t cb_phi = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr uint32_t KC = get_compile_time_arg_val(3);
    constexpr uint32_t WT = get_compile_time_arg_val(4);
    constexpr uint32_t RT = get_compile_time_arg_val(5);
    constexpr uint32_t J = get_compile_time_arg_val(6);
    constexpr auto s_args = TensorAccessorArgs<7>();
    constexpr auto phi_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;

    const uint32_t s_page = get_local_cb_interface(cb_s).fifo_page_size;
    const uint32_t phi_page = get_local_cb_interface(cb_phi).fifo_page_size;
    const auto s_s = TensorAccessor(s_args, s_addr);
    const auto s_phi = TensorAccessor(phi_args, phi_addr);

    Noc noc;
    CircularBuffer cbs(cb_s), cbphi(cb_phi);

    cbphi.reserve_back(KC * WT);
    for (uint32_t i = 0; i < KC * WT; ++i) {
        noc.async_read(s_phi, cbphi, phi_page, {.page_id = q * KC * WT + i}, {.offset_bytes = i * phi_page});
    }
    noc.async_read_barrier();
    cbphi.push_back(KC * WT);

    for (uint32_t r = j; r < RT; r += J) {
        cbs.reserve_back(KC);
        for (uint32_t k = 0; k < KC; ++k) {
            noc.async_read(s_s, cbs, s_page, {.page_id = r * KT + q * KC + k}, {.offset_bytes = k * s_page});
        }
        noc.async_read_barrier();
        cbs.push_back(KC);
    }
}
