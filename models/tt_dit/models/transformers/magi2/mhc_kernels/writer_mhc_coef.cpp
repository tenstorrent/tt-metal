// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC coefficients (mhc_stats.mhc_coef): per row tile r, h (fp32) and hp (bf16) to page r.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t hp_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_h = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hp = get_compile_time_arg_val(1);
#if COEF_RES
    constexpr auto h_args = TensorAccessorArgs<3>();
#else
    constexpr auto h_args = TensorAccessorArgs<2>();
#endif
    constexpr auto hp_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t h_page = get_local_cb_interface(cb_h).fifo_page_size;
    const uint32_t hp_page = get_local_cb_interface(cb_hp).fifo_page_size;
    const auto s_h = TensorAccessor(h_args, h_addr);
    const auto s_hp = TensorAccessor(hp_args, hp_addr);
    Noc noc;
    CircularBuffer cbh(cb_h), cbhp(cb_hp);
#if COEF_RES
    // a36: the Sinkhorn logits tile (fp32, columns 8-23) moved to columns 0-15, zeros in 16-31 (MHCSinkhorn's slice
    // and zero pad), written to hr page r
    constexpr uint32_t cb_hr = get_compile_time_arg_val(2);
    constexpr auto hr_args = TensorAccessorArgs<hp_args.next_compile_time_args_offset()>();
    const uint32_t hr_addr = get_common_arg_val<uint32_t>(2);
    const auto s_hr = TensorAccessor(hr_args, hr_addr);
    CircularBuffer cbhr(cb_hr);
#endif
#if PF_SIGNAL
    uint32_t pf_ai = 0;
#endif
    for (uint32_t r = start; r < start + count; ++r) {
        cbh.wait_front(1);
        noc.async_write(cbh, s_h, h_page, {.offset_bytes = 0}, {.page_id = r});
        cbhp.wait_front(1);
        noc.async_write(cbhp, s_hp, hp_page, {.offset_bytes = 0}, {.page_id = r});
#if COEF_RES
        cbhr.wait_front(1);
        {
            // fp32 tile: faces (0, 1) = rows 0-15, (2, 3) = rows 16-31; face 0 / 2 = columns 0-15, 1 / 3 = 16-31
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_hr));
            for (uint32_t hf = 0; hf < 2; ++hf) {
                volatile tt_l1_ptr uint32_t* lo = t + (2 * hf) * 256;
                volatile tt_l1_ptr uint32_t* hi = lo + 256;
                for (uint32_t row = 0; row < 16; ++row) {
                    for (uint32_t c = 0; c < 8; ++c) {
                        lo[row * 16 + c] = lo[row * 16 + 8 + c];  // columns 8-15 -> 0-7
                        lo[row * 16 + 8 + c] = hi[row * 16 + c];  // columns 16-23 -> 8-15
                    }
                    for (uint32_t c = 0; c < 16; ++c) {
                        hi[row * 16 + c] = 0;  // columns 16-31 -> 0
                    }
                }
            }
        }
        noc.async_write(cbhr, s_hr, h_page, {.offset_bytes = 0}, {.page_id = r});
#endif
        noc.async_write_barrier();
#if PF_SIGNAL
        // a42 "pfuse": row r's h / hp / hr are in DRAM: signal the cores that wait for them (runtime args per row:
        // count, then (noc x, noc y, semaphore id) per target)
        {
            const uint32_t nt = get_arg_val<uint32_t>(pf_ai++);
            for (uint32_t t = 0; t < nt; ++t) {
                const uint32_t tx = get_arg_val<uint32_t>(pf_ai++);
                const uint32_t ty = get_arg_val<uint32_t>(pf_ai++);
                const uint32_t sid = get_arg_val<uint32_t>(pf_ai++);
                noc_semaphore_inc(get_noc_addr(tx, ty, get_semaphore(sid)), 1);
            }
        }
#endif
        cbh.pop_front(1);
        cbhp.pop_front(1);
#if COEF_RES
        cbhr.pop_front(1);
#endif
    }
#if PF_SIGNAL
    noc_async_atomic_barrier();
#endif
}
