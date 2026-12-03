// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a36 "rtw" (a36_kernels.route_weights), reader: per unit u (a row-tile of [1, h, S, E], all E / 32 column tiles):
//   CB_S: the ET score tiles (fp32 pages u * ET + c), CB_M: the ET 0/1 mask tiles (fp32), built here from the top-k
//   index tile u (uint16, columns 0 .. K-1): zeroed by local DMA from a zero tile, then 1.0 at each row's K experts.
// Tile layout (32x32, 4 faces of 16x16, row-major within a face): datum (t, c) at element
// ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16 (in 32-bit words for fp32, 16-bit halfwords for uint16).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t FP = 4096;
}  // namespace

void kernel_main() {
    const uint32_t s_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t i_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_s = get_compile_time_arg_val(0);
    constexpr uint32_t cb_m = get_compile_time_arg_val(1);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(2);  // scratch: [0] zero fp32 tile, [1] index tile
    constexpr uint32_t ET = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);
    constexpr uint32_t E = get_compile_time_arg_val(5);
    constexpr uint32_t I_PAGE = get_compile_time_arg_val(6);  // the index tile's bytes (uint16: 2048)
    constexpr auto s_args = TensorAccessorArgs<7>();
    constexpr auto i_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto s_s = TensorAccessor(s_args, s_addr);
    const auto s_i = TensorAccessor(i_args, i_addr);
    constexpr uint32_t i_page = FP;  // the index tile's offset in the scratch CB (its pages are fp32 tiles)

    Noc noc;
    CircularBuffer cbs(cb_s), cbm(cb_m), cbraw(cb_raw);
#if RT_MODE == 2
    // divide mode: the second tensor is the denominator [1, h, S, 1] fp32 (page u) -> CB_M; the first the probs
    for (uint32_t u = start; u < start + count; ++u) {
        cbs.reserve_back(ET);
        for (uint32_t c = 0; c < ET; ++c) {
            noc.async_read(s_s, cbs, FP, {.page_id = u * ET + c}, {.offset_bytes = c * FP});
        }
        cbm.reserve_back(1);
        noc.async_read(s_i, cbm, FP, {.page_id = u}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cbs.push_back(ET);
        cbm.push_back(1);
    }
    return;
#endif
    cbraw.reserve_back(2);
    const uint32_t raw = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw);
    for (uint32_t w = 0; w < FP / 4; ++w) {
        zero[w] = 0;
    }
    const uint64_t zero_noc = get_noc_addr(raw);
#if RT_IDX32
    volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + i_page);
#else
    volatile tt_l1_ptr uint16_t* idx = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw + i_page);
#endif

    for (uint32_t u = start; u < start + count; ++u) {
        noc.async_read(s_i, cbraw, I_PAGE, {.page_id = u}, {.offset_bytes = i_page});
        cbs.reserve_back(ET);
        for (uint32_t c = 0; c < ET; ++c) {
            noc.async_read(s_s, cbs, FP, {.page_id = u * ET + c}, {.offset_bytes = c * FP});
        }
        cbm.reserve_back(ET);
        const uint32_t m_base = get_write_ptr(cb_m);
        for (uint32_t c = 0; c < ET; ++c) {
            noc_async_read(zero_noc, m_base + c * FP, FP);
        }
        noc.async_read_barrier();
        noc_async_read_barrier();
        for (uint32_t t = 0; t < 32; ++t) {
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t e = idx[tile_word(t, j)];
                if (e < E) {
                    volatile tt_l1_ptr uint32_t* m =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(m_base + (e >> 5) * FP);
                    m[tile_word(t, e & 31)] = 0x3F800000u;
                }
            }
        }
        cbs.push_back(ET);
        cbm.push_back(ET);
    }
}
