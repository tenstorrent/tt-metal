// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 s23 MoE ring, merged work cores (EX_MRW): writer_r2rs.cpp's part on the expert cores, included into
// writer_experts.cpp's kernel_main before the hop loop. cw_combine_hop(h): this core's token tiles of hop h's items
// (32 rows, or DT tiles at the last hop, one 16 KB page) to the ring buffer; after each item one count in the item's
// done word on the senders of its direction. Compile-time args from MRW_CT: cb out, DT, TensorAccessorArgs of buf.
// Common args from MRW_CA: buf, then per link the noc x, y of the forward sender, then of the backward, then the done
// base. (The ring index r is the expert writer's common arg 5.)

constexpr uint32_t cw_out = get_compile_time_arg_val(MRW_CT);
constexpr uint32_t CW_DT = get_compile_time_arg_val(MRW_CT + 1);
constexpr auto cw_buf_args = TensorAccessorArgs<MRW_CT + 2>();
constexpr uint32_t CW_TROW = 32 * CW_DT * 32 * 2;
constexpr uint32_t CW_L = RC_LW;
const auto cw_buf = TensorAccessor(cw_buf_args, get_common_arg_val<uint32_t>(MRW_CA), CW_TROW);
const uint32_t cw_done = get_common_arg_val<uint32_t>(MRW_CA + 1 + 4 * CW_L);
const uint32_t cw_r = get_common_arg_val<uint32_t>(5);
const uint32_t cw_core = get_absolute_logical_x() * RC_GRID_Y + get_absolute_logical_y();
// (joined expert core: its first part is step RC_JOIN_K's, the senders' done word RC_JOIN_K RC of each direction)
uint32_t cw_idx[2] = {RC_JOIN_K * RC_C, RC_JOIN_K * RC_C};
CircularBuffer cw_cbo(cw_out);
auto cw_combine_hop = [&](uint32_t hop) {
#if RC_JOIN_K
    if (hop < RC_JOIN_K) {  // (joined expert core: the combine cores alone own these steps; no done counts)
        return;
    }
#endif
    for (uint32_t p = 0; p < 2 * RC_C; ++p) {
        const ring_rs::Item it = ring_rs::item<RC_S, RC_C, RC_TS, RC_HL>(cw_r, hop * 2 * RC_C + p);
        uint32_t m0, m1;
#if RC_JOIN_K
        ring_rs::core_range(it.m, RC_NC + cw_core, RC_ITEM_NC(it.k), &m0, &m1);
#else
        ring_rs::core_range(it.m, cw_core, RC_NC, &m0, &m1);
#endif
        for (uint32_t m = m0; m < m1; ++m) {
            cw_cbo.wait_front(CW_DT);
            const uint32_t tt = ring_rs::token_tile<IX_T, RC_TS>(it, m);
            noc.async_write(cw_cbo, cw_buf, CW_TROW, {.offset_bytes = 0}, {.page_id = tt});
            noc.async_write_barrier();
            cw_cbo.pop_front(CW_DT);
        }
        const uint32_t dir = p < RC_C ? 0 : 1;
        for (uint32_t l = 0; l < CW_L; ++l) {
            const uint32_t x = get_common_arg_val<uint32_t>(MRW_CA + 1 + 2 * (dir * CW_L + l));
            const uint32_t y = get_common_arg_val<uint32_t>(MRW_CA + 2 + 2 * (dir * CW_L + l));
            noc_semaphore_inc(get_noc_addr(x, y, cw_done + 4 * cw_idx[dir]), 1);
        }
        noc_async_atomic_barrier();
        ++cw_idx[dir];
    }
};
