// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 s23 MoE ring, merged work cores (EX_MRW): compute_r2rs.cpp's combine on the expert cores, included into
// compute_experts.cpp's kernel_main before the hop loop. cc_combine_hop(h): this core's token tiles of hop h (the
// reader's order): W @ Y (+ the previous device's sum as an identity K tile) in the fp32 dest, packed untilized (or as
// tiles at the last hop). Compile-time args from MRW_CT: cb xrm, cb w, cb meta, cb x, cb out, DT.

constexpr uint32_t cc_xrm = get_compile_time_arg_val(MRW_CT);
constexpr uint32_t cc_w = get_compile_time_arg_val(MRW_CT + 1);
constexpr uint32_t cc_meta = get_compile_time_arg_val(MRW_CT + 2);
constexpr uint32_t cc_x = get_compile_time_arg_val(MRW_CT + 3);
constexpr uint32_t cc_out = get_compile_time_arg_val(MRW_CT + 4);
constexpr uint32_t CC_DT = get_compile_time_arg_val(MRW_CT + 5);
constexpr uint32_t CC_OUT_CT = 4;
constexpr uint32_t CC_KTMAX = MRW_SLOTS;
// (a70 s24: cb x may be the experts' tilized-x CB, free while the combine runs: then its whole size, MRW_XPAGES, is
// reserved and popped each tile so the experts' next reserve starts at the CB's base again)
#ifdef MRW_XPAGES
constexpr uint32_t CC_X_PAGES = MRW_XPAGES;
#else
constexpr uint32_t CC_X_PAGES = CC_KTMAX * CC_DT;
#endif
const uint32_t cc_core = get_absolute_logical_x() * RC_GRID_Y + get_absolute_logical_y();
CircularBuffer cc_cbxrm(cc_xrm), cc_cbw(cc_w), cc_cbm(cc_meta), cc_cbx(cc_x), cc_cbo(cc_out);
auto cc_combine_hop = [&](uint32_t hop) {
    uint32_t count = 0;
#if RC_JOIN_K
    if (hop < RC_JOIN_K) {
        return;
    }
#endif
    for (uint32_t p = 0; p < 2 * RC_C; ++p) {
        const ring_rs::Item it = ring_rs::item<RC_S, RC_C, RC_TS, RC_HL>(0, hop * 2 * RC_C + p);
        uint32_t m0, m1;
#if RC_JOIN_K
        ring_rs::core_range(it.m, RC_NC + cc_core, RC_ITEM_NC(it.k), &m0, &m1);
#else
        ring_rs::core_range(it.m, cc_core, RC_NC, &m0, &m1);
#endif
        count += m1 - m0;
    }
    for (uint32_t t = 0; t < count; ++t) {
        cc_cbm.wait_front(1);
        uint32_t kt = 0, tile_out = 0;
        UNPACK(({
            asm volatile("fence" ::: "memory");
            volatile tt_l1_ptr uint32_t* meta =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cc_meta).fifo_rd_ptr << 4);
            kt = meta[0];
            tile_out = meta[1];
        }));
        kt = share(kt);
        tile_out = share(tile_out);
        cc_cbm.pop_front(1);

        reconfig_data_format_srca(cc_xrm);
        pack_reconfig_data_format(cc_x);
        PACK((llk_pack_reconfig_l1_acc(0)));
        tilize_init(cc_xrm, CC_DT, cc_x);
        cc_cbx.reserve_back(CC_X_PAGES);
        for (uint32_t k = 0; k < kt; ++k) {
            cc_cbxrm.wait_front(CC_DT);
            tilize_block(cc_xrm, CC_DT, cc_x, 0, k * CC_DT);
            cc_cbxrm.pop_front(CC_DT);
        }
        tilize_uninit(cc_xrm, cc_x);
        cc_cbx.push_back(CC_X_PAGES);

        cc_cbx.wait_front(CC_X_PAGES);
        cc_cbw.wait_front(CC_KTMAX);
        reconfig_data_format(cc_x, cc_w);
        pack_reconfig_data_format(cc_out);
        matmul_init(cc_w, cc_x);
        cc_cbo.reserve_back(CC_DT);
        if (tile_out) {
            for (uint32_t o = 0; o < CC_DT; o += CC_OUT_CT) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < kt; ++k) {
                    for (uint32_t i = 0; i < CC_OUT_CT; ++i) {
                        matmul_tiles(cc_w, cc_x, k, k * CC_DT + o + i, i);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < CC_OUT_CT; ++i) {
                    pack_tile(i, cc_out);
                }
                tile_regs_release();
            }
        } else {
            pack_untilize_dest_init<CC_OUT_CT, CC_DT>(cc_out);
            for (uint32_t o = 0; o < CC_DT; o += CC_OUT_CT) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < kt; ++k) {
                    for (uint32_t i = 0; i < CC_OUT_CT; ++i) {
                        matmul_tiles(cc_w, cc_x, k, k * CC_DT + o + i, i);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<CC_OUT_CT, CC_DT>(cc_out, 1, o / CC_OUT_CT);
                tile_regs_release();
            }
            pack_untilize_uninit(cc_out);
        }
        cc_cbo.push_back(CC_DT);
        cc_cbx.pop_front(CC_X_PAGES);
        cc_cbw.pop_front(CC_KTMAX);
    }
};
