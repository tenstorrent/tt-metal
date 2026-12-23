// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core writer (BRISC, NoC1): land_piece + send_piece hand-off + store_piece + W mcast.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_common.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    namespace ct = mrs::writer_ct;
    constexpr uint32_t C = get_compile_time_arg_val(ct::C);
    constexpr uint32_t NI = get_compile_time_arg_val(ct::NI);
    constexpr uint32_t P_fin = get_compile_time_arg_val(ct::P_FIN);
    constexpr uint32_t P_land = get_compile_time_arg_val(ct::P_LAND);
    constexpr uint32_t D_fin = get_compile_time_arg_val(ct::D_FIN);
    constexpr uint32_t lines_m = get_compile_time_arg_val(ct::LINES_M);
    constexpr uint32_t lines_n = get_compile_time_arg_val(ct::LINES_N);
    constexpr uint32_t out_row_tiles = get_compile_time_arg_val(ct::OUT_ROW_TILES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t sb_limit = get_compile_time_arg_val(ct::SB_LIMIT);
    constexpr uint32_t num_links = get_compile_time_arg_val(ct::NUM_LINKS);
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();

    constexpr uint32_t pieces_idx = mrs::writer_common::COUNT;
    constexpr uint32_t port_fwd_idx = pieces_idx + 2 * C * 2;
    constexpr uint32_t port_bwd_idx = port_fwd_idx + num_links;
    constexpr uint32_t items_idx = port_bwd_idx + num_links;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(mrs::writer_common::OUT_ADDR);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(mrs::writer_common::MAILBOX_ADDR);
    const uint32_t arr_fwd_addr = get_common_arg_val<uint32_t>(mrs::writer_common::ARR_FWD_SEM);
    const uint32_t arr_bwd_addr = get_common_arg_val<uint32_t>(mrs::writer_common::ARR_BWD_SEM);

    const uint32_t packed_coord = get_arg_val<uint32_t>(mrs::writer_rt::PACKED_COORD);
    const uint32_t m_idx = packed_coord & 0xFFu;
    const uint32_t n_idx = (packed_coord >> 8) & 0xFFu;
    const uint32_t half = (packed_coord >> 16) & 0xFFu;
    const uint32_t link = (packed_coord >> 24) & 0xFFu;

    const uint32_t port_fwd = get_common_arg_val<uint32_t>(port_fwd_idx + link);
    const uint32_t port_bwd = get_common_arg_val<uint32_t>(port_bwd_idx + link);
    const uint32_t packed_mbox = get_arg_val<uint32_t>(mrs::writer_rt::PACKED_MBOX);
    const uint64_t mbox_fwd = get_noc_addr(port_fwd & 0xFFFFu, port_fwd >> 16, mailbox_addr + (packed_mbox & 0xFFFFu));
    const uint64_t mbox_bwd = get_noc_addr(port_bwd & 0xFFFFu, port_bwd >> 16, mailbox_addr + (packed_mbox >> 16));

    const uint32_t packed_follow = get_arg_val<uint32_t>(mrs::writer_rt::PACKED_FOLLOW);
    const uint32_t n_follow_fwd = packed_follow & 0xFFu;
    const uint32_t n_follow_bwd = (packed_follow >> 8) & 0xFFu;
    const uint32_t follow_fwd_idx = packed_follow >> 16;
    const uint32_t follow_bwd_idx = follow_fwd_idx + n_follow_fwd;

    auto forward = [&](uint32_t first, uint32_t n, uint32_t sem_addr) {
        for (uint32_t f = 0; f < n; ++f) {
            const uint32_t xy = get_arg_val<uint32_t>(first + f);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, sem_addr), 1);
        }
    };

    {
        MaybeDeviceZoneScope("wr_zero_tile");
        Noc noc;
        CircularBuffer zero_buf(mrs::cb::ZERO);
        zero_buf.reserve_back(1);
        noc.async_write_zeros(zero_buf, tile_bytes);
        noc.write_zeros_l1_barrier();
        zero_buf.push_back(1);
    }

    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
    volatile tt_l1_ptr uint32_t* arr_fwd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr_fwd_addr);
    volatile tt_l1_ptr uint32_t* arr_bwd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arr_bwd_addr);
    volatile tt_l1_ptr uint32_t* consumed_fwd =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mrs::sem::CONSUMED_FWD));
    volatile tt_l1_ptr uint32_t* consumed_bwd =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(mrs::sem::CONSUMED_BWD));
    const uint32_t fin_base = get_read_ptr(mrs::cb::FINISHED);
    uint32_t n_arr_fwd = 0, n_arr_bwd = 0;
    for (uint32_t i = 0; i < NI; ++i) {
        const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + i);
        n_arr_fwd += (word & mrs::item::ARR_FWD) ? 1 : 0;
        n_arr_bwd += (word & mrs::item::ARR_BWD) ? 1 : 0;
    }

    auto store = [&](uint32_t word, uint32_t slot_addr) {
        const uint32_t ch = mrs::item::chunk(word);
        const uint32_t rot_m = mrs::item::rot_m(word);
        const uint32_t rot_n = mrs::item::rot_n(word);
        const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
        const uint32_t orig = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2 + 1);
        const uint32_t pr = dims & 0xFFFFu;
        const uint32_t pc = dims >> 16;
        const uint32_t core_m = mrs::line_extent(pr, lines_m, m_idx, rot_m);
        const uint32_t core_n = mrs::line_extent(pc, lines_n, n_idx, rot_n);
        if (core_m == 0 || core_n == 0) {
            return;
        }
        MaybeDeviceZoneScope("wr_store");
        const uint32_t r0 = (orig & 0xFFFFu) + mrs::line_offset(pr, lines_m, m_idx, rot_m);
        const uint32_t c0 = (orig >> 16) + mrs::line_offset(pc, lines_n, n_idx, rot_n);
        const mrs::Subblock sb = mrs::choose_subblock(core_m, core_n, sb_limit);
        for (uint32_t t = 0; t < core_m * core_n; ++t) {
            uint32_t r, c;
            mrs::subblock_major_rc(t, sb, core_n, r, c);
            noc_async_write_page((r0 + r) * out_row_tiles + c0 + c, out, slot_addr + t * tile_bytes);
        }
        noc_async_write_barrier();
    };

    constexpr uint32_t W_CT = get_named_compile_time_arg_val("w_ct_offset");
    constexpr uint32_t W_RT = get_named_compile_time_arg_val("w_rt_offset");
    constexpr auto mc_w = McastArgs<W_CT, W_RT>();
    static_assert(decltype(mc_w)::active, "W multicast channel must be attached to the writer");
    constexpr uint32_t WMC_RING = MRS_WMC_RING;
    constexpr uint32_t WMC_LAST = 1u << 31;
    Noc wnoc;
    const bool w_sender = mc_w.can_send();
    auto w_tx = mc_w.optional_sender(wnoc);
    volatile tt_l1_ptr uint32_t* wmc_ring =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(mrs::cb::WMC_RING));
    volatile tt_l1_ptr uint32_t* wmc_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_WMC_SEM_READY));
    volatile tt_l1_ptr uint32_t* wmc_freed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_WMC_SEM_FREED));
    constexpr uint32_t W_CR_SEM = detail::positional_mcast_semaphore<W_CT, mcast_wire::CONSUMER_READY>();
    volatile tt_l1_ptr uint32_t* w_consumer_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_CR_SEM));
    uint32_t w_acks = 0;
    if (w_sender) {
        constexpr uint32_t ct_acks = decltype(mc_w)::ack_count;
        if constexpr (ct_acks != ACK_EQUALS_FANOUT) {
            w_acks = ct_acks;
        } else {
            w_acks = get_arg_val<uint32_t>(W_RT + decltype(mc_w)::runtime_layout.ack);
        }
    }

    bool w_done = !w_sender;
    uint32_t w_taken = 0, w_win_issued = 0, w_win_freed = 0;
    uint32_t landed_fwd = 0, landed_bwd = 0;
    uint32_t sig = 0, popped = 0;
    uint32_t acked_fwd = 0, acked_bwd = 0;

    MaybeDeviceZoneScope("wr_loop");
    while (popped < NI || landed_fwd < n_arr_fwd || landed_bwd < n_arr_bwd || !w_done) {
        invalidate_l1_cache();
        if (landed_fwd < n_arr_fwd && *arr_fwd >= landed_fwd + 1) {
            cb_reserve_back(mrs::cb::LANDING_FWD, P_land);
            cb_push_back(mrs::cb::LANDING_FWD, P_land);
            forward(follow_fwd_idx, n_follow_fwd, arr_fwd_addr);
            ++landed_fwd;
        }
        if (landed_bwd < n_arr_bwd && *arr_bwd >= landed_bwd + 1) {
            cb_reserve_back(mrs::cb::LANDING_BWD, P_land);
            cb_push_back(mrs::cb::LANDING_BWD, P_land);
            forward(follow_bwd_idx, n_follow_bwd, arr_bwd_addr);
            ++landed_bwd;
        }
        if (!w_done && w_taken < *wmc_ready) {
            const uint32_t e = w_taken % WMC_RING;
            const uint32_t addr = wmc_ring[2 * e];
            const uint32_t word = wmc_ring[2 * e + 1];
            const uint32_t bytes = word & ~WMC_LAST;
            if (bytes == 0) {
                w_done = true;
                ++w_taken;
            } else if (*w_consumer_ready >= w_acks) {
                w_tx->template send<SourceL1Guard::CallerManaged>(addr, addr, bytes);
                ++w_taken;
                w_win_issued += (word & WMC_LAST) ? 1 : 0;
            }
        }
        if (w_win_freed < w_win_issued && ncrisc_noc_nonposted_writes_sent(noc_index)) {
            w_win_freed = w_win_issued;
            *wmc_freed = w_win_freed;
        }
        if (sig < NI && sig - popped < D_fin &&
            cb_pages_available_at_front(mrs::cb::FINISHED, (sig - popped + 1) * P_fin)) {
            const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + sig);
            if (word & mrs::item::FINAL) {
                store(word, fin_base + (sig % D_fin) * P_fin * tile_bytes);
            } else {
                noc_semaphore_inc((word & mrs::item::OUT_FWD) ? mbox_fwd : mbox_bwd, 1);
            }
            ++sig;
        }
        if (popped < sig) {
            const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + popped);
            bool done = true;
            if (word & mrs::item::OUT_FWD) {
                done = *consumed_fwd >= acked_fwd + 1;
                acked_fwd += done ? 1 : 0;
            } else if (word & mrs::item::OUT_BWD) {
                done = *consumed_bwd >= acked_bwd + 1;
                acked_bwd += done ? 1 : 0;
            }
            if (done) {
                cb_pop_front(mrs::cb::FINISHED, P_fin);
                ++popped;
            }
        }
    }
    if (w_sender) {
        noc_async_write_barrier();
        *wmc_ready = 0;
        *wmc_freed = 0;
    }
    if (n_arr_fwd > 0) {
        noc_semaphore_inc(get_noc_addr(arr_fwd_addr), 0u - n_arr_fwd);
    }
    if (n_arr_bwd > 0) {
        noc_semaphore_inc(get_noc_addr(arr_bwd_addr), 0u - n_arr_bwd);
    }
    noc_async_atomic_barrier();
}
