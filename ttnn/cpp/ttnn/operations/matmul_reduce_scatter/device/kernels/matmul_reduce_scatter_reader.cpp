// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): load_resident_operand + stream_operand_block.
//
// Per item of this core's half (transport order) and per K-block of kb tiles, one window of each operand:
//   A window: nom_m x kb tiles (m-major, the core's core_m rows valid at the front)
//   W window: kb x nom_n tiles (k-major, row stride nom_n, the core's core_n columns valid)
// W multicast hand-off: on a W-line sender this kernel only READS the W window (NoC0) and posts each landed
// round (addr, bytes) to its core's writer, which multicasts it on NoC1.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_common.hpp"

using namespace dataflow_kernel_lib;

template <
    uint32_t ROUND_ROWS,
    uint32_t STRIDE,
    bool ASYNC_MCAST,
    bool SINGLE_SLOT,
    typename Mc,
    typename Tx,
    typename Rx,
    typename ReadRows>
FORCE_INLINE void stream_window(
    const Noc& noc,
    bool sender,
    const Mc& mc,
    Tx& tx,
    Rx& rx,
    uint32_t dst,
    uint32_t rows,
    uint32_t tile_bytes,
    ReadRows read_rows) {
    const uint32_t rounds = (rows + ROUND_ROWS - 1) / ROUND_ROWS;
    if (!sender) {
        if constexpr (Mc::active) {
            for (uint32_t r = 0; r < rounds; ++r) {
                rx->receive();
            }
        }
        return;
    }
    if constexpr (ASYNC_MCAST && SINGLE_SLOT) {
        noc_async_writes_flushed();
    }
    const bool tagged = rounds > 1;
    auto issue = [&](uint32_t r) {
        if (tagged) {
            set_read_trid(noc, (r & 1) + 1);
        }
        const uint32_t r0 = r * ROUND_ROWS;
        const uint32_t r1 = r0 + ROUND_ROWS < rows ? r0 + ROUND_ROWS : rows;
        read_rows(r0, r1);
    };
    issue(0);
    for (uint32_t r = 0; r < rounds; ++r) {
        if (r + 1 < rounds) {
            issue(r + 1);
        }
        if (tagged) {
            async_read_barrier_with_trid(noc, (r & 1) + 1);
        } else {
            noc_async_read_barrier();
        }
        const uint32_t r0 = r * ROUND_ROWS;
        const uint32_t n_rows = r0 + ROUND_ROWS < rows ? ROUND_ROWS : rows - r0;
        const uint32_t addr = dst + r0 * STRIDE * tile_bytes;
        if constexpr (Mc::active) {
            if constexpr (ASYNC_MCAST) {
                noc_async_writes_flushed();
                tx->template send<SourceL1Guard::CallerManaged>(addr, addr, n_rows * STRIDE * tile_bytes);
            } else {
                tx->send(addr, addr, n_rows * STRIDE * tile_bytes);
            }
        }
    }
    if (tagged) {
        set_read_trid(noc, 0);
    }
}

template <uint32_t ROUND_ROWS, uint32_t STRIDE, typename ReadRows, typename Post>
FORCE_INLINE void read_window_post(
    const Noc& noc, uint32_t dst, uint32_t rows, uint32_t tile_bytes, ReadRows read_rows, Post post) {
    const uint32_t rounds = (rows + ROUND_ROWS - 1) / ROUND_ROWS;
    const bool tagged = rounds > 1;
    auto issue = [&](uint32_t r) {
        if (tagged) {
            set_read_trid(noc, (r & 1) + 1);
        }
        const uint32_t r0 = r * ROUND_ROWS;
        const uint32_t r1 = r0 + ROUND_ROWS < rows ? r0 + ROUND_ROWS : rows;
        read_rows(r0, r1);
    };
    issue(0);
    for (uint32_t r = 0; r < rounds; ++r) {
        if (r + 1 < rounds) {
            issue(r + 1);
        }
        if (tagged) {
            async_read_barrier_with_trid(noc, (r & 1) + 1);
        } else {
            noc_async_read_barrier();
        }
        const uint32_t r0 = r * ROUND_ROWS;
        const uint32_t n_rows = r0 + ROUND_ROWS < rows ? ROUND_ROWS : rows - r0;
        post(dst + r0 * STRIDE * tile_bytes, n_rows * STRIDE * tile_bytes, r + 1 == rounds);
    }
    if (tagged) {
        set_read_trid(noc, 0);
    }
}

void kernel_main() {
    namespace ct = mrs::reader_ct;
    constexpr uint32_t Kt = get_compile_time_arg_val(ct::KT);
    constexpr uint32_t kb = get_compile_time_arg_val(ct::KB);
    constexpr uint32_t nkb = get_compile_time_arg_val(ct::NKB);
    constexpr uint32_t nom_m = get_compile_time_arg_val(ct::NOM_M);
    constexpr uint32_t nom_n = get_compile_time_arg_val(ct::NOM_N);
    constexpr uint32_t lines_m = get_compile_time_arg_val(ct::LINES_M);
    constexpr uint32_t lines_n = get_compile_time_arg_val(ct::LINES_N);
    constexpr uint32_t blk_rows = get_compile_time_arg_val(ct::BLK_ROWS);
    constexpr uint32_t blk_cols = get_compile_time_arg_val(ct::BLK_COLS);
    constexpr uint32_t Nt = get_compile_time_arg_val(ct::NT);
    constexpr bool scatter_rows = get_compile_time_arg_val(ct::SCATTER_ROWS) != 0;
    constexpr uint32_t C = get_compile_time_arg_val(ct::C);
    constexpr uint32_t NI = get_compile_time_arg_val(ct::NI);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(ct::A_TILE_BYTES);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(ct::W_TILE_BYTES);
    constexpr uint32_t a_round_tiles = get_compile_time_arg_val(ct::A_ROUND_TILES);
    constexpr uint32_t w_round_rows = get_compile_time_arg_val(ct::W_ROUND_ROWS);
    constexpr bool async_mcast = get_compile_time_arg_val(ct::ASYNC_MCAST) != 0;
    constexpr bool a_single_slot = get_compile_time_arg_val(ct::A_SINGLE_SLOT) != 0;
    constexpr bool w_single_slot = get_compile_time_arg_val(ct::W_SINGLE_SLOT) != 0;
    constexpr bool w_interleaved = get_compile_time_arg_val(ct::W_INTERLEAVED) != 0;
    constexpr bool w_first = get_compile_time_arg_val(ct::W_FIRST) != 0;
    constexpr auto a_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto w_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    static_assert(nkb * kb == Kt, "K-blocks must tile Kt");
    static_assert(a_round_tiles >= 1 && a_round_tiles <= NOC_MAX_TRANSACTION_ID_COUNT, "A round exceeds a trid");
    static_assert(w_round_rows >= 1 && w_round_rows * nom_n <= NOC_MAX_TRANSACTION_ID_COUNT, "W round exceeds a trid");

    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();

    constexpr uint32_t a_push = nom_m * kb;
    constexpr uint32_t w_push = kb * nom_n;
    constexpr uint32_t pieces_idx = mrs::reader_common::COUNT;
    constexpr uint32_t items_idx = pieces_idx + 2 * C * 2;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(mrs::reader_common::A_ADDR);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(mrs::reader_common::W_ADDR);
    const uint32_t packed_coord = get_arg_val<uint32_t>(mrs::reader_rt::PACKED_COORD);
    const uint32_t m_idx = packed_coord & 0xFFu;
    const uint32_t n_idx = (packed_coord >> 8) & 0xFFu;
    const uint32_t half = (packed_coord >> 16) & 0xFFu;

    const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);
    constexpr bool w_bank_columns = w_interleaved && (Nt % NUM_DRAM_BANKS == 0);
    const uint32_t w_row_step =
        static_cast<uint32_t>(w_acc.get_noc_addr(NUM_DRAM_BANKS) - w_acc.get_noc_addr(0)) * (Nt / NUM_DRAM_BANKS);
    uint64_t w_col_base[nom_n];

    Noc noc;
    CircularBuffer a_buf(mrs::cb::ACT_WINDOW), w_buf(mrs::cb::WEIGHT_WINDOW);
    auto a_tx = mc_a.optional_sender(noc);
    auto a_rx = mc_a.optional_receiver(noc);
    auto& w_tx = a_tx;  // never sent on: W sender takes read_window_post
    auto w_rx = mc_w.optional_receiver(noc);
    const bool a_sender = mc_a.can_send();
    const bool w_sender = mc_w.can_send();

    constexpr uint32_t WMC_RING = MRS_WMC_RING;
    constexpr uint32_t WMC_LAST = 1u << 31;
    volatile tt_l1_ptr uint32_t* wmc_ring =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(mrs::cb::WMC_RING));
    volatile tt_l1_ptr uint32_t* wmc_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_WMC_SEM_READY));
    volatile tt_l1_ptr uint32_t* wmc_freed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_WMC_SEM_FREED));
    uint32_t wmc_posted = 0;
    uint32_t wmc_win = 0;
    uint32_t wmc_pos = 0;
    uint32_t wmc_last_pos = ~0u;
    auto wmc_post = [&](uint32_t addr, uint32_t bytes, bool last) {
        wmc_ring[2 * (wmc_posted % WMC_RING)] = addr;
        wmc_ring[2 * (wmc_posted % WMC_RING) + 1] = bytes | (last ? WMC_LAST : 0u);
        ++wmc_posted;
        *wmc_ready = wmc_posted;
    };

    for (uint32_t i = 0; i < NI; ++i) {
        const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + i);
        const uint32_t o = mrs::item::owner(word);
        const uint32_t ch = mrs::item::chunk(word);
        const uint32_t rot_m = mrs::item::rot_m(word);
        const uint32_t rot_n = mrs::item::rot_n(word);
        const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
        const uint32_t orig = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2 + 1);
        const uint32_t pr = dims & 0xFFFFu;
        const uint32_t pc = dims >> 16;
        const uint32_t core_m = mrs::line_extent(pr, lines_m, m_idx, rot_m);
        const uint32_t core_n = mrs::line_extent(pc, lines_n, n_idx, rot_n);
        const uint32_t row0 =
            (scatter_rows ? o * blk_rows : 0) + (orig & 0xFFFFu) + mrs::line_offset(pr, lines_m, m_idx, rot_m);
        const uint32_t col0 =
            (scatter_rows ? 0 : o * blk_cols) + (orig >> 16) + mrs::line_offset(pc, lines_n, n_idx, rot_n);
        const bool load_a = (word & mrs::item::LOAD_A) && core_m > 0;
        const bool load_w = (word & mrs::item::LOAD_W) && core_n > 0;

        for (uint32_t b = 0; b < nkb; ++b) {
            const uint32_t k0 = b * kb;
            auto a_window = [&]() {
                {
                    MaybeDeviceZoneScope("rd_a_reserve");
                    a_buf.reserve_back(a_push);
                }
                if (load_a) {
                    MaybeDeviceZoneScope("rd_a_load");
                    const uint32_t dst = a_buf.get_write_ptr();
                    auto a_read = [&](uint32_t t0, uint32_t t1) {
                        for (uint32_t t = t0; t < t1; ++t) {
                            noc_async_read_page((row0 + t / kb) * Kt + k0 + t % kb, a_acc, dst + t * a_tile_bytes);
                        }
                    };
                    stream_window<a_round_tiles, 1, async_mcast, a_single_slot>(
                        noc, a_sender, mc_a, a_tx, a_rx, dst, core_m * kb, a_tile_bytes, a_read);
                }
                a_buf.push_back(a_push);
            };
            auto w_window = [&]() {
                {
                    MaybeDeviceZoneScope("rd_w_reserve");
                    w_buf.reserve_back(w_push);
                }
                if (load_w) {
                    MaybeDeviceZoneScope("rd_w_load");
                    const uint32_t dst = w_buf.get_write_ptr();
                    if constexpr (w_bank_columns) {
                        if (w_sender) {
                            for (uint32_t n = 0; n < core_n; ++n) {
                                w_col_base[n] = w_acc.get_noc_addr(k0 * Nt + col0 + n);
                                ASSERT(
                                    static_cast<uint64_t>(static_cast<uint32_t>(w_col_base[n])) +
                                        static_cast<uint64_t>(kb) * w_row_step <=
                                    0xFFFFFFFFull);
                            }
                        }
                    }
                    auto w_read_rows = [&](uint32_t r0, uint32_t r1) {
                        if constexpr (w_bank_columns) {
                            for (uint32_t k = r0; k < r1; ++k) {
                                const uint32_t d = dst + k * nom_n * w_tile_bytes;
                                for (uint32_t n = 0; n < core_n; ++n) {
                                    noc_async_read(w_col_base[n] + k * w_row_step, d + n * w_tile_bytes, w_tile_bytes);
                                }
                            }
                        } else {
                            for (uint32_t k = r0; k < r1; ++k) {
                                for (uint32_t n = 0; n < core_n; ++n) {
                                    noc_async_read_page(
                                        (k0 + k) * Nt + col0 + n, w_acc, dst + (k * nom_n + n) * w_tile_bytes);
                                }
                            }
                        }
                    };
                    if (w_sender) {
                        const uint32_t need =
                            (!w_single_slot && wmc_pos == wmc_last_pos + 1) ? (wmc_win > 0 ? wmc_win - 1 : 0) : wmc_win;
                        {
                            MaybeDeviceZoneScope("rd_w_freed");
                            do {
                                invalidate_l1_cache();
                            } while (*wmc_freed < need);
                        }
                        read_window_post<w_round_rows, nom_n>(noc, dst, kb, w_tile_bytes, w_read_rows, wmc_post);
                        ++wmc_win;
                        wmc_last_pos = wmc_pos;
                    } else {
                        stream_window<w_round_rows, nom_n, async_mcast, w_single_slot>(
                            noc, w_sender, mc_w, w_tx, w_rx, dst, kb, w_tile_bytes, w_read_rows);
                    }
                }
                ++wmc_pos;
                w_buf.push_back(w_push);
            };
            if constexpr (w_first) {
                w_window();
                a_window();
            } else {
                a_window();
                w_window();
            }
        }
    }
    if (w_sender) {
        wmc_post(0, 0, false);  // sentinel: no more W rounds this call
    }
    if constexpr (async_mcast) {
        noc_async_write_barrier();
    }
}
