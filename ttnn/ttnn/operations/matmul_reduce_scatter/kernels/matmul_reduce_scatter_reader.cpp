// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core W feeder (NCRISC, NoC0).
//
// cb_wgt: the slot's W block (kb x block_n bf8_b tiles per K-block), read from DRAM by the grid column's row-0 core and
// multicast down the column (ttnn.Mcast "w", handshake per round). cb_wgt holds wgt_depth blocks; block g lives in
// slot g % wgt_depth. (A is fed by the writer RISC on NoC1, so the two multicasts use different NoCs and RISCs.)
//
// The sender is event-driven (Perf 2, feed_issue): one loop polls "the oldest unsent block has landed" (its read
// transaction id drained) between the K rows of reads it issues ahead, with up to W_AHEAD blocks of reads in flight
// (read trids 1..W_AHEAD; a new block only once cb_wgt has its slot). A landed block is multicast at once, so neither
// an issue loop nor a whole-block barrier sits between a block's arrival and its multicast, and reads stay in flight
// under every multicast (in slot 0, where A and W share the DRAM, the feed then runs at the DRAM's pace).
// Reads: tile (k, n) is page k * Nt + n; pages NUM_DRAM_BANKS apart sit one aligned page apart in the same bank (the
// TensorAccessor contiguity contract, contiguous_page_stride()), so the tiles P = NB / gcd(Nt, NB) K rows apart in a
// column share a bank, P * Nt / NB pages apart. The block's first P x block_n addresses come from the TensorAccessor,
// every later tile's by one add; one-packet reads in the op's k-major tile order (each K row touches all the block's
// banks, so every bank is busy from the block's first reads).
// The multicast returns once issued (SourceL1Guard::CallerManaged): slot g % depth is rewritten only by the reads of
// block g + depth, issued after the flush that precedes the send of block g + 1 (depth >= W_AHEAD + 2).
// Slot 0's first K-block goes as s0_split units of kb / s0_split K rows (Perf 2, slot0_shape: each unit its own read
// transaction id and multicast, so the compute starts on the first one); the loop runs over units (block 0's units,
// then one unit per block) exactly as over blocks, W_AHEAD units in flight.

// RAW API (helper bypass, measured — keep it): no kernel-lib helper offers a stream of reads with several blocks in
// flight whose completion is tested without blocking; the public noc_async_read_barrier_with_trid blocks, so the loop
// polls the internal noc_cmd_buf_ready + ncrisc_noc_read_with_transaction_id_flushed (Perf 2, glm53_dense_ffn_down,
// full op fastest chip: blocking trid barrier 115.38 us vs polled 114.74 us, same session). Per-tile
// TensorAccessor::get_noc_addr is replaced by one add from each block's first addresses (W issue 1.65 -> ~1.0 us per
// block); McastArgs stays (send<SourceL1Guard::CallerManaged>: sender time per multicast 1.05-1.3 -> ~0.7 us).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
// Stage zones (permanent): compiled in when the host sets MRS_ZONES=1 (per-stage breakdown runs). Off by default:
// at this granularity (per K-block, per item) they overflow the device profiler's per-RISC buffer under the
// perf_measure protocol (600 calls per read), which then drops programs.
#if defined(MRS_ZONES)
#if __has_include("ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp")
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#endif
#ifndef MaybeDeviceZoneScope
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
#else
#define MaybeDeviceZoneScope(name)
#endif

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_wgt = get_compile_time_arg_val(0);
    constexpr uint32_t tensor_k_tiles = get_compile_time_arg_val(1);  // Kt
    constexpr uint32_t kb = get_compile_time_arg_val(2);              // K tiles per block
    constexpr uint32_t block_n = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_n_tiles = get_compile_time_arg_val(4);  // W row pitch in tiles
    constexpr uint32_t num_slots = get_compile_time_arg_val(5);
    constexpr uint32_t wgt_page = get_compile_time_arg_val(6);
    constexpr uint32_t wgt_depth = get_compile_time_arg_val(7);  // blocks in cb_wgt
    constexpr uint32_t s0_split = get_compile_time_arg_val(8);   // units of slot 0's first K-block
    constexpr auto wgt_args = TensorAccessorArgs<9>();
    constexpr auto mc_wgt = McastArgs<
        get_named_compile_time_arg_val("w_ct_offset"),
        get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t num_kblocks = tensor_k_tiles / kb;
    constexpr uint32_t wgt_block_tiles = kb * block_n;
    constexpr uint32_t wgt_block_bytes = wgt_block_tiles * wgt_page;
    constexpr uint32_t total_blocks = num_slots * num_kblocks;
    static_assert(wgt_depth >= 3, "read g+1 while multicasting g and computing g-1");
    // unit u: block 0's units first (u < s0_split, block 0, part u), then block u - s0_split + 1 whole
    constexpr uint32_t total_units = total_blocks - 1 + s0_split;
    constexpr uint32_t unit0_rows = kb / s0_split;
    static_assert(kb % s0_split == 0, "slot 0's first K-block splits into whole K rows");
    auto unit_tiles = [](uint32_t u) { return u < s0_split ? unit0_rows * block_n : wgt_block_tiles; };

    const uint32_t wgt_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t n_start_idx = 1;  // per slot: first W tile-column of this core's piece

    Noc noc;
    CircularBuffer wgt_buf(cb_wgt);
    const auto wgt = TensorAccessor(wgt_args, wgt_addr);
#if defined(MRS_ABL_NODM)
    // perf-only ablation: no W reads or multicast, CB handshakes kept
    for (uint32_t u = 0; u < total_units; ++u) {
        wgt_buf.reserve_back(unit_tiles(u));
        wgt_buf.push_back(unit_tiles(u));
    }
    return;
#endif
    const bool wgt_sender = mc_wgt.can_send();

    if (wgt_sender) {
        constexpr uint32_t W_AHEAD = 2;  // W blocks of reads in flight (Perf 2: 2 and 3 measured equal, 1 slower)
        // slot reuse: block h is issued once block h - W_AHEAD + 1 is sent, i.e. after the flush that guarantees the
        // multicast of h - W_AHEAD - 1 >= h - depth has left L1
        static_assert(wgt_depth >= W_AHEAD + 1, "cb_wgt holds the blocks in flight plus the one being multicast");
        constexpr uint32_t NB = NUM_DRAM_BANKS;
        constexpr uint32_t gcd_nb = [] {
            uint32_t a = tensor_n_tiles % NB, b = NB;
            while (a) {
                const uint32_t t = b % a;
                b = a;
                a = t;
            }
            return b;
        }();
        constexpr uint32_t P = NB / gcd_nb;                                // K rows between same-bank tiles
        constexpr uint32_t runs = P < kb ? P : kb;                         // address rows per block
        constexpr uint32_t src_step = P * tensor_n_tiles / NB * wgt_page;  // bytes between them in the bank
        const uint32_t base = wgt_buf.get_write_ptr();                     // slot 0 (fresh CB)
        auto pipe = mc_wgt.optional_sender(noc);
        uint64_t row0[runs][block_n] = {};  // the issuing block's first `runs` K rows of tile addresses
        // units (send_g / iss_g count units); the issuing unit: K rows [k_lo, k_lo + iss_rows) of its block
        uint32_t send_g = 0, iss_g = 0, iss_k = 0, dst = 0, k_lo = 0, iss_rows = kb;
#if defined(MRS_ZONES)
        // per-call totals (a zone per K row would overflow the profiler): time issuing reads, and time the loop found
        // no landed block and no read it could issue (waiting on the DRAM or on the compute to free a slot)
        uint64_t t_issue = 0, t_idle = 0;
#endif
        while (send_g < total_units) {
            if (iss_g > send_g && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + send_g % W_AHEAD)) {
                // unit send_g landed (the cmd-buf check orders the counter poll after the last read's issue)
                invalidate_l1_cache();
                const bool part = send_g < s0_split;  // a unit of block 0 (ring slot 0)
                const uint32_t nt = part ? unit0_rows * block_n : wgt_block_tiles;
                {
                    MaybeDeviceZoneScope("rd-mcast");
                    const uint32_t src = base + (part ? send_g * unit0_rows * block_n * wgt_page
                                                      : ((send_g - s0_split + 1) % wgt_depth) * wgt_block_bytes);
                    noc_async_writes_flushed();  // the multicast of send_g - 1 has left L1
                    if (pipe) {
                        pipe->template send<SourceL1Guard::CallerManaged>(src, src, nt * wgt_page);
                    }
                }
                wgt_buf.push_back(nt);
                ++send_g;
                continue;
            }
#if defined(MRS_ZONES)
            const uint64_t t0 = get_timestamp();
#endif
            if (iss_g < total_units && iss_g - send_g < W_AHEAD) {
                if (iss_k == 0) {
                    // in flight counted as whole blocks (a unit of block 0 reserves a block's tiles: a wait, never more)
                    if (!wgt_buf.pages_reservable_at_back((iss_g - send_g + 1) * wgt_block_tiles)) {
#if defined(MRS_ZONES)
                        t_idle += get_timestamp() - t0;
#endif
                        continue;  // the compute has not freed unit iss_g's slot yet
                    }
                    const uint32_t g = iss_g < s0_split ? 0 : iss_g - s0_split + 1;  // the unit's block
                    k_lo = iss_g < s0_split ? iss_g * unit0_rows : 0;
                    iss_rows = iss_g < s0_split ? unit0_rows : kb;
                    if (k_lo == 0) {
                        const uint32_t k0 = (g % num_kblocks) * kb;
                        const uint32_t n0 = get_arg_val<uint32_t>(n_start_idx + g / num_kblocks);
                        for (uint32_t r = 0; r < runs; ++r) {
                            for (uint32_t n = 0; n < block_n; ++n) {
                                row0[r][n] = wgt.get_noc_addr((k0 + r) * tensor_n_tiles + n0 + n);
                            }
                        }
                        dst = base + (g % wgt_depth) * wgt_block_bytes;
                    }
                    noc_async_read_set_trid(1 + iss_g % W_AHEAD);
                }
                const uint32_t kk = k_lo + iss_k;  // K row within the block
                const uint32_t off = (kk / P) * src_step;
                uint32_t d = dst + kk * block_n * wgt_page;
                for (uint32_t n = 0; n < block_n; ++n) {
                    noc_async_read<NOC_MAX_BURST_SIZE>(row0[kk % P][n] + off, d, wgt_page);
                    d += wgt_page;
                }
                if (++iss_k == iss_rows) {
                    iss_k = 0;
                    ++iss_g;
                }
#if defined(MRS_ZONES)
                t_issue += get_timestamp() - t0;
            } else {
                t_idle += get_timestamp() - t0;
#endif
            }
        }
#if defined(MRS_ZONES)
        DeviceTimestampedData("rd-issue-t", t_issue);
        DeviceTimestampedData("rd-idle-t", t_idle);
#endif
        noc_async_read_set_trid(0);
        noc_async_write_barrier();  // the last multicast has landed
    } else {
        for (uint32_t u = 0; u < total_units; ++u) {
            const uint32_t nt = unit_tiles(u);
            wgt_buf.reserve_back(nt);
            MaybeDeviceZoneScope("rd-mcast");
            auto pipe = mc_wgt.optional_receiver(noc);
            if (pipe) {
                pipe->receive();
            }
            wgt_buf.push_back(nt);
        }
    }
}
