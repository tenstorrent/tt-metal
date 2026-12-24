// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// relu2_expert_ffn reader (NCRISC / NoC0).
//
// compute cores: expert offsets/counts -> cb_meta (for compute), TileSum zero tile, per-expert weight
//                slices W1[:, my N1 cols] and W2[group K-range, my L_J cols] (prefetched one expert ahead,
//                one batch of async reads + one barrier per expert), and the x K-block multicast receive
//                (handshake) into cb_x.
// prep cores:    expert offsets/counts -> cb_meta (for prep compute), row-major x block reads into cb_x_rm
//                for the K-block rounds this prep core owns (round % n_prep == prep index).
//
// The x / gather / reduce protocols are rounds every core walks in the same (expert, chunk, block) order;
// see op_design.md "Block schedule".

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "api/debug/kernel_profiler.hpp"
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

using namespace dataflow_kernel_lib;

namespace {

constexpr uint32_t N_EXPERTS = 16;
constexpr uint32_t TILE_ROWS = 32;

constexpr uint32_t M_BLK = get_named_compile_time_arg_val("block_m_tiles");
constexpr uint32_t KB = get_named_compile_time_arg_val("block_k_tiles");
constexpr uint32_t LT = get_named_compile_time_arg_val("lt");
constexpr uint32_t IT = get_named_compile_time_arg_val("it");
constexpr uint32_t N1 = get_named_compile_time_arg_val("n1");
constexpr uint32_t LJ = get_named_compile_time_arg_val("lj");
constexpr uint32_t S = get_named_compile_time_arg_val("group_size");
constexpr uint32_t N_PREP = get_named_compile_time_arg_val("n_prep");
constexpr uint32_t ROW_BYTES = get_named_compile_time_arg_val("row_bytes");
constexpr uint32_t WEIGHT_ISSUE_SPREAD = get_named_compile_time_arg_val("weight_issue_spread");
constexpr uint32_t I_I = S * N1;
constexpr uint32_t NKB = LT / KB;
constexpr uint32_t XBLK = M_BLK * KB;    // tiles per x K-block
constexpr uint32_t SEG_BYTES = KB * 64;  // one row segment of a K-block (KB tiles * 32 bf16)
constexpr uint32_t W1_TILES = LT * N1;
constexpr uint32_t W2_TILES = I_I * LJ;

constexpr uint32_t cb_meta_id = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_x_id = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_w1_id = get_named_compile_time_arg_val("cb_w1");
constexpr uint32_t cb_w2_id = get_named_compile_time_arg_val("cb_w2");
constexpr uint32_t cb_red_zero_id = get_named_compile_time_arg_val("cb_red_zero");
constexpr uint32_t cb_x_rm_id = get_named_compile_time_arg_val("cb_x_rm");

constexpr auto x_args = TensorAccessorArgs<0>();
constexpr auto off_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto cnt_args = TensorAccessorArgs<off_args.next_compile_time_args_offset()>();
constexpr auto w1_args = TensorAccessorArgs<cnt_args.next_compile_time_args_offset()>();
constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();

struct ExpertTable {
    uint32_t off[N_EXPERTS];
    uint32_t cnt[N_EXPERTS];
    uint32_t row_tiles(uint32_t e) const { return (cnt[e] + TILE_ROWS - 1) / TILE_ROWS; }
    uint32_t chunks(uint32_t e) const { return (row_tiles(e) + M_BLK - 1) / M_BLK; }
    uint32_t next_nonempty(uint32_t e) const {
        while (e < N_EXPERTS && cnt[e] == 0) {
            ++e;
        }
        return e;
    }
};

// Read the device-resident offsets / counts (two 64 B pages) into cb_meta and keep a local copy.
FORCE_INLINE void load_expert_table(ExpertTable& t) {
    const uint32_t off_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cnt_addr = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t PAGE = N_EXPERTS * sizeof(uint32_t);
    const auto off_acc = TensorAccessor(off_args, off_addr, PAGE);
    const auto cnt_acc = TensorAccessor(cnt_args, cnt_addr, PAGE);
    CircularBuffer cb_meta(cb_meta_id);
    cb_meta.reserve_back(1);
    const uint32_t meta_l1 = cb_meta.get_write_ptr();
    noc_async_read(off_acc.get_noc_addr(0), meta_l1, PAGE);
    noc_async_read(cnt_acc.get_noc_addr(0), meta_l1 + PAGE, PAGE);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
        t.off[e] = meta[e];
        t.cnt[e] = meta[N_EXPERTS + e];
    }
    cb_meta.push_back(1);
}

template <bool IS_PREP>
void run() {
    // Value-dependent offsets keep the role-specific pipe calls of the other role uninstantiated.
    constexpr auto xmc = McastArgs<
        get_named_compile_time_arg_val("xmc_ct_offset") + (IS_PREP ? 0 : 0),
        get_named_compile_time_arg_val("xmc_rt_offset")>();

    ExpertTable table;
    load_expert_table(table);

    if constexpr (IS_PREP) {
        // ---------------- prep core: row-major x block reads ----------------
        const uint32_t q = get_arg_val<uint32_t>(2);
        const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
        const auto x_acc = TensorAccessor(x_args, x_addr, ROW_BYTES);
        CircularBuffer cb_x_rm(cb_x_rm_id);
        uint32_t round = 0;
        for (uint32_t e = table.next_nonempty(0); e < N_EXPERTS; e = table.next_nonempty(e + 1)) {
            const uint32_t m_e = table.row_tiles(e);
            const uint32_t n_chunks = table.chunks(e);
            for (uint32_t c = 0; c < n_chunks; ++c) {
                const uint32_t m_left = m_e - c * M_BLK;
                const uint32_t m_t = m_left < M_BLK ? m_left : M_BLK;  // valid tile-rows of this chunk
                const uint32_t row0 = table.off[e] + c * M_BLK * TILE_ROWS;
                for (uint32_t b = 0; b < NKB; ++b, ++round) {
                    if (round % N_PREP != q) {
                        continue;
                    }
                    {
                        MaybeDeviceZoneScope("prep-x-read-wait");
                        cb_x_rm.reserve_back(XBLK);  // nominal block; rows >= m_t stay stale (never written out)
                    }
                    MaybeDeviceZoneScope("prep-x-read");
                    const uint32_t l1 = cb_x_rm.get_write_ptr();
                    for (uint32_t r = 0; r < m_t * TILE_ROWS; ++r) {
                        noc_async_read(x_acc.get_noc_addr(row0 + r, b * SEG_BYTES), l1 + r * SEG_BYTES, SEG_BYTES);
                    }
                    noc_async_read_barrier();
                    cb_x_rm.push_back(XBLK);
                }
            }
        }
    } else {
        // ---------------- compute core: weights + x multicast receive ----------------
        const uint32_t g = get_arg_val<uint32_t>(0);
        const uint32_t s = get_arg_val<uint32_t>(1);
        const uint32_t mm1_col0 = g * I_I + s * N1;  // my mm1 columns of I
        const uint32_t mm2_row0 = g * I_I;           // my group's mm2 K-range
        const uint32_t mm2_col0 = s * LJ;            // my output columns of L

        prepare_reduce_auxiliary_tiles<
            cb_red_zero_id,
            compute_kernel_lib::ReduceAlgorithm::TileSum,
            PoolType::SUM,
            ReduceDim::REDUCE_ROW>();

        CircularBuffer cb_w1(cb_w1_id);
        CircularBuffer cb_w2(cb_w2_id);
        CircularBuffer cb_x(cb_x_id);
        const uint32_t w_tile_bytes = get_tile_size(cb_w1_id);
        Noc noc;
        auto x_receiver = xmc.receiver(noc);

        // load_weights_block: one async batch per expert (barrier issued by the caller). Tiles are numbered
        // linearly over [W1 slice | W2 slice] so the batch can be issued in pieces between x rounds.
        constexpr uint32_t W_TILES = W1_TILES + W2_TILES;
        uint32_t w1_l1 = 0, w2_l1 = 0, w1_base = 0, w2_base = 0;
        auto reserve_weights = [&](uint32_t e) {
            cb_w1.reserve_back(W1_TILES);
            cb_w2.reserve_back(W2_TILES);
            w1_l1 = cb_w1.get_write_ptr();
            w2_l1 = cb_w2.get_write_ptr();
            w1_base = get_common_arg_val<uint32_t>(4 + e);
            w2_base = get_common_arg_val<uint32_t>(4 + N_EXPERTS + e);
        };
        auto issue_weights = [&](uint32_t t0, uint32_t t1) {
            const auto w1 = TensorAccessor(w1_args, w1_base, w_tile_bytes);
            const auto w2 = TensorAccessor(w2_args, w2_base, w_tile_bytes);
            for (uint32_t t = t0; t < t1; ++t) {
                if (t < W1_TILES) {
                    const uint32_t k = t / N1, n = t % N1;
                    noc_async_read(w1.get_noc_addr(k * IT + mm1_col0 + n), w1_l1 + t * w_tile_bytes, w_tile_bytes);
                } else {
                    const uint32_t u = t - W1_TILES;
                    const uint32_t k = u / LJ, l = u % LJ;
                    noc_async_read(
                        w2.get_noc_addr((mm2_row0 + k) * LT + mm2_col0 + l), w2_l1 + u * w_tile_bytes, w_tile_bytes);
                }
            }
        };

        uint32_t e = table.next_nonempty(0);
        if (e < N_EXPERTS) {
            MaybeDeviceZoneScope("w-first");
            reserve_weights(e);
            issue_weights(0, W_TILES);
            noc_async_read_barrier();
            cb_w1.push_back(W1_TILES);
            cb_w2.push_back(W2_TILES);
        }
        uint32_t round = 0;
        while (e < N_EXPERTS) {
            const uint32_t next = table.next_nonempty(e + 1);
            const uint32_t n_chunks = table.chunks(e);
            // WEIGHT_ISSUE_SPREAD: issue the next expert's reads in one piece per x round of this expert, so the
            // (bandwidth-paced) issue loop does not hold back this expert's x acks; 0 = all up front.
            const uint32_t n_rounds = WEIGHT_ISSUE_SPREAD ? n_chunks * NKB : 1;
            const uint32_t piece = (W_TILES + n_rounds - 1) / n_rounds;
            uint32_t issued = 0;
            if (next < N_EXPERTS) {
                MaybeDeviceZoneScope("w-prefetch-issue");
                reserve_weights(next);  // never blocks with W_DEPTH >= 3
                if (!WEIGHT_ISSUE_SPREAD) {
                    issue_weights(0, W_TILES);
                    issued = W_TILES;
                }
            }
            for (uint32_t c = 0; c < n_chunks; ++c) {
                for (uint32_t b = 0; b < NKB; ++b, ++round) {
                    {
                        MaybeDeviceZoneScope("x-recv-slot-wait");
                        cb_x.reserve_back(XBLK);
                    }
                    {
                        MaybeDeviceZoneScope("x-recv");
                        x_receiver.receive(round);
                    }
                    cb_x.push_back(XBLK);
                    if (next < N_EXPERTS && issued < W_TILES) {
                        MaybeDeviceZoneScope("w-prefetch-issue");
                        const uint32_t end = issued + piece < W_TILES ? issued + piece : W_TILES;
                        issue_weights(issued, end);
                        issued = end;
                    }
                }
            }
            if (next < N_EXPERTS) {
                MaybeDeviceZoneScope("w-prefetch-wait");
                noc_async_read_barrier();
                cb_w1.push_back(W1_TILES);
                cb_w2.push_back(W2_TILES);
            }
            e = next;
        }
    }
}

}  // namespace

void kernel_main() { run<get_named_compile_time_arg_val("is_prep") != 0>(); }
