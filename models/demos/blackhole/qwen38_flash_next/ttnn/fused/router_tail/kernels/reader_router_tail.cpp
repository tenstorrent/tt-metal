// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail, reader. A group of `group` cores serves one token row (group 1: one core serves every row of its
// token_mask): core `slot` reads logits tiles first_tile .. first_tile + n_tiles - 1 (fp32 or bf16) and keeps their
// top_k per row (router_select.h). A helper (slot > 0) writes its list into the leader's cb_cand at its slot and raises
// the leader's semaphore; the leader waits for the group, merges the lists in slot order (= expert order, so equal
// values keep the lower expert) and writes, per row it owns,
//   cb_top    row r: the top_k logits as fp32, the other columns -1e30 (their exp is 0);
//   cb_shift  row r: the largest logit in every column (the softmax's shift);
//   cb_idx_t  [k, token]: the experts, as the writer reads them.
// Rows the leader does not own are 0 in cb_top / cb_shift. Runtime args: logits_addr, tile_row, rows_in_tile,
// token_mask, first_tile, n_tiles, group, slot, leader NoC x, leader NoC y.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "router_select.h"

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_row = get_arg_val<uint32_t>(1);
    const uint32_t rows_in_tile = get_arg_val<uint32_t>(2);
    const uint32_t token_mask = get_arg_val<uint32_t>(3);
    const uint32_t first_tile = get_arg_val<uint32_t>(4);
    const uint32_t n_tiles = get_arg_val<uint32_t>(5);
    const uint32_t group = get_arg_val<uint32_t>(6);
    const uint32_t slot = get_arg_val<uint32_t>(7);
    const uint32_t leader_x = get_arg_val<uint32_t>(8);
    const uint32_t leader_y = get_arg_val<uint32_t>(9);

    constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t cb_sum_scaler = get_named_compile_time_arg_val("cb_sum_scaler");
    constexpr uint32_t cb_top = get_named_compile_time_arg_val("cb_top");
    constexpr uint32_t cb_shift = get_named_compile_time_arg_val("cb_shift");
    constexpr uint32_t cb_idx_t = get_named_compile_time_arg_val("cb_idx_t");
    constexpr uint32_t cb_cand = get_named_compile_time_arg_val("cb_cand");
    constexpr uint32_t sem_cand = get_named_compile_time_arg_val("sem_cand");
    constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t logit_bytes = get_named_compile_time_arg_val("logit_bytes");
    constexpr uint32_t padding = 0xF149F2CAu;   // -1e30f
    constexpr uint32_t list_words = 2 * top_k;  // a slot of cb_cand: top_k value bits, then top_k experts
    static_assert(logit_bytes == 4 || logit_bytes == 2, "fp32 or bf16 logits");
    static_assert((list_words * 4) % 16 == 0, "slots must keep the NoC's 16-byte L1 alignment");

    constexpr auto logits_args = TensorAccessorArgs<0, 0>();
    const auto logits = TensorAccessor(logits_args, logits_addr);

    const Noc noc;
    DataflowBuffer in0(cb_in0);  // the reader's own staging: never pushed
    const uint32_t tile_bytes = in0.get_entry_size();
    in0.reserve_back(Wt);
    for (uint32_t w = 0; w < n_tiles; ++w) {
        noc.async_read(
            logits, in0, tile_bytes, {.page_id = tile_row * Wt + first_tile + w}, {.offset_bytes = w * tile_bytes});
    }
    if (slot == 0) {
        dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
            cb_sum_scaler,
            ckernel::PoolType::SUM,
            ckernel::ReduceDim::REDUCE_ROW>();
    }
    DataflowBuffer cand(cb_cand);  // never pushed: the group's lists, at one address on every core of the program
    cand.reserve_back(1);
    const uint32_t cand_base = cand.get_write_ptr();
    noc.async_read_barrier();
    invalidate_l1_cache();  // the staged tiles and the helpers' lists land by NoC

    const uint32_t staged = in0.get_write_ptr();
    const auto scan = [&](uint32_t row, uint32_t* bits, uint16_t* experts) {
        const auto load = [&](uint32_t e) -> uint32_t {
            const uint32_t offset = (e >> 5) * 1024 + router_select::face_offset(row, e & 31);
            if constexpr (logit_bytes == 4) {
                return CoreLocalMem<volatile uint32_t>(staged)[offset];
            } else {
                return static_cast<uint32_t>(CoreLocalMem<volatile uint16_t>(staged)[offset]) << 16;
            }
        };
        const auto expert = [&](uint32_t e) -> uint32_t { return first_tile * 32 + e; };
        router_select::top_k<top_k>(load, expert, n_tiles * 32, bits, experts);
    };
    const auto store = [&](uint32_t at, const uint32_t* bits, const uint16_t* experts) {
        const CoreLocalMem<volatile uint32_t> words(at);
        for (uint32_t k = 0; k < top_k; ++k) {
            words[k] = bits[k];
            words[top_k + k] = experts[k];
        }
    };

    Semaphore<> landed(sem_cand);
    if (slot != 0) {
        // a helper serves exactly one row: its list goes to the leader's slot
        uint32_t row = 0;
        while (((token_mask >> row) & 1u) == 0) {
            ++row;
        }
        uint32_t bits[top_k];
        uint16_t experts[top_k];
        scan(row, bits, experts);
        const uint32_t at = cand_base + slot * list_words * 4;
        store(at, bits, experts);
        invalidate_l1_cache();  // a fence on Blackhole: the stores are in L1 before the NoC reads them
        noc.async_write(
            CoreLocalMem<uint32_t>(at),
            UnicastEndpoint{},
            list_words * 4,
            {},
            {.noc_x = leader_x, .noc_y = leader_y, .addr = at});
        noc.async_write_barrier();
        landed.up(noc, leader_x, leader_y, 1);
        noc.async_atomic_barrier();
        return;
    }

    DataflowBuffer top(cb_top);
    DataflowBuffer shift(cb_shift);
    DataflowBuffer idx_t(cb_idx_t);
    top.reserve_back(1);
    shift.reserve_back(1);
    idx_t.reserve_back(1);
    const CoreLocalMem<volatile uint32_t> top_words(top.get_write_ptr());
    const CoreLocalMem<volatile uint32_t> shift_words(shift.get_write_ptr());
    const CoreLocalMem<volatile uint32_t> idx_words(idx_t.get_write_ptr());
    for (uint32_t i = 0; i < 1024; ++i) {
        top_words[i] = 0u;
        shift_words[i] = 0u;
    }
    for (uint32_t row = 0; row < rows_in_tile; ++row) {
        if (((token_mask >> row) & 1u) == 0) {
            continue;
        }
        uint32_t bits[top_k];
        uint16_t experts[top_k];
        scan(row, bits, experts);
        if (group > 1) {
            store(cand_base, bits, experts);
            landed.wait(group - 1);
            invalidate_l1_cache();
            const CoreLocalMem<volatile uint32_t> lists(cand_base);
            const auto load = [&](uint32_t i) -> uint32_t { return lists[(i / top_k) * list_words + i % top_k]; };
            const auto expert = [&](uint32_t i) -> uint32_t {
                return lists[(i / top_k) * list_words + top_k + i % top_k];
            };
            router_select::top_k<top_k>(load, expert, group * top_k, bits, experts);
        }
        for (uint32_t col = 0; col < 32; ++col) {
            top_words[router_select::face_offset(row, col)] = col < top_k ? bits[col] : padding;
            shift_words[router_select::face_offset(row, col)] = bits[0];
        }
        for (uint32_t k = 0; k < top_k; ++k) {
            idx_words[router_select::face_offset(k, row)] = experts[k];
        }
    }
    top.push_back(1);
    shift.push_back(1);
    idx_t.push_back(1);
}
