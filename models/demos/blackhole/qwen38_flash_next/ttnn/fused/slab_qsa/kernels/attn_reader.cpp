// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Attention core, reader: the units' projected query and gate tiles (columns of the fused projection), their rotary
// rows and the query norm's weight; then the key / value chunks: grants a slot's credit once compute has popped it,
// pushes a chunk when its slot's semaphore shows it.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "attn_common.h"
void kernel_main() {
    uint32_t arg = 0;
    const uint32_t position_addr = get_arg_val<uint32_t>(arg++), projection_addr = get_arg_val<uint32_t>(arg++),
                   cos_addr = get_arg_val<uint32_t>(arg++), sin_addr = get_arg_val<uint32_t>(arg++),
                   gamma_addr = get_arg_val<uint32_t>(arg++), first = get_arg_val<uint32_t>(arg++),
                   units = get_arg_val<uint32_t>(arg++);
    const uint32_t feeder_xy = arg;  // x, y per feeder
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows"),
                       feeders = get_named_compile_time_arg_val("feeders"),
                       projection_tiles = get_named_compile_time_arg_val("projection_tiles"),
                       qg_first = get_named_compile_time_arg_val("qg_first"),
                       units_max = get_named_compile_time_arg_val("units_max"),
                       sem_credit = get_named_compile_time_arg_val("sem_credit"),
                       sem_slot = get_named_compile_time_arg_val("sem_slot");
    constexpr auto position_args = TensorAccessorArgs<0>();
    constexpr auto projection_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<projection_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    const auto position = TensorAccessor(position_args, position_addr);
    const auto projection = TensorAccessor(projection_args, projection_addr);
    const auto cos = TensorAccessor(cos_args, cos_addr);
    const auto sin = TensorAccessor(sin_args, sin_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    const uint32_t tile = get_tile_size(cb_kv);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t scratch = get_write_ptr(cb_scratch);
    noc_async_read(position.get_noc_addr(0), scratch, 4);
    cb_reserve_back(cb_gamma, DIM_TILES);
    const uint32_t gamma_base = get_write_ptr(cb_gamma);
    for (uint32_t d = 0; d < DIM_TILES; ++d) {
        noc_async_read(gamma.get_noc_addr(d), gamma_base + d * tile, tile);
    }
    noc_async_read_barrier();
    const uint32_t chunks = chunks_of(*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch), rows);
    // the weight's one row repeated over its tile's rows
    for (uint32_t d = 0; d < DIM_TILES; ++d) {
        for (uint32_t face = 0; face < 4; ++face) {
            const auto* src = reinterpret_cast<tt_l1_ptr uint32_t*>(gamma_base + d * tile + (face & 1) * 512);
            auto* dst = reinterpret_cast<tt_l1_ptr uint32_t*>(gamma_base + d * tile + face * 512);
            for (uint32_t r = face < 2 ? 1 : 0; r < 16; ++r) {
                for (uint32_t w = 0; w < 8; ++w) {
                    dst[r * 8 + w] = src[w];
                }
            }
        }
    }
    cb_reserve_back(cb_ctl, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl)) = chunks;
    cb_push_back(cb_ctl, 1);
    cb_push_back(cb_gamma, DIM_TILES);
    for (uint32_t u = first; u < first + units; ++u) {
        const uint32_t t = u / HEADS, page = t * projection_tiles + qg_first + (u % HEADS) * 2 * DIM_TILES;
        cb_reserve_back(cb_q_raw, DIM_TILES);
        cb_reserve_back(cb_rope, 2 * ROPE_TILES);
        const uint32_t q = get_write_ptr(cb_q_raw), rope = get_write_ptr(cb_rope);
        for (uint32_t d = 0; d < DIM_TILES; ++d) {
            noc_async_read(projection.get_noc_addr(page + d), q + d * tile, tile);
        }
        for (uint32_t d = 0; d < ROPE_TILES; ++d) {
            noc_async_read(cos.get_noc_addr(t * ROPE_TILES + d), rope + d * tile, tile);
            noc_async_read(sin.get_noc_addr(t * ROPE_TILES + d), rope + (ROPE_TILES + d) * tile, tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb_q_raw, DIM_TILES);
        cb_push_back(cb_rope, 2 * ROPE_TILES);
    }

    volatile tt_l1_ptr uint32_t* slot_sem[KV_SLOTS];
    for (uint32_t s = 0; s < KV_SLOTS; ++s) {
        slot_sem[s] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_slot + s));
    }
    const uint32_t credit_addr = get_semaphore(sem_credit);
    uint32_t granted = 0, pushed = 0, popped = 0;
    const auto grant = [&]() {
        const uint32_t f = granted % feeders;
        noc_semaphore_inc(
            get_noc_addr(
                get_arg_val<uint32_t>(feeder_xy + 2 * f), get_arg_val<uint32_t>(feeder_xy + 2 * f + 1), credit_addr),
            1);
        ++granted;
    };
    while (granted < chunks && granted < KV_SLOTS) {
        grant();
    }
    volatile tt_reg_ptr uint32_t* acked = get_cb_tiles_acked_ptr(cb_kv);
    uint16_t seen = static_cast<uint16_t>(*acked);
    while (popped < chunks) {  // to the last chunk: the gates take the memory of the raw queries
        invalidate_l1_cache();
        if (pushed < chunks && *slot_sem[pushed % KV_SLOTS] >= pushed + 1) {
            cb_reserve_back(cb_kv, KV_TILES);  // free since the grant
            cb_push_back(cb_kv, KV_TILES);
            ++pushed;
        }
        const uint16_t now = static_cast<uint16_t>(*acked);
        while (static_cast<uint16_t>(now - seen) >= KV_TILES) {
            seen += KV_TILES;
            ++popped;
        }
        if (granted < chunks && granted < popped + KV_SLOTS) {
            grant();
        }
    }
    for (uint32_t u = first; u < first + units; ++u) {  // the gates, read last: one unit at a time
        const uint32_t page = u / HEADS * projection_tiles + qg_first + ((u % HEADS) * 2 + 1) * DIM_TILES;
        cb_reserve_back(cb_gate, DIM_TILES);
        for (uint32_t d = 0; d < DIM_TILES; ++d) {
            noc_async_read(projection.get_noc_addr(page + d), get_write_ptr(cb_gate) + d * tile, tile);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gate, DIM_TILES);
    }
    noc_async_read_barrier();
    noc_async_atomic_barrier();
}
