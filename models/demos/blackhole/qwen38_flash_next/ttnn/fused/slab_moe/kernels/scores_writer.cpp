// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab routing, writer: the scores tile's and the index tile's first top_k columns as ROW_MAJOR rows (bf16, uint16),
// and this tile row's word of every local expert's token mask (masks page e, word t: bit r = token 32 t + r is routed
// to e).  With pad_rows a row whose page of the real-row column holds 0 is padding: its scores are zero (the reduce
// reads none of its expert rows) and it is in no mask, so no expert's weights are read for it.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t ids_addr = get_arg_val<uint32_t>(0), scores_rm_addr = get_arg_val<uint32_t>(1),
                   ids_rm_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   count = get_arg_val<uint32_t>(4), masks_addr = get_arg_val<uint32_t>(5),
                   first_expert = get_arg_val<uint32_t>(6), real_addr = get_arg_val<uint32_t>(7);
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k"),
                       id_bytes = get_named_compile_time_arg_val("id_bytes");
    constexpr uint32_t cb_ids = 4, cb_words = 5, cb_scores = 16,
                       experts = get_named_compile_time_arg_val("local_experts"),
                       PITCH = 64;  // DRAM writes keep the address mod 64
    constexpr bool pad_rows = get_named_compile_time_arg_val("pad_rows") != 0;
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto scores_rm_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto ids_rm_args = TensorAccessorArgs<scores_rm_args.next_compile_time_args_offset()>();
    constexpr auto masks_args = TensorAccessorArgs<ids_rm_args.next_compile_time_args_offset()>();
    const auto masks = TensorAccessor(masks_args, masks_addr);
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto scores_rm = TensorAccessor(scores_rm_args, scores_rm_addr);
    const auto ids_rm = TensorAccessor(ids_rm_args, ids_rm_addr);
    const uint32_t l1 = get_write_ptr(cb_ids), words = (get_write_ptr(cb_words) + PITCH - 1) & ~(PITCH - 1);
    for (uint32_t t = first; t < first + count; ++t) {
        noc_async_read(ids.get_noc_addr(t), l1, 1024 * id_bytes);
        if constexpr (pad_rows) {  // into the words' place, until the ids are read
            constexpr auto real_args = TensorAccessorArgs<masks_args.next_compile_time_args_offset()>();
            const auto real = TensorAccessor(real_args, real_addr);
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_read(real.get_noc_addr(t * 32 + r), words + r * PITCH, 4);
            }
        }
        cb_wait_front(cb_scores, 1);
        const uint32_t scores = get_read_ptr(cb_scores);
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t real_rows = 0xFFFFFFFF;  // bit r: row r is a token's
        if constexpr (pad_rows) {
            for (uint32_t r = 0; r < 32; ++r) {
                if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words + r * PITCH) == 0) {
                    real_rows &= ~(1u << r);
                    auto* row =
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scores + (r >> 4) * 1024 + (r & 15) * 32);
                    for (uint32_t k = 0; k < top_k; ++k) {
                        row[k] = 0;
                    }
                }
            }
        }
        if constexpr (id_bytes == 4) {  // uint32 ids to uint16 in place: the element order is unchanged
            auto* wide = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
            auto* narrow = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1);
            for (uint32_t i = 0; i < 1024; ++i) {
                narrow[i] = wide[i];
            }
        }
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row = (r >> 4) * 1024 + (r & 15) * 32;  // top_k <= 16: the left faces
            noc_async_write(scores + row, scores_rm.get_noc_addr(t * 32 + r), top_k * 2);
            noc_async_write(l1 + row, ids_rm.get_noc_addr(t * 32 + r), top_k * 2);
        }
        const uint32_t at = (t * 4) % PITCH;
        for (uint32_t e = 0; e < experts; ++e) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words + e * PITCH + at) = 0;
        }
        for (uint32_t r = 0; r < 32; ++r) {
            if (!(real_rows >> r & 1)) {
                continue;
            }
            auto* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1 + (r >> 4) * 1024 + (r & 15) * 32);
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t e = uint32_t(row[k]) - first_expert;
                if (e < experts) {
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words + e * PITCH + at) |= 1u << r;
                }
            }
        }
        for (uint32_t e = 0; e < experts; ++e) {
            noc_async_write(words + e * PITCH + at, masks.get_noc_addr(e, t * 4), 4);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_scores, 1);
    }
    noc_async_write_barrier();
}
