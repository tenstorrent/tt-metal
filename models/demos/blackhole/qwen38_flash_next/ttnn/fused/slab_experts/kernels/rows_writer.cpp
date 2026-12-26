// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab experts, writer: per job the routed tokens (the expert's mask), their rows for the compute kernel to tilize, and
// the expert's output rows, each into page token * top_k + k (k = the expert's place in the token's top-k).
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "experts_common.h"

void kernel_main() {
    const uint32_t masks_addr = get_arg_val<uint32_t>(0), ids_addr = get_arg_val<uint32_t>(1),
                   hidden_addr = get_arg_val<uint32_t>(2), rows_addr = get_arg_val<uint32_t>(3),
                   first_expert = get_arg_val<uint32_t>(4), core = get_arg_val<uint32_t>(5);
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k"),
                       mask_words = get_named_compile_time_arg_val("mask_words"),
                       assign_off = get_named_compile_time_arg_val("assign_off"),
                       sem_jobs = get_named_compile_time_arg_val("sem_jobs"),
                       ids_off = get_named_compile_time_arg_val("ids_off"),
                       scratch_off = get_named_compile_time_arg_val("scratch_off");
    constexpr uint32_t IDS_PITCH = 64;
    constexpr auto masks_args = TensorAccessorArgs<0>();
    constexpr auto ids_args = TensorAccessorArgs<masks_args.next_compile_time_args_offset()>();
    constexpr auto hidden_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto rows_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    const auto masks = TensorAccessor(masks_args, masks_addr);
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto hidden = TensorAccessor(hidden_args, hidden_addr);
    const auto rows = TensorAccessor(rows_args, rows_addr);
    const uint32_t scratch = get_write_ptr(cb_scratch) + scratch_off, routes = scratch + ids_off;
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_jobs)), 1);
    invalidate_l1_cache();
    auto* jobs =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_shared) + assign_off) + core * JOBS_MAX;
    cb_reserve_back(cb_ctl, 1);
    auto* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl));
    uint32_t count = 0;
    for (; count < JOBS_MAX && jobs[count] != 0; ++count) {
        ctl[1 + count] = ((job_rows(jobs[count]) + 31) >> 5) | (job_start(jobs[count]) << 8);
    }
    ctl[0] = count;
    cb_push_back(cb_ctl, 1);

    uint16_t token[JOB_ROWS];
    uint32_t page[JOB_ROWS];
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t job = jobs[j], e = job_expert(job), first = job_first(job), n = job_rows(job),
                       tiles = (n + 31) >> 5;
        noc_async_read(masks.get_noc_addr(e), scratch, mask_words * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        uint32_t skip = first, found = 0;
        for (uint32_t w = 0; w < mask_words && found < n; ++w) {
            uint32_t bits = words[w];
            while (bits && found < n) {
                const uint32_t bit = __builtin_ctz(bits);
                bits &= bits - 1;
                if (skip) {
                    --skip;
                } else {
                    token[found++] = w * 32 + bit;
                }
            }
        }
        for (uint32_t r = 0; r < n; ++r) {
            noc_async_read(ids.get_noc_addr(token[r]), routes + r * IDS_PITCH, top_k * 2);
        }
        for (uint32_t t = 0; t < tiles; ++t) {
            for (uint32_t q = 0; q < PARTS; ++q) {
                cb_reserve_back(cb_rm, PART);
                uint32_t dst = get_write_ptr(cb_rm);
                for (uint32_t r = t * 32; r < t * 32 + 32; ++r, dst += PART_BYTES) {
                    if (r < n) {
                        noc_async_read(hidden.get_noc_addr(token[r], q * PART_BYTES), dst, PART_BYTES);
                    } else {
                        for (uint32_t z = 0; z < PART_BYTES; z += MEM_ZEROS_SIZE) {
                            noc_async_read(
                                zeros, dst + z, PART_BYTES - z < MEM_ZEROS_SIZE ? PART_BYTES - z : MEM_ZEROS_SIZE);
                        }
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_rm, PART);
            }
        }
        invalidate_l1_cache();
        const uint16_t id = first_expert + e;
        for (uint32_t r = 0; r < n; ++r) {
            auto* route = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(routes + r * IDS_PITCH);
            uint32_t k = 0;
            while (k + 1 < top_k && route[k] != id) {
                ++k;
            }
            page[r] = token[r] * top_k + k;
        }
        for (uint32_t t = 0; t < tiles; ++t) {
            for (uint32_t q = 0; q < PARTS; ++q) {
                cb_wait_front(cb_rows, PART);
                uint32_t src = get_read_ptr(cb_rows);
                for (uint32_t r = t * 32; r < t * 32 + 32 && r < n; ++r, src += PART_BYTES) {
                    noc_async_write(src, rows.get_noc_addr(page[r], q * PART_BYTES), PART_BYTES);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_rows, PART);
            }
        }
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
}
