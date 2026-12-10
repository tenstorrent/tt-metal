// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_repeat page_replicate regime, writer half (BRISC).
//
// The page grid of x has num_dims dims D_k (merged on the host), each repeated R_k times; out
// has dims D_k * R_k. Work unit u = i * R_tot + j pairs x page i with repetition j (row-major
// over R). Its out page is  base(i) + jterm(j),  base(i) = sum_k i_k * S_k,
// jterm(j) = sum_k j_k * D_k * S_k, with S_k the row-major page stride of out dim k. Both are
// walked by odometers (no per-page division); the only divisions decompose the core's first
// unit.
//
// Per block of x pages the reader pushes: every slot is stored to each out page of its units in
// this core's range, then noc_async_writes_flushed() (the slots may be refilled) and pop.
//
// Raw-API entries (page writes, flush, barrier) have no kernel_lib helper: kernel_lib has no
// TensorAccessor page-streaming helper.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t MAX_DIMS = 8;

namespace {

// The software write counters (noc_async_writes_flushed / _barrier compare them with the NIU's) bumped
// once per block for the writes issued without a counter update: a local-memory read-modify-write
// between the NoC register stores of every issue costs more than the issue itself.
FORCE_INLINE void count_writes(uint32_t n) {
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(noc_index, n);
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc_index, n);
    } else {
        noc_nonposted_writes_num_issued[noc_index] += n;
        noc_nonposted_writes_acked[noc_index] += n;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_pages = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t out_page_size = get_compile_time_arg_val(2);   // aligned page stride of out
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(3);  // bytes of one out page that are written
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t num_dims = get_compile_time_arg_val(5);
    // A ROW_MAJOR out sharded across its width: an out row is out_row_pages pages of out_seg_bytes
    // (the last one partial), each staged at an out_seg_stride pitch in the slot by the reader.
    constexpr uint32_t out_row_pages = get_compile_time_arg_val(6);
    constexpr uint32_t out_seg_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t out_seg_stride = get_compile_time_arg_val(8);
    // > 1: the slot holds one x stick and each out page gets it write_reps times along the row.
    constexpr uint32_t write_reps = get_compile_time_arg_val(9);
    constexpr uint32_t stick_bytes = out_page_bytes / write_reps;
    constexpr auto out_args = TensorAccessorArgs<10>();
    static_assert(num_dims >= 1 && num_dims <= MAX_DIMS, "num_dims out of range");

    // Common args: x_addr, out_addr, R_tot, then per dim (D_k, R_k, S_k, D_k * S_k).
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t rep_total = get_common_arg_val<uint32_t>(2);
    uint32_t dim_in[num_dims], dim_rep[num_dims], stride_i[num_dims], stride_j[num_dims];
    for (uint32_t k = 0; k < num_dims; ++k) {
        dim_in[k] = get_common_arg_val<uint32_t>(3 + 4 * k);
        dim_rep[k] = get_common_arg_val<uint32_t>(4 + 4 * k);
        stride_i[k] = get_common_arg_val<uint32_t>(5 + 4 * k);
        stride_j[k] = get_common_arg_val<uint32_t>(6 + 4 * k);
    }

    const uint32_t unit_first = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    const uint32_t page_count = get_arg_val<uint32_t>(2);

    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_size);

    // Decompose the first unit: x page i (digits i_k over D) and repetition j (digits j_k over R).
    uint32_t i_digit[num_dims], j_digit[num_dims];
    uint32_t i_lin = unit_first / rep_total;
    uint32_t j_lin = unit_first - i_lin * rep_total;
    uint32_t base = 0, jterm = 0;
    for (int32_t k = num_dims - 1; k >= 0; --k) {
        const uint32_t iq = i_lin / dim_in[k];
        i_digit[k] = i_lin - iq * dim_in[k];
        i_lin = iq;
        base += i_digit[k] * stride_i[k];
        const uint32_t jq = j_lin / dim_rep[k];
        j_digit[k] = j_lin - jq * dim_rep[k];
        j_lin = jq;
        jterm += j_digit[k] * stride_j[k];
    }

    uint32_t units_left = unit_count;
    uint32_t issued = 0;  // writes of this block not yet in the software counters
    for (uint32_t done = 0; done < page_count; done += block_pages) {
        const uint32_t left = page_count - done;
        const uint32_t n = left < block_pages ? left : block_pages;

        {
            DeviceZoneScopedN("front_wait");
            cb_wait_front(cb_pages, n);
        }
        {
            DeviceZoneScopedN("store_block");
            uint32_t slot = get_read_ptr(cb_pages);
            for (uint32_t p = 0; p < n; ++p) {
                // Units of this x page in the core's range: up to the end of R or of the range.
                while (units_left > 0) {
                    if constexpr (write_reps > 1) {
                        const uint32_t page = base + jterm;
                        for (uint32_t c = 0; c < write_reps; ++c) {
                            noc_async_write(slot, out_accessor.get_noc_addr(page, c * stick_bytes), stick_bytes);
                        }
                    } else if constexpr (out_row_pages == 1 && out_page_bytes <= NOC_MAX_BURST_SIZE) {
                        const uint64_t dst = out_accessor.get_noc_addr(base + jterm);
                        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                        ncrisc_noc_fast_write<noc_mode, false, false /*update_counter*/>(
                            noc_index,
                            write_cmd_buf,
                            slot,
                            dst,
                            out_page_bytes,
                            NOC_UNICAST_WRITE_VC,
                            false,
                            false,
                            1,
                            true,
                            false);
                        ++issued;
                    } else if constexpr (out_row_pages == 1) {
                        noc_async_write(slot, out_accessor.get_noc_addr(base + jterm), out_page_bytes);
                    } else {
                        const uint32_t first = (base + jterm) * out_row_pages;
                        for (uint32_t s = 0; s < out_row_pages; ++s) {
                            const uint32_t left = out_page_bytes - s * out_seg_bytes;
                            noc_async_write(
                                slot + s * out_seg_stride,
                                out_accessor.get_noc_addr(first + s),
                                left < out_seg_bytes ? left : out_seg_bytes);
                        }
                    }
                    --units_left;
                    // Odometer over j; a full wrap means this x page is done.
                    int32_t k = num_dims - 1;
                    for (; k >= 0; --k) {
                        jterm += stride_j[k];
                        if (++j_digit[k] < dim_rep[k]) {
                            break;
                        }
                        jterm -= dim_rep[k] * stride_j[k];
                        j_digit[k] = 0;
                    }
                    if (k < 0) {
                        break;
                    }
                }
                // Next x page: odometer over i.
                for (int32_t k = num_dims - 1; k >= 0; --k) {
                    base += stride_i[k];
                    if (++i_digit[k] < dim_in[k]) {
                        break;
                    }
                    base -= dim_in[k] * stride_i[k];
                    i_digit[k] = 0;
                }
                slot += slot_bytes;
            }
            // The NoC reads a write's source after issue: the slots may only be refilled once
            // every write of this block has left L1.
            count_writes(issued);
            issued = 0;
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_pages, n);
    }

    {
        // The next program starts right after this one: no write may stay in flight.
        DeviceZoneScopedN("write_barrier");
        noc_async_write_barrier();
    }
}
