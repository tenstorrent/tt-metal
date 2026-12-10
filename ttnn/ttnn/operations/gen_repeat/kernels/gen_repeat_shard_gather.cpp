// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_repeat page_replicate regime, sharded-out form (one kernel, NCRISC): the out is sharded in L1, so
// every core fills its OWN out shards in place. It walks the pages of each of its shards
// (TensorAccessor::shard_pages, row-major in the shard) and NoC-reads, straight into the page's L1 slot of
// the resident out shard, the x page it repeats (ROW_MAJOR: the x stick, rep_w times along the out row).
// No CB, no store: the out data never crosses the NoC a second time. With num_parts = 2 the same kernel runs on
// both data-movement RISCs, each walking its half of every shard on its own NoC.
//
// Page map (the host merged the page grid of x into num_dims dims D_k, each repeated R_k times; out has
// dims D_k * R_k, row-major): out digit o_k -> x digit o_k mod D_k. Consecutive page ids walk an
// odometer; a jump (a new shard row) decomposes the id once.
//
// Raw-API entries (page reads, barrier) have no kernel_lib helper: kernel_lib has no TensorAccessor
// shard-walking helper.

// RAW-LLK BYPASS (Perf 2, measured; do not "fix" back to noc_async_read; perf_experiments/shard_gather_issue_cost):
//  - noc_async_read -> ncrisc_noc_read_set_state once (command word, MID, length) + raw NOC_CMD_BUF register
//    issue per read (destination, source, send), source coordinate rewritten only when the source core changes,
//    software read counter bumped once before the barrier (count_reads). kernel_lib has no stateful-read helper.
//  - TWO command buffers per RISC: reads alternate between read_cmd_buf and this RISC's write_cmd_buf (unused by
//    the kernel; set to a read state at start, its source coordinate handed back at the end). A command buffer
//    stays busy ~25-35 cycles after a send; alternating hides it (r0: 1 buffer 1.68 us -> 2 buffers 0.98 us).
//    3 or 4 buffers (write-reg / atomic) measured SLOWER (1.71 / 1.80 us); a raw-pointer register path hung.
//  - shard_pages() walked per RUN, not per page: a run = consecutive out page ids in consecutive L1 slots
//    (num_contiguous_pages), cut into sub-runs whose x pages are consecutive in one x bank; the inner loop is
//    issue-only (r0: per-page walk 2.40 us -> run walk 1.68 us, both single-buffer).
//  Requires stick_bytes <= NOC_MAX_BURST_SIZE (one packet per read), dedicated NoC mode.
//  Together: r0 (x and out height-sharded on the same 4 cores) 2.48 -> 0.98 us; r18 6.41 -> 2.60 us. Leaves
//  write_cmd_buf with a read command word: every later user (ncrisc_noc_fast_write, set_state helpers) rewrites it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gen_repeat_zones.hpp"

constexpr uint32_t MAX_DIMS = 8;

// Pages from id on that sit contiguously in one bank (0 for an interleaved accessor: no run is cached).
template <typename Accessor>
inline uint32_t contiguous_run(const Accessor& accessor, uint32_t id) {
    if constexpr (Accessor::DSpec::is_interleaved) {
        return 0;
    } else {
        return accessor.num_contiguous_pages(id);
    }
}

// A run of consecutive page ids (not a strided one).
template <typename Accessor>
inline bool unit_stride(const Accessor& accessor) {
    if constexpr (Accessor::DSpec::is_interleaved) {
        return false;
    } else {
        return accessor.contiguous_page_stride() == 1;
    }
}

// Raw read issue on a command buffer whose command word, MID and length were set once (ncrisc_noc_read_set_state):
// destination, source, send. No software counter update per read (count_reads once before the barrier).
FORCE_INLINE void issue_read(uint32_t src_lo, uint32_t dst) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, src_lo);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

template <uint32_t buf>
FORCE_INLINE void issue_read_on(uint32_t src_lo, uint32_t dst) {
    while (!noc_cmd_buf_ready(noc_index, buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_TARG_ADDR_LO, src_lo);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

template <uint32_t rep_w, uint32_t stick_bytes, bool second_first>
FORCE_INLINE void issue_page(uint32_t src_lo, uint32_t dst) {
#pragma GCC unroll 8
    for (uint32_t c = 0; c < rep_w; ++c) {
        if (((c & 1) != 0) != second_first) {
            issue_read_on<write_cmd_buf>(src_lo, dst + c * stick_bytes);
        } else {
            issue_read(src_lo, dst + c * stick_bytes);
        }
    }
}

FORCE_INLINE void count_reads(uint32_t n) {
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        inc_noc_counter_val<proc_type, NocBarrierType::READS_NUM_ISSUED>(noc_index, n);
    } else {
        noc_reads_num_issued[noc_index] += n;
    }
}

void kernel_main() {
    constexpr uint32_t x_page_size = get_compile_time_arg_val(0);    // aligned page stride of x
    constexpr uint32_t out_page_size = get_compile_time_arg_val(1);  // aligned page stride of out
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(2);    // bytes read per x page
    constexpr uint32_t rep_w = get_compile_time_arg_val(3);          // copies of the stick per out page
    constexpr uint32_t num_dims = get_compile_time_arg_val(4);
    // The pages of every shard are cut into num_parts equal slices, one per data-movement RISC (each on its own NoC).
    constexpr uint32_t num_parts = get_compile_time_arg_val(5);
    constexpr uint32_t part = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    static_assert(num_dims >= 1 && num_dims <= MAX_DIMS, "num_dims out of range");

    // Common args: x_addr, out_addr, then per dim (D_k, R_k).
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    uint32_t dim_in[num_dims], dim_out[num_dims], x_stride[num_dims];
    for (uint32_t k = 0; k < num_dims; ++k) {
        dim_in[k] = get_common_arg_val<uint32_t>(2 + 2 * k);
        dim_out[k] = dim_in[k] * get_common_arg_val<uint32_t>(3 + 2 * k);
    }
    uint32_t stride = 1;
    for (int32_t k = num_dims - 1; k >= 0; --k) {
        x_stride[k] = stride;
        stride *= dim_in[k];
    }

    // This core's shards: shard_first + s * shard_step, s < shard_count.
    const uint32_t shard_first = get_arg_val<uint32_t>(0);
    const uint32_t shard_step = get_arg_val<uint32_t>(1);
    const uint32_t shard_count = get_arg_val<uint32_t>(2);

    const auto x_accessor = TensorAccessor(x_args, x_addr, x_page_size);
    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_size);

    // A sharded x keeps runs of consecutive page ids contiguous in one bank: the address of a page inside the
    // last looked-up run is an offset from its first page (TensorAccessor::get_noc_addr of a sharded page
    // decomposes the id over the shard grid, the dominant per-page cost for small pages).
    const bool x_runs = contiguous_run(x_accessor, 0) > 0 && unit_stride(x_accessor);
    uint32_t run_first = 0, run_end = 0;
    uint64_t run_src = 0;

    uint32_t out_digit[num_dims], x_digit[num_dims];
    uint32_t x_id = 0;
    uint32_t next_id = 0xFFFFFFFFu;  // the id the odometer currently points at

    constexpr bool one_packet = stick_bytes <= NOC_MAX_BURST_SIZE;
    static_assert(
        one_packet,
        "gen_repeat_shard_gather: one-packet sticks only (the host routes larger ones to the spread split)");
    uint32_t cur_coord = 0xFFFFFFFFu;
    uint32_t issued = 0;
    // Command word, MID (0: on-chip) and length once; the coordinate is written when the source core changes.
    ncrisc_noc_read_set_state<noc_mode, true /*one_packet*/>(noc_index, read_cmd_buf, 0, stick_bytes);
    // The second command buffer (this RISC's write buffer on its NoC, unused by this kernel) also issues reads:
    // read command word, return coordinate = this core, length. Restored to its write state at the end.
    const uint32_t local_coord = static_cast<uint32_t>(get_noc_addr(0) >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        write_cmd_buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, local_coord);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_AT_LEN_BE, stick_bytes);

    // Out pages: runs of consecutive page ids at consecutive L1 slots (a whole height shard is one run).
    const bool out_runs = unit_stride(out_accessor);
    constexpr uint32_t L = num_dims - 1;

    const uint32_t shard_volume = out_accessor.dspec().shard_volume();
    const uint32_t slice_begin = shard_volume * part / num_parts;
    const uint32_t slice_end = shard_volume * (part + 1) / num_parts;
    // An empty slice (a shard of fewer pages than RISCs) has nothing to do: shard_pages(id, 0, 0) would walk the
    // whole shard.
    const uint32_t shards_here = slice_begin < slice_end ? shard_count : 0;
    for (uint32_t s = 0; s < shards_here; ++s) {
        const uint32_t shard_id = shard_first + s * shard_step;
        auto pages = out_accessor.shard_pages(shard_id, slice_begin, slice_end);
        auto it = pages.begin();
        const auto it_end = pages.end();
        while (it != it_end) {
            const auto& page = *it;
            const uint32_t id = page.page_id();
            uint32_t n = 1;
            if (out_runs) {
                n = out_accessor.num_contiguous_pages(id);
                const uint32_t left = slice_end - page.page_in_shard();
                n = n < left ? n : left;
            }
            if (id != next_id) {
                uint32_t rem = id;
                x_id = 0;
                for (int32_t k = num_dims - 1; k >= 0; --k) {
                    const uint32_t q = rem / dim_out[k];
                    out_digit[k] = rem - q * dim_out[k];
                    rem = q;
                    x_digit[k] = out_digit[k] % dim_in[k];
                    x_id += x_digit[k] * x_stride[k];
                }
            }
            // The out page is resident in this core's L1: the low bits of its NoC address are the L1 address.
            uint32_t dst = static_cast<uint32_t>(page.noc_addr());
            const uint32_t run = n;
            while (n > 0) {
                // Sub-run: out pages whose x pages are consecutive ids (up to the wrap of the innermost x digit)
                // and contiguous in x's bank.
                uint32_t m = dim_in[L] - x_digit[L];
                m = m < n ? m : n;
                uint64_t src;
                if (x_id >= run_first && x_id < run_end) {
                    src = run_src + static_cast<uint64_t>(x_id - run_first) * x_page_size;
                } else {
                    src = x_accessor.get_noc_addr(x_id);
                    if (x_runs && m > 1) {
                        run_first = x_id;
                        run_end = x_id + contiguous_run(x_accessor, x_id);
                        run_src = src;
                    } else {
                        run_first = run_end = 0;
                    }
                }
                if (x_id >= run_first && x_id < run_end) {
                    const uint32_t r = run_end - x_id;
                    m = m < r ? m : r;
                } else {
                    m = 1;
                }
                const uint32_t coord = static_cast<uint32_t>(src >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
                if (coord != cur_coord) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, coord);
                    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_COORDINATE, coord);
                    cur_coord = coord;
                }
                uint32_t src_lo = static_cast<uint32_t>(src);
                for (uint32_t p = 0; p < m; ++p) {
                    // Alternate the two buffers on every issue: an odd rep_w starts every other page on the second.
                    if (rep_w % 2 == 0 || (p & 1) == 0) {
                        issue_page<rep_w, stick_bytes, false>(src_lo, dst);
                    } else {
                        issue_page<rep_w, stick_bytes, true>(src_lo, dst);
                    }
                    src_lo += x_page_size;
                    dst += out_page_size;
                }
                issued += m * rep_w;
                n -= m;
                // Advance the odometer by m: m - 1 steps inside the innermost digit (no wrap), then one full step.
                x_digit[L] += m - 1;
                out_digit[L] += m - 1;
                x_id += (m - 1) * x_stride[L];
                for (int32_t k = num_dims - 1; k >= 0; --k) {
                    ++out_digit[k];
                    if (++x_digit[k] == dim_in[k]) {
                        x_digit[k] = 0;
                        x_id -= (dim_in[k] - 1) * x_stride[k];
                    } else {
                        x_id += x_stride[k];
                    }
                    if (out_digit[k] < dim_out[k]) {
                        break;
                    }
                    out_digit[k] = 0;
                }
            }
            next_id = id + run;
            it += run;
        }
    }
    count_reads(issued);

    {
        GEN_REPEAT_ZONE("read_barrier");
        noc_async_read_barrier();
    }
    // Hand the write buffer back in the state the NoC init left it: ncrisc_noc_fast_write rewrites every register
    // it uses except the source coordinate (this core), so only that one is restored.
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_COORDINATE, local_coord);
}
