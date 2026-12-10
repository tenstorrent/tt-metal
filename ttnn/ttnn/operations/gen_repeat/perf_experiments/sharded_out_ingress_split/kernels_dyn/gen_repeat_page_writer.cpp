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
//
// EXPERIMENT sharded_out_ingress_split: the writes may go on either NoC. GR_WNOC_RT: this core's NoC is runtime
// arg 3 (needs DM_DYNAMIC_NOC, where both NoCs' counters are kept); GR_WALT: alternate the NoC per write
// (dynamic mode). Software counters, flush and barrier are kept per NoC.
//
// RAW-LLK BYPASS (Perf 1, measured; do not "fix" back to the helpers):
//  - noc_async_write -> ncrisc_noc_fast_write<..., update_counter=false> with the software write counters
//    bumped once per block (count_writes): the per-write read-modify-write of the counters between the NoC
//    register stores cost more than the address arithmetic (write-loop bench, 8 cores x 128 x 512 B:
//    51 -> 45 cyc per write from this alone).
//  - noc_async_write_one_packet_set_state / _with_state -> raw NOC_CMD_BUF register writes (coordinate,
//    source, destination, send): the helpers fix the destination coordinate in the state, so they cannot
//    serve an interleaved out whose consecutive pages sit on different banks; kernel_lib has only a
//    read-state helper.
//  - TensorAccessor::get_noc_addr -> a (bank, bank-row offset) table of the repetition offsets plus one
//    divide per x page, for an interleaved out (no per-write division by the bank count).
//  Together: 51 -> 36 cyc per write in the bench; in the op the shard-stationary split of r2 8.17 -> 6.62 us,
//  the spread split ~-3%. Assumes nothing else uses write_cmd_buf during the store loop (true here).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gen_repeat_zones.hpp"

constexpr uint32_t MAX_DIMS = 8;

namespace {

// A page id of an interleaved tensor as (bank, offset of its bank row): page = row * NB + bank.
template <bool DRAM>
struct BankPos {
    static constexpr uint32_t NB = DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    uint32_t bank;
    uint32_t off;  // row * aligned page

    FORCE_INLINE static BankPos of(uint32_t page, uint32_t aligned_page) {
        const uint32_t row = page / NB;
        return {page - row * NB, row * aligned_page};
    }
};

constexpr uint32_t MAX_JTAB =
    64;  // repetitions per x page served by the jterm table (512 B of the ~4.9 KB BRISC stack)

// The software write counters (noc_async_writes_flushed / _barrier compare them with the NIU's) bumped
// once per block for the writes issued without a counter update: a local-memory read-modify-write
// between the NoC register stores of every issue costs more than the issue itself.
FORCE_INLINE void count_writes(uint8_t noc, uint32_t n) {
    if (n == 0) {
        return;
    }
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(noc, n);
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc, n);
    } else {
        noc_nonposted_writes_num_issued[noc] += n;
        noc_nonposted_writes_acked[noc] += n;
    }
}
constexpr bool both_nocs = noc_mode == DM_DYNAMIC_NOC;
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
#ifdef GR_WNOC_RT
    const uint8_t wnoc0 = static_cast<uint8_t>(get_arg_val<uint32_t>(3));
    if constexpr (noc_mode == DM_DEDICATED_NOC) {
        // Dedicated mode keeps software counters for the kernel's own NoC only: take the other NoC's from its NIU
        // (only this RISC writes on it; the reader there only reads).
        if (wnoc0 != noc_index) {
            noc_local_state_init(wnoc0);
        }
    }
#else
    const uint8_t wnoc0 = noc_index;
#endif
    uint8_t wn = wnoc0;

    // Decompose the first unit: x page i (digits i_k over D) and repetition j (digits j_k over R).
    uint32_t i_digit[num_dims], j_digit[num_dims];
    uint32_t i_lin = unit_first / rep_total;
    uint32_t j_lin = unit_first - i_lin * rep_total;
    uint32_t j_cur = j_lin;  // linear repetition index of the next unit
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

    // Interleaved out, one page per unit, one NoC packet per page, R_tot <= MAX_JTAB: the out page of
    // unit (i, j) is base(i) + jterm(j). jterm is tabulated once as (bank, bank-row offset) pairs; base
    // is resolved once per x page (one divide per x page instead of per unit); a unit adds the two with
    // one wrap compare and issues on a write command buffer whose command word and length were set
    // once (raw NOC_CMD_BUF registers: coordinate, source, destination, send per page).
    constexpr bool walk =
        !out_args.is_sharded && write_reps == 1 && out_row_pages == 1 && out_page_bytes <= NOC_MAX_BURST_SIZE;
    constexpr bool is_dram = out_args.is_dram;
    using Pos = BankPos<is_dram>;
    constexpr uint32_t NB = Pos::NB;
    const uint32_t aligned_page =
        align_power_of_2(out_page_size, interleaved_addr_gen::get_allocator_alignment<is_dram>());
    Pos jtab[walk ? MAX_JTAB : 1];
    // The table costs one divide per entry up front: only worth it when the core reuses each entry
    // (at least two units per repetition); a core with fewer units keeps the accessor path.
    const bool tab = walk && rep_total <= MAX_JTAB && unit_count >= 2 * rep_total;
    if constexpr (walk) {
        if (tab) {
            uint32_t jd[num_dims];
            uint32_t jt = 0;
            for (uint32_t k = 0; k < num_dims; ++k) {
                jd[k] = 0;
            }
            for (uint32_t j = 0; j < rep_total; ++j) {
                jtab[j] = Pos::of(jt, aligned_page);
                for (int32_t k = num_dims - 1; k >= 0; --k) {
                    jt += stride_j[k];
                    if (++jd[k] < dim_rep[k]) {
                        break;
                    }
                    jt -= dim_rep[k] * stride_j[k];
                    jd[k] = 0;
                }
            }
            ncrisc_noc_write_set_state<false /*posted*/, true /*one_packet*/>(
                wnoc0, write_cmd_buf, out_accessor.get_noc_addr(0, 0, wnoc0), out_page_bytes, NOC_UNICAST_WRITE_VC);
        }
    }

    uint32_t units_left = unit_count;
    uint32_t issued = 0;      // writes of this block not yet in the software counters (NoC wnoc0)
    uint32_t issued_alt = 0;  // ... on the other NoC (GR_WALT)
    for (uint32_t done = 0; done < page_count; done += block_pages) {
        const uint32_t left = page_count - done;
        const uint32_t n = left < block_pages ? left : block_pages;

        {
            GEN_REPEAT_ZONE("front_wait");
            cb_wait_front(cb_pages, n);
        }
        {
            GEN_REPEAT_ZONE("store_block");
            uint32_t slot = get_read_ptr(cb_pages);
            for (uint32_t p = 0; p < n; ++p) {
                // Units of this x page in the core's range: up to the end of R or of the range.
                if (walk && tab) {
                    const Pos bp = Pos::of(base, aligned_page);
                    const uint32_t row_base = out_addr + bp.off;
                    while (units_left > 0) {
                        uint32_t bank = bp.bank + jtab[j_cur].bank;
                        uint32_t dst = row_base + jtab[j_cur].off;
                        if (bank >= NB) {
                            bank -= NB;
                            dst += aligned_page;
                        }
                        const uint32_t xy = interleaved_addr_gen::get_noc_xy<is_dram>(bank, wnoc0);
                        dst += interleaved_addr_gen::get_bank_offset<is_dram>(bank);
                        while (!noc_cmd_buf_ready(wnoc0, write_cmd_buf));
                        NOC_CMD_BUF_WRITE_REG(wnoc0, write_cmd_buf, NOC_RET_ADDR_COORDINATE, xy & NOC_COORDINATE_MASK);
                        NOC_CMD_BUF_WRITE_REG(wnoc0, write_cmd_buf, NOC_TARG_ADDR_LO, slot);
                        NOC_CMD_BUF_WRITE_REG(wnoc0, write_cmd_buf, NOC_RET_ADDR_LO, dst);
                        NOC_CMD_BUF_WRITE_REG(wnoc0, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
                        ++issued;
                        --units_left;
                        if (++j_cur == rep_total) {
                            j_cur = 0;
                            break;
                        }
                    }
                } else {
                    while (units_left > 0) {
                        if constexpr (write_reps > 1) {
                            const uint32_t page = base + jterm;
                            for (uint32_t c = 0; c < write_reps; ++c) {
                                noc_async_write(
                                    slot, out_accessor.get_noc_addr(page, c * stick_bytes, wn), stick_bytes, wn);
                            }
                        } else if constexpr (out_row_pages == 1 && out_page_bytes <= NOC_MAX_BURST_SIZE) {
                            const uint64_t dst = out_accessor.get_noc_addr(base + jterm, 0, wn);
                            while (!noc_cmd_buf_ready(wn, write_cmd_buf));
                            ncrisc_noc_fast_write<noc_mode, false, false /*update_counter*/>(
                                wn,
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
#ifdef GR_WALT
                            if (wn == wnoc0) {
                                ++issued;
                            } else {
                                ++issued_alt;
                            }
                            wn ^= 1;
#else
                            ++issued;
#endif
                        } else if constexpr (out_row_pages == 1) {
                            noc_async_write(slot, out_accessor.get_noc_addr(base + jterm, 0, wn), out_page_bytes, wn);
                        } else {
                            const uint32_t first = (base + jterm) * out_row_pages;
                            for (uint32_t s = 0; s < out_row_pages; ++s) {
                                const uint32_t left = out_page_bytes - s * out_seg_bytes;
                                noc_async_write(
                                    slot + s * out_seg_stride,
                                    out_accessor.get_noc_addr(first + s, 0, wn),
                                    left < out_seg_bytes ? left : out_seg_bytes,
                                    wn);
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
            count_writes(wnoc0, issued);
            count_writes(wnoc0 ^ 1, issued_alt);
            issued = 0;
            issued_alt = 0;
            noc_async_writes_flushed(wnoc0);
            if constexpr (both_nocs) {
                noc_async_writes_flushed(wnoc0 ^ 1);
            }
        }
        cb_pop_front(cb_pages, n);
    }

    {
        // The next program starts right after this one: no write may stay in flight.
        GEN_REPEAT_ZONE("write_barrier");
        noc_async_write_barrier(wnoc0);
        if constexpr (both_nocs) {
            noc_async_write_barrier(wnoc0 ^ 1);
        }
    }
}
