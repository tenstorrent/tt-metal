// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Isolated write-loop bench (BRISC). Core c stores N pages from its resident L1 slots to out pages
// page_j = base + j * stride (slot j % K), flushing every F writes and barriering at the end: the
// page_replicate writer's store loop with the reader and the odometer held trivial.
//
// VARIANT (compile-time):
//   0 nowrite   launch floor, no loop.
//   1 baseline  TensorAccessor::get_noc_addr(page) + noc_async_write (default max_page_size: any-length path).
//   2 onepkt    TensorAccessor::get_noc_addr(page) + noc_async_write<page_bytes> (one-packet path when it fits).
//   3 stateful  TensorAccessor::get_noc_addr(page) + raw write cmd-buf state: NOC_CTRL and NOC_AT_LEN_BE
//               programmed once, per write only coordinate / src / dst / send.
//   4 walk      incremental interleaved bank walk (no per-page division) + noc_async_write<page_bytes>.
//   5 walkstate bank walk + the raw stateful issue of variant 3.
//   6 hwfloor   reference, NOT correct: raw stateful issue of the same page N times (no address work) - the NIU floor.
//   7 addronly  reference, no NoC: the baseline's address + loop work only (accessor address into a sink).
//   8 onepkt_trid  variant 2, but each flush block is tagged with trid 1/2 and a block end waits only for the
//               PREVIOUS block's trid to leave L1 (noc_async_write_flushed_with_trid): one block stays in flight.
//   9 walkstate_trid  variant 5 with the trid double-buffered flush of variant 8.
//  10 walk2buf   bank walk + plain issue alternating two write command buffers (write_cmd_buf / write_reg_cmd_buf):
//               write k+1 is programmed while write k's buffer is still busy.
//  11 walkstate2buf  bank walk + stateful issue on two command buffers (each keeps its own NOC_CTRL / length).
//  12 acc2buf    TensorAccessor::get_noc_addr + plain issue on two command buffers.
//  13 statebatch variant 3 with the software write counters bumped once per flush block (no local-memory load or
//               store between the NoC register stores of an issue).
//  14 walkstatebatch  variant 5 with the batched counters of variant 13.
//  15 accbatch   TensorAccessor::get_noc_addr + the full (non-stateful) one-packet issue with the batched counters.
//
// Raw-LLK justification (variants 3, 5): the stateful helpers of dataflow_api
// (noc_async_write_one_packet_set_state / _with_state) and kernel_lib (which has only a read-state helper,
// local_copy_helpers_dataflow) fix the destination NoC coordinate in the state, so they cannot serve an
// interleaved out whose consecutive pages land on different banks. The raw path keeps the command word and
// length in the command buffer and rewrites only NOC_RET_ADDR_COORDINATE, NOC_TARG_ADDR_LO, NOC_RET_ADDR_LO and
// NOC_CMD_CTRL per write.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

// Interleaved page -> (bank, offset within bank region) walked incrementally: page += stride is
// bank += stride % NB (wrap carries one bank row) and row_off += (stride / NB) * aligned page.
template <bool DRAM>
struct BankWalk {
    static constexpr uint32_t NB = DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    uint32_t bank;
    uint32_t row_off;  // bank_base_address + row * aligned_page
    uint32_t aligned_page;
    uint32_t step_bank;
    uint32_t step_off;

    FORCE_INLINE void init(uint32_t page, uint32_t stride, uint32_t base_addr, uint32_t page_size) {
        aligned_page = align_power_of_2(page_size, interleaved_addr_gen::get_allocator_alignment<DRAM>());
        const uint32_t row = page / NB;
        bank = page - row * NB;
        row_off = base_addr + row * aligned_page;
        const uint32_t srow = stride / NB;
        step_bank = stride - srow * NB;
        step_off = srow * aligned_page;
    }
    FORCE_INLINE uint32_t xy(uint8_t noc) const { return interleaved_addr_gen::get_noc_xy<DRAM>(bank, noc); }
    FORCE_INLINE uint32_t local() const { return row_off + interleaved_addr_gen::get_bank_offset<DRAM>(bank); }
    FORCE_INLINE uint64_t noc_addr(uint8_t noc) const {
        return noc_address_backend::bank_address<DRAM>(bank, local(), noc);
    }
    FORCE_INLINE void advance() {
        bank += step_bank;
        row_off += step_off;
        if (bank >= NB) {
            bank -= NB;
            row_off += aligned_page;
        }
    }
};

// Stateful issue on write_cmd_buf: command word + length programmed once (one-packet writes only).
FORCE_INLINE void write_state_init(uint64_t first_dst, uint32_t len, uint32_t buf = write_cmd_buf) {
    ncrisc_noc_write_set_state<false /*posted*/, true /*one_packet*/>(
        noc_index, buf, first_dst, len, NOC_UNICAST_WRITE_VC);
}
// Plain one-packet issue on an explicit command buffer (noc_async_write_one_packet on buf).
FORCE_INLINE void write_issue_on(uint32_t buf, uint32_t src, uint64_t dst, uint32_t len) {
    while (!noc_cmd_buf_ready(noc_index, buf));
    ncrisc_noc_fast_write<noc_mode>(noc_index, buf, src, dst, len, NOC_UNICAST_WRITE_VC, false, false, 1, true, false);
}
template <bool count = true>
FORCE_INLINE void write_state_issue(uint32_t src, uint32_t xy, uint32_t dst_local, uint32_t buf = write_cmd_buf) {
    while (!noc_cmd_buf_ready(noc_index, buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_COORDINATE, xy & NOC_COORDINATE_MASK);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_RET_ADDR_LO, dst_local);
    NOC_CMD_BUF_WRITE_REG(noc_index, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    if constexpr (count) {
        noc_nonposted_writes_num_issued[noc_index] += 1;
        noc_nonposted_writes_acked[noc_index] += 1;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t variant = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);     // bytes written per page
    constexpr uint32_t out_page_size = get_compile_time_arg_val(2);  // out page stride handed to the accessor
    constexpr uint32_t num_writes = get_compile_time_arg_val(3);
    constexpr uint32_t stride = get_compile_time_arg_val(4);
    constexpr uint32_t num_slots = get_compile_time_arg_val(5);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t flush_every = get_compile_time_arg_val(7);
    constexpr auto out_args = TensorAccessorArgs<8>();
    constexpr bool one_packet = page_bytes <= NOC_MAX_BURST_SIZE;

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t base = get_arg_val<uint32_t>(2);

    if constexpr (variant == 0) {
        return;
    } else {
        const auto acc = TensorAccessor(out_args, out_addr, out_page_size);
        constexpr bool use_walk =
            (variant == 4 || variant == 5 || variant == 9 || variant == 10 || variant == 11 || variant == 14) &&
            !out_args.is_sharded;
        constexpr bool batch = (variant == 13 || variant == 14 || variant == 15) && one_packet;
        constexpr bool use_state =
            (variant == 3 || variant == 5 || variant == 6 || variant == 9 || variant == 13 || variant == 14) &&
            one_packet;
        constexpr bool two_buf = (variant >= 10 && variant <= 12) && one_packet && (write_cmd_buf != write_reg_cmd_buf);
        uint32_t pending = 0;
        constexpr bool two_buf_state = two_buf && variant == 11;
        constexpr uint32_t buf_xor = write_cmd_buf ^ write_reg_cmd_buf;
        uint32_t buf = write_cmd_buf;
        constexpr bool use_trid = (variant == 8 || variant == 9);
        BankWalk<out_args.is_dram> walk;
        if constexpr (use_walk) {
            walk.init(base, stride, out_addr, out_page_size);
        }
        if constexpr (use_state) {
            write_state_init(acc.get_noc_addr(base), page_bytes);
        }
        if constexpr (two_buf_state) {
            write_state_init(acc.get_noc_addr(base), page_bytes, write_cmd_buf);
            write_state_init(acc.get_noc_addr(base), page_bytes, write_reg_cmd_buf);
        }

        uint32_t page = base;
        uint32_t slot = 0;
        uint32_t since_flush = 0;
        uint32_t trid = 1;
        uint32_t sink = 0;
        if constexpr (use_trid) {
            noc_async_write_set_trid(trid);
        }
        const uint64_t fixed = acc.get_noc_addr(base);
        for (uint32_t j = 0; j < num_writes; ++j) {
            const uint32_t src = src_addr + slot * slot_bytes;
            if constexpr (two_buf_state && use_walk) {
                write_state_issue(src, walk.xy(noc_index), walk.local(), buf);
                buf ^= buf_xor;
            } else if constexpr (two_buf_state) {
                const uint64_t a = acc.get_noc_addr(page);
                write_state_issue(src, (uint32_t)(a >> NOC_ADDR_COORD_SHIFT), (uint32_t)a, buf);
                buf ^= buf_xor;
            } else if constexpr (two_buf && use_walk) {
                write_issue_on(buf, src, walk.noc_addr(noc_index), page_bytes);
                buf ^= buf_xor;
            } else if constexpr (two_buf) {
                write_issue_on(buf, src, acc.get_noc_addr(page), page_bytes);
                buf ^= buf_xor;
            } else if constexpr (variant == 6) {
                write_state_issue(src, (uint32_t)(fixed >> NOC_ADDR_COORD_SHIFT), (uint32_t)fixed);
            } else if constexpr (variant == 7) {
                const uint64_t a = acc.get_noc_addr(page);
                sink += (uint32_t)a + (uint32_t)(a >> 32) + src;
            } else if constexpr (variant == 15 && batch) {
                const uint64_t a = acc.get_noc_addr(page);
                while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                ncrisc_noc_fast_write<noc_mode, false, false /*update_counter*/>(
                    noc_index, write_cmd_buf, src, a, page_bytes, NOC_UNICAST_WRITE_VC, false, false, 1, true, false);
            } else if constexpr (use_walk && use_state) {
                write_state_issue<!batch>(src, walk.xy(noc_index), walk.local());
            } else if constexpr (use_walk) {
                noc_async_write<page_bytes>(src, walk.noc_addr(noc_index), page_bytes);
            } else if constexpr (use_state) {
                const uint64_t a = acc.get_noc_addr(page);
                write_state_issue<!batch>(src, (uint32_t)(a >> NOC_ADDR_COORD_SHIFT), (uint32_t)a);
            } else if constexpr (variant >= 2) {
                noc_async_write<page_bytes>(src, acc.get_noc_addr(page), page_bytes);
            } else {
                noc_async_write(src, acc.get_noc_addr(page), page_bytes);
            }
            if constexpr (use_walk) {
                walk.advance();
            } else {
                page += stride;
            }
            if (++slot == num_slots) {
                slot = 0;
            }
            if constexpr (flush_every > 0) {
                if (++since_flush == flush_every) {
                    since_flush = 0;
                    if constexpr (batch) {
                        noc_nonposted_writes_num_issued[noc_index] += flush_every;
                        noc_nonposted_writes_acked[noc_index] += flush_every;
                    }
                    if constexpr (use_trid) {
                        // Tag the next block, then wait only for the block before this one.
                        trid = 3 - trid;
                        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                        noc_async_write_set_trid(trid);
                        noc_async_write_flushed_with_trid(trid);
                    } else {
                        noc_async_writes_flushed();
                    }
                }
            }
        }
        if constexpr (batch) {
            const uint32_t rest = flush_every > 0 ? since_flush : num_writes;
            noc_nonposted_writes_num_issued[noc_index] += rest;
            noc_nonposted_writes_acked[noc_index] += rest;
        }
        if constexpr (variant == 7) {
            *reinterpret_cast<volatile uint32_t*>(src_addr) = sink;  // keep the address work alive
        }
        if constexpr (use_trid) {
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
            noc_async_write_set_trid(0);
        }
        noc_async_write_barrier();
    }
}
