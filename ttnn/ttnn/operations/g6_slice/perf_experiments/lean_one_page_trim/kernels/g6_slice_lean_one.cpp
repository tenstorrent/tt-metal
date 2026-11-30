// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_slice lean ONE-PAGE kernel (perf_experiments/lean_one_page_trim). Programs whose every core moves exactly one
// whole page (page_copy tile or stick_copy stick, interleaved, not the L1-owner path): no page walk, no loop.
//
//   [address math] -> read issue -> [write cmd-buf prepared under the read latency] -> read barrier
//   -> [stick realign] -> write issue -> write barrier.
//
// VARIANT (ct arg 7) - the bake-off menu:
//   0 ACC_PLAIN  TensorAccessor addresses (in/out page ids), plain noc_async_read / noc_async_write (= baseline 1-page
//                path with the walk branch compiled out)
//   1 HOST_PLAIN host-precomputed (bank id, offset in bank) per core, get_noc_addr_from_bank_id; plain write
//   2 HOST_STATE as 1, plus the write's cmd-buf state (ctrl, coordinate, length) set while the read is in flight;
//                noc_async_write_one_packet_with_state after the barrier
//   3 HOST_RAW   as 1, every write register (ctrl, coord, len, src, dst) and the write counters set while the read is
//                in flight; after the read barrier the write is ONE store (NOC_CMD_CTRL = SEND_REQ). Barriers poll the
//                NIU status register against a target taken once (no per-poll counter loads).
//   4 ACC_RAW    TensorAccessor addresses + the HOST_RAW write/barriers (isolates the address-math part)
//
// Raw NoC on purpose (no kernel_lib helper does a gather-then-scatter on one RISC; see the op's lean kernel head):
// the 1-page core's critical path is read issue + read latency + write issue + write latency, and the write issue
// (106 cycles measured in the baseline) sits on it right after the read lands - pre-arming the write command buffer
// moves that cost under the read latency.

#include "api/dataflow/dataflow_api.h"
#include "../../../kernels/g6_slice_runs.hpp"

namespace {
constexpr uint32_t ACC_PLAIN = 0, HOST_PLAIN = 1, HOST_STATE = 2, HOST_RAW = 3, ACC_RAW = 4;

FORCE_INLINE uint32_t reads_target(uint8_t noc) {
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        return get_noc_counter_val<proc_type, NocBarrierType::READS_NUM_ISSUED>(noc) +
               get_noc_counter_val<1 - proc_type, NocBarrierType::READS_NUM_ISSUED>(noc);
    } else {
        return noc_reads_num_issued[noc];
    }
}
FORCE_INLINE uint32_t acks_target(uint8_t noc) {
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        return get_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc) +
               get_noc_counter_val<1 - proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc);
    } else {
        return noc_nonposted_writes_acked[noc];
    }
}
FORCE_INLINE void count_write(uint8_t noc) {
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(noc, 1);
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc, 1);
    } else {
        noc_nonposted_writes_num_issued[noc] += 1;
        noc_nonposted_writes_acked[noc] += 1;
    }
}
// Wait until the status register reaches target (wrap-safe; a later transaction of another RISC only overshoots).
FORCE_INLINE void wait_status(uint8_t noc, uint32_t reg, uint32_t target) {
    while (int32_t(NOC_STATUS_READ_REG(noc, reg) - target) < 0) {
    }
    invalidate_l1_cache();
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t xfer_bytes = get_compile_time_arg_val(1);  // tile page, or stick bytes
    constexpr bool STICKS = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t WRITE_NOC_ARG = get_compile_time_arg_val(3);
    constexpr uint8_t wnoc = WRITE_NOC_ARG == 0xFF ? noc_index : uint8_t(WRITE_NOC_ARG);
    constexpr uint32_t READ_NOC_ARG = get_compile_time_arg_val(4);
    constexpr uint8_t rnoc = READ_NOC_ARG == 0xFF ? noc_index : uint8_t(READ_NOC_ARG);
    constexpr bool IN_DRAM = get_compile_time_arg_val(5) != 0;
    constexpr bool OUT_DRAM = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t VARIANT = get_compile_time_arg_val(7);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(9);
    constexpr auto x_args = TensorAccessorArgs<10>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr bool ACC = VARIANT == ACC_PLAIN || VARIANT == ACC_RAW;
    constexpr bool RAW = VARIANT == HOST_RAW || VARIANT == ACC_RAW;
    // The one-packet stateful write needs the transfer in one NoC packet; bigger sticks use the plain write.
    constexpr bool STATE = VARIANT == HOST_STATE && xfer_bytes <= NOC_MAX_BURST_SIZE;
    constexpr bool PRE = (RAW && xfer_bytes <= NOC_MAX_BURST_SIZE);

    // Common: x addr, out addr, stick byte offset. Per core: in bank, in offset (in bank, from the buffer base),
    // out bank, out offset, in page, out page (the last two for the accessor variants).
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t stick_byte_offset = STICKS ? get_common_arg_val<uint32_t>(2) : 0;
    const uint32_t base = get_write_ptr(cb_scratch);
    const uint32_t read_land = STICKS ? g6_slice::stick_read_land(stick_byte_offset, base) : 0;

    {
        G6_ZONE("G6_LEAN_READ_ISSUE");
        uint64_t src;
        if constexpr (ACC) {
            const auto x = TensorAccessor(x_args, x_addr, x_page_bytes);
            src = x.get_noc_addr(get_arg_val<uint32_t>(4), stick_byte_offset, rnoc);
        } else {
            src = get_noc_addr_from_bank_id<IN_DRAM>(
                get_arg_val<uint32_t>(0), x_addr + get_arg_val<uint32_t>(1) + stick_byte_offset, rnoc);
        }
        noc_async_read<xfer_bytes>(src, base + read_land, xfer_bytes, rnoc);
    }

    const uint32_t write_land = STICKS ? g6_slice::stick_write_land(stick_byte_offset, base) : 0;
    const uint32_t write_src = base + write_land;
    uint64_t dst;
    {
        G6_ZONE("G6_LEAN_WRITE_PREP");
        if constexpr (ACC) {
            const auto out = TensorAccessor(out_args, out_addr, out_page_bytes);
            dst = out.get_noc_addr(get_arg_val<uint32_t>(5), 0, wnoc);
        } else {
            dst = get_noc_addr_from_bank_id<OUT_DRAM>(
                get_arg_val<uint32_t>(2), out_addr + get_arg_val<uint32_t>(3), wnoc);
        }
        if constexpr (STATE) {
            noc_async_write_one_packet_set_state(dst, xfer_bytes, wnoc);
        }
        if constexpr (PRE) {
            while (!noc_cmd_buf_ready(wnoc, write_cmd_buf)) {
            }
            NOC_CMD_BUF_WRITE_REG(
                wnoc,
                write_cmd_buf,
                NOC_CTRL,
                NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) |
                    NOC_CMD_RESP_MARKED);
            NOC_CMD_BUF_WRITE_REG(wnoc, write_cmd_buf, NOC_TARG_ADDR_LO, write_src);
            NOC_CMD_BUF_WRITE_REG(wnoc, write_cmd_buf, NOC_RET_ADDR_LO, uint32_t(dst));
            NOC_CMD_BUF_WRITE_REG(
                wnoc,
                write_cmd_buf,
                NOC_RET_ADDR_COORDINATE,
                uint32_t(dst >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
            NOC_CMD_BUF_WRITE_REG(wnoc, write_cmd_buf, NOC_AT_LEN_BE, xfer_bytes);
            count_write(wnoc);
        }
    }
    {
        G6_ZONE("G6_LEAN_READ_BARRIER");
        if constexpr (RAW) {
            wait_status(rnoc, NIU_MST_RD_RESP_RECEIVED, reads_target(rnoc));
        } else {
            noc_async_read_barrier(rnoc);
        }
    }
    if constexpr (STICKS) {
        if (read_land != write_land) {
            G6_ZONE("G6_STICK_REALIGN");
            g6_slice::shift_bytes_down(base + read_land, read_land - write_land, xfer_bytes);
        }
    }
    {
        G6_ZONE("G6_LEAN_WRITE_ISSUE");
        if constexpr (PRE) {
            NOC_CMD_BUF_WRITE_REG(wnoc, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        } else if constexpr (STATE) {
            noc_async_write_one_packet_with_state(write_src, uint32_t(dst), wnoc);
        } else {
            noc_async_write<xfer_bytes>(write_src, dst, xfer_bytes, wnoc);
        }
    }
    G6_ZONE("G6_LEAN_WRITE_BARRIER");
    if constexpr (RAW) {
        wait_status(wnoc, NIU_MST_WR_ACK_RECEIVED, acks_target(wnoc));
    } else {
        noc_async_write_barrier(wnoc);
    }
}
