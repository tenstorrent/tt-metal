// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace peer_fanout {
static_assert(noc_mode == DM_DEDICATED_NOC && write_at_cmd_buf != read_cmd_buf && write_at_cmd_buf != write_cmd_buf);
static_assert(get_compile_time_arg_val(2) == 4096 && NEMO_PEER_READS == 2 && !MOE_ASYNC_NOTIFY);
static_assert(
    (get_compile_time_arg_val(0) == 24 && NEMO_PEER_FANOUT == 1) ||
    (get_compile_time_arg_val(0) == 32 && (NEMO_PEER_FANOUT == 2 || NEMO_PEER_FANOUT == 6)));

// One BRISC owns this command buffer. The eight unicast increments
// target the same aligned CB24 word, with the same VC and increment.
// Changing endpoint never changes the operand, local address, wrap,
// response request or return address. Every call programs fresh state.
template <uint32_t stride>
inline void increment(uint32_t first, uint32_t local, uint32_t value) {
    static_assert(stride == 1 || stride == 2);
    noc_semaphore_inc(remote(get_arg_val<uint32_t>(first), local), value);
    for (uint32_t c = 1; c < 8; ++c) {
        const auto addr = remote(get_arg_val<uint32_t>(first + stride * c), local);
#ifdef ARCH_BLACKHOLE
        RECORD_NOC_EVENT_WITH_ADDR(NocEventType::SEMAPHORE_INC, 0, addr, 0, NOC_UNICAST_WRITE_VC, false, noc_index);
        SYNC_SIGNAL_NOC_ADDR("SYNC-SEM-SET-REMOTE", addr, noc_index);
        WAYPOINT("NSIW");
        DEBUG_SANITIZE_NOC_ADDR(noc_index, addr, 4);
        DEBUG_INSERT_DELAY(TransactionAtomic);
        while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
        }
        noc_assert_targ_addr_mid_clear(noc_index, write_at_cmd_buf);
        const uint32_t xy = (addr >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_COORDINATE, xy);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_CMD_CTRL, 1);
        // Match Blackhole noc_fast_atomic_increment. Every command
        // is nonposted, and the caller keeps its original barrier.
        noc_nonposted_atomics_acked[noc_index] += 1;
        WAYPOINT("NSID");
#else
        noc_semaphore_inc(addr, value);
#endif
    }
}
}  // namespace peer_fanout
