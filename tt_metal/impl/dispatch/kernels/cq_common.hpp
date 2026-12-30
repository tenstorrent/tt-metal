// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core_config.h"
#include "internal/risc_attribs.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "cq_commands.hpp"
#include "cq_helpers.hpp"
#include "telemetry.hpp"

#include "internal/debug/sanitize.h"
#include "api/debug/assert.h"
#include <array>

// The command queue read interface controls reads from the issue region, host owns the issue region write interface
// Commands and data to send to device are pushed into the issue region
struct CQReadInterface {
    uint32_t issue_fifo_size;
    uint32_t issue_fifo_limit;  // range is inclusive of the limit
    uint32_t issue_fifo_rd_ptr;
    uint32_t issue_fifo_rd_toggle;
};

// The command queue write interface controls writes to the completion region, host owns the completion region read
// interface Data requests from device and event states are written to the completion region
struct CQWriteInterface {
    uint32_t completion_fifo_size;
    uint32_t completion_fifo_limit;  // range is inclusive of the limit
    uint32_t completion_fifo_wr_ptr;
    uint32_t completion_fifo_wr_toggle;
};

// PROGRAMMABLE_CORE_TYPE is set by the HAL JIT defines from the build's HalProgrammableCoreType.
constexpr ProgrammableCoreType programmable_core_type = static_cast<ProgrammableCoreType>(PROGRAMMABLE_CORE_TYPE);

template <typename T>
FORCE_INLINE T round_up_pow2(T v, uint32_t pow2_size) {
    return (v + (pow2_size - 1)) & ~static_cast<T>(pow2_size - 1);
}

FORCE_INLINE
uint32_t div_up(uint32_t n, uint32_t d) { return (n + d - 1) / d; }

FORCE_INLINE
uint32_t wrap_ge(uint32_t a, uint32_t b) {
    // Careful below: have to take the signed diff for 2s complement to handle the wrap
    // Below relies on taking the diff first then the compare to move the wrap
    // to 2^31 away
    int32_t diff = a - b;
    return diff >= 0;
}

FORCE_INLINE
uint32_t wrap_gt(uint32_t a, uint32_t b) {
    // Careful below: have to take the signed diff for 2s complement to handle the wrap
    // Below relies on taking the diff first then the compare to move the wrap
    // to 2^31 away
    int32_t diff = a - b;
    return diff > 0;
}

// On Quasar, an L1 word shared with another agent must use the uncached alias, on both the writing and
// the reading side: NoC writes and atomics do not snoop the DM caches, and the NIU reads TL1 directly.
// No-op on BH/WH.
constexpr FORCE_INLINE uintptr_t l1_uncached_addr(uintptr_t addr) {
#ifdef ARCH_QUASAR
    return addr + MEM_L1_UNCACHED_BASE;
#else
    return addr;
#endif
}

// Inverse of l1_uncached_addr: maps an uncached-alias address back to its cached form.
// Identity on non-Quasar. Used to store the host-visible (cached-form) prefetch_q_rd_ptr value.
constexpr FORCE_INLINE uintptr_t l1_cached_addr(uintptr_t addr) {
#ifdef ARCH_QUASAR
    ASSERT(addr >= MEM_L1_UNCACHED_BASE);
    return addr - MEM_L1_UNCACHED_BASE;
#else
    return addr;
#endif
}

template <typename T>
FORCE_INLINE volatile T tt_l1_ptr* uncached_l1_ptr(uintptr_t addr) {
    return reinterpret_cast<volatile T tt_l1_ptr*>(l1_uncached_addr(addr));
}

// Credits dispatch and dispatch_s return to prefetch. A cached AMO only reaches the local node's
// pool row, which works because Quasar FD is hd-only -- all three stages share one dispatch engine,
// enforced by the #error in cq_prefetch.cpp. Emule has no cached pool.
#if defined(ARCH_QUASAR) && !defined(TT_EMULE_USE_L1_POOL)
constexpr SemScope fd_upstream_sem_scope = SemScope::DM_LOCAL_CACHED;
#else
constexpr SemScope fd_upstream_sem_scope = SemScope::LOCAL_NONATOMIC;
#endif

// Never store in a global: the constructor resolves through sem_l1_base, which firmware populates only
// in firmware_config_init(). The token is built here, not host-generated, because only it takes a scope.
template <uint32_t sem_id, SemScope scope>
FORCE_INLINE auto fd_semaphore() {
    return Semaphore<programmable_core_type>(SemaphoreBindingToken{sem_id, scope});
}

// The host's init write lands in the ordinary semaphore slot, not the pool, so copy it across. Remove this
// if FD becomes a Metal 2.0 kernel -- the firmware's init_dm_local_cached() does it. A plain store is safe here:
// a consumer returns credits only after consuming a command, which prefetch can only send after seeding.
template <uint32_t sem_id>
FORCE_INLINE void fd_seed_upstream_sem() {
    if constexpr (fd_upstream_sem_scope == SemScope::DM_LOCAL_CACHED) {
#if defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)
        static_assert(
            sem_id < MEM_SEM_CACHED_POOL_SIZE / MEM_SEM_CACHED_POOL_ROW, "semaphore id has no row in the cached pool");
        *reinterpret_cast<uint32_t*>(
            static_cast<uintptr_t>(MEM_SEM_CACHED_POOL_BASE) + sem_id * MEM_SEM_CACHED_POOL_ROW) =
            *uncached_l1_ptr<uint32_t>(get_semaphore<programmable_core_type>(sem_id));
#endif
    }
}

#ifdef ARCH_QUASAR
// Returns a pointer to the L1 worker completion counter for `stream`. Workers signal completion
// into L1 (DISPATCH_MESSAGE_ADDR) on Quasar rather than NOC stream registers. `completion_counter_offset`
// selects this CQ's range of counters, when multiple CQs share this dispatch core. `first_stream_used`
// is the index of the first stream used by this CQ. Workers increment it with a NoC atomic, so every
// access to it uses the uncached view.
FORCE_INLINE volatile uint32_t* worker_completion_sem_addr(
    uint32_t stream, uint32_t first_stream_used, uint32_t completion_counter_offset) {
    return uncached_l1_ptr<uint32_t>(
        DISPATCH_MESSAGE_ADDR + L1_ALIGNMENT * (completion_counter_offset + stream - first_stream_used));
}
#endif

// Fills in where workers report done for a go: the dispatcher sending it (at NOC 0 virtual coordinates noc_x, noc_y)
// and this CQ's completion counters, offset by completion_counter_offset. The host leaves both out of the go, so a go
// recorded in a trace replays on any CQ.
FORCE_INLINE uint32_t add_go_signal_done_target(
    uint32_t go_signal_value, uint32_t noc_x, uint32_t noc_y, uint32_t completion_counter_offset) {
    go_msg_t go_msg;
    go_msg.all = go_signal_value;
    go_msg.master_x = noc_x;
    go_msg.master_y = noc_y;
    go_msg.dispatch_message_offset += completion_counter_offset;
    return go_msg.all;
}

constexpr bool use_fabric(uint64_t fabric_router_xy) { return fabric_router_xy != 0; }

// Widest transfer length a handler can count down in one register.
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
using transfer_length_t = uint64_t;
#else
using transfer_length_t = uint32_t;
#endif

// Takes the next part of remaining_length that fits in transfer_length_t. Where that is 64 bits it is all of it,
// and max_batch_size is unused.
constexpr FORCE_INLINE transfer_length_t
take_transfer_length(uint64_t& remaining_length, [[maybe_unused]] uint32_t max_batch_size) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    const transfer_length_t length = remaining_length;
    remaining_length = 0;
    return length;
#else
    const transfer_length_t length =
        (remaining_length > max_batch_size) ? max_batch_size : static_cast<transfer_length_t>(remaining_length);
    remaining_length -= length;
    return length;
#endif
}

#ifdef ARCH_BLACKHOLE
// NOC_RET_ADDR_MID holds the high 32 bits of the destination and the with_state issuers only reprogram the low
// 32, so a destination that carries past 2^32 part way through a transfer would keep writing into the previous
// 4GB window.
FORCE_INLINE void cq_noc_set_ret_addr_mid(uint32_t noc, uint32_t cmd_buf, uint64_t dst_addr) {
    NOC_CMD_BUF_WRITE_REG(noc, cmd_buf, NOC_RET_ADDR_MID, (uint32_t)(dst_addr >> 32));
}
#endif

// Compose a multicast destination from a host-packed NOC_MULTICAST_ENCODING
// rectangle and a local offset. On XY backends this is the ordinary packed
// composition. Under ATT a packed rectangle must not go through
// get_noc_addr_helper.
FORCE_INLINE uint64_t cq_mcast_noc_addr(uint32_t packed_rect, uint64_t offset) {
#if defined(NOC_ATT_ENABLED)
    return noc_v3_cq_packed_mcast_base(packed_rect) | (offset & NOC_V3_CQ_MCAST_LOCAL_MASK);
#else
    return get_noc_addr_helper(packed_rect, offset);
#endif
}

#if defined(NOC_DIE_ROW_PITCH)
#if defined(NOC_ATT_ENABLED)
#error "The dispatch kernels split multicasts per die on XY multicast addresses, which ATT does not use"
#endif
#include "internal/tt-2xx/quasar/noc_die_split.h"

// True when the multicast rectangle in dst covers worker rows of more than one die.
FORCE_INLINE bool cq_mcast_spans_dies(uint64_t dst) {
    auto die_of = [](uint32_t y) {
        return y < NOC_DIE_FIRST_WORKER_ROW ? 0u : (y - NOC_DIE_FIRST_WORKER_ROW) / NOC_DIE_ROW_PITCH;
    };
    return die_of(NOC_MCAST_ADDR_START_Y(dst)) != die_of(NOC_MCAST_ADDR_END_Y(dst));
}
#endif

// True on a package of several dies, where a multicast rectangle can span dies.
#if defined(NOC_DIE_ROW_PITCH)
constexpr bool cq_multi_die = true;
#else
constexpr bool cq_multi_die = false;
#endif

// Calls write(die_dst, die_num_dests) once per die when the multicast rectangle in dst spans the dies of a
// multi-die package, with the rectangle clipped to that die and its share of num_dests. Otherwise calls it once
// with the caller's values, which is all a single-die build compiles.
template <typename WriteFn>
FORCE_INLINE void cq_mcast_for_each_die(uint64_t dst, uint32_t num_dests, WriteFn write) {
#if defined(NOC_DIE_ROW_PITCH)
    // The command-queue init_state always sets SRC_INCLUDE on Quasar.
    if (noc_multicast_split_per_die(
            noc_index, dst, num_dests, /*src_include=*/true, [&](uint64_t die_dst, uint32_t die_dests, bool) {
                write(die_dst, die_dests);
            })) {
        return;
    }
#endif
    write(dst, num_dests);
}

#if defined(NOC_ATT_ENABLED)
// Stateful CQ reads whose source is a bank id. The address backend turns the bank id
// into the operand's base (under ATT a DRAM bank maps straight to its selector, with no
// table search). So the command-queue kernels can name DRAM and L1 banks by bank number
// and let the address backend produce the address, instead of naming them by coordinates
// and converting. These sit here, not in the V3 API header, because the backend and the
// bank tables are only available once the dataflow address layer has been included.
template <bool is_dram>
inline __attribute__((always_inline)) uint64_t noc_v3_cq_bank_base(uint32_t bank, uint8_t noc) {
    return noc_address_backend::bank_address<is_dram>(bank, 0, noc);
}

// The split-source noc_read_with_state with the source base taken from a bank id.
// Kept as its own function so the bank resolve only happens under the NOC flag.
template <
    uint8_t noc_mode = DM_DEDICATED_NOC,
    uint32_t cmd_buf,
    enum CQNocFlags flags,
    bool is_dram,
    enum CQNocSend send = CQ_NOC_SEND,
    enum CQNocWait wait = CQ_NOC_WAIT>
inline __attribute__((always_inline)) void noc_read_with_state_bank(
    uint32_t noc, uint32_t bank, uint64_t src_addr, uint32_t dst_addr, uint32_t size) {
    static_assert(noc_mode != DM_DYNAMIC_NOC, "Quasar does not support DYNAMIC_NOC as it has only 1 NOC");

    if constexpr (flags & CQ_NOC_FLAG_SRC) {
        noc_v3_cq_state[cmd_buf].src_local = src_addr;
    }
    if constexpr (flags & CQ_NOC_FLAG_NOC) {
        noc_v3_cq_state[cmd_buf].src_base = noc_v3_cq_bank_base<is_dram>(bank, noc);
    }
    if constexpr (flags & (CQ_NOC_FLAG_SRC | CQ_NOC_FLAG_NOC)) {
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            cmd_buf,
            TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8,
            noc_v3_cq_state[cmd_buf].src_base | noc_v3_cq_state[cmd_buf].src_local);
    }
    if constexpr (flags & CQ_NOC_FLAG_DST) {
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, noc_v3_local_operand(dst_addr));
    }
    if constexpr (flags & CQ_NOC_FLAG_LEN) {
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET / 8, size);
    }
    if constexpr (send) {
        __builtin_riscv_ttrocc_cmdbuf_issue_trans(cmd_buf);
        noc_async_read_inc_num_issued(1, noc);
    }
}
#endif  // NOC_ATT_ENABLED

template <
    enum CQNocFlags flags,
    enum CQNocWait wait = CQ_NOC_WAIT,
    enum CQNocSend send = CQ_NOC_SEND,
    uint32_t cmd_buf = NCRISC_WR_CMD_BUF,
    bool update_counters = false,
    bool set_ret_mid = false>
FORCE_INLINE void cq_noc_async_write_with_state(
    uint32_t src_addr, uint64_t dst_addr, uint32_t size = 0, uint32_t ndests = 1, uint8_t noc = noc_index) {
    static_assert(!set_ret_mid || wait, "set_ret_mid writes NOC_RET_ADDR_MID, which needs the ready wait first");
    if constexpr (wait) {
        WAYPOINT("CNSW");
        while (!noc_cmd_buf_ready(noc, cmd_buf));
        WAYPOINT("CNSD");
    }

#ifdef ARCH_BLACKHOLE
    // Only for callers whose MID comes from this dst_addr. A caller that points MID somewhere else, such as a
    // PCIe batch opened by cq_noc_async_write_init_state_pcie, must leave this off or its routing is lost.
    // The command buffer has to be idle to accept this, which is what the wait above guarantees.
    if constexpr (set_ret_mid) {
        cq_noc_set_ret_addr_mid(noc, cmd_buf, dst_addr);
    }
#endif

    noc_write_with_state<DM_DEDICATED_NOC, cmd_buf, flags, CQ_NOC_send, CQ_NOC_wait, false>(
        noc, src_addr, dst_addr, size, ndests);

    if constexpr (send) {
        DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_FROM_STATE(noc, cmd_buf);
        noc_write_with_state<DM_DEDICATED_NOC, cmd_buf, CQ_NOC_sndl, send, CQ_NOC_wait, update_counters>(
            noc, src_addr, dst_addr, size, ndests);
    }
}
// Similar to the above function but this one takes noc-xy coordinates as a separate argument to permit 64-bit
// addressing at NOC tile
template <
    enum CQNocFlags flags,
    enum CQNocWait wait = CQ_NOC_WAIT,
    enum CQNocSend send = CQ_NOC_SEND,
    uint32_t cmd_buf = NCRISC_WR_CMD_BUF,
    bool update_counters = false>
FORCE_INLINE void cq_noc_async_wwrite_with_state(
    uint32_t src_addr,
    uint32_t dst_noc_addr,
    uint64_t dst_addr,
    uint32_t size = 0,
    uint32_t ndests = 1,
    uint8_t noc = noc_index) {
    if constexpr (wait) {
        WAYPOINT("CNSW");
        while (!noc_cmd_buf_ready(noc, cmd_buf));
        WAYPOINT("CNSD");
    }
    noc_wwrite_with_state<DM_DEDICATED_NOC, cmd_buf, flags, CQ_NOC_send, CQ_NOC_wait, false>(
        noc, src_addr, dst_noc_addr, dst_addr, size, ndests);
    if constexpr (send) {
        DEBUG_SANITIZE_NOC_WRITE_TRANSACTION_FROM_STATE(noc, cmd_buf);
        noc_wwrite_with_state<DM_DEDICATED_NOC, cmd_buf, CQ_NOC_sndl, send, CQ_NOC_wait, update_counters>(
            noc, src_addr, dst_noc_addr, dst_addr, size, ndests);
    }
}

// More generic version of cq_noc_async_write_with_state: Allows writing an arbitrary amount of data, when the NOC
// config (dst_noc, VC..) have been specified.
// flush_last_transfer sets the flush packet tag on the final transfer so that a credit atomic issued after
// this call -- typically from CBWriter::release_pages -- cannot commit to L1 ahead of the payload.
// No-op on tt-1xx, which has no packet tags.

// send is exposed so a test can drive the address walk without putting traffic on the wire. Production callers
// leave it at CQ_NOC_SEND.
template <
    bool write_last_packet = true,
    bool update_counters = false,
    enum CQNocWait wait_first = CQ_NOC_WAIT,
    uint32_t cmd_buf = NCRISC_WR_CMD_BUF,
    bool flush_last_transfer = false,
    enum CQNocSend send = CQ_NOC_SEND,
    bool set_ret_mid = false>
inline uint32_t cq_noc_async_write_with_state_any_len(
    uint32_t src_addr, uint64_t dst_addr, uint32_t size = 0, uint32_t ndests = 1, uint8_t noc = noc_index) {
    if (size > NOC_MAX_BURST_SIZE) {
        cq_noc_async_write_with_state<CQ_NOC_SnDL, wait_first, send, cmd_buf, update_counters, set_ret_mid>(
            src_addr, dst_addr, NOC_MAX_BURST_SIZE, ndests);
        src_addr += NOC_MAX_BURST_SIZE;
        dst_addr += NOC_MAX_BURST_SIZE;
        size -= NOC_MAX_BURST_SIZE;
        while (size > NOC_MAX_BURST_SIZE) {
            cq_noc_async_write_with_state<CQ_NOC_SnDl, CQ_NOC_WAIT, send, cmd_buf, update_counters, set_ret_mid>(
                src_addr, dst_addr, NOC_MAX_BURST_SIZE, ndests, noc);
            src_addr += NOC_MAX_BURST_SIZE;
            dst_addr += NOC_MAX_BURST_SIZE;
            size -= NOC_MAX_BURST_SIZE;
        }
    }
    if constexpr (write_last_packet) {
#if defined(ARCH_QUASAR)
        if constexpr (flush_last_transfer) {
            noc_set_packet_tags<cmd_buf>(/*snoop=*/false, /*flush=*/true);
        }
#endif
        cq_noc_async_write_with_state<CQ_NOC_SnDL, CQ_NOC_WAIT, send, cmd_buf, update_counters, set_ret_mid>(
            src_addr, dst_addr, size, ndests, noc);
#if defined(ARCH_QUASAR)
        if constexpr (flush_last_transfer) {
            noc_set_packet_tags<cmd_buf>(/*snoop=*/false, /*flush=*/false);
        }
#endif
        return 0;
    } else {
        static_assert(
            !flush_last_transfer,
            "flush_last_transfer requires write_last_packet: this call does not issue the final transfer, so there "
            "is nothing to tag here. Tag it at the call that does.");
        return size;
    }
}

template <enum CQNocFlags flags, bool mcast = false, bool linked = false, uint32_t cmd_buf = NCRISC_WR_CMD_BUF>
FORCE_INLINE void cq_noc_async_write_init_state(
    uint32_t src_addr, uint64_t dst_addr, uint32_t size = 0, uint32_t ndests = 1, uint8_t noc = noc_index) {
    WAYPOINT("CNIW");
    uint32_t heartbeat = 0;
    while (!noc_cmd_buf_ready(noc, cmd_buf)) {
        IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat);
    }
    WAYPOINT("CNID");

    constexpr enum CQNocCmdFlags cmd_flags = static_cast<enum CQNocCmdFlags>(
        (mcast ? CQ_NOC_CMD_FLAG_MCAST : 0x0) | (linked ? CQ_NOC_CMD_FLAG_LINKED : 0x0));
    constexpr uint32_t vc = mcast ? NOC_DISPATCH_MULTICAST_WRITE_VC : NOC_UNICAST_WRITE_VC;

    DEBUG_SANITIZE_NO_LINKED_TRANSACTION(noc, mcast ? DEBUG_SANITIZE_NOC_MULTICAST : DEBUG_SANITIZE_NOC_UNICAST);

    noc_write_init_state<cmd_buf, cmd_flags>(noc, vc);
    cq_noc_async_write_with_state<flags, CQ_NOC_wait, CQ_NOC_send, cmd_buf>(src_addr, dst_addr, size, ndests);
}

// Sends the multicast that cq_noc_async_write_init_state set up for the worker rectangle packed_rect, without
// waiting for the command buffer. Returns the number of writes issued, which is one per die the rectangle spans.
FORCE_INLINE uint32_t cq_noc_async_write_mcast_issue(uint32_t packed_rect, uint32_t num_dests) {
#if defined(NOC_DIE_ROW_PITCH)
    uint32_t writes = 0;
    // Each die's write reprograms the coordinates and destination count, so it waits for the command buffer.
    cq_mcast_for_each_die(cq_mcast_noc_addr(packed_rect, 0), num_dests, [&](uint64_t die_dst, uint32_t die_dests) {
        cq_noc_async_write_with_state<CQ_NOC_sNdl, CQ_NOC_WAIT>(0, die_dst, 0, die_dests);
        writes++;
    });
    return writes;
#else
    cq_noc_async_write_with_state<CQ_NOC_sndl, CQ_NOC_wait>(0, 0, 0, num_dests);
    return 1;
#endif
}

// Same as cq_noc_async_write_init_state, but for a destination routed through the PCIe core. The with_state
// issuers do not program NOC_RET_ADDR_MID, so the routing bit is set once here and stays for the whole
// batch. Pair every call with noc_async_write_clear_pcie_state on the same command buffer.
template <uint32_t cmd_buf = NCRISC_WR_CMD_BUF>
FORCE_INLINE void cq_noc_async_write_init_state_pcie(uint64_t dst_noc_addr, uint8_t noc = noc_index) {
#ifdef ARCH_BLACKHOLE
    WAYPOINT("CNIW");
    uint32_t heartbeat = 0;
    while (!noc_cmd_buf_ready(noc, cmd_buf)) {
        IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat);
    }
    WAYPOINT("CNID");

    DEBUG_SANITIZE_NO_LINKED_TRANSACTION(noc, DEBUG_SANITIZE_NOC_UNICAST);

    noc_write_init_state<cmd_buf, CQ_NOC_mkp>(noc, NOC_UNICAST_WRITE_VC);
    noc_cmd_buf_set_ret_addr_mid_pcie(noc, cmd_buf, dst_noc_addr);
    NOC_CMD_BUF_WRITE_REG(
        noc, cmd_buf, NOC_RET_ADDR_COORDINATE, (uint32_t)(dst_noc_addr >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
#else
    // Only Blackhole keeps PCIe routing in a MID register that the with_state issuers leave alone, so
    // everywhere else the ordinary init_state already programs the routing.
    cq_noc_async_write_init_state<CQ_NOC_sNdl, false, false, cmd_buf>(0, dst_noc_addr, 0, 1, noc);
#endif
}
// Similar to the above function but this one takes noc-xy coordinates as a separate argument to permit 64-bit
// addressing at NOC tile
template <enum CQNocFlags flags, bool mcast = false, bool linked = false, uint32_t cmd_buf = NCRISC_WR_CMD_BUF>
FORCE_INLINE void cq_noc_async_wwrite_init_state(
    uint32_t src_addr,
    uint32_t dst_noc_addr,
    uint64_t dst_addr,
    uint32_t size = 0,
    uint8_t noc = noc_index,
    uint32_t ndests = 1) {
    WAYPOINT("CNIW");
    uint32_t heartbeat = 0;
    while (!noc_cmd_buf_ready(noc, cmd_buf)) {
        IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat);
    }
    WAYPOINT("CNID");

    constexpr enum CQNocCmdFlags cmd_flags = static_cast<enum CQNocCmdFlags>(
        (mcast ? CQ_NOC_CMD_FLAG_MCAST : 0x0) | (linked ? CQ_NOC_CMD_FLAG_LINKED : 0x0));
    constexpr uint32_t vc = mcast ? NOC_DISPATCH_MULTICAST_WRITE_VC : NOC_UNICAST_WRITE_VC;

    DEBUG_SANITIZE_NO_LINKED_TRANSACTION(noc, mcast ? DEBUG_SANITIZE_NOC_MULTICAST : DEBUG_SANITIZE_NOC_UNICAST);

    noc_write_init_state<cmd_buf, cmd_flags>(noc, vc);
    cq_noc_async_wwrite_with_state<flags, CQ_NOC_wait, CQ_NOC_send, cmd_buf>(
        src_addr, dst_noc_addr, dst_addr, size, ndests, noc);
}

template <enum CQNocInlineFlags flags, enum CQNocWait wait = CQ_NOC_WAIT, enum CQNocSend send = CQ_NOC_SEND>
FORCE_INLINE void cq_noc_inline_dw_write_with_state(
    uint64_t dst_addr, uint32_t val = 0, uint8_t be = 0xF, uint8_t noc = noc_index) {
#if defined(ARCH_BLACKHOLE)
    noc_async_writes_flushed();  // ensure inline_l1_src_addr is not overwritten
    uintptr_t inline_l1_src_addr = noc_get_interim_inline_value_addr(noc, dst_addr);
    volatile tt_l1_ptr uint32_t* inline_l1_src_addr_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inline_l1_src_addr);
    *inline_l1_src_addr_ptr = val;
    cq_noc_async_write_with_state<CQ_NOC_SnDL, CQ_NOC_WAIT, CQ_NOC_SEND, NCRISC_WR_REG_CMD_BUF>(
        static_cast<uint32_t>(inline_l1_src_addr), dst_addr, 4);
#else
    if constexpr (wait) {
        WAYPOINT("NISW");
        while (!noc_cmd_buf_ready(noc, NCRISC_WR_REG_CMD_BUF));
        WAYPOINT("NISD");
    }

    noc_inline_dw_write_with_state<NCRISC_WR_REG_CMD_BUF, flags, CQ_NOC_wait, CQ_NOC_send>(noc, dst_addr, val, be);

    if constexpr (send) {
        DEBUG_SANITIZE_NOC_ADDR_FROM_STATE(noc, NCRISC_WR_REG_CMD_BUF);
        noc_inline_dw_write_with_state<NCRISC_WR_REG_CMD_BUF, CQ_NOC_INLINE_ndvb, CQ_NOC_wait, send>(
            noc, dst_addr, val, be);
    }
#endif
}

// TODO: noc_inline_dw_write currently hardcodes most of these parameters, which we copied here
// If needed, add templates for setting these
template <enum CQNocInlineFlags flags>
FORCE_INLINE void cq_noc_inline_dw_write_init_state(
    uint64_t dst_addr, uint32_t val = 0, uint8_t be = 0xF, uint8_t noc = noc_index) {
#if defined(ARCH_BLACKHOLE)
    // On Blackhole inline writes are disabled so use cq_noc_async_write_init_state with inline write cmd buf
    // See comment in `noc_inline_dw_write` for more details
    uintptr_t inline_l1_src_addr = noc_get_interim_inline_value_addr(noc, dst_addr);
    volatile tt_l1_ptr uint32_t* inline_l1_src_addr_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inline_l1_src_addr);
    cq_noc_async_write_init_state<CQ_NOC_sNdl, false, false, NCRISC_WR_REG_CMD_BUF>(0, dst_addr, 0);
#else
    WAYPOINT("NIIW");
    uint32_t heartbeat = 0;
    while (!noc_cmd_buf_ready(noc, NCRISC_WR_REG_CMD_BUF)) {
        IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat);
    }
    WAYPOINT("NIID");

    constexpr uint32_t static_vc = NOC_UNICAST_WRITE_VC;
    constexpr enum CQNocCmdFlags cmd_flags = CQ_NOC_mkp;
    DEBUG_SANITIZE_NO_LINKED_TRANSACTION(
        noc, (cmd_flags & CQ_NOC_CMD_FLAG_MCAST) ? DEBUG_SANITIZE_NOC_MULTICAST : DEBUG_SANITIZE_NOC_UNICAST);

    noc_inline_dw_write_init_state<NCRISC_WR_REG_CMD_BUF, cmd_flags>(noc, static_vc);
    cq_noc_inline_dw_write_with_state<flags, CQ_NOC_wait, CQ_NOC_send>(dst_addr, val, be);
#endif
}

template <uint32_t sem_id>
FORCE_INLINE void cb_wait_all_pages(uint32_t n) {
    volatile tt_l1_ptr uint32_t* sem_addr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_uncached_addr(get_semaphore<programmable_core_type>(sem_id)));

    // Downstream component sets the MSB as a terminate bit
    // Mask that off to avoid a race between the sem count and terminate
    n &= 0x7fffffff;

    WAYPOINT("TAPW");
    do {
        invalidate_l1_cache();
    } while ((*sem_addr & 0x7fffffff) != n);  // mask off terminate bit
    WAYPOINT("TAPD");
}

// my_sem_scope applies only to my_sem_id, the credits a consumer returns here; downstream_sem_id is
// always reached over the NoC.
template <
    uint32_t my_sem_id,
    uint8_t noc_idx,
    uint32_t downstream_noc_xy,
    uint32_t downstream_sem_id,
    uint32_t buffer_base = 0,
    uint32_t buffer_end = 0,
    uint32_t buffer_page_size = 0,
    SemScope my_sem_scope = SemScope::LOCAL_NONATOMIC>
class CBWriter {
public:
    FORCE_INLINE void acquire_pages(uint32_t n) {
        auto my_sem = fd_semaphore<my_sem_id, my_sem_scope>();

        WAYPOINT("DAPW");
        // Use a wrapping compare here to compare distance
        // Required for trace which steals downstream credits and may make the value negative
        uint32_t heartbeat = 0;
        do {
            IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat);
        } while (wrap_gt(n, additional_count + my_sem.value()));
        WAYPOINT("DAPD");
        additional_count -= n;
    }

    // Wait for all n pages to be available. If the consumer is using blocks, it may never return all pages at once
    // unless it calls release_all_pages to return partially-consumed blocks.
    FORCE_INLINE void wait_all_pages(uint32_t n) {
        auto my_sem = fd_semaphore<my_sem_id, my_sem_scope>();

        // Downstream component sets the MSB as a terminate bit
        // Mask that off to avoid a race between the sem count and terminate
        n &= 0x7fffffff;

        WAYPOINT("TAPW");
        while (((additional_count + my_sem.value()) & 0x7fffffff) != n) {  // mask off terminate bit
        }
        WAYPOINT("TAPD");
    }

    // Inform the consumer that n pages are available.
    FORCE_INLINE void release_pages(uint32_t n, uint32_t writer_ptr = 0, bool round_to_page_size = false) {
#if ASSERT_ENABLED
        if constexpr (buffer_page_size != 0) {
            constexpr uint32_t buffer_size = buffer_end - buffer_base;
            if constexpr (buffer_size != 0) {
                if (n != 0) {
                    // In the middle of writing a command, the writer pointer may not be aligned to the page size, but
                    // must always be past the number of pages released.
                    uint32_t adjusted_writer_ptr =
                        round_to_page_size ? (writer_ptr - (writer_ptr - buffer_base) % buffer_page_size) : writer_ptr;
                    uint64_t bytes = n * buffer_page_size;
                    uint32_t expected = watch_released_ptr_ + bytes;
                    if (expected > buffer_end) {
                        expected -= buffer_size;
                    }

                    // Allow writer to be one page ahead if round_to_page_size is true (writer has advanced
                    // into the next page but we round down to the page boundary). This can happen when we do
                    // write_pages_to_dispatcher<1, true> and the final write fills a page. The later check at the end
                    // of the command with round_to_page_size=false will check that all the data is eventually written
                    // out.
                    bool one_page_ahead = false;
                    if (round_to_page_size) {
                        uint32_t expected_plus_page = expected + buffer_page_size;
                        if (expected_plus_page > buffer_end) {
                            expected_plus_page -= buffer_size;
                        }
                        one_page_ahead = (adjusted_writer_ptr == expected_plus_page) ||
                                         ((expected_plus_page == buffer_end) && (adjusted_writer_ptr == buffer_base));
                    }

                    // It's possible the writer_ptr wrapped and the expected pointer is at the very end of the buffer so
                    // it hasn't wrapped yet.
                    ASSERT(
                        (adjusted_writer_ptr == expected) ||
                        ((expected == buffer_end) && (adjusted_writer_ptr == buffer_base)) || one_page_ahead);
                    watch_released_ptr_ = expected;
                }
            }
        }
#endif
        noc_semaphore_inc(
            get_noc_addr_helper(downstream_noc_xy, get_semaphore<programmable_core_type>(downstream_sem_id)),
            n,
            noc_idx);
    }

    uint32_t additional_count{0};

#if ASSERT_ENABLED
private:
    // Pointer to the end of the last released page. Used for watcher assertions.
    uint32_t watch_released_ptr_{buffer_base};
#endif
};

// CBReader
// Lightweight reader for a semaphore-backed circular buffer (command/data ring).
// Responsibilities:
//  - Tracks producer credits via an upstream semaphore and maintains a local consumer count.
//  - Advances a byte-address "fence" that limits consumption to the current block boundary.
//  - Uses per-block next-start addresses to bound processing and handle wrap-around of the ring.
//  - Provides non-blocking availability via acquire_pages() and a blocking drain via wait_all_pages().
// Notes:
//  - This class only accounts for pages locally; it does NOT release credits back to the producer.
//    Use CBReaderWithReleasePolicy for block-based credit release, or CBReaderWithManualRelease when the caller
//    returns credits explicitly.
template <
    uint32_t my_sem_id,
    uint32_t cb_log_page_size,
    uint32_t cb_blocks,
    uint32_t cb_pages_per_block,
    uint32_t cb_base>
class CBReader {
public:
    FORCE_INLINE void wait_all_pages() {
        volatile tt_l1_ptr uint32_t* sem_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            l1_uncached_addr(get_semaphore<programmable_core_type>(my_sem_id)));

        uint32_t to_wait_for = upstream_count_;

        // Downstream component sets the MSB as a terminate bit
        // Mask that off to avoid a race between the sem count and terminate
        to_wait_for &= 0x7fffffff;

        WAYPOINT("TAPW");
        do {
            invalidate_l1_cache();
        } while ((*sem_addr & 0x7fffffff) != to_wait_for);  // mask off terminate bit
        WAYPOINT("TAPD");
    }

    // Return available space (in bytes) after data_ptr. This data will always be contiguous in memory and will never
    // wrap around.
    uint32_t available_bytes(uintptr_t data_ptr) const { return static_cast<uint32_t>(cb_fence_ - data_ptr); }

protected:
    FORCE_INLINE void init() {
        for (uint32_t i = 0; i < cb_blocks; i++) {
            uint32_t next_block = i + 1;
            uint32_t offset = next_block * cb_pages_per_block * (1 << cb_log_page_size);
            this->block_next_start_addr_[i] = cb_base + offset;
        }

        this->cb_fence_ = cb_base;
        this->rd_block_idx_ = 0;
    }

    // Advance the block to the next index, wrapping around if necessary.
    FORCE_INLINE void move_rd_to_next_block() {
        static_assert((cb_blocks & (cb_blocks - 1)) == 0);
        rd_block_idx_++;
        rd_block_idx_ &= cb_blocks - 1;
    }

    // Acquire pages from upstream. Updates the cb_fence and returns the number of pages acquired. May block waiting for
    // credits from upstream if we already acquired all the pages previously.
    template <typename T = NoTelemetryBlockGuard>
    FORCE_INLINE uint32_t acquire_pages() {
        static_assert(is_telemetry_block_guard<T>::value, "T must be a telemetry block guard");
        volatile tt_l1_ptr uint32_t* sem_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            l1_uncached_addr(get_semaphore<programmable_core_type>(my_sem_id)));

        if (local_count_ == upstream_count_) {
            WAYPOINT("UAPW");
            T block_guard;
            uint32_t heartbeat = 0;
            do {
                invalidate_l1_cache();
                IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat, 0);
            } while ((upstream_count_ = *sem_addr) == local_count_);
            WAYPOINT("UAPD");
        }

        // Set a fence to limit how much is processed at once
        uint32_t limit = static_cast<uint32_t>((block_next_start_addr_[rd_block_idx_] - cb_fence_) >> cb_log_page_size);
        uint32_t available = upstream_count_ - local_count_;
        uint32_t usable = (available > limit) ? limit : available;

        local_count_ += usable;
        cb_fence_ += usable << cb_log_page_size;

        return usable;
    }

    // Byte address fence delimiting the end of currently usable data (do not process beyond this address).
    uintptr_t cb_fence_{0};
    // Byte addresses of the start of the next block for each block index; used to cap processing per block and wrap.
    uintptr_t block_next_start_addr_[cb_blocks]{};
    // Current read block index within the circular buffer.
    uint32_t rd_block_idx_{0};

private:
    // Last value read from the upstream semaphore (producer credits). Cached snapshot for availability checks.
    uint32_t upstream_count_{0};
    // Number of pages this reader has already accounted for (consumed) into the cb_fence_ region.
    uint32_t local_count_{0};
};

// Reader that releases a block of pages at a time. At most one block of pages can be available at a time.
template <
    uint32_t my_sem_id,
    uint32_t cb_log_page_size,
    uint32_t cb_blocks,
    uint8_t noc_idx,
    uint32_t noc_xy,
    uint32_t sem_id,
    uint32_t cb_pages_per_block,
    uint32_t cb_base,
    typename ReleasePolicy>
class CBReaderWithReleasePolicy : public CBReader<my_sem_id, cb_log_page_size, cb_blocks, cb_pages_per_block, cb_base> {
public:
    FORCE_INLINE void init() {
        this->CBReader<my_sem_id, cb_log_page_size, cb_blocks, cb_pages_per_block, cb_base>::init();
        this->block_writes_checkpoint_ = noc_nonposted_writes_checkpoint(noc_index);
    }

    // Returns how much data is available. Will block until data is available. Tracks via blocked
    // counter addresses if check_blocking is true.May release old pages before cmd_ptr to
    // writer. Updates cmd_ptr on wrap-around.
    // noc_increment_nonposted_writes_issued() must be called before calling this function.
    // If this function doesn't return sufficient data, there are two options:
    // 1. Process all the available data and then call this function again.
    // 2. Call get_cb_page_and_release_pages to attempt to get more data.
    template <typename T = NoTelemetryBlockGuard>
    FORCE_INLINE uint32_t wait_for_available_data_and_release_old_pages(uintptr_t& cmd_ptr) {
        static_assert(is_telemetry_block_guard<T>::value, "T must be a telemetry block guard");
        if (this->available_bytes(cmd_ptr) == 0) {
            if (this->cb_fence_ == this->block_next_start_addr_[this->rd_block_idx_]) {
                if (this->rd_block_idx_ == cb_blocks - 1) {
                    cmd_ptr = cb_base;
                    this->cb_fence_ = cb_base;
                }
                move_rd_to_next_block_and_release_pages();
            }
            this->template acquire_pages<T>();
        }
        return this->available_bytes(cmd_ptr);
    }

    // Get new CB pages. If getting new pages would require switching the the next block, this will call on_boundary to
    // handle the orphan data that would otherwise be lost and will then release old pages to writer.
    //
    // The argument to on_boundary is whether the next block is the first block in the circular buffer (in which case
    // cmd_ptr is set to the base address after on_boundary is called).
    // noc_increment_nonposted_writes_issued() must be called before on_boundary returns.
    template <typename OnBoundaryFn>
    FORCE_INLINE uint32_t get_cb_page_and_release_pages(uintptr_t& cmd_ptr, OnBoundaryFn&& on_boundary) {
        if (this->cb_fence_ == this->block_next_start_addr_[this->rd_block_idx_]) {
            const bool will_wrap = (this->rd_block_idx_ == cb_blocks - 1);
            on_boundary(will_wrap);
            if (will_wrap) {
                cmd_ptr = cb_base;
                this->cb_fence_ = cb_base;
            }
            move_rd_to_next_block_and_release_pages();
        }
        return this->acquire_pages();
    }

    FORCE_INLINE void release_all_pages(uintptr_t curr_ptr) {
        release_block_pages();
        uint32_t pages_to_release = static_cast<uint32_t>(
            cb_pages_per_block - ((this->block_next_start_addr_[this->rd_block_idx_] - curr_ptr) >> cb_log_page_size));
        if (pages_to_release != 0) {
            ReleasePolicy::template release<noc_idx, noc_xy, sem_id>(pages_to_release);
        }
    }

private:
    FORCE_INLINE void release_block_pages() {
        // When finishing a block, don't immediately return it, but just checkpoint the nonposted writes issued so
        // far. We will wait for writes to be sent and will return the block when the next block is finished; this
        // allows time for writes from that block to complete. Note: on archs that checkpoint with a count, this is
        // incorrect if writes can be sent out of order. We should use transaction IDs instead in that case.
        if (released_prev_block_) {
            WAYPOINT("CBRW");
            while (!noc_nonposted_writes_sent_since(noc_index, this->block_writes_checkpoint_));
            ReleasePolicy::template release<noc_idx, noc_xy, sem_id>(cb_pages_per_block);
            WAYPOINT("CBRD");
        } else {
            released_prev_block_ = true;
        }
        this->block_writes_checkpoint_ = noc_nonposted_writes_checkpoint(noc_index);
    }

    FORCE_INLINE void move_rd_to_next_block_and_release_pages() {
        release_block_pages();
        this->move_rd_to_next_block();
    }

    bool released_prev_block_{false};
    // Checkpoint of the nonposted writes issued at block entry; used to wait/clear before releasing credits.
    uint32_t block_writes_checkpoint_{0};
};

template <uint32_t my_sem_id, uint32_t cb_log_page_size, uint32_t cb_base, uint32_t cb_end>
class CBReaderWithManualRelease {
    static_assert((cb_end - cb_base) % (1 << cb_log_page_size) == 0, "CB size must be a whole number of pages");

public:
    FORCE_INLINE void init() {
        cb_fence_ = cb_base;
        upstream_count_ = 0;
        local_count_ = 0;
    }

    // Return available space (in bytes) after data_ptr. This data will always be contiguous in memory and will never
    // wrap around.
    uint32_t available_bytes(uintptr_t data_ptr) const { return static_cast<uint32_t>(cb_fence_ - data_ptr); }

    // Get a new CB page. Will update cmd_ptr on wrap-around. Returns the number of pages acquired. Will not release
    // pages to writer.
    FORCE_INLINE uint32_t get_cb_page(uintptr_t& cmd_ptr) {
        if (cb_fence_ == cb_end) {
            cmd_ptr = cb_base;
            cb_fence_ = cb_base;
        }

        return acquire_pages();
    }

    // Returns how much data is available. Will block until data is available.
    FORCE_INLINE uint32_t wait_for_available_data(uintptr_t& cmd_ptr) {
        if (available_bytes(cmd_ptr) == 0) {
            get_cb_page(cmd_ptr);
        }
        return available_bytes(cmd_ptr);
    }

    // Advance cmd_ptr by length. If we wrap around, wrap the fence (should only happen if we hit the end exactly).
    FORCE_INLINE void consumed_data(uintptr_t& cmd_ptr, uint32_t length) {
        // This is ugly: get_cb_page code can wrap and this can wrap
        // They peacefully coexist because we won't wrap there and here at once
        if (cmd_ptr + length >= cb_end) {
            length -= static_cast<uint32_t>(cb_end - cmd_ptr);
            cmd_ptr = cb_base;
            if (cb_fence_ == cb_end) {
                // We hit the nail on the head, wrap the fence
                ASSERT(length == 0);
                cb_fence_ = cb_base;
            }
        }
        cmd_ptr += length;
    }

private:
    // Acquire pages from upstream up to the end of the ring. Pages are released manually by the caller.
    FORCE_INLINE uint32_t acquire_pages() {
        volatile tt_l1_ptr uint32_t* sem_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            l1_uncached_addr(get_semaphore<programmable_core_type>(my_sem_id)));

        if (local_count_ == upstream_count_) {
            WAYPOINT("UAPW");
            uint32_t heartbeat = 0;
            do {
                invalidate_l1_cache();
                IDLE_ERISC_HEARTBEAT_AND_RETURN(heartbeat, 0);
            } while ((upstream_count_ = *sem_addr) == local_count_);
            WAYPOINT("UAPD");
        }

        uint32_t limit = static_cast<uint32_t>((cb_end - cb_fence_) >> cb_log_page_size);
        uint32_t available = upstream_count_ - local_count_;
        uint32_t usable = (available > limit) ? limit : available;

        local_count_ += usable;
        cb_fence_ += usable << cb_log_page_size;

        return usable;
    }

    // Byte address fence delimiting the end of currently usable data (do not process beyond this address).
    uintptr_t cb_fence_{0};
    // Last value read from the upstream semaphore (producer credits). Cached snapshot for availability checks.
    uint32_t upstream_count_{0};
    // Number of pages this reader has already accounted for (consumed) into the cb_fence_ region.
    uint32_t local_count_{0};
};

constexpr uint32_t l1_to_local_cache_copy_chunk = 6;

// NOTE: CAREFUL USING THIS FUNCTION
// It is call "careful_copy" because you need to be careful...
// It copies beyond count by up to 5 elements make sure src and dst addresses are safe
// first_line_invalidated says the caller already invalidated the line holding l1_ptr, so this skips it. Set it
// only when the source cannot have wrapped away from the command header whose invalidate covers that line.
template <
    uint32_t l1_to_local_cache_copy_chunk,
    uint32_t l1_cache_elements_rounded,
    bool invalidate_source = false,
    bool first_line_invalidated = false>
FORCE_INLINE void careful_copy_from_l1_to_local_cache(
    volatile uint32_t tt_l1_ptr* l1_ptr, uint32_t count, uint32_t* l1_cache) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    if constexpr (invalidate_source) {
        // The source arrived over the NoC, which does not snoop, so a cached copy left over from an earlier
        // ring wrap is stale. Range covers the up-to-chunk-1 elements this function reads past count.
        uintptr_t start = reinterpret_cast<uintptr_t>(l1_ptr);
        uint32_t size = sizeof(uint32_t) * (count + l1_to_local_cache_copy_chunk - 1);
        if constexpr (first_line_invalidated) {
            // Shrink by what is skipped, not just advance: keeping the size would push the range one line
            // past the array and hand back the line just saved. A short array can skip past its own end.
            const uint32_t skipped = round_up_pow2(start, L2_CACHE_LINE_SIZE) - start;
            start += skipped;
            size = skipped < size ? size - skipped : 0;
        }
        invalidate_l2_cache_range(start, size);
    }
#endif
    ASSERT(l1_to_local_cache_copy_chunk == 6);
    ASSERT(count <= l1_cache_elements_rounded);
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    static_assert(sizeof(uintptr_t) == 8);

    // Same chunk as three 8-byte words. Unaligned 8-byte access is not available, so this needs both ends aligned.
    ASSERT(((reinterpret_cast<uintptr_t>(l1_ptr)) & 7) == 0);
    ASSERT(((reinterpret_cast<uintptr_t>(l1_cache)) & 7) == 0);

    using aliasing_uint64_t = uint64_t __attribute__((may_alias));
    auto* src = reinterpret_cast<volatile aliasing_uint64_t tt_l1_ptr*>(l1_ptr);
    auto* dst = reinterpret_cast<aliasing_uint64_t*>(l1_cache);
    for (uint32_t copied = 0; copied < count; copied += l1_to_local_cache_copy_chunk) {
        uint64_t v0 = src[0];
        uint64_t v1 = src[1];
        uint64_t v2 = src[2];
        dst[0] = v0;
        dst[1] = v1;
        dst[2] = v2;
        src += 3;
        dst += 3;
    }
#else
    uint32_t n = 0;
    while (n < count) {
        uint32_t v0 = l1_ptr[n + 0];
        uint32_t v1 = l1_ptr[n + 1];
        uint32_t v2 = l1_ptr[n + 2];
        uint32_t v3 = l1_ptr[n + 3];
        uint32_t v4 = l1_ptr[n + 4];
        uint32_t v5 = l1_ptr[n + 5];
        l1_cache[n + 0] = v0;
        l1_cache[n + 1] = v1;
        l1_cache[n + 2] = v2;
        l1_cache[n + 3] = v3;
        l1_cache[n + 4] = v4;
        l1_cache[n + 5] = v5;
        n += 6;
    }
#endif
}

template <bool telemetry_enabled, size_t max_num_worker_sems>
FORCE_INLINE uint32_t set_sub_device_worker_counts(
    uintptr_t cmd_ptr,
    std::array<uint32_t, max_num_worker_sems>& workers_per_sub_device,
    volatile tt_l1_ptr uint32_t* sub_device_worker_counts_update,
    uintptr_t dispatch_telemetry_base) {
    volatile CQDispatchCmd tt_l1_ptr* cmd = reinterpret_cast<volatile CQDispatchCmd tt_l1_ptr*>(cmd_ptr);
    uint32_t num_sub_devices = cmd->set_sub_device_worker_counts.num_sub_devices;
    ASSERT(num_sub_devices <= max_num_worker_sems);
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Reaches past the header window invalidated at command entry.
    invalidate_l2_cache_range(cmd_ptr + sizeof(CQDispatchCmd), num_sub_devices * sizeof(uint32_t));
#endif
    volatile tt_l1_ptr uint32_t* data_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmd_ptr + sizeof(CQDispatchCmd));

    static uint32_t local_sub_device_worker_counts_update = 0;

    for (uint32_t i = 0; i < num_sub_devices; ++i) {
        uint32_t worker_count = *(data_ptr++);
        workers_per_sub_device[i] = worker_count;
        if constexpr (telemetry_enabled) {
            reinterpret_cast<volatile tt_l1_ptr tt::tt_metal::dispatch_telemetry_types::DispatchCoreTelemetry*>(
                dispatch_telemetry_base)
                ->workers_per_sub_device[i] = worker_count;
        }
#if DEVICE_PRINT_DISPATCH_ENABLED
        DPRINT("dispatch_s sub_device_idx={} num_workers={}\n", i, workers_per_sub_device[i]);
#endif
    }
    for (uint32_t i = num_sub_devices; i < max_num_worker_sems; ++i) {
        workers_per_sub_device[i] = 0;
        if constexpr (telemetry_enabled) {
            reinterpret_cast<volatile tt_l1_ptr tt::tt_metal::dispatch_telemetry_types::DispatchCoreTelemetry*>(
                dispatch_telemetry_base)
                ->workers_per_sub_device[i] = 0;
        }
    }

    *sub_device_worker_counts_update = ++local_sub_device_worker_counts_update;
    uint32_t command_size = sizeof(CQDispatchCmd) + num_sub_devices * sizeof(uint32_t);
    return round_up_pow2(command_size, L1_ALIGNMENT);
}

// Single wide load of a field in a `packed` struct, which the compiler would otherwise reassemble from
// byte loads (packed sets struct alignment to 1).
//
// The `void*` parameter is required: taking the address of a packed member as `T*` trips
// -Waddress-of-packed-member, which this build promotes to an error.
//
// Unchecked caller obligations: T must match the field's width (a narrower T silently truncates), and
// the field must be naturally aligned.
template <typename T>
FORCE_INLINE T load_aligned(const volatile void* ptr) {
    ASSERT((reinterpret_cast<uintptr_t>(ptr) & (alignof(T) - 1)) == 0);
    return *reinterpret_cast<const volatile T*>(ptr);
}
