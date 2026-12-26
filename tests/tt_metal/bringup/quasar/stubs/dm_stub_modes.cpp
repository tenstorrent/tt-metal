// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Quasar bring-up DM stub, C++ part: the rocc mode (L5_7) and the L6 modes, on DM n's own stack; no globals or library
// calls. Register offsets and values are for Grendel (tt-2.0.0): 2.0.1 and 2.0.2 place the RoCC registers elsewhere.

#include <stdint.h>

#include "bringup_layout.h"

namespace {

inline __attribute__((always_inline)) volatile uint32_t* word(uint64_t addr) {
    return reinterpret_cast<volatile uint32_t*>(addr);
}

// Polls done() as the .S wait loops do: a miss waits COUNT_DELAY. Each poll takes one from budget, which the waits of
// one run share, so together they give up after POLL_LIMIT polls. Returns this wait's polls, or 0 if it gave up.
template <typename Done>
inline __attribute__((always_inline)) uint32_t bounded_poll(uint32_t& budget, Done done) {
    for (uint32_t polls = 1; budget != 0; polls++) {
        budget--;
        if (done()) {
            return polls;
        }
        for (uint32_t i = BRINGUP_COUNT_DELAY; i != 0; i--) {
            asm volatile("");
        }
    }
    return 0;
}

template <uint32_t OFFSET>
inline __attribute__((always_inline)) void rocc_wr(uint64_t value) {
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(0, OFFSET / 8, value);
}

// A non-posted 64 B write on RoCC command buffer 0: init_wr_cmd_buf (noc_cmd_buf_common.h) with transaction ID
// BRINGUP_ROCC_TRID, then ncrisc_noc_fast_write (noc_nonblocking_api_v2.h).
inline __attribute__((always_inline)) void rocc_write(uint64_t coord, uint64_t src, uint64_t dst) {
    __builtin_riscv_ttrocc_cmdbuf_reset(0);
    rocc_wr<BRINGUP_ROCC_MISC>(BRINGUP_ROCC_MISC_WRITE);
    rocc_wr<BRINGUP_ROCC_SRC_COORD>(coord);
    rocc_wr<BRINGUP_ROCC_REQ_VC>(BRINGUP_ROCC_WR_REQ_VC);
    rocc_wr<BRINGUP_ROCC_RESP_VC>(BRINGUP_ROCC_WR_RESP_VC);
    rocc_wr<BRINGUP_ROCC_WR_SENT_TR_ID>(BRINGUP_ROCC_TRID);
    rocc_wr<BRINGUP_ROCC_TR_ACK_TR_ID>(BRINGUP_ROCC_TRID);
    rocc_wr<BRINGUP_ROCC_TR_ID>(BRINGUP_ROCC_TRID);
    rocc_wr<BRINGUP_ROCC_MAX_BYTES_IN_PACKET>(BRINGUP_ROCC_MAX_PACKET);
    rocc_wr<BRINGUP_ROCC_SRC_ADDR>(src);
    rocc_wr<BRINGUP_ROCC_DEST_ADDR>(dst);
    rocc_wr<BRINGUP_ROCC_DEST_COORD>(coord);
    rocc_wr<BRINGUP_ROCC_LEN_BYTES>(BRINGUP_ROCC_BYTES);
    __builtin_riscv_ttrocc_cmdbuf_issue_trans(0);
}

// The same write on NIU command buffer 0: the source coordinate as noc_init sets it, then ncrisc_noc_fast_write
// (noc_nonblocking_api_v1.h). The caller has waited for the buffer to be ready.
inline __attribute__((always_inline)) void v1_write(uint32_t coord, uint32_t src, uint32_t dst) {
    *word(BRINGUP_NIU_TARG_ADDR_MID) = 0;
    *word(BRINGUP_NIU_TARG_ADDR_HI) = coord;
    *word(BRINGUP_NIU_CTRL_LO) = BRINGUP_NIU_WRITE_CMD;
    *word(BRINGUP_NIU_CTRL_HI) = BRINGUP_NIU_TRID;
    *word(BRINGUP_NIU_TARG_ADDR_LO) = src;
    *word(BRINGUP_NIU_RET_ADDR_LO) = dst;
    *word(BRINGUP_NIU_RET_ADDR_MID) = 0;
    *word(BRINGUP_NIU_RET_ADDR_HI) = coord;
    *word(BRINGUP_NIU_AT_LEN) = BRINGUP_ROCC_BYTES;
    asm volatile("fence iorw, iorw" ::: "memory");
    *word(BRINGUP_NIU_CMD_CTRL) = BRINGUP_NIU_SEND_REQ;
}

template <uint32_t BUF, uint32_t OFFSET>
inline __attribute__((always_inline)) void cmdbuf_wr(uint64_t value) {
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(BUF, OFFSET / 8, value);
}

// One transfer on RoCC command buffer BUF, every register set as ncrisc_noc_fast_write (buffer 0, non-posted write) or
// ncrisc_noc_fast_read (buffer 1, read) leaves it. A multicast also gives its number of destinations.
template <uint32_t BUF>
inline __attribute__((always_inline)) void pinger_transfer(
    uint64_t misc,
    uint64_t req_vc,
    uint64_t resp_vc,
    uint64_t trid,
    uint64_t src_coord,
    uint64_t src,
    uint64_t dst_coord,
    uint64_t dst,
    uint64_t len,
    uint64_t mcast_dests = 0) {
    __builtin_riscv_ttrocc_cmdbuf_reset(BUF);
    cmdbuf_wr<BUF, BRINGUP_ROCC_MISC>(misc);
    cmdbuf_wr<BUF, BRINGUP_ROCC_REQ_VC>(req_vc);
    cmdbuf_wr<BUF, BRINGUP_ROCC_RESP_VC>(resp_vc);
    cmdbuf_wr<BUF, BRINGUP_ROCC_WR_SENT_TR_ID>(trid);
    cmdbuf_wr<BUF, BRINGUP_ROCC_TR_ACK_TR_ID>(trid);
    cmdbuf_wr<BUF, BRINGUP_ROCC_TR_ID>(trid);
    cmdbuf_wr<BUF, BRINGUP_ROCC_MAX_BYTES_IN_PACKET>(BRINGUP_ROCC_MAX_PACKET);
#ifdef BRINGUP_QSR_S1_STUB
    // ATT on: only the local side's coordinate is written, SRC on the write buffer 0 and DEST on the read buffer 1, as
    // tt-metal's command-buffer init does (noc_cmd_buf_common.h); the other keeps its reset value.
    if constexpr (BUF == 0) {
        cmdbuf_wr<BUF, BRINGUP_ROCC_SRC_COORD>(src_coord);
    }
    cmdbuf_wr<BUF, BRINGUP_ROCC_SRC_ADDR>(src);
    if constexpr (BUF != 0) {
        cmdbuf_wr<BUF, BRINGUP_ROCC_DEST_COORD>(dst_coord);
    }
#else
    cmdbuf_wr<BUF, BRINGUP_ROCC_SRC_COORD>(src_coord);
    cmdbuf_wr<BUF, BRINGUP_ROCC_SRC_ADDR>(src);
    cmdbuf_wr<BUF, BRINGUP_ROCC_DEST_COORD>(dst_coord);
#endif
    cmdbuf_wr<BUF, BRINGUP_ROCC_DEST_ADDR>(dst);
    cmdbuf_wr<BUF, BRINGUP_ROCC_LEN_BYTES>(len);
    if (mcast_dests != 0) {
        cmdbuf_wr<BUF, BRINGUP_ROCC_MCAST_DESTS>(mcast_dests);
    }
    __builtin_riscv_ttrocc_cmdbuf_issue_trans(BUF);
}

template <uint32_t OFFSET>
inline __attribute__((always_inline)) void scmdbuf_wr(uint64_t value) {
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(OFFSET / 8, value);
}

// One non-posted atomic increment by 1 of dst on dst_coord, on the simple command buffer as noc_fast_atomic_increment
// (noc_nonblocking_api_v2.h) sets it; the old value returns to ret on the own node.
inline __attribute__((always_inline)) void atomic_increment(
    uint64_t coord, uint64_t ret, uint64_t dst_coord, uint64_t dst) {
    __builtin_riscv_ttrocc_scmdbuf_reset();
    scmdbuf_wr<BRINGUP_ROCC_MISC>(BRINGUP_ROCC_MISC_ATOMIC);
    scmdbuf_wr<BRINGUP_ROCC_REQ_VC>(BRINGUP_ROCC_WR_REQ_VC);
    scmdbuf_wr<BRINGUP_ROCC_RESP_VC>(BRINGUP_ROCC_WR_RESP_VC);
    scmdbuf_wr<BRINGUP_ROCC_TR_ID>(BRINGUP_NOC_ATOMIC_TRID);
    scmdbuf_wr<BRINGUP_ROCC_SRC_COORD>(coord);
    scmdbuf_wr<BRINGUP_ROCC_SRC_ADDR>(ret);
    scmdbuf_wr<BRINGUP_ROCC_DEST_COORD>(dst_coord);
    scmdbuf_wr<BRINGUP_ROCC_DEST_ADDR>(dst);
    scmdbuf_wr<BRINGUP_ROCC_LEN_BYTES>(BRINGUP_NOC_ATOMIC_INCR_LEN);
    scmdbuf_wr<BRINGUP_ROCC_INLINE_DATA>(1);
    __builtin_riscv_ttrocc_scmdbuf_issue_trans();
}

}  // namespace

// DM dm's rocc mode on its uncached slot. DATA: RoCC polls, the DM's read of the last target word after the ack, the
// same two for v1, the coordinate used, and the NIU write-ack counter's rise across the RoCC write. Returns the final.
extern "C" uint32_t dm_stub_rocc(uint64_t dm, volatile uint32_t* slot) {
    volatile uint32_t* data = slot + (BRINGUP_OFF_DATA / 4);
    const uint64_t block = BRINGUP_ROCC_BASE + (BRINGUP_ROCC_STRIDE * dm);
    const uint32_t last = BRINGUP_ROCC_BYTES - 4;
    const uint32_t coord = *word(BRINGUP_NOC_NODE_ID) & BRINGUP_NODE_COORD_MASK;
    data[4] = coord;
    uint32_t budget = BRINGUP_POLL_LIMIT;

    const uint32_t acks_before_rocc = *word(BRINGUP_NIU_WR_ACK_RECEIVED);
    // The read above completes before the RoCC write, so its ack cannot already be in acks_before_rocc.
    asm volatile("fence" ::: "memory");
    rocc_write(coord, block + BRINGUP_ROCC_SRC, block + BRINGUP_ROCC_DST);
    const uint32_t rocc_polls = bounded_poll(budget, [] { return __builtin_riscv_ttrocc_cmdbuf_tr_ack(0) == 0; });
    // The RoCC write's ack must also raise the NIU write-ack counter by one: a tr_ack of 0 alone also passes with
    // nothing issued.
    const uint32_t niu_polls = rocc_polls == 0 ? 0 : bounded_poll(budget, [acks_before_rocc] {
        return *word(BRINGUP_NIU_WR_ACK_RECEIVED) == acks_before_rocc + 1;
    });
    data[5] = *word(BRINGUP_NIU_WR_ACK_RECEIVED) - acks_before_rocc;
    data[0] = rocc_polls;
    if (rocc_polls == 0) {
        return BRINGUP_FINAL_GAVE_UP_ROCC_ACK;
    }
    if (niu_polls == 0) {
        return BRINGUP_FINAL_GAVE_UP_ROCC_NIU_ACK;
    }
    data[1] = *word(BRINGUP_UNCACHED + block + BRINGUP_ROCC_DST + last);

    if (bounded_poll(budget, [] { return *word(BRINGUP_NIU_CMD_CTRL) == 0; }) == 0) {
        return BRINGUP_FINAL_GAVE_UP_V1_READY;
    }
    v1_write(coord, block + BRINGUP_ROCC_V1_SRC, block + BRINGUP_ROCC_V1_DST);
    const uint32_t v1_polls =
        bounded_poll(budget, [acks_before_rocc] { return *word(BRINGUP_NIU_WR_ACK_RECEIVED) == acks_before_rocc + 2; });
    data[2] = v1_polls;
    if (v1_polls == 0) {
        return BRINGUP_FINAL_GAVE_UP_V1_ACK;
    }
    data[3] = *word(BRINGUP_UNCACHED + block + BRINGUP_ROCC_V1_DST + last);
    asm volatile("fence" ::: "memory");
    return BRINGUP_FINAL_DM;
}

// DM dm's pinger mode (PINGER_ATT in the qsr.s1 build): SRC to the target, the target back into BACK, then a compare.
// DATA: coordinate, write polls, NIU write acks, read polls, NIU read responses, mismatches, first mismatch index (all
// ones if none), its value.
extern "C" uint32_t dm_stub_pinger(uint64_t dm, volatile uint32_t* slot) {
    volatile uint32_t* data = slot + (BRINGUP_OFF_DATA / 4);
    const uint64_t block = BRINGUP_PINGER_BASE + (BRINGUP_PINGER_STRIDE * dm);
    const uint32_t coord = *word(BRINGUP_NOC_NODE_ID) & BRINGUP_NODE_COORD_MASK;
    data[0] = coord;
#ifdef BRINGUP_QSR_S1_STUB
    // ATT operands: the flat address alone names the target; the local side goes through the ATT's local window.
    const uint64_t target = 0;
    const uint64_t addr = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_FLAT_LO) |
                          (static_cast<uint64_t>(*word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_FLAT_HI)) << 32);
    const uint64_t local = BRINGUP_ATT_LOCAL_BASE | block;
#else
    const uint32_t target = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_COORD) & BRINGUP_NODE_COORD_MASK;
    const uint32_t addr = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_ADDR);
    const uint64_t local = block;
#endif
    const uint32_t len = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_LEN);
    if (len == 0 || len > BRINGUP_PINGER_BYTES || len % 4 != 0) {
        return BRINGUP_FINAL_PING_BAD_LENGTH;
    }
    uint32_t budget = BRINGUP_POLL_LIMIT;

    const uint32_t acks_before = *word(BRINGUP_NIU_WR_ACK_RECEIVED);
    pinger_transfer<0>(
        BRINGUP_ROCC_MISC_WRITE,
        BRINGUP_ROCC_WR_REQ_VC,
        BRINGUP_ROCC_WR_RESP_VC,
        BRINGUP_ROCC_TRID,
        coord,
        local + BRINGUP_PINGER_SRC,
        target,
        addr,
        len);
    const uint32_t write_polls = bounded_poll(budget, [] { return __builtin_riscv_ttrocc_cmdbuf_tr_ack(0) == 0; });
    data[1] = write_polls;
    data[2] = *word(BRINGUP_NIU_WR_ACK_RECEIVED) - acks_before;
    if (write_polls == 0) {
        return BRINGUP_FINAL_GAVE_UP_PING_WRITE;
    }

    const uint32_t responses_before = *word(BRINGUP_NIU_RD_RESP_RECEIVED);
    pinger_transfer<1>(
        BRINGUP_ROCC_MISC_READ,
        BRINGUP_ROCC_RD_REQ_VC,
        BRINGUP_ROCC_RD_RESP_VC,
        BRINGUP_PINGER_READ_TRID,
        target,
        addr,
        coord,
        local + BRINGUP_PINGER_BACK,
        len);
    const uint32_t read_polls = bounded_poll(budget, [] { return __builtin_riscv_ttrocc_cmdbuf_tr_ack(1) == 0; });
    data[3] = read_polls;
    data[4] = *word(BRINGUP_NIU_RD_RESP_RECEIVED) - responses_before;
    if (read_polls == 0) {
        return BRINGUP_FINAL_GAVE_UP_PING_READ;
    }

    volatile uint32_t* src = word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_SRC);
    volatile uint32_t* back = word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_BACK);
    uint32_t mismatches = 0;
    uint32_t first = ~0U;
    uint32_t first_value = 0;
    for (uint32_t i = 0; i < len / 4; i++) {
        const uint32_t value = back[i];
        if (value != src[i]) {
            if (mismatches == 0) {
                first = i;
                first_value = value;
            }
            mismatches++;
        }
    }
    data[5] = mismatches;
    data[6] = first;
    data[7] = first_value;
    asm volatile("fence" ::: "memory");
    return mismatches == 0 ? BRINGUP_FINAL_DM : BRINGUP_FINAL_PING_MISMATCH;
}

#ifndef BRINGUP_QSR_S1_STUB
// DM dm's multicast mode: SRC to every node of the command's rectangle, its own included. DATA: coordinate, ack polls,
// NIU write acks, and the DM's read of the last word of its own copy after the ack.
extern "C" uint32_t dm_stub_multicast(uint64_t dm, volatile uint32_t* slot) {
    volatile uint32_t* data = slot + (BRINGUP_OFF_DATA / 4);
    const uint64_t block = BRINGUP_PINGER_BASE + (BRINGUP_PINGER_STRIDE * dm);
    const uint32_t coord = *word(BRINGUP_NOC_NODE_ID) & BRINGUP_NODE_COORD_MASK;
    data[0] = coord;
    const uint32_t rect = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_COORD) & BRINGUP_MCAST_COORD_MASK;
    const uint32_t addr = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_ADDR);
    const uint32_t len = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_LEN);
    const uint32_t dests = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_COUNT);
    if (len == 0 || len > BRINGUP_PINGER_BYTES || len % 4 != 0 || dests == 0) {
        return BRINGUP_FINAL_PING_BAD_LENGTH;
    }
    uint32_t budget = BRINGUP_POLL_LIMIT;

    const uint32_t acks_before = *word(BRINGUP_NIU_WR_ACK_RECEIVED);
    pinger_transfer<0>(
        BRINGUP_ROCC_MISC_MCAST_WRITE,
        BRINGUP_ROCC_MCAST_REQ_VC,
        BRINGUP_ROCC_MCAST_RESP_VC,
        BRINGUP_ROCC_TRID,
        coord,
        block + BRINGUP_PINGER_SRC,
        rect,
        addr,
        len,
        dests);
    const uint32_t polls = bounded_poll(budget, [] { return __builtin_riscv_ttrocc_cmdbuf_tr_ack(0) == 0; });
    data[1] = polls;
    data[2] = *word(BRINGUP_NIU_WR_ACK_RECEIVED) - acks_before;
    if (polls == 0) {
        return BRINGUP_FINAL_GAVE_UP_MCAST_ACK;
    }
    data[3] = *word(BRINGUP_UNCACHED + addr + len - 4);
    asm volatile("fence" ::: "memory");
    return BRINGUP_FINAL_DM;
}

// DM dm's NOC-atomic mode: CMD_COUNT increments of the command's word, each waited for until its ack and its old value
// are back. DATA: coordinate, ack polls, NIU atomic responses, return polls, first and last old value, increments done.
extern "C" uint32_t dm_stub_noc_atomic(uint64_t dm, volatile uint32_t* slot) {
    volatile uint32_t* data = slot + (BRINGUP_OFF_DATA / 4);
    const uint64_t block = BRINGUP_PINGER_BASE + (BRINGUP_PINGER_STRIDE * dm);
    const uint32_t coord = *word(BRINGUP_NOC_NODE_ID) & BRINGUP_NODE_COORD_MASK;
    data[0] = coord;
    const uint32_t target = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_COORD) & BRINGUP_NODE_COORD_MASK;
    const uint32_t addr = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_ADDR);
    const uint32_t count = *word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_CMD_COUNT);
    if (count == 0 || count > BRINGUP_NOC_ATOMIC_MAX_COUNT) {
        return BRINGUP_FINAL_PING_BAD_LENGTH;
    }
    uint32_t budget = BRINGUP_POLL_LIMIT;
    volatile uint32_t* ret = word(BRINGUP_UNCACHED + block + BRINGUP_PINGER_BACK);

    const uint32_t responses_before = *word(BRINGUP_NIU_ATOMIC_RESP_RECEIVED);
    uint32_t final = BRINGUP_FINAL_DM;
    uint32_t ack_polls = 0;
    uint32_t ret_polls = 0;
    uint32_t done = 0;
    for (; done < count; done++) {
        *ret = BRINGUP_NOC_ATOMIC_RET_UNSET;
        asm volatile("fence" ::: "memory");
        atomic_increment(coord, block + BRINGUP_PINGER_BACK, target, addr);
        // The ack wait for a transaction ID of its own, as noc_cmd_buf_common.h's *_with_transaction_id_flushed.
        const uint32_t acked = bounded_poll(
            budget, [] { return __builtin_riscv_ttrocc_scmdbuf_tr_ack_trid(BRINGUP_NOC_ATOMIC_TRID) == 0; });
        ack_polls += acked;
        if (acked == 0) {
            final = BRINGUP_FINAL_GAVE_UP_ATOMIC_ACK;
            break;
        }
        const uint32_t returned = bounded_poll(budget, [ret] { return *ret != BRINGUP_NOC_ATOMIC_RET_UNSET; });
        ret_polls += returned;
        if (returned == 0) {
            final = BRINGUP_FINAL_GAVE_UP_ATOMIC_RETURN;
            break;
        }
        if (done == 0) {
            data[4] = *ret;
        }
        data[5] = *ret;
    }
    data[1] = ack_polls;
    data[2] = *word(BRINGUP_NIU_ATOMIC_RESP_RECEIVED) - responses_before;
    data[3] = ret_polls;
    data[6] = done;
    asm volatile("fence" ::: "memory");
    return final;
}
#endif
