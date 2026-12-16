// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts in teams (reader_ / writer_per_core_expert.cpp). Each unit reads its expert's whole weights,
// and those DRAM reads pace the op; so the cores work in teams of T on one unit at a time, and only the team's leader
// reads the weights from DRAM: each block lands in the leader's circular buffer and the other members read it from
// there over the NoC (a relay). Teams: cores 1 + t T ... (t + 1) T (row-major logical index; core 0 deals), cores past
// the last whole team idle. The leader takes team units (at most T unit_tiles row tiles of one expert) from the work
// queue and forwards each to its members; a team unit's row tiles are split into T near-equal shares.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace expert_team {

// Rank r's share [start, start + count) of a team unit's mt row tiles (the first mt % T ranks one more).
template <uint32_t T>
FORCE_INLINE void share(uint32_t mt, uint32_t r, uint32_t& start, uint32_t& count) {
    const uint32_t base = mt / T, rem = mt % T;
    count = base + (r < rem ? 1 : 0);
    start = r * base + (r < rem ? r : rem);
}

// The members with a share besides the leader: ranks 1 .. participants(mt).
template <uint32_t T>
FORCE_INLINE uint32_t participants(uint32_t mt) {
    return (mt < T ? mt : T) - 1;
}

FORCE_INLINE volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t sem) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem));
}

FORCE_INLINE uint64_t core_noc(uint32_t xy, uint32_t l1) { return get_noc_addr(xy & 0xFFFF, xy >> 16, l1); }

// The team's scratch in each core's routing scratch, after the work queue box (2 records at box_l1): the inbox (kRing
// records), the forward source (1 record), the gate / up relay's done words (T) and the down relay's (T).
constexpr uint32_t kRing = 4;
constexpr uint32_t kRecordBytes = 16;
struct Scratch {
    uint32_t inbox, forward_src, gate_up_done, down_done;
};
template <uint32_t T>
constexpr Scratch scratch(uint32_t box_l1) {
    const uint32_t inbox = box_l1 + 2 * kRecordBytes;
    const uint32_t src = inbox + kRing * kRecordBytes;
    return {inbox, src, src + kRecordBytes, src + kRecordBytes + T * 4};
}

// A weight stream relayed through the leader's circular buffer (two blocks of slot_bytes from its base, at the same
// L1 address on every core). Block c (the leader's c-th block of the program: ordinal k of a team unit, block j:
// c = k blocks_per_unit + j) sits in slot c % 2. Leader: claim(c, p) before writing block c (every participant of
// block c - 2 has read that slot), publish(p) once it landed (sem_ready + 1 on each participant). Participant:
// fetch(c, dst) waits for its next sem_ready, reads the slot, then adds 1 to its word done[rank] on the leader. The
// done words are per rank (a shared count would let a member one block ahead stand in for one behind); the leader
// zeroes them before its first publish, so no increment can arrive earlier.
template <uint32_t T>
class Relay {
public:
    Relay(uint32_t sem_ready, uint32_t done_l1, uint32_t base, uint32_t slot_bytes, bool leader) :
        sem_ready_(sem_ready), done_l1_(done_l1), base_(base), slot_bytes_(slot_bytes) {
        if (leader) {
            for (uint32_t r = 0; r < T; ++r) {
                done()[r] = 0;
            }
            asm volatile("fence" ::: "memory");
        }
    }

    void claim(uint32_t c, uint32_t p) {
        const uint32_t before = c >= 2 ? hist_[c % 2] : 0;  // block c - 2's participants: ranks 1 .. before
        hist_[c % 2] = p;
        for (uint32_t r = 1; r <= before; ++r) {
            ++need_[r];
            noc_semaphore_wait_min(done() + r, need_[r]);
        }
    }

    // members: the NoC x | y << 16 of ranks 0 ... T - 1 (the leader's team)
    void publish(const uint32_t* members, uint32_t p) {
        for (uint32_t r = 1; r <= p; ++r) {
            noc_semaphore_inc(core_noc(members[r], get_semaphore(sem_ready_)), 1);
        }
    }

    void fetch(uint32_t c, uint32_t leader_xy, uint32_t rank, uint32_t dst) {
        noc_semaphore_wait_min(sem_ptr(sem_ready_), ++fetched_);
        noc_async_read(core_noc(leader_xy, base_ + (c % 2) * slot_bytes_), dst, slot_bytes_);
        noc_async_read_barrier();
        noc_semaphore_inc(core_noc(leader_xy, done_l1_ + rank * 4), 1);
    }

private:
    volatile tt_l1_ptr uint32_t* done() const { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_l1_); }

    uint32_t sem_ready_, done_l1_, base_, slot_bytes_;
    uint32_t need_[T] = {}, hist_[2] = {0, 0}, fetched_ = 0;
};

// The leader's forwards of team units (queue index, ordinal) to its members: a ring of kRing 16-byte records in each
// member's inbox (inbox_l1, the same address on every core); sem_fwd on the member counts the records written, sem_ack
// on the leader the records read (each member acks each record), so a slot is rewritten only once every member read
// it. src_l1: the leader's 16-byte source record.

class Forward {
public:
    Forward(uint32_t sem_fwd, uint32_t sem_ack, uint32_t inbox_l1, uint32_t src_l1) :
        sem_fwd_(sem_fwd), sem_ack_(sem_ack), inbox_l1_(inbox_l1), src_l1_(src_l1) {}

    // leader: record k (index, k) to members 1 .. members_n - 1
    void send(const uint32_t* members, uint32_t members_n, uint32_t index, uint32_t k) {
        if (members_n < 2) {
            return;
        }
        if (k >= kRing) {
            noc_semaphore_wait_min(sem_ptr(sem_ack_), (k - kRing + 1) * (members_n - 1));
        }
        noc_async_writes_flushed();  // the previous record has left the source
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_l1_);
        src[0] = index;
        src[1] = k;
        asm volatile("fence" ::: "memory");
        const uint32_t at = inbox_l1_ + (k % kRing) * kRecordBytes;
        for (uint32_t r = 1; r < members_n; ++r) {
            noc_async_write(src_l1_, core_noc(members[r], at), kRecordBytes);
        }
        noc_async_write_barrier();  // the records landed before they are announced
        for (uint32_t r = 1; r < members_n; ++r) {
            noc_semaphore_inc(core_noc(members[r], get_semaphore(sem_fwd_)), 1);
        }
    }

    // member: whether a record is waiting
    bool waiting() const {
        invalidate_l1_cache();
        return *sem_ptr(sem_fwd_) > received_;
    }

    // member: the next record's queue index (and its ordinal k)
    uint32_t receive(uint32_t leader_xy, uint32_t& k) {
        noc_semaphore_wait_min(sem_ptr(sem_fwd_), received_ + 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* rec =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(inbox_l1_ + (received_ % kRing) * kRecordBytes);
        const uint32_t index = rec[0];
        k = rec[1];
        ++received_;
        noc_semaphore_inc(core_noc(leader_xy, get_semaphore(sem_ack_)), 1);
        return index;
    }

private:
    uint32_t sem_fwd_, sem_ack_, inbox_l1_, src_l1_;
    uint32_t received_ = 0;
};

}  // namespace expert_team
