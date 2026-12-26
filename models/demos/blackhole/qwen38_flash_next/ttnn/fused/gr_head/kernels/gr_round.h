// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The GR head's one cross-chip round on an exchange core (halfprog.h's Round and Sender): the local slot (the four
// branch stats pieces and the 4 x 12 per-branch partial pieces, row_pieces.h) is assembled by its producers in the
// exchange core's staging region, each raising `staged` once; the round all-gathers the four devices' slots as
// `packets` equal fused write + increment packets per peer (a fabric packet's payload is limited), then multicasts the
// device-major slots to the four leads and sets `gathered` on them.  Any exchange kernel can run it before its own
// round on the same connection (a round has its own landing buffer and counter: halfprog.h).
//   NCRISC: round_local (staged -> this device's place in the slot, then `packed`), then round_send.
//   BRISC: wait `packed`, round_send, round_wait_cast.

#pragma once

#include "../../halfprog/kernels/halfprog.h"

namespace gr_head {

// staging (local) -> this device's place of the round's slot; then `packed` on this core.
FORCE_INLINE void round_local(
    const halfprog::Round& round,
    uint32_t rank,
    uint32_t device_bytes,
    uint32_t staging,
    uint32_t staged_sem,
    uint32_t staged_count,
    uint32_t packed_sem) {
    halfprog::Flag(staged_sem).wait(staged_count);
    noc_async_write(staging, get_noc_addr(my_x[0], my_y[0], round.slot() + rank * device_bytes), device_bytes);
    noc_async_write_barrier();
    halfprog::Flag(packed_sem).post(my_x[0], my_y[0]);
    noc_async_atomic_barrier();
}

#if defined(HALFPROG_FABRIC)
// This device's place of the slot to every peer this RISC serves, in `packets` pieces.
template <typename SenderT>
FORCE_INLINE void round_send(
    SenderT& tx, const halfprog::Round& round, uint32_t rank, uint32_t device_bytes, uint32_t packets) {
    const uint32_t mine = round.slot() + rank * device_bytes;
    const uint32_t piece = device_bytes / packets;
    for (uint32_t p = 0; p < packets; ++p) {
        tx.gather(mine + p * piece, piece, mine + p * piece, round.counter);
    }
}
#endif

// Every peer's slot landed; once the leads are ready, the slots to their gathered region, then `gathered` on them.
FORCE_INLINE void round_wait_cast(
    const halfprog::Round& round,
    uint32_t devices,
    uint32_t device_bytes,
    uint32_t packets,
    uint32_t ready_sem,
    uint32_t ready_count,
    const halfprog::Rect& leads,
    uint32_t gathered_dst,
    uint32_t gathered_sem) {
    round.wait((devices - 1) * packets);
    halfprog::Ready::wait_all(ready_sem, ready_count);
    noc_async_write_barrier();
    noc_async_write_multicast(round.slot(), leads.mcast(gathered_dst), devices * device_bytes, leads.cores);
    const uint32_t flag = get_semaphore(gathered_sem);
    *halfprog::word(flag) = 1;
    noc_async_write_barrier();
    noc_semaphore_set_multicast(flag, leads.mcast(flag), leads.cores);
    noc_async_write_barrier();
}

}  // namespace gr_head
