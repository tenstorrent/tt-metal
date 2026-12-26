// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The jobs' W0 and W1 columns into cb_w, two batches in flight: from DRAM, or from the core of the chain's job before;
// and on to the core of the job after.  `step` never blocks for long.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "routed_common.h"
#include "../../kernels/settle.h"

template <typename Bank, typename NocOf>  // Bank(b): the NoC address of byte 0 of DRAM bank b; NocOf(core, address)
struct Stream {
    static constexpr uint32_t SLOTS = 2, tile_bytes = get_tile_size(cb_w), batch_bytes = BATCH * tile_bytes;
    enum State : uint8_t { FREE, READING, ASKED, HERE, FORWARD };
    const uint32_t* jobs;
    uint32_t count, core, sync, base, weights;
    uint32_t total;
    const Bank& bank;
    const NocOf& noc_of;
    volatile tt_l1_ptr uint32_t* landed[SLOTS];
    uint32_t taken[SLOTS];
    State state[SLOTS] = {FREE, FREE};
    struct Place {
        uint8_t job, part;  // part: a column's halves of K by turns
    } at[SLOTS], next{0, 0};
    uint32_t started = 0, pushed = 0;

    Stream(
        const uint32_t* jobs,
        uint32_t count,
        uint32_t core,
        uint32_t sync,
        uint32_t base,
        uint32_t weights,
        const Bank& bank,
        const NocOf& noc_of) :
        jobs(jobs),
        count(count),
        core(core),
        sync(sync),
        base(base),
        weights(weights),
        total(count * 2 * INTERMEDIATE),
        bank(bank),
        noc_of(noc_of) {
        for (uint32_t s = 0; s < SLOTS; ++s) {
            landed[s] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_semaphore(get_named_compile_time_arg_val("sem_landed") + s));
            taken[s] = *landed[s];
        }
    }
    // The word job `job` is asked for `part` by, on its core: one per parity
    uint32_t room(uint32_t job, uint32_t part) const { return sync + SYNC_ROOM + 4 * (2 * job + (part & 1)); }
    bool done() const { return pushed == total && state[0] == FREE && state[1] == FREE; }

    void read(uint32_t e, uint32_t part, uint32_t dst) const {
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t q = 4 * (part / 2 + (r >> 1) * INTERMEDIATE) + 2 * (part & 1) + (r & 1);
            noc_async_read(
                bank(q % BANKS) + weights + (e * GU_BANK_TILES + q / BANKS * RUN) * tile_bytes,
                dst + r * RUN * tile_bytes,
                RUN * tile_bytes);
        }
    }

    void step() {
        if (started < total && state[started % SLOTS] == FREE &&
            cb_pages_reservable_at_back(cb_w, (started - pushed + 1) * BATCH)) {
            const uint32_t s = started++ % SLOTS, job = jobs[next.job], dst = base + s * batch_bytes;
            at[s] = next;
            if (job & FROM_PREVIOUS) {  // ask the job before for the batch
                const uint32_t source = core == 0 ? next.job - 1 : next.job;
                const uint32_t to = room(source, next.part), out = sync + SYNC_OUT + 16 * s + (to & 15);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out) = dst;
                settle(out);
                noc_async_write(out, noc_of(core == 0 ? CORES - 1 : core - 1, to), 4);
                state[s] = ASKED;
            } else {
                noc_async_read_set_trid(1 + s);
                read(job_expert(job), next.part, dst);
                state[s] = READING;
            }
            if (++next.part == 2 * INTERMEDIATE) {
                next.part = 0;
                ++next.job;
            }
        }
        for (uint32_t s = 0; s < SLOTS; ++s) {
            if (state[s] == READING && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + s)) {
                state[s] = HERE;
            } else if (state[s] == ASKED && *landed[s] != taken[s]) {
                ++taken[s];
                state[s] = HERE;
            } else if (state[s] == FORWARD) {
                auto* asked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(room(at[s].job, at[s].part));
                const uint32_t dst = *asked;
                if (dst != 0) {
                    *asked = 0;
                    const uint32_t to = core + 1 == CORES ? 0 : core + 1;
                    noc_async_write(base + s * batch_bytes, noc_of(to, dst), batch_bytes);
                    // behind the batch on the same path; the slots lie at the same addresses on every core
                    noc_semaphore_inc(
                        noc_of(to, get_semaphore(get_named_compile_time_arg_val("sem_landed") + (dst != base))), 1);
                    noc_async_writes_flushed();  // the slot may be read into again
                    state[s] = FREE;
                }
            }
        }
        if (pushed < started && state[pushed % SLOTS] == HERE) {
            const uint32_t s = pushed++ % SLOTS;
            cb_push_back(cb_w, BATCH);
            state[s] = jobs[at[s].job] & TO_NEXT ? FORWARD : FREE;
        }
    }
};
