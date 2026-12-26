// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Phase 1, per job beside the weights: the routed tokens from the expert's mask, for the rows kernel and for the job's
// place in phase 2, and the tile of their scores.  `step` waits for nothing.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "routed_common.h"
#include "../../kernels/settle.h"

template <typename Masks, typename Ids, typename Scores, typename NocOf>
struct Prepare {
    static constexpr uint32_t TRID_IDS = 3, TRID_MASK = 4, top_k = get_named_compile_time_arg_val("top_k");
    const uint32_t* jobs;
    uint32_t count, scratch;
    const volatile tt_l1_ptr uint32_t* places;
    const Masks& masks;
    const Ids& ids;
    const Scores& scores;
    const NocOf& noc_of;
    volatile tt_l1_ptr uint32_t* listed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("sem_tokens")));
    volatile tt_l1_ptr uint32_t* taken =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("sem_taken")));
    uint32_t job = 0;
    bool routes = false;  // the job's ids and scores are on their way

    Prepare(
        const uint32_t* jobs,
        uint32_t count,
        uint32_t scratch,
        const volatile tt_l1_ptr uint32_t* places,
        const Masks& masks,
        const Ids& ids,
        const Scores& scores,
        const NocOf& noc_of) :
        jobs(jobs),
        count(count),
        scratch(scratch),
        places(places),
        masks(masks),
        ids(ids),
        scores(scores),
        noc_of(noc_of) {
        for (uint32_t j = 0; j < 2 && j < count; ++j) {
            fetch_mask(j);
        }
    }
    bool done() const { return job == count; }
    tt_l1_ptr uint16_t* tokens(uint32_t j) const {
        return reinterpret_cast<tt_l1_ptr uint16_t*>(scratch + SCRATCH_OUT + j % TOKEN_LISTS * PITCH);
    }
    void fetch_mask(uint32_t j) const {
        noc_async_read_set_trid(TRID_MASK + (j & 1));
        noc_async_read(
            masks.get_noc_addr(job_expert(jobs[j]), FIRST_TOKEN / 8),
            scratch + SCRATCH_MASKS + (j & 1) * MASK_BYTES,
            MASK_WORDS * 4);
    }

    void step() {
        if (job == count) {
            return;
        }
        const uint32_t n = job_rows(jobs[job]);
        if (!routes) {
            if (*taken + TOKEN_LISTS <= job ||
                !ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID_MASK + (job & 1))) {
                return;
            }
            const auto* words = reinterpret_cast<tt_l1_ptr uint32_t*>(scratch + SCRATCH_MASKS + (job & 1) * MASK_BYTES);
            auto* token = tokens(job);
            uint32_t skip = job_first(jobs[job]), found = 0;
            for (uint32_t w = 0; found < n; ++w) {
                uint32_t bits = words[w];
                if (skip) {
                    const uint32_t ones = __builtin_popcount(bits);
                    if (skip >= ones) {
                        skip -= ones;
                        continue;
                    }
                    for (; skip; --skip) {
                        bits &= bits - 1;
                    }
                }
                for (; bits && found < n; bits &= bits - 1) {
                    token[found++] = w * 32 + __builtin_ctz(bits);
                }
            }
            for (uint32_t r = n; r < JOB_ROWS; ++r) {
                token[r] = NO_TOKEN;
            }
            settle(reinterpret_cast<uint32_t>(token + JOB_ROWS - 2));
            noc_semaphore_set(listed, job + 1);
            const uint32_t place = places[job];
            noc_async_write(
                scratch + SCRATCH_OUT + job % TOKEN_LISTS * PITCH,
                noc_of(place & 0xFF, scratch + SCRATCH_TOKENS + (place >> 8) * PITCH),
                PITCH);
            noc_async_read_set_trid(TRID_IDS);
            for (uint32_t r = 0; r < n; ++r) {
                noc_async_read(ids.get_noc_addr(FIRST_TOKEN + token[r]), scratch + SCRATCH_IDS + r * PITCH, top_k * 2);
                noc_async_read(
                    scores.get_noc_addr(FIRST_TOKEN + token[r]), scratch + SCRATCH_SCORES + r * PITCH, top_k * 2);
            }
            if (job + 2 < count) {
                fetch_mask(job + 2);
            }
            routes = true;
        } else if (
            cb_pages_reservable_at_back(cb_score, 1) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID_IDS)) {
            // column 0 of the score tile: the expert's score of each row
            const uint16_t e = job_expert(jobs[job]);
            auto* score = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_score));
            for (uint32_t r = 0; r < JOB_ROWS; ++r) {
                uint32_t value = 0;
                if (r < n) {
                    const auto* route = reinterpret_cast<tt_l1_ptr uint16_t*>(scratch + SCRATCH_IDS + r * PITCH);
                    uint32_t k = 0;
                    while (k + 1 < top_k && route[k] != e) {
                        ++k;
                    }
                    value = reinterpret_cast<tt_l1_ptr uint16_t*>(scratch + SCRATCH_SCORES + r * PITCH)[k];
                }
                score[(r >> 4) * 512 + (r & 15) * 16] = value;
            }
            cb_push_back(cb_score, 1);
            routes = false;
            ++job;
        }
    }
};
