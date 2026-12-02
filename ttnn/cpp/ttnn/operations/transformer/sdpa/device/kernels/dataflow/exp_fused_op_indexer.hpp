// SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/debug/assert.h"
#include "exp_ring_utils.hpp"

struct RingSDPAOpIndexer {
    RingIdSequencer seq;
    bool initialized = false;

    RingSDPAOpIndexer() {}

    RingSDPAOpIndexer(uint32_t ring_size, uint32_t ring_index, uint32_t direction) {
        seq = RingIdSequencer(ring_index, ring_size, direction);
        initialized = true;
    }

    uint32_t get_next_ring_id_and_sync() {
        ASSERT(initialized);
        return seq.get_next_ring_id([](uint32_t, uint32_t) {});
    }
};
