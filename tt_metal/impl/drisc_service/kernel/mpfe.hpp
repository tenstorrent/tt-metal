// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// GDDR controller port (MPFE) weights. Part of drisc_service.cpp's translation unit.

#include <cstdint>

#include "experimental/gddr_mc.h"
#include "hostdev/drisc_service/abi.hpp"
#include "service_state.hpp"

// Managed GDDR6 MC MPFE ports (1..3), in MPFE slot order (free, NoC1-endpoint, NoC0-endpoint tile). {0, 0, 0} on the
// NoC1-endpoint-tile seat, so only the free-tile seat accesses MC registers (SYSIP-400 APB arbiter contention).
uint8_t mpfe_ports[abi::MPFE_NUM_PORTS] = {};
uint8_t mpfe_cur_weight[abi::MPFE_NUM_PORTS] = {};
uint32_t mpfe_status_word[abi::MPFE_NUM_PORTS] = {};

FORCE_INLINE bool is_managed_mpfe_port(uint8_t port) {
    return !(port < abi::MPFE_FIRST_PORT || port > abi::MPFE_LAST_PORT);
}

FORCE_INLINE bool sets_mpfe_weight(const Client& client) {
    static_assert(abi::MPFE_NUM_PORTS == 3);
    return (client.mpfe_weight[0] | client.mpfe_weight[1] | client.mpfe_weight[2]) != 0;
}

// Write `target` to managed MPFE port `idx` with read-back verification and up to abi::MPFE_MAX_RETRIES retries.
// Updates ServiceHeader::mpfe_status[idx] with WRITTEN_BIT, port, this write's expected/observed weight, maximum retry
// count across all writes, and sticky mismatch bit.
__attribute__((noinline, optimize("Os"))) void mpfe_apply_weight(uint32_t idx, uint32_t target) {
    const uint8_t port = mpfe_ports[idx];
    if (!is_managed_mpfe_port(port)) {
        return;
    }
    uint32_t observed = 0;
    uint32_t retries = 0;
    for (uint32_t attempt = 0; attempt <= abi::MPFE_MAX_RETRIES; ++attempt) {
        gddr_mc_write_mpfe_weight(port, target);
        observed = gddr_mc_read_mpfe_weight(port);
        if (observed == target) {
            break;
        }
        if (attempt < abi::MPFE_MAX_RETRIES) {
            ++retries;
        }
    }
    const bool mismatch = (observed != target);
    const uint32_t prev_retries =
        (mpfe_status_word[idx] >> abi::MPFE_STATUS_RETRIES_SHIFT) & abi::MPFE_STATUS_RETRIES_MASK;
    const uint32_t max_retries = (retries > prev_retries) ? retries : prev_retries;
    const uint32_t prev_mismatch = mpfe_status_word[idx] & abi::MPFE_STATUS_MISMATCH_BIT;
    const uint32_t low = ((target & abi::MPFE_STATUS_EXPECTED_MASK) << abi::MPFE_STATUS_EXPECTED_SHIFT) |
                         (observed & abi::MPFE_STATUS_OBSERVED_MASK);
    mpfe_status_word[idx] =
        (prev_mismatch | (mismatch ? abi::MPFE_STATUS_MISMATCH_BIT : 0u)) | abi::MPFE_STATUS_WRITTEN_BIT |
        (max_retries << abi::MPFE_STATUS_RETRIES_SHIFT) |
        ((static_cast<uint32_t>(port) & abi::MPFE_STATUS_PORT_MASK) << abi::MPFE_STATUS_PORT_SHIFT) | low;
    command_block->header.mpfe_status[idx] = mpfe_status_word[idx];
    mpfe_cur_weight[idx] = static_cast<uint8_t>(observed);
}

// Read-check managed MPFE ports at boot; write 0 only if hardware is non-zero (e.g. after a crashed/hung prior run).
// A seat with mpfe_ports == {0, 0, 0} (the NoC1-endpoint-tile seat) makes no MC access and leaves header.mpfe_status
// zero.
__attribute__((noinline, optimize("Os"))) void mpfe_boot_check() {
    for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
        const uint8_t port = command_block->header.mpfe_ports[idx];
        mpfe_ports[idx] = port;
        mpfe_cur_weight[idx] = 0;
        mpfe_status_word[idx] = 0;
        if (!is_managed_mpfe_port(port)) {
            command_block->header.mpfe_status[idx] = 0;
            continue;
        }
        const uint32_t observed = gddr_mc_read_mpfe_weight(port);
        mpfe_cur_weight[idx] = static_cast<uint8_t>(observed);
        mpfe_status_word[idx] =
            ((static_cast<uint32_t>(port) & abi::MPFE_STATUS_PORT_MASK) << abi::MPFE_STATUS_PORT_SHIFT) |
            (observed & abi::MPFE_STATUS_OBSERVED_MASK);
        command_block->header.mpfe_status[idx] = mpfe_status_word[idx];
        if (observed != GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT) {
            mpfe_apply_weight(idx, GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT);
        }
    }
}

// The managed MPFE ports take the weights of the earliest-attached live (attached or draining) client that set any
// weight, or the default if none did; written only on change.
__attribute__((noinline, optimize("Os"))) void recompute_mpfe_weights() {
    const Client* owner = nullptr;
    for (uint32_t s = 0; s < abi::MAX_CLIENTS; ++s) {
        const Client& client = clients[s];
        if (client.state != SLOT_IDLE && sets_mpfe_weight(client) &&
            (owner == nullptr || static_cast<int32_t>(client.attach_seq - owner->attach_seq) < 0)) {
            owner = &client;
        }
    }
    for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
        const uint8_t port = mpfe_ports[idx];
        if (!is_managed_mpfe_port(port)) {
            continue;
        }
        const uint32_t target = owner != nullptr ? owner->mpfe_weight[idx] : GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT;
        if (target != mpfe_cur_weight[idx]) {
            mpfe_apply_weight(idx, target);
        }
    }
}
