// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Stream registers: what the value the router reads from each means, by the register's role (the manifest's `role`),
// against the facts about the channel the role names. Values only: what a count implies about flow waits for what the
// router doesn't publish yet.

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>

#include <hostdevcommon/fabric_common.h>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// How a VC credits a packet back across the link, which says when each end lets go of it: the ERISC's
// ENABLE_FIRST_LEVEL_ACK_VC<v>, recorded by the manifest as the first_level_ack field of the router's sender channels
// on that VC.
enum class CreditMode : uint8_t {
    // The receiver takes the packet off its packets-sent count at retire, once it has issued the packet's forward or
    // local write. The sender frees the packet's slot at its completion, which the receiver sends later.
    COMPLETION,
    // The receiver acks the packet as it arrives, and takes it off its packets-sent count then. The sender frees the
    // packet's slot when the ack reaches it.
    FIRST_LEVEL_ACK,
};

// What a stream register's value is read against, beyond the register itself: the manifest's facts about the channel
// its role names.
struct StreamRegisterFacts {
    // The slots of the channel a count is about: a sender channel's own (sender_free_slots), a receiver channel's
    // (receiver_pkts_sent), or the sibling's sender channel an edge lands on (downstream_free_slots). Null for a
    // scratch register, and where the manifest doesn't give it: an edge landing on the tensix mux, or a channel with
    // no slots.
    std::optional<uint32_t> depth;
    // A receiver's packets-sent count: the credit mode of the receiver's VC on the ERISC that names it, from its
    // router's sender channels on that VC. Null for every other role, and when the router has no sender channel on
    // that VC to say.
    std::optional<CreditMode> credit_mode;
};

// The credit mode a channel's first_level_ack field says.
CreditMode describe_credit_mode(bool first_level_ack);

// The facts the stream register at `path` (for_each_router_region's path, below `router`'s node) is read against,
// from the channel or edge its path names: a channel's depth and, for a receiver's, its ERISC's credit mode; or
// for an edge, the depth of the sibling's sender channel it lands on, found in `facts`. Empty for a register of the
// router's own fields.
StreamRegisterFacts describe_stream_register_facts(
    const manifest::ManifestFacts& facts, const manifest::Router& router, std::string_view path);

// -- Counts (every StreamRole).

// A count as the router reads it, sign-extended from stream_count_mask's width: a count taken below zero wraps
// within the hardware's count and reads as a large number under the mask.
int32_t sign_extend_stream_count(uint32_t count);

// Whether `count` can be the count of a channel of `depth` slots: at most depth. True when the depth isn't known.
bool is_stream_count_in_range(uint32_t count, std::optional<uint32_t> depth);

// The channel's slots the count doesn't hold, depth - count: a sender channel's packets not sent yet, or an edge's
// slots in the sibling not credited back yet. Null when the depth isn't known or the count is out of range.
std::optional<uint32_t> find_slots_not_counted(uint32_t count, std::optional<uint32_t> depth);

// Role-specific detail of a stream count register.
struct SenderFreeSlotsDetail {
    std::optional<uint32_t> unsent;
};

struct DownstreamFreeSlotsDetail {
    std::optional<uint32_t> uncredited;
};

struct ReceiverPktsSentDetail {
    std::optional<CreditMode> credit_mode;
};

struct PlainStreamCountDetail {};

using StreamCountDetail =
    std::variant<SenderFreeSlotsDetail, DownstreamFreeSlotsDetail, ReceiverPktsSentDetail, PlainStreamCountDetail>;

struct StreamCount {
    std::optional<uint32_t> raw;
    uint32_t count = 0;
    // Sign-extended count when count > depth; null when in range.
    std::optional<int32_t> signed_count;
    std::optional<uint32_t> depth;
    StreamCountDetail detail;
};

// -- The ERISC sync (MULTI_RISC_TEARDOWN_SYNC).

// What the ERISC sync's value says. Both are null for a value the router never writes.
struct EriscSyncState {
    std::optional<EriscSyncPhase> phase;
    std::optional<EriscSyncStep> step;
};

// The step and phase the ERISC sync's value says, as the router writes it (sync_erisc, make_erisc_sync_value).
EriscSyncState read_erisc_sync(uint32_t value);

struct EriscSync {
    std::optional<uint32_t> raw;
    uint32_t value = 0;
    std::optional<EriscSyncPhase> phase;
    std::optional<EriscSyncStep> step;
};

// -- Shown.

StreamCount decode_stream_count(
    std::optional<uint32_t> raw, uint32_t count, StreamRole role, const StreamRegisterFacts& register_facts);

EriscSync decode_erisc_sync(std::optional<uint32_t> raw, uint32_t value);

}  // namespace tt::tt_fabric::decode
