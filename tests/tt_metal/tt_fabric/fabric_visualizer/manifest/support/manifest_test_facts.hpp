// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Hand-built manifest facts for the device-free tests, and helpers to change them.
//
// make_facts is the base a test changes to test one behavior: a validator, a function given some input. Keep it small
// and valid (ManifestValidators.MinimalFactsAreValid). A test adds what it needs, through the helpers below where a
// change must touch several parts to stay consistent, rather than the base holding every case up front.

#pragma once

#include <cstdint>
#include <string_view>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::manifest {

// A uint32_t at `address`.
L1At<uint32_t> word_at(uint32_t address);

// A channel's ring buffer of `num_slots` slots, each starting with the run's packet header.
content::L1 ring_buffer_at(uint32_t address, uint32_t num_slots);

// A uint32_t stream register with `role`, as the stream assignment gives a channel's or edge's.
content::StreamReg stream_reg_at(uint32_t stream_id, uint32_t address, StreamRegisterRole role);

// One mesh, M0, of two chips. C0 is this rank's, with one router, E0, whose link reaches W0 on C1, another rank's chip.
ManifestFacts make_facts();

// make_facts with the cases no mock cluster reaches, so the round trip and the validators see them:
// - the run: a sub-context; both routing words; an inter-mesh VC.
// - the arch: Blackhole, with its firmware mailbox and base firmware words.
// - M0: wraps on both axes; VC1 uses L1 counter credits. C0 is an intermesh boundary.
// - E0: two ERISCs, the second with its own fields and opt level; VC1, serviced only by the second ERISC; Z0 as the
//   producer of its VC0 sender channel; a VC0 edge that ends at Z0's tensix mux; an acked credit, ring buffers, fields
//   of every kind on channels and on the edge, live downstreams with an empty VC, a multi-sampled stream register, and
//   leftover L1, which nothing writes.
// - Z0: an intermesh link to M1, in mux mode, with a trimmed receiver, an edge to E0, no live downstreams and no
//   leftover L1.
// - M1: another host's mesh, with express routing.
ManifestFacts make_facts_with_every_part();

// ============ Finding parts ============
// Each fails the test, by throwing, when the facts don't have the part.

// The chip `path` names, such as "M0/C0".
Chip& get_chip(ManifestFacts& facts, std::string_view path);
// The local part of the chip `path` names, which must be local.
LocalChip& get_local_chip(ManifestFacts& facts, std::string_view path);
// The router `path` names, such as "M0/C0/E0".
Router& get_router(ManifestFacts& facts, std::string_view path);
Router& get_router(ManifestFacts& facts, const RouterRef& router);
// ============ Changing parts that must agree ============

// Adds `erisc` to `router`, and an entry for it to every per-ERISC list: no fields and a null forwards_on. Sets the
// shape's num_active_eriscs. Returns the new ERISC's id.
uint32_t add_erisc(Router& router, const Erisc& erisc);

// Adds a downstream edge numbered `edge` to the router `from`, on `to`'s VC, landing on the sender channel `to`, with
// no fields on each of `from`'s ERISCs, and sets the producer it implies with set_producer_from_edge, as
// describe_local_chip does: unless the edge ends at the target's tensix mux, `from` becomes that channel's producer,
// and the channel must have none. Returns the edge, which stays valid until the router gets another edge on that VC.
DownstreamEdge& add_sibling_edge(
    ManifestFacts& facts,
    const RouterRef& from,
    const SenderChannelRef& to,
    uint32_t edge,
    bool through_tensix_mux = false);

// Router E0 on M0's C0, in a written manifest.
const nlohmann::ordered_json& router_e0(const nlohmann::ordered_json& manifest);
nlohmann::ordered_json& router_e0(nlohmann::ordered_json& manifest);

// Reading `manifest` fails, with a message holding `expected`.
void expect_parse_fails_with(const nlohmann::ordered_json& manifest, std::string_view expected);

}  // namespace tt::tt_fabric::manifest
