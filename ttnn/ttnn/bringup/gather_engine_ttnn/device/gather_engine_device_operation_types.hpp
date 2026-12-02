// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::bringup::gather_engine {

// deepseek_v41_flash_d_p GE.1: the gather engine's two programs.
enum class EngineKind : uint8_t {
    ENGINE = 0,  // one launch a gather-hide region (or a deadline's drain): the walk of the piece table
    SIGNAL = 1,  // one core writes the engine's control word (pacing: run / back-off / stop)
    SELECT = 2,  // IX.2: a selective history fetch (request bitmaps from a top-k, exchange, compact send, id remap)
};

// Everything structural about one engine instance (made once by the model, kept; its hash computed once).
// ENGINE consts: [N, C, L, NS, NW, B, SPIN, TW, PAYLOAD, NSLOT, home x, home y, port cores, (x, y) x port cores]
//        groups[q]: chip q's ports (peer row, peer col, link id, link index) x ports; sems: [ctl, cur, slot x NSLOT]
// SIGNAL consts: [x, y (the signalling core), engine cores, (x, y) x engine cores]; sems: [ctl]
// SELECT consts (IX.2): [N, C, L, SPIN, PAYLOAD, NS, W, RB, QR, KW, SLOTS, home x, home y, ports, (x, y) x ports,
//        (x, y) x W workers]; groups as ENGINE; sems: [requests, data, barrier, expected (home core), go (every core)]
struct EnginePlan {
    EngineKind kind = EngineKind::ENGINE;
    uint32_t rows = 0, cols = 0;
    std::vector<uint32_t> consts;
    std::vector<std::vector<uint32_t>> groups;
    std::vector<uint32_t> sems;
    uint64_t hash = 0;
};

struct GatherEngineParams {
    std::shared_ptr<const EnginePlan> plan;
    // Per-call values (never in the program key: written into the cached programs' runtime args on every call).
    // ENGINE: [mode, gen, ready mask, upto, drained slots (mask), tag, pieces, oob piece]; SIGNAL: [value]
    // SELECT: [gen, R, magic, map x 8 words, (record buffer A, record buffer B, h) x NS]
    std::vector<uint32_t> values;

    static constexpr auto attribute_names = std::forward_as_tuple("kind", "plan_hash");
    auto attribute_values() const {
        return std::make_tuple(static_cast<uint32_t>(plan->kind), static_cast<uint64_t>(plan->hash));
    }
};

struct GatherEngineInputs {
    // ENGINE / SIGNAL: [the piece table: [1, 1, pieces, TW] uint32 ROW_MAJOR DRAM interleaved]
    // SELECT: [top-k rows (remapped in place), the history buffer (out), the scratch [3 N, RB] uint8]
    std::vector<Tensor> io;
};

}  // namespace ttnn::operations::bringup::gather_engine
