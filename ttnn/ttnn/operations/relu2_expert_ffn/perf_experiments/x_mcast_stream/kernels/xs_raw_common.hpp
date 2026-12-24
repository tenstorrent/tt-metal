// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Raw-NoC x protocol (variants preack / chain / dual*): semaphore ids + flags. X_DEPTH == 2.
//   SEM_ACK     on each prep sender: monotonic count of compute-core acks for its rounds (NACK per round)
//   SEM_RDY1+s  on every core: data-ready value of slot s for the NoC1 half (round t -> t / X_DEPTH + 1)
//   SEM_RDY0+s  on every core: same for the NoC0 half (DUAL only)
//   SEM_GO      on each prep sender: chain token from the previous round's sender (CHAIN only)
//   SEM_SRC_W / SEM_SRC_R  local 4 B multicast sources for the writer / reader flag
//   SEM_HALF_GO / SEM_HALF_DONE  local writer <-> reader handoff for the NoC0 half (DUAL only)
#pragma once
#include <stdint.h>
namespace xsr {
constexpr uint32_t SEM_ACK = 0;
constexpr uint32_t SEM_RDY1 = 1;
constexpr uint32_t SEM_RDY0 = 3;
constexpr uint32_t SEM_GO = 5;
constexpr uint32_t SEM_SRC_W = 6;
constexpr uint32_t SEM_SRC_R = 7;
constexpr uint32_t SEM_HALF_GO = 8;
constexpr uint32_t SEM_HALF_DONE = 9;
constexpr uint32_t SEM_HALF_SRC = 10;  // writer -> reader: L1 address of the block (reader's CB rd ptr is stale)
constexpr uint32_t N_SEMS = 11;
constexpr uint32_t PREACK = get_named_compile_time_arg_val("preack");
constexpr uint32_t CHAIN = get_named_compile_time_arg_val("chain");
constexpr uint32_t DUAL = get_named_compile_time_arg_val("dual");
constexpr uint32_t NACK = get_named_compile_time_arg_val("n_ack");
constexpr uint32_t NDEST = get_named_compile_time_arg_val("n_dest");
FORCE_INLINE volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}
}  // namespace xsr
