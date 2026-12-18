// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul native unary epilogue (GCB4, DESIGN.md 2.74 "Native epilogue"): an activation automatmul's own pack-thread
// epilogue does not implement (ttnn.linear runs it as a ttnn.unary_chain after its matmul) is fused by tt-metal's own
// SFPU defines (unary_op_utils get_defines, id ACTIVATION, idst i_) on the math thread over the final Dst tiles:
// compute.cpp AMM_MATH_ACT. The package's key: op "UNARY", p0 = UnaryOpType | (parameter count << 16), p1 / p2 = the
// parameters' fp32 bits (Python _unary_key).

#pragma once

#include <optional>
#include <string>

#include "amm_hw.hpp"

namespace ttnn::experimental::prim::automatmul::hw {

bool is_unary_key(const std::optional<ActKey>& key);
// a UNARY key's ttnn::operations::unary::UnaryOpType (as its integer value) and parameter count (for the planner's
// epilogue price, NAT12)
uint32_t unary_op_of(const ActKey& key);
uint32_t unary_nparams_of(const ActKey& key);
// the compute kernel's defines for a UNARY key: tt-metal's SFPU_OP_INIT_ACTIVATION / SFPU_OP_FUNC_ACTIVATION (idst i_)
// and their include switches, plus AMM_MATH_ACT; odt: the output dtype (the op's input dtype after the matmul).
// Throws std::invalid_argument for an op tt-metal has no SFPU form of.
Defines unary_act_defines(const ActKey& key, Dt odt);
// NAT12: a UNARY key's ttnn UnaryOpType name ("" if the enum has none)
std::string unary_op_name(const ActKey& key);

}  // namespace ttnn::experimental::prim::automatmul::hw
