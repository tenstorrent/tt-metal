// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "amm_unary.hpp"

#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"

namespace ttnn::experimental::prim::automatmul::hw {

bool is_unary_key(const std::optional<ActKey>& key) { return key.has_value() && key->op == "UNARY"; }

uint32_t unary_op_of(const ActKey& key) { return key.p0 & 0xFFFFu; }
uint32_t unary_nparams_of(const ActKey& key) { return key.p0 >> 16; }

Defines unary_act_defines(const ActKey& key, Dt odt) {
    using tt::tt_metal::DataType;
    const auto op = static_cast<ttnn::operations::unary::UnaryOpType>(key.p0 & 0xFFFFu);
    const uint32_t np = key.p0 >> 16;
    if (np > 2) {
        throw std::invalid_argument("automatmul: a unary activation with more than two parameters");
    }
    std::vector<float> prm;
    for (uint32_t i = 0; i < np; ++i) {
        float x;
        const uint32_t b = i == 0 ? key.p1 : key.p2;
        std::memcpy(&x, &b, 4);
        prm.push_back(x);
    }
    const DataType dt = odt == Dt::FP32  ? DataType::FLOAT32
                        : odt == Dt::BF8 ? DataType::BFLOAT8_B
                        : odt == Dt::BF4 ? DataType::BFLOAT4_B
                                         : DataType::BFLOAT16;
    std::optional<std::span<const float>> ps;
    if (np > 0) {
        ps = std::span<const float>(prm.data(), prm.size());
    }
    std::map<std::string, std::string> m;
    try {
        m = ttnn::operations::unary::utils::get_defines<float>(op, ps, "ACTIVATION", "i_", dt);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("automatmul: activation: ") + e.what());
    }
    Defines out(m.begin(), m.end());
    out.emplace_back("AMM_MATH_ACT", "1");
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::hw
