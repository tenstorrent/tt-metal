// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "amm_unary.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"

#include <enchantum/enchantum.hpp>

namespace ttnn::experimental::prim::automatmul::hw {

bool is_unary_key(const std::optional<ActKey>& key) { return key.has_value() && key->op == "UNARY"; }

uint32_t unary_op_of(const ActKey& key) { return key.p0 & 0xFFFFu; }
uint32_t unary_nparams_of(const ActKey& key) { return key.p0 >> 16; }

namespace {
using ttnn::operations::unary::UnaryOpType;
// NAT13: the ops tt-metal's unary program runs with a dedicated compute kernel (unary_op_utils
// get_compute_kernel_path: get_defines gives them no SFPU form, or one over Dst tiles 1 / 2 that their kernels fill
// first) run on the one Dst tile as a chain of tt-metal's generic SFPU ops, each op's init right before its call (as
// tt-metal's own unary chains, SFPU_OP_CHAIN_0), or HARDSWISH by one SFPU pass. LGAMMA (a five-tile kernel) has no
// one-tile form: refused here; the package runs it after the call (ttnn.unary_chain, as ttnn.linear). DESIGN.md
// "Dedicated-kernel ops".
struct SubOp {
    UnaryOpType op;
    std::vector<float> p;
};

std::string op_str(UnaryOpType op) { return std::string(enchantum::to_string(op)); }

std::vector<SubOp> dedicated_chain(UnaryOpType op, const std::vector<float>& prm) {
    auto need = [&](size_t n) {
        if (prm.size() != n) {
            throw std::invalid_argument("automatmul: activation " + op_str(op) + " takes " + std::to_string(n) +
                                        " parameter(s)");
        }
    };
    switch (op) {
        case UnaryOpType::IDENTITY: return {};
        case UnaryOpType::MAC_TSS:  // x * b + c
            need(2);
            return {{UnaryOpType::MUL_UNARY_SFPU, {prm[0]}}, {UnaryOpType::ADD_UNARY_SFPU, {prm[1]}}};
        case UnaryOpType::WHERE_TSS:  // x != 0 ? t : f = (x != 0) * (t - f) + f (t - f rounded to fp32 once)
            need(2);
            return {{UnaryOpType::UNARY_NE, {0.0f}},
                    {UnaryOpType::MUL_UNARY_SFPU, {prm[0] - prm[1]}},
                    {UnaryOpType::ADD_UNARY_SFPU, {prm[1]}}};
        case UnaryOpType::LOGSIGMOID:  // -softplus(-x) (beta 1, threshold 20: tt-metal's softplus defaults)
            need(0);
            return {{UnaryOpType::NEG, {}}, {UnaryOpType::SOFTPLUS, {1.0f, 20.0f}}, {UnaryOpType::NEG, {}}};
        case UnaryOpType::LOGIT: {  // [clamp to [min(eps, 1 - eps), max(..)] if eps >= 0, as tt-metal] -log(1 / x - 1)
            if (prm.size() > 1) {
                need(1);
            }
            std::vector<SubOp> c;
            if (!prm.empty() && prm[0] >= 0.0f) {
                c.push_back({UnaryOpType::CLAMP_TSS, {std::min(prm[0], 1.0f - prm[0]), std::max(prm[0], 1.0f - prm[0])}});
            }
            c.push_back({UnaryOpType::RECIP, {}});
            c.push_back({UnaryOpType::ADD_UNARY_SFPU, {-1.0f}});
            c.push_back({UnaryOpType::LOG, {}});
            c.push_back({UnaryOpType::NEG, {}});
            return c;
        }
        default:
            throw std::invalid_argument("automatmul: activation " + op_str(op) +
                                        " has no one-tile SFPU form (tt-metal runs it with its own kernel)");
    }
}

std::map<std::string, std::string> tt_defines(UnaryOpType op, const std::vector<float>& prm, tt::tt_metal::DataType dt) {
    std::optional<std::span<const float>> ps;
    if (!prm.empty()) {
        ps = std::span<const float>(prm.data(), prm.size());
    }
    try {
        return ttnn::operations::unary::utils::get_defines<float>(op, ps, "ACTIVATION", "i_", dt);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("automatmul: activation: ") + e.what());
    }
}

// HARDSWISH's one SFPU pass (8 rows of Dst tile i_ per face): x * clamp(x / 6 + 0.5, 0, 1), the clamp as tt-metal's
// hardsigmoid (ckernel_sfpu_activations.h: _relu_max_body_ against 1.0 after its init's Prgm0 = 1 / 6, Prgm1 = 0.5);
// tt-metal's hardswish_kernel multiplies x by hardsigmoid(x) (fp32: SFPU mul_binary; bf16: the FPU)
constexpr const char* HARDSWISH_FUNC =
    "MATH((_llk_math_eltwise_unary_sfpu_params_([]() { for (int d_ = 0; d_ < 8; d_++) { sfpi::vFloat x_ = "
    "sfpi::dst_reg[0]; sfpi::vFloat h_ = (x_ * sfpi::vConstFloatPrgm0) + sfpi::vConstFloatPrgm1; sfpi::dst_reg[0] = "
    "x_ * ckernel::sfpu::_relu_max_body_(h_, 1.0f); sfpi::dst_reg++; } }, i_, VectorMode::RC)));";

Defines dedicated_defines(UnaryOpType op, const std::vector<float>& prm, tt::tt_metal::DataType dt) {
    std::map<std::string, std::string> m;
    std::string init, func;
    if (op == UnaryOpType::HARDSWISH) {
        if (!prm.empty()) {
            throw std::invalid_argument("automatmul: activation HARDSWISH takes no parameters");
        }
        m = tt_defines(UnaryOpType::HARDSIGMOID, {}, dt);  // (its include switch and its init)
        init = m["SFPU_OP_INIT_ACTIVATION"];
        func = HARDSWISH_FUNC;
    } else {
        // (the chain runs on the fp32 value in Dst whatever the output dtype: its scalars as fp32, so LOGIT's clamp
        // to 1 - eps is not rounded to a bf16 1.0, whose logit is inf; QB2 293039)
        for (const auto& s : dedicated_chain(op, prm)) {
            auto d = tt_defines(s.op, s.p, tt::tt_metal::DataType::FLOAT32);
            func += d["SFPU_OP_INIT_ACTIVATION"] + " " + d["SFPU_OP_FUNC_ACTIVATION"] + " ";
            d.erase("SFPU_OP_INIT_ACTIVATION");
            d.erase("SFPU_OP_FUNC_ACTIVATION");
            m.insert(d.begin(), d.end());
        }
    }
    m["SFPU_OP_INIT_ACTIVATION"] = init;
    m["SFPU_OP_FUNC_ACTIVATION"] = func;
    Defines out(m.begin(), m.end());
    out.emplace_back("AMM_MATH_ACT", "1");
    return out;
}
}  // namespace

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
    if (ttnn::operations::unary::utils::uses_dedicated_compute_kernel(op, dt)) {  // NAT13 (dedicated_defines)
        return dedicated_defines(op, prm, dt);
    }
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
    // NAT13 (QB2 293302: 'rdiv_tile' was not declared): get_macro_definition gives RDIV no include switch (the default
    // SFPU_OP_COMPUTE_KERNEL_API_INCLUDE); tt-metal's unary kernels include rdiv.h unconditionally, ours through its switch,
    // after the binop-with-scalar header, which brings the Converter that ckernel_sfpu_rdiv.h uses (QB2 293390)
    if (op == ttnn::operations::unary::UnaryOpType::RDIV) {
        m["SFPU_OP_RDIV_INCLUDE"] = "1";
        m["SFPU_OP_BINOP_WITH_SCALAR_INCLUDE"] = "1";
    }
    Defines out(m.begin(), m.end());
    out.emplace_back("AMM_MATH_ACT", "1");
    return out;
}

std::string unary_op_name(const ActKey& key) {
    return std::string(enchantum::to_string(static_cast<ttnn::operations::unary::UnaryOpType>(key.p0 & 0xFFFFu)));
}

namespace {
// NAT12: hw::act_defines' UNARY builder: the price check (hw::unary_cycles throws for an op without a measured price,
// before any program is built; the table's op name must be this ttnn's), then tt-metal's defines
Defines priced_unary_defines(const ActKey& key, Dt odt) {
    const auto c = unary_cycles(key);
    const std::string name = unary_op_name(key);
    if (*c.name && name != c.name) {  // (an empty name: the UNARY_BOUND hook's bound price)
        throw std::invalid_argument("automatmul: UnaryOpType " + std::to_string(key.p0 & 0xFFFFu) + " is " + name +
                                    " in this ttnn but " + c.name + " in hw::unary_table: re-measure the table");
    }
    return unary_act_defines(key, odt);
}
[[maybe_unused]] const bool nat12_unary_defines_registered = (unary_defines_fn() = &priced_unary_defines, true);
}  // namespace

}  // namespace ttnn::experimental::prim::automatmul::hw
