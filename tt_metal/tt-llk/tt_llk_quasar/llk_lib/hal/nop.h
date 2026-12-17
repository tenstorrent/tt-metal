// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "unpack/types.h"
#include "utils/helpers.h"
#include "utils/operation.h"

namespace hal::nop
{

namespace detail
{
constexpr bool is_valid(const hal::unpack::Engine engine)
{
    return engine == hal::unpack::Engine::Unpacker0 || engine == hal::unpack::Engine::Unpacker1;
}
} // namespace detail

// A NOP is only meaningful relative to the queue it occupies; one function per pipeline.

namespace operation
{
/** @brief Encode a one-cycle frontend issue bubble (NOP). */
constexpr hal::Operation thread()
{
    return hal::detail::make_operation(TT_OP_NOP);
}

/** @brief Encode a ThCon/TDMA queue bubble (DMANOP). */
constexpr hal::Operation scalar()
{
    return hal::detail::make_operation(TT_OP_DMANOP);
}

/** @brief Encode a pure SFPU issue bubble (SFPNOP with all bank-done flags cleared). */
constexpr hal::Operation vector()
{
    return hal::detail::make_operation(static_cast<std::uint32_t>(TT_OP_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/)));
}

/**
 * @brief Encode a pure-delay unpacker bubble (UNPACR_NOP, delay flavor).
 *
 * @tparam Engine: Unpacker whose queue the bubble occupies.
 * @note Quasar UNPACR_NOP supports only Unpacker0 and Unpacker1.
 */
template <hal::unpack::Engine Engine>
constexpr hal::Operation unpacker()
{
    static_assert(detail::is_valid(Engine), "UNPACR_NOP engine must be Unpacker0 or Unpacker1");
    return hal::detail::make_operation(TT_OP_UNPACR_NOP(
        hal::to_underlying(Engine),
        0 /*Set_Dvalid*/,
        0 /*Stall_Cntrl*/,
        0 /*Bank_Clr_Ctrl*/,
        0 /*Src_ClrVal_Ctrl*/,
        hal::to_underlying(hal::unpack::detail::NopMode::Delay)));
}
} // namespace operation

/** @brief Consume one frontend issue slot and cycle (NOP). */
inline __attribute__((always_inline)) void thread()
{
    hal::detail::run_immediate<operation::thread()>();
}

/** @brief Consume one TDMA instruction slot and cycle (DMANOP). */
inline __attribute__((always_inline)) void scalar()
{
    hal::detail::run_immediate<operation::scalar()>();
}

/** @brief Consume one SFPU issue slot and cycle (SFPNOP with all bank-done flags cleared). */
inline __attribute__((always_inline)) void vector()
{
    hal::detail::run_immediate<operation::vector()>();
}

/** @brief Consume one unpacker instruction slot and cycle (UNPACR_NOP, delay flavor). */
template <hal::unpack::Engine Engine>
inline __attribute__((always_inline)) void unpacker()
{
    hal::detail::run_immediate<operation::unpacker<Engine>()>();
}

} // namespace hal::nop
