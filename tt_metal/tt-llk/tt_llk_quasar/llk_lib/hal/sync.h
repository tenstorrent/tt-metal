// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "utils/helpers.h"
#include "utils/operation.h"
#include "utils/validate.h"

namespace hal::sync
{

namespace detail
{
inline constexpr std::uint32_t MutexCount = 6u;
} // namespace detail

/**
 * @brief Zero-size handle to one of Quasar's six Tensix mutexes (`mutex<0..5>`).
 *
 * @tparam Id: Physical mutex index in `[0, 5]`.
 */
template <std::uint32_t Id>
class MutexHandle
{
    static_assert(Id < detail::MutexCount, "Quasar mutex index must be in [0, 5]");

public:
    /** @brief Encode ATGETM / ATRELM for this mutex without issuing them. */
    class Operations
    {
    public:
        /** @brief Encode ATGETM without issuing it. */
        constexpr hal::Operation acquire() const
        {
            return hal::detail::make_operation(TT_OP_ATGETM(Id));
        }

        /** @brief Encode ATRELM without issuing it. */
        constexpr hal::Operation release() const
        {
            return hal::detail::make_operation(TT_OP_ATRELM(Id));
        }
    };

    /** @brief Return an encoding view for this mutex. */
    constexpr Operations operation() const
    {
        return {};
    }

    /**
     * @brief Acquire this mutex with one immediate ATGETM.
     *
     * @note Re-entrant per thread (non-counted: one ATRELM releases it). Any preceding STALLWAIT must
     *       include STALL_SYNC, or ATGETM can slip past the wait and stall while holding the mutex.
     */
    inline __attribute__((always_inline)) void acquire() const
    {
        hal::detail::run_immediate<Operations {}.acquire()>();
    }

    /**
     * @brief Release this mutex with one immediate ATRELM.
     *
     * @note Has no effect if the issuing thread does not currently hold the mutex.
     */
    inline __attribute__((always_inline)) void release() const
    {
        hal::detail::run_immediate<Operations {}.release()>();
    }
};

/** @brief Mutex handle `mutex<0..5>`. */
template <std::uint32_t Id>
inline constexpr MutexHandle<Id> mutex {};

} // namespace hal::sync
