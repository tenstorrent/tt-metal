// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// dnij ack-bridge CPU test stub (DS41F-0183): TT_FATAL / TT_THROW as plain exceptions, so the real
// layer_completion_queue.cpp / named_shm.cpp / inter_process_counter_channel.cpp compile without tt_stl.
#pragma once
#include <stdexcept>
#include <fmt/format.h>

#define TT_FATAL(cond, ...)                                     \
    do {                                                        \
        if (!(cond)) {                                          \
            throw std::runtime_error(fmt::format(__VA_ARGS__)); \
        }                                                       \
    } while (0)
#define TT_THROW(...) throw std::runtime_error(fmt::format(__VA_ARGS__))
