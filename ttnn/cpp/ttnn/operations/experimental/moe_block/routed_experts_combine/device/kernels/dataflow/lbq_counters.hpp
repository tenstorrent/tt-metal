// RESEARCH (lingbot-moe): wait-cycle counters, one DeviceTimestampedData each at the end of a call
#pragma once
#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
namespace lbq {
inline __attribute__((always_inline)) uint32_t now() {
    return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
}  // namespace lbq
