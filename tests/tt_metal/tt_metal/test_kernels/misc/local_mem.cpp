// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A kernel's start-up code sets up the kernel's static data before every run. This kernel checks
// that all of its data has its initial value, then spoils its variables, so that a second run finds
// the initial values only if the start-up code has put them there again. The test also runs two
// builds of the kernel in turn (LOCAL_MEM_VARIANT 0 and 1), which differ in every initial value and
// constant, so that what one leaves in memory cannot pass for the data of the other. A failed check
// hangs the kernel (with the watcher on, it reports the line).

#include <cstdint>

#include "api/debug/assert.h"

#if !defined(COMPILE_FOR_BRISC) && !defined(COMPILE_FOR_NCRISC) && !defined(COMPILE_FOR_ERISC) && \
    !defined(COMPILE_FOR_IDLE_ERISC) && !defined(COMPILE_FOR_AERISC) && !defined(COMPILE_FOR_DM)
#include "api/compute/common.h"
#endif

#define CHECK(condition)    \
    do {                    \
        if (!(condition)) { \
            ASSERT(0);      \
            while (1) {     \
            }               \
        }                   \
    } while (0)

#if !defined(LOCAL_MEM_VARIANT)
#define LOCAL_MEM_VARIANT 0
#endif
constexpr uint32_t VARIANT = LOCAL_MEM_VARIANT;
constexpr uint32_t SPOILED = 0xdeadbeef;

// Small objects.
constexpr uint64_t EIGHT_BYTE_VALUE = 0xABCD0123ABCD0123 + VARIANT;
constexpr uint32_t NONZERO_VALUE = 0xAABB0000 + VARIANT * 0x100;
volatile uint64_t global_eight_byte_val = EIGHT_BYTE_VALUE;
volatile uint32_t nonzero[4] = {
    NONZERO_VALUE,
    NONZERO_VALUE + 1,
    NONZERO_VALUE + 2,
    NONZERO_VALUE + 3,
};
volatile uint32_t zero[4] = {0, 0, 0, 0};

// Objects of a size that start-up code handles with a loop rather than word by word. They are no
// larger than that needs, as a compute kernel has well under a kilobyte for its data.
constexpr uint32_t LARGE_WORDS = 12;
#define LARGE_VALUE(index) (0xC0DE0000 + VARIANT * 0x10000 + (index) * 0x0101)
#define LARGE_VALUES_4(index) LARGE_VALUE(index), LARGE_VALUE(index + 1), LARGE_VALUE(index + 2), LARGE_VALUE(index + 3)
#define LARGE_VALUES {LARGE_VALUES_4(0), LARGE_VALUES_4(4), LARGE_VALUES_4(8)}
volatile uint32_t large_nonzero[LARGE_WORDS] = LARGE_VALUES;
volatile uint32_t large_zero[LARGE_WORDS];

// Initial values that are addresses.
volatile uint32_t* volatile address_in_nonzero = &large_nonzero[5 + VARIANT];
volatile uint32_t* volatile address_in_zero = &large_zero[7 - VARIANT];

#if defined(ARCH_QUASAR)
// Each thread of the kernel has its own.
thread_local volatile uint32_t thread_nonzero = NONZERO_VALUE + 4;
thread_local volatile uint32_t thread_zero;
thread_local volatile uint32_t thread_large_nonzero[LARGE_WORDS] = LARGE_VALUES;
thread_local volatile uint32_t thread_large_zero[LARGE_WORDS];
#endif

// Data that is not a variable of the program, but which the program has in memory all the same:
// the initial value of a local array, a string, floating-point constants, and whatever tables the
// compiler's library routines for floating point bring along. The program cannot spoil these.
constexpr uint32_t TABLE_INDEX = 48;
constexpr float DIVISOR = VARIANT ? 36.0f : 72.0f;
volatile uint32_t table_index = TABLE_INDEX;
volatile float divisor = DIVISOR;
[[gnu::noinline]] uint32_t value_from_constants() {
    const uint32_t index = table_index;
    uint32_t steps[16] = {
        0x38 + VARIANT, 0xd0, 0x80, 0x80, 0x80, 0x38 + 2 * VARIANT, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 + 4 * VARIANT};
    steps[index & 1] += index;
    const uint32_t from_array = steps[0] + steps[5] + steps[15];

    const char* volatile text = VARIANT ? "memory, local" : "local memory";
    const uint32_t from_string = static_cast<uint32_t>(text[index & 7]);

    const float quotient = (96.0f + static_cast<float>(index)) / divisor;
    const uint32_t from_float = static_cast<uint32_t>(quotient * (VARIANT ? 48.0f : 192.0f));

    return from_array + from_string + from_float;
}
constexpr uint32_t VALUE_FROM_CONSTANTS = (0x38 + VARIANT + TABLE_INDEX) + (0x38 + 2 * VARIANT) +
                                          (16 + 4 * VARIANT)               // from the array
                                          + (VARIANT ? 'm' : 'l')          // from the string
                                          + (VARIANT ? 4 * 48 : 2 * 192);  // from the constants

void kernel_main() {
    CHECK(
        nonzero[0] == NONZERO_VALUE && nonzero[1] == NONZERO_VALUE + 1 && nonzero[2] == NONZERO_VALUE + 2 &&
        nonzero[3] == NONZERO_VALUE + 3);
    CHECK(zero[0] == 0 && zero[1] == 0 && zero[2] == 0 && zero[3] == 0);
    CHECK(global_eight_byte_val == EIGHT_BYTE_VALUE);

    for (uint32_t index = 0; index < LARGE_WORDS; index++) {
        CHECK(large_nonzero[index] == LARGE_VALUE(index));
        CHECK(large_zero[index] == 0);
    }
    CHECK(address_in_nonzero == &large_nonzero[5 + VARIANT] && *address_in_nonzero == LARGE_VALUE(5 + VARIANT));
    CHECK(address_in_zero == &large_zero[7 - VARIANT]);

#if defined(ARCH_QUASAR)
    CHECK(thread_nonzero == NONZERO_VALUE + 4 && thread_zero == 0);
    for (uint32_t index = 0; index < LARGE_WORDS; index++) {
        CHECK(thread_large_nonzero[index] == LARGE_VALUE(index));
        CHECK(thread_large_zero[index] == 0);
    }
#endif

    CHECK(table_index == TABLE_INDEX && divisor == DIVISOR);
    CHECK(value_from_constants() == VALUE_FROM_CONSTANTS);

    // Ensure back to back runs get fresh data
    for (uint32_t index = 0; index < 4; index++) {
        nonzero[index] = SPOILED;
        zero[index] = SPOILED;
    }
    global_eight_byte_val = SPOILED;
    for (uint32_t index = 0; index < LARGE_WORDS; index++) {
        large_nonzero[index] = SPOILED;
        large_zero[index] = SPOILED;
    }
    address_in_nonzero = nullptr;
    address_in_zero = nullptr;
#if defined(ARCH_QUASAR)
    thread_nonzero = SPOILED;
    thread_zero = SPOILED;
    for (uint32_t index = 0; index < LARGE_WORDS; index++) {
        thread_large_nonzero[index] = SPOILED;
        thread_large_zero[index] = SPOILED;
    }
#endif
    table_index = SPOILED;
    divisor = 1.0f;
}
