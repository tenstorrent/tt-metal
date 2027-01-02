// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "core_config.h"
#ifndef ARCH_QUASAR
#include "ckernel_globals.h"
#endif
#include "internal/tensix_functions.h"
#include "internal/risc_attribs.h"
#include "internal/crt1.h"
#include "dev_mem_map.h"
#include "hostdevcommon/kernel_structs.h"
#include "hostdev/rta_constants.h"
#include "hostdev/dev_msgs.h"
#include "noc/noc_parameters.h"
#include "api/debug/dprint.h"
#include "api/debug/waypoint.h"
#include "risc_common.h"
#if !defined(COMPILE_FOR_TRISC)
#if defined(KERNEL_BUILD)
#include "api/dataflow/dataflow_api.h"
#else
#include "internal/dataflow/dataflow_api_common.h"
#endif
#endif

constexpr size_t round_up_to_mult_of_4(size_t value) { return ((value + 3) / 4) * 4; }

// Whether TRISC0 parks on its PC buffer once idle (tt-1xx brisc.cc and trisc.cc). Blackhole only: there a parked
// TRISC's clock gater stops its clock; on Wormhole parking saves nothing and the wake costs launch latency.
#if defined(ARCH_BLACKHOLE)
constexpr bool TRISC0_PARKS_WHEN_IDLE = true;
#else
constexpr bool TRISC0_PARKS_WHEN_IDLE = false;
#endif

// Use uint32_t entries when uint16_t array sizes would be unaligned (not a multiple of 4 bytes),
// which would cause l1_to_local_mem_copy to read from misaligned L1 addresses.
// With NUM_NOCS=1 for Quasar, odd bank counts produce non-4-byte-aligned table sizes.
#if defined(ARCH_QUASAR) && (NUM_DRAM_BANKS % 2 != 0 || NUM_L1_BANKS % 2 != 0)
typedef uint32_t bank_noc_xy_t;
#else
typedef uint16_t bank_noc_xy_t;
#endif

extern bank_noc_xy_t dram_bank_to_noc_xy[NUM_NOCS][NUM_DRAM_BANKS];
extern int32_t bank_to_dram_offset[NUM_DRAM_BANKS];
extern bank_noc_xy_t l1_bank_to_noc_xy[NUM_NOCS][NUM_L1_BANKS];
extern int32_t bank_to_l1_offset[NUM_L1_BANKS];

// Per DRAM bank, the core that holds the bank's Tensor prefetcher op signal counters: on Blackhole the bank's
// free DRAM subchannel, whose NIUs are in stream mode on both NoCs, so a plain local address reaches its L1 from
// either; on Quasar the dispatch engine that runs the prefetcher for every bank. Packed the way
// dram_bank_to_noc_xy packs a coordinate, which is the same on both NoCs. The host fills it per device at init
// (all zero on a device that runs no prefetcher) right after the bank tables above, and only Tensix
// data-movement firmware loads it. uint32_t entries keep the table 4-byte sized for any bank count. Only
// Blackhole and Quasar firmware define it: no other arch runs the Tensor prefetcher, and on Wormhole the table
// would come out of the local memory that BRISC/NCRISC kernels share with the firmware's globals for their stack.
// See api/dataflow/tensor_prefetcher_signal.h.
extern uint32_t tensor_prefetcher_signal_noc_xy[NUM_DRAM_BANKS];

// These arrays are used to store the worker logical to virtual coordinate mapping. Only
// defined in cores that need this information for NOC transactions (e.g. DM cores).
// Round up to nearest multiple of 4 to ensure uint32_t alignment for L1 to local copies
extern uint8_t worker_logical_col_to_virtual_col[round_up_to_mult_of_4(noc_size_x)];
extern uint8_t worker_logical_row_to_virtual_row[round_up_to_mult_of_4(noc_size_y)];

inline void noc_bank_table_init(uint64_t mem_bank_to_noc_addr) {
    constexpr int32_t dram_to_noc_size_bytes = sizeof(dram_bank_to_noc_xy);
    constexpr int32_t l1_to_noc_size_bytes = sizeof(l1_bank_to_noc_xy);
    static_assert(
        dram_to_noc_size_bytes % 4 == 0, "dram_bank_to_noc_xy size must be 4-byte aligned for l1_to_local_mem_copy");
    static_assert(
        l1_to_noc_size_bytes % 4 == 0, "l1_bank_to_noc_xy size must be 4-byte aligned for l1_to_local_mem_copy");
    l1_to_local_mem_copy(
        (uint*)dram_bank_to_noc_xy,
        (uint tt_l1_ptr*)mem_bank_to_noc_addr,
        l1_word_count_from_bytes(dram_to_noc_size_bytes));
    l1_to_local_mem_copy(
        (uint*)l1_bank_to_noc_xy,
        (uint tt_l1_ptr*)(mem_bank_to_noc_addr + dram_to_noc_size_bytes),
        l1_word_count_from_bytes(l1_to_noc_size_bytes));

    constexpr int32_t dram_offsets_size_bytes = sizeof(bank_to_dram_offset);
    static_assert(
        dram_offsets_size_bytes % 4 == 0, "bank_to_dram_offset size must be 4-byte aligned for l1_to_local_mem_copy");
    l1_to_local_mem_copy(
        (uint*)bank_to_dram_offset,
        (uint tt_l1_ptr*)(mem_bank_to_noc_addr + dram_to_noc_size_bytes + l1_to_noc_size_bytes),
        l1_word_count_from_bytes(dram_offsets_size_bytes));
    constexpr int32_t l1_offsets_size_bytes = sizeof(bank_to_l1_offset);
    static_assert(
        l1_offsets_size_bytes % 4 == 0, "bank_to_l1_offset size must be 4-byte aligned for l1_to_local_mem_copy");
    l1_to_local_mem_copy(
        (uint*)bank_to_l1_offset,
        (uint tt_l1_ptr*)(mem_bank_to_noc_addr + dram_to_noc_size_bytes + l1_to_noc_size_bytes +
                          dram_offsets_size_bytes),
        l1_word_count_from_bytes(l1_offsets_size_bytes));
}

#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)
// Load tensor_prefetcher_signal_noc_xy, which the host writes right after the four tables
// noc_bank_table_init loads from the same scratch.
inline void tensor_prefetcher_signal_table_init(uint64_t mem_bank_to_noc_addr) {
    constexpr int32_t bank_tables_size_bytes = sizeof(dram_bank_to_noc_xy) + sizeof(l1_bank_to_noc_xy) +
                                               sizeof(bank_to_dram_offset) + sizeof(bank_to_l1_offset);
    l1_to_local_mem_copy(
        (uint*)tensor_prefetcher_signal_noc_xy,
        (uint tt_l1_ptr*)(mem_bank_to_noc_addr + bank_tables_size_bytes),
        l1_word_count_from_bytes(sizeof(tensor_prefetcher_signal_noc_xy)));
}
#endif

inline void noc_worker_logical_to_virtual_map_init(uint64_t worker_logical_to_virtual_map_addr) {
    constexpr int32_t worker_logical_col_to_virtual_col_size_bytes = sizeof(worker_logical_col_to_virtual_col);
    static_assert(
        worker_logical_col_to_virtual_col_size_bytes % 4 == 0,
        "worker_logical_col_to_virtual_col size must be 4-byte aligned for l1_to_local_mem_copy");
    l1_to_local_mem_copy(
        (uint*)worker_logical_col_to_virtual_col,
        (uint tt_l1_ptr*)(worker_logical_to_virtual_map_addr),
        l1_word_count_from_bytes(worker_logical_col_to_virtual_col_size_bytes));

    constexpr int32_t worker_logical_row_to_virtual_row_size_bytes = sizeof(worker_logical_row_to_virtual_row);
    static_assert(
        worker_logical_row_to_virtual_row_size_bytes % 4 == 0,
        "worker_logical_row_to_virtual_row size must be 4-byte aligned for l1_to_local_mem_copy");
    l1_to_local_mem_copy(
        (uint*)worker_logical_row_to_virtual_row,
        (uint tt_l1_ptr*)(worker_logical_to_virtual_map_addr + worker_logical_col_to_virtual_col_size_bytes),
        l1_word_count_from_bytes(worker_logical_row_to_virtual_row_size_bytes));
}

FORCE_INLINE
uint32_t firmware_config_init(
    tt_l1_ptr mailboxes_t* const mailboxes, uint32_t core_type_index, uint32_t processor_index) {
#ifdef ARCH_QUASAR
    extern thread_local uint32_t tt_l1_ptr* rta_l1_base;
    extern thread_local uint32_t tt_l1_ptr* crta_l1_base;
    extern thread_local uint32_t tt_l1_ptr* sem_l1_base[ProgrammableCoreType::COUNT];
#else
    extern uint32_t tt_l1_ptr* rta_l1_base;
    extern uint32_t tt_l1_ptr* crta_l1_base;
    extern uint32_t tt_l1_ptr* sem_l1_base[ProgrammableCoreType::COUNT];
#endif

    // TODO: check the asm for this loop to be sure loads are scheduled ok
    uintptr_t kernel_config_base[ProgrammableCoreType::COUNT];
    launch_msg_t* launch_msg_address = &(mailboxes->launch[mailboxes->launch_msg_rd_ptr]);
#pragma GCC unroll ProgrammableCoreType::COUNT
    for (uint32_t index = 0; index < ProgrammableCoreType::COUNT; index++) {
        kernel_config_base[index] = launch_msg_address->kernel_config.kernel_config_base[index];
        sem_l1_base[index] =
            (uint32_t tt_l1_ptr*)(kernel_config_base[index] + launch_msg_address->kernel_config.sem_offset[index]);
    }
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // TODO: Remove MEM_L1_UNCACHED_BASE here and invalidate cache lines when cache invalidating
    // functionality is ready for Quasar
    // Note that the uncached address range is only valid for Quasar DM cores.
    rta_l1_base = (uint32_t tt_l1_ptr*)(kernel_config_base[core_type_index] +
                                        launch_msg_address->kernel_config.rta_offset[processor_index].rta_offset +
                                        MEM_L1_UNCACHED_BASE);
    crta_l1_base = (uint32_t tt_l1_ptr*)(kernel_config_base[core_type_index] +
                                         launch_msg_address->kernel_config.rta_offset[processor_index].crta_offset +
                                         MEM_L1_UNCACHED_BASE);
#else
    rta_l1_base = (uint32_t tt_l1_ptr*)(kernel_config_base[core_type_index] +
                                        launch_msg_address->kernel_config.rta_offset[processor_index].rta_offset);
    crta_l1_base = (uint32_t tt_l1_ptr*)(kernel_config_base[core_type_index] +
                                         launch_msg_address->kernel_config.rta_offset[processor_index].crta_offset);
#endif

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
#ifdef ARCH_QUASAR
    extern thread_local uint32_t rta_count;
    extern thread_local uint32_t crta_count;
#else
    extern uint32_t rta_count;
    extern uint32_t crta_count;
#endif
    // Initialize RTA count from L1 memory
    // Set to 0 if: 1. offset is sentinel (no args set)
    //              2. memory contains known garbage pattern 0xBEEF#### (uninitialized slot)
    if (launch_msg_address->kernel_config.rta_offset[processor_index].rta_offset == RTA_CRTA_NO_ARGS_SENTINEL ||
        ((rta_l1_base[0] & 0xFFFF0000) == WATCHER_RTA_UNSET_PATTERN)) {
        rta_count = 0;
    } else {
        rta_count = rta_l1_base[0];
        rta_l1_base += 1;  // Skip count word
    }

    // Initialize CRTA count from L1 memory
    // Set to 0 if: 1. offset is sentinel (no common args set)
    //              2. memory contains known garbage pattern 0xBEEF#### (unicast mode, kernel has no CRTAs)
    if (launch_msg_address->kernel_config.rta_offset[processor_index].crta_offset == RTA_CRTA_NO_ARGS_SENTINEL ||
        ((crta_l1_base[0] & 0xFFFF0000) == WATCHER_RTA_UNSET_PATTERN)) {
        crta_count = 0;
    } else {
        crta_count = crta_l1_base[0];
        crta_l1_base += 1;  // Skip count word
    }
#endif

    return kernel_config_base[core_type_index];
}

// The go message for this core's current launch message slot, in its sub-device's go ring.
FORCE_INLINE volatile tt_l1_ptr go_msg_t* current_go_message(tt_l1_ptr mailboxes_t* const mailboxes) {
    return &mailboxes->go_messages[mailboxes->go_message_index].slot[mailboxes->launch_msg_rd_ptr % GO_RING_DEPTH];
}

// Marks every go message done, so a slot only holds a go once the dispatcher writes one there. Row 0 slot 0, which the
// host polls for the end of firmware init, is written last.
FORCE_INLINE void clear_go_messages(volatile tt_l1_ptr go_ring_t* go_messages) {
    for (int32_t row = go_message_num_entries - 1; row >= 0; row--) {
        for (int32_t slot = GO_RING_DEPTH - 1; slot >= 0; slot--) {
            go_messages[row].slot[slot].signal = RUN_MSG_DONE;
        }
    }
}

FORCE_INLINE
void wait_for_go_message() {
#ifdef ARCH_QUASAR
    tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE + MEM_L1_UNCACHED_BASE);
#else
    tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE);
#endif
    while (current_go_message(mailboxes)->signal != RUN_MSG_GO) {
        invalidate_l1_cache();
    }
}

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
FORCE_INLINE
void zero_semaphore_regions() {
    // Invalidate first: a dirty line left from before boot is written back ahead of the zeros, not over them.
    invalidate_l2_cache_range(MEM_SEM_REGIONS_BASE, MEM_SEM_REGIONS_SIZE);
    volatile uint32_t* sem_words = reinterpret_cast<volatile uint32_t*>(MEM_L1_UNCACHED_BASE + MEM_SEM_REGIONS_BASE);
    for (uint32_t w = 0; w < MEM_SEM_REGIONS_SIZE / sizeof(uint32_t); w++) {
        sem_words[w] = 0;
    }
}
#endif  // ARCH_QUASAR && COMPILE_FOR_DM

#if !defined(COMPILE_FOR_TRISC)
#include "noc_address_backend.h"

FORCE_INLINE uint64_t calculate_dispatch_addr(volatile go_msg_t* go_message_in) {
    go_msg_t go_message;
    go_message.all = go_message_in->all;
#ifdef ARCH_QUASAR
    constexpr uint32_t dispatch_message_stride = L1_ALIGNMENT;
#else
    constexpr uint32_t dispatch_message_stride = NOC_STREAM_REG_SPACE_SIZE;
#endif
    const uint32_t local_addr = DISPATCH_MESSAGE_ADDR + dispatch_message_stride * go_message.dispatch_message_offset;
    return noc_address_backend::dispatch_address(go_message.master_x, go_message.master_y, local_addr);
}

FORCE_INLINE void notify_dispatch_core_done(uint64_t dispatch_addr, uint8_t noc_index) {
#ifdef ARCH_QUASAR
    // Quasar has no stream registers; dispatch_addr points to an L1 worker completion counter address.
    noc_fast_atomic_increment<DM_DEDICATED_NOC>(
        noc_index,
        NCRISC_AT_CMD_BUF,
        dispatch_addr,
        NOC_UNICAST_WRITE_VC,
        1,     // increment
        31,    // wrap bits
        false  // linked
    );
#else
    // Workaround for BH inline writes does not apply here because this writes to a stream register.
    // See comment in `noc_get_interim_inline_value_addr` for more details.
    noc_fast_write_dw_inline<DM_DEDICATED_NOC>(
        noc_index,
        NCRISC_AT_CMD_BUF,
        1 << REMOTE_DEST_BUF_WORDS_FREE_INC,
        dispatch_addr,
        0xF,  // byte-enable
        NOC_UNICAST_WRITE_VC,
        false,  // mcast
        true    // posted
    );
#endif
}
#endif

#if defined(COMPILE_FOR_BRISC) && (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE))
// Spins until NCRISC and the TRISCs have finished; the BRISC firmware and the NoC counter capture in the BRISC kernel
// entry both wait here.
FORCE_INLINE void wait_subordinates_done(volatile tt_l1_ptr subordinate_map_t* sync) {
    WAYPOINT("NTW");
    while (sync->all != RUN_SYNC_MSG_ALL_SUBORDINATES_DONE) {
#if defined(ARCH_WORMHOLE)
        // Avoid hammering L1 while other cores are trying to work. Seems not to be needed on Blackhole, probably
        // because invalidate_l1_cache takes time.
        asm volatile("nop; nop; nop; nop; nop");
#endif
        invalidate_l1_cache();
    }
    WAYPOINT("NTD");
}
#endif

#if defined(DEBUG_EARLY_RETURN_KERNELS) && !defined(DISPATCH_KERNEL)
// Used to early-return when NULLing out kernels. Will always return true while a kernel is running, but can't be
// optimized away.
FORCE_INLINE
bool is_message_go() {
    tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE);

    return current_go_message(mailboxes)->signal == RUN_MSG_GO;
}

#define EARLY_RETURN_FOR_DEBUG \
    if (is_message_go()) {     \
        goto early_debug_exit; \
    }
#define EARLY_RETURN_FOR_DEBUG_EXIT \
    early_debug_exit:
#else
#define EARLY_RETURN_FOR_DEBUG
#define EARLY_RETURN_FOR_DEBUG_EXIT
#endif

// NOTE: the tt-llk test harness keeps a synchronized copy of this function in
// tt_metal/tt-llk/tests/helpers/include/boot.h, so its firmware boots in the same gathering
// configuration this one does. test_gathering_config.py fails if the two drift apart; edit both.
inline __attribute__((always_inline)) void configure_gathering() {
#if defined(ARCH_BLACKHOLE) && !defined(ENABLE_GATHERING)
    // Workaround for tt-metal#16439, making sure gathering multiple instructions issued to Tensix is disabled
    // Brisc does not issue Tensix instructions but to be consistent for all riscs around Tensix we disable it
    // Disable gathering: set bit 18
    asm(R"ASM(
        .option push
        li   t1, 0x2
        csrrs zero, 0x7c0, t1
        li   t1, 0x1
        slli t1, t1, 18
        fence
        csrrs zero, 0x7c0, t1
        li   t1, 0x2
        csrrc zero, 0x7c0, t1
        fence
        .option pop
         )ASM" ::
            : "t1");
#endif
}

// Turns the TRISC instruction cache off for the kernel about to run. Call at kernel entry: the cache is on out of
// reset, and an earlier kernel can leave it on. No effect when ENABLE_GATHERING is defined.
inline __attribute__((always_inline)) void disable_trisc_instrn_cache() {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_TRISC) && !defined(ENABLE_GATHERING)
    // AIHWE-8776: the TRISC instruction cache can store a stale bundle after a dropped write and then gives Tensix
    // the wrong instruction. CSR_CFG bit 18 (cfgDisTriscCache) turns the cache off.
    asm(R"ASM(
        .option push
        fence
        li   t1, 0x1
        slli t1, t1, 18
        csrrs zero, 0x7c0, t1
        .option pop
         )ASM" ::
            : "t1");
#endif
}

inline __attribute__((always_inline)) void configure_l1_data_cache() {
#if defined(ARCH_BLACKHOLE) || (defined(ARCH_QUASAR) && defined(COMPILE_FOR_TRISC))
    // Blackhole's L1 cache can be disabled by setting bit 3 and enabled by clearing it. Grayskull and Wormhole do not
    // have L1 cache The cache is default disabled. When hw APIs better hide L1 cache, we can keep it enabled L1 cache
    // can be enabled by setting `TT_METAL_ENABLE_L1_DATA_CACHE_RISCVS` env var. It can be enabled risc by risc export
    // TT_METAL_ENABLE_L1_DATA_CACHE_RISCVS=<BR,NC,TR*,ER*>
    // Quasar TRISCs have the same non-snooped L1 read cache, on at reset, and MEM_L1_UNCACHED_BASE does not bypass it
    // for them, so it is turned off the same way.
#if defined(ENABLE_L1_DATA_CACHE)
    set_l1_data_cache<true>();
#else
    set_l1_data_cache<false>();
#endif
#endif
}

inline __attribute__((always_inline)) void disable_relaxed_memory_ordering() {
#if defined(ARCH_BLACKHOLE) && defined(DISABLE_RELAXED_MEMORY_ORDERING)
    // Disable relaxed ordering which allows loads to bypass stores when going to separate addresses (bit 0)
    asm(R"ASM(
        li t1, 0x1
        csrrs zero, 0x7c0, t1
            )ASM" ::
            : "t1");
#endif
}

inline __attribute__((always_inline)) void configure_csr() {
    configure_gathering();
    configure_l1_data_cache();
    disable_relaxed_memory_ordering();
}

struct coord_t {
    uint8_t x;
    uint8_t y;
};

FORCE_INLINE coord_t get_virtual_coord_from_worker_logical_coord(uint8_t worker_x, uint8_t worker_y) {
    return {worker_logical_col_to_virtual_col[worker_x], worker_logical_row_to_virtual_row[worker_y]};
}
