// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
#include "ckernel.h"
#include "internal/firmware_common.h"
#include "risc_common.h"
#include <tensix.h>
#include <cstdint>
#include "hostdev/dev_msgs.h"

#include "api/debug/kernel_profiler.hpp"

#include "internal/debug/fw_debug.h"
#include "internal/hw_thread.h"
#include "api/debug/waypoint.h"
#include "api/debug/dprint.h"
#include "internal/debug/stack_usage.h"
#include "api/debug/ring_buffer.h"
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h"
#if DFB_TRISC_HAS_INTERFACE
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_init.h"
#endif
#include "api/circular_buffer_constants.h"
#include "api/kernel_thread_globals.h"
#include "ckernel_buf_desc.h"  // ckernel::trisc::BD_TABLE_NUM_ENTRIES
#if defined(UCK_CHLKC_UNPACK)
#include "llk_dest_borrow.h"  // _llk_dest_borrow_init_
#endif
#if defined(UCK_CHLKC_MATH)
#include "cmath_common.h"    // ckernel::math::AluCfgTracker (definition of alu_cfg below)
#endif

// clang-format on

// The pack and isolate-SFPU TRISCs carry the producer side of the dataflow-buffer init that the other
// threads do not; the pack image sits at ~93% of MEM_TRISC_FIRMWARE_SIZE (5120 B) before any debug feature
// is turned on. The watcher and DPRINT each cost it roughly 1.3-3 KB of .text, so either one alone
// fits but the two together do not -- measured on main: watcher-only 4776 B, DPRINT-only 3180 B,
// both 6140 B against the 5120 B limit. Enabling both produces a link-time region overflow at device
// open ("segment[0] ... overflows region:0 limit of 0x1400 bytes"), which is far harder to read than
// this message. Turn off one of the two: unset TT_METAL_WATCHER, or unset TT_METAL_DPRINT_CORES.
#if (defined(UCK_CHLKC_PACK) || defined(UCK_CHLKC_ISOLATE_SFPU)) && defined(WATCHER_ENABLED) && \
    defined(DEBUG_PRINT_ENABLED)
#error \
    "Quasar pack (trisc2) and isolate-SFPU (trisc3) TRISC firmware does not fit with both the watcher and DPRINT enabled: the two together exceed MEM_TRISC_FIRMWARE_SIZE (5120 B). Disable one -- unset TT_METAL_WATCHER, or unset TT_METAL_DPRINT_CORES."
#endif

#if defined(PROFILE_KERNEL)
namespace kernel_profiler {
thread_local std::uint32_t wIndex __attribute__((used));
thread_local std::uint32_t stackSize __attribute__((used));
thread_local std::uint32_t sums[SUM_COUNT] __attribute__((used));
thread_local std::uint32_t sumIDs[SUM_COUNT] __attribute__((used));
}  // namespace kernel_profiler
#endif

thread_local std::uint32_t hw_thread_idx __attribute__((used));
thread_local std::uint32_t tt_l1_ptr* rta_l1_base __attribute__((used));
thread_local std::uint32_t tt_l1_ptr* crta_l1_base __attribute__((used));
thread_local std::uint32_t tt_l1_ptr* sem_l1_base[ProgrammableCoreType::COUNT] __attribute__((used));

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
thread_local std::uint32_t rta_count __attribute__((used));
thread_local std::uint32_t crta_count __attribute__((used));
#endif

std::uint8_t my_logical_x_ __attribute__((used));
std::uint8_t my_logical_y_ __attribute__((used));
std::uint8_t my_relative_x_ __attribute__((used));
std::uint8_t my_relative_y_ __attribute__((used));

#if DFB_TRISC_HAS_INTERFACE
thread_local LocalDFBInterface g_dfb_interface[dfb::MAX_ACTIVE_DFBS_TRISC] __attribute__((used));
thread_local std::uint8_t g_dfb_logical_to_compact[dfb::NUM_DFBS] __attribute__((used));
thread_local DFBTCSlot g_dfb_tc_slots[dfb::MAX_TRISC_TC_SLOTS] __attribute__((used));
#endif
// Defined for all TRISC types (including math) so kernels that include dataflow_buffer headers link cleanly.
// For math TRISC, setup_local_dfb_interfaces is not called, so this stays 0; dfb_ensure_ready
// returns immediately for any DFB math TRISC is not a participant in (expected_signal == 0).
thread_local uintptr_t g_dfb_config_base_addr __attribute__((used));

#ifdef ENABLE_LLK_ASSERT
namespace llk_tdma_guard {
// TEN-4746 tile-counter guard mask (Quasar). thread_local so each TRISC gets its own mask in the
// host-threaded emulation (tt-llk#1678); declared extern thread_local in llk_tdma_guard.h.
thread_local std::uint32_t tdma_guard_armed_mask __attribute__((used)) = 0;
}  // namespace llk_tdma_guard

namespace llk_reinit_guard {
// #44071 re-init guard (Quasar). thread_local per TRISC (tt-llk#1678); declared extern in
// llk_reinit_guard.h.
thread_local std::uint8_t reinit_guard_slots[ckernel::trisc::BD_TABLE_NUM_ENTRIES] __attribute__((used)) = {};
}  // namespace llk_reinit_guard
#endif

namespace ckernel {

// Transition shim
#if defined(__PTR_CONST)
#define PTR_CONST const
#else
#define PTR_CONST
#endif
// volatile tt_reg_ptr uint* const reg_base = reinterpret_cast<volatile uint*>(0xFFB10000);
// volatile tt_reg_ptr uint* const pc_buf_base = reinterpret_cast<volatile uint*>(PC_BUF_BASE);
// volatile tt_reg_ptr uint* const regfile = reinterpret_cast<volatile uint*>(REGFILE_BASE);
#undef PTR_CONST

// Flip between 0 and 1 to keep state between kernel calls
thread_local std::uint32_t cfg_state_id __attribute__((used)) = 0;
thread_local std::uint32_t op_info_offset __attribute__((used)) = 0;
namespace trisc {
// Dest register offset (0, 256 or 512), kept between kernel calls to keep the dest pointer
thread_local std::uint16_t dest_register_offset __attribute__((used)) = 0;
// Tile-shape index (log2 Dest rows per tile) of the last math init; read on the per-tile Dest addressing path
// instead of the TILE_SHAPE_IDX GPR. thread_local per TRISC (tt-llk#1678). Declared extern thread_local in
// ckernel_trisc_common.h. Every TRISC sets it to the 32x32 stride before each kernel launch, so a kernel never reads
// the zero it holds here: the TRISC firmware keeps its thread-local data zero-initialised.
thread_local std::uint16_t dest_tile_shape_idx __attribute__((used)) = 0;
// Replay window of the last no-MOP matmul init, read by every no-MOP matmul block call. thread_local per TRISC
// (tt-llk#1678). Declared extern thread_local in ckernel_trisc_common.h.
thread_local std::uint32_t matmul_no_mop_replay_window __attribute__((used)) = 0;
}  // namespace trisc
namespace pack {
// Dest bank cleared by the dvalid pack section-done; thread_local per pack TRISC (tt-llk#1678).
// Declared extern thread_local in cpack_common.h.
thread_local std::uint32_t clear_dest_bank_id __attribute__((used)) = 0;
}  // namespace pack

tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE + MEM_L1_UNCACHED_BASE);
}  // namespace ckernel

using namespace ckernel;

// Per-Neo ALU-format config state; declared extern thread_local in llk_math_common.h.
#if defined(UCK_CHLKC_MATH)
thread_local ckernel::math::AluCfgTracker alu_cfg __attribute__((used)) = {};
// Unpack-to-dest: set once math has seen the unpacker's first UNPACK_MATH post of the program.
thread_local bool unpack_math_seeded __attribute__((used)) = false;
#endif

// Called from trisc_irq_entry, which saves no vector registers, so built without the vector extension.
extern "C" __attribute__((noinline, used, hot, target("cpu=tt-qsr32-tensix"))) void
handle_interrupt() {
    uint32_t trisc_id = internal_::get_trisc_id();
    uint32_t error_code = RISC_PIC_BRISC_EX_REG_BASE(trisc_id)[HW_ERROR_INTERRUPT_INDEX] >> 8 & 0x3f;
    if (error_code == trisc_id || (35 - error_code) == trisc_id ||
        (error_code > 3 && error_code < 32 && trisc_id == 0)) {
        ASSERT(0 == 1, debug_assert_type_t::DebugAssertHwFault);
        uint32_t hirv = *(RISC_PIC_BRISC_HW_INT_REG(trisc_id));  // clears the interrupt after handling the error
        (void)hirv;
    } else {
        uint32_t hirv = *(RISC_PIC_BRISC_HW_INT_REG(trisc_id));  // clears the interrupt
        (void)hirv;
        return;
    }
#if !defined(WATCHER_ENABLED)  // hang anyway
    while (1) {
        ;
    }
#endif
}

// HW error interrupt entry: saves the caller-saved registers around handle_interrupt.
// A TRISC skips an mret when a branch predictor entry for another PC matches it, and runs on at mret + 4. The
// jump there retries the mret, which returns because the first attempt cleared that prediction (with branch
// history off, CSR_CFG's reset value).
extern "C" __attribute__((naked)) void trisc_irq_entry() {
    asm volatile(
        "addi sp, sp, -(16 * 4)\n"
        "sw ra, 0 * 4(sp)\n"
        "sw t0, 1 * 4(sp)\n"
        "sw t1, 2 * 4(sp)\n"
        "sw t2, 3 * 4(sp)\n"
        "sw t3, 4 * 4(sp)\n"
        "sw t4, 5 * 4(sp)\n"
        "sw t5, 6 * 4(sp)\n"
        "sw t6, 7 * 4(sp)\n"
        "sw a0, 8 * 4(sp)\n"
        "sw a1, 9 * 4(sp)\n"
        "sw a2, 10 * 4(sp)\n"
        "sw a3, 11 * 4(sp)\n"
        "sw a4, 12 * 4(sp)\n"
        "sw a5, 13 * 4(sp)\n"
        "sw a6, 14 * 4(sp)\n"
        "sw a7, 15 * 4(sp)\n"
        "call handle_interrupt\n"
        "lw ra, 0 * 4(sp)\n"
        "lw t0, 1 * 4(sp)\n"
        "lw t1, 2 * 4(sp)\n"
        "lw t2, 3 * 4(sp)\n"
        "lw t3, 4 * 4(sp)\n"
        "lw t4, 5 * 4(sp)\n"
        "lw t5, 6 * 4(sp)\n"
        "lw t6, 7 * 4(sp)\n"
        "lw a0, 8 * 4(sp)\n"
        "lw a1, 9 * 4(sp)\n"
        "lw a2, 10 * 4(sp)\n"
        "lw a3, 11 * 4(sp)\n"
        "lw a4, 12 * 4(sp)\n"
        "lw a5, 13 * 4(sp)\n"
        "lw a6, 14 * 4(sp)\n"
        "lw a7, 15 * 4(sp)\n"
        "addi sp, sp, 16 * 4\n"
        "mret_loop: mret\n"
        "j mret_loop\n");
}

void init_sync_registers() {
    // TODO: check if this is needed with transition to DFBs
    // https://github.com/tenstorrent/tt-metal/issues/36889
    // volatile tt_reg_ptr uint* tiles_received_ptr;
    // volatile tt_reg_ptr uint* tiles_acked_ptr;
    // for (uint32_t operand = 0; operand < NUM_CIRCULAR_BUFFERS; operand++) {
    //     tiles_received_ptr = get_cb_tiles_received_ptr(operand);
    //     tiles_received_ptr[0] = 0;
    //     tiles_acked_ptr = get_cb_tiles_acked_ptr(operand);
    //     tiles_acked_ptr[0] = 0;
    // }
}

inline void enable_cc_stack() {
#if defined(UCK_CHLKC_MATH)
    constexpr std::uint32_t SFPENCC_IMM12_BOTH = 3;
    constexpr std::uint32_t SFPENCC_MOD1_EI_RI = 10;
    TTI_SFPENCC(SFPENCC_IMM12_BOTH, SFPENCC_MOD1_EI_RI);  // Enable all the SFPU lanes
#endif
}

// Clear ClientL valid for packer remapper pairs in [lo, hi) so pairs from launch N cannot leak into launch N+1.
// lo==0xFF means nothing was programmed.
FORCE_INLINE void dfb_clear_packer_remapper_window(
    uint32_t trisc_id, volatile tt_l1_ptr std::uint8_t* trisc_run, uint8_t lo, uint8_t hi) {
#if DFB_TRISC_CAN_PRODUCE
    if (lo == 0xFFu) {
        return;
    }
    // Drop this thread's remapper pairs only after the TRISCs that can issue counter updates through them have
    // drained. Clearing before that lets a Tensix-only counter update alias onto overlay counter id & 0xF.
    // Math never touches DFB tile counters.
    using ckernel::trisc::TriscID;
    volatile tt_l1_ptr std::uint32_t* const neo_sync =
        reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(trisc_run - trisc_id);
#if defined(UCK_CHLKC_ISOLATE_SFPU)
    // trisc3's pairs feed trisc0 or trisc3 itself, so it waits for trisc0 only.
    constexpr std::uint32_t dfb_trisc_mask = std::uint32_t{0xFFu} << (static_cast<uint32_t>(TriscID::Unpack) * 8);
#else
    constexpr std::uint32_t dfb_trisc_mask = (std::uint32_t{0xFFu} << (static_cast<uint32_t>(TriscID::Unpack) * 8)) |
                                             (std::uint32_t{0xFFu} << (static_cast<uint32_t>(TriscID::Sfpu) * 8));
#endif
    while ((*neo_sync & dfb_trisc_mask) != 0u) {
        invalidate_l1_cache();
    }
    for (uint32_t i = lo; i < hi; i++) {
        WRITE_REG32(REMAP_CLIENT_L_CONFIG_REG_ADDR32(i), 0u);
    }
    asm volatile("fence" ::: "memory");
#endif
}

extern "C" std::uint32_t _start1() {
    configure_csr();
    // Max out the memory access timeout (CSR_TIMEOUT_COUNT). When it fires, the waiting load reads 0 and the
    // stores behind it are dropped, so a compute thread that waits long for its producer computes garbage.
    // How long a thread waits depends on the whole program, so no shorter limit is safe. The CSR goes back
    // to 65536 on every core reset, so set it at boot.
    constexpr std::uint32_t CSR_TIMEOUT_COUNT = 0xBD0;
    asm volatile("csrw %0, %1" : : "i"(CSR_TIMEOUT_COUNT), "r"(0xFFFFFFFFu));
    // Raw read: hw_thread_idx has not been filled yet, and do_thread_crt1() below zeroes the .tbss
    // it lives in, so caching it any earlier would just be discarded.
    std::uint32_t hartid = internal_::read_hw_thread_idx();
    std::uint32_t neo_id = internal_::get_neo_id();
    std::uint32_t trisc_id = internal_::get_trisc_id();
    volatile tt_l1_ptr std::uint8_t* const trisc_run =
        &((tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE + MEM_L1_UNCACHED_BASE))
             ->subordinate_sync.map[hartid];  // first entry is for NCRISC

    if (neo_id == 0) {
        extern std::uint32_t __ldm_data_start[];
        do_crt1(__ldm_data_start);
        (*GET_MAILBOX_ADDRESS_DEV(fw_shared_globals_ready))[MaxDMProcessorsPerCoreType + trisc_id] =
            SHARED_GLOBALS_READY_GO;
    }
    extern std::uint32_t __ldm_tdata_init[];
    do_thread_crt1(__ldm_tdata_init);
    // .tbss has been zeroed: cache this thread's hw index.
    internal_::init_hw_thread_idx();
    // DEVICE_PRINT and WAYPOINT index their per-thread slots via get_hw_thread_idx(), so they have to
    // come after the cache is filled.
    DEVICE_PRINT("hartid: {}\n", hartid);
    WAYPOINT("I");

    while ((*GET_MAILBOX_ADDRESS_DEV(fw_shared_globals_ready))[MaxDMProcessorsPerCoreType + trisc_id] !=
           SHARED_GLOBALS_READY_GO) {
        invalidate_l1_cache();
    }
    // Initialize GPRs to all 0s
#pragma GCC unroll 0
    for (int i = 0; i < 64; i++) {
        regfile[i] = 0;
    }
    my_logical_x_ = mailboxes->core_info.absolute_logical_x;
    my_logical_y_ = mailboxes->core_info.absolute_logical_y;
#if defined(UCK_CHLKC_UNPACK)
    // Reset every tile counter on this Neo, in case they are in some invalid sticky state left from previous
    // program runs. An unrouted reset of Tensix-only counter 16+c also hits overlay counter c, so the Tensix-only
    // counters are linked in remapper pairs while they are reset.
    //
    // On Quasar, TRISC stores are posted and leave in program order. The pairs must be live at the remapper before
    // the resets reach it, so read back the last pair register and fence, which holds the resets until it returns.
    // The resets must reach the remapper before the pairs are cleared, but no TRISC access can show that, so nothing
    // is read back there. The clears stay behind the resets through store order, the Neo's back-pressure and path
    // lengths, shown in RTL simulations. See tenstorrent/tt-metal#69001 and #69044.
    constexpr uint32_t num_pairs = dfb::NUM_TENSIX_ONLY_TILE_COUNTERS / 2;
    static_assert(dfb::REMAPPER_ONE_TO_ONE_PAIR_START + dfb::NUM_TENSIX * num_pairs <= dfb::NUM_REMAPPER_PAIRINGS);
    const uint32_t first_pair = dfb::REMAPPER_ONE_TO_ONE_PAIR_START + neo_id * num_pairs;
    const uint32_t client_id = static_cast<uint32_t>(overlay::NEO_0) + neo_id;
#pragma GCC unroll 0
    for (uint32_t i = 0; i < num_pairs; i++) {
        const uint32_t tc = dfb::TC_TENSIX_POOL_START + 2 * i;
        WRITE_REG32(REMAP_CLIENT_R_CONFIG_REG_ADDR32(first_pair + i), client_id | ((tc + 1) << 3));
        WRITE_REG32(REMAP_CLIENT_L_CONFIG_REG_ADDR32(first_pair + i), client_id | (tc << 3) | (1u << 8));
    }
    (void)READ_REG32(REMAP_CLIENT_L_CONFIG_REG_ADDR32(first_pair + num_pairs - 1));  // pairs live before the resets
    asm volatile("fence" ::: "memory");                                              // resets wait for the readback
    for (uint32_t tc = 0; tc < dfb::NUM_TILE_COUNTERS_PER_TENSIX; tc++) {
        ckernel::trisc::tile_counters[tc].f.reset = 1;
    }
#pragma GCC unroll 0
    for (uint32_t i = 0; i < num_pairs; i++) {
        WRITE_REG32(REMAP_CLIENT_L_CONFIG_REG_ADDR32(first_pair + i), 0u);
    }
    (void)READ_REG32(REMAP_CLIENT_L_CONFIG_REG_ADDR32(first_pair + num_pairs - 1));  // pairs cleared before signaling
    _llk_dest_borrow_init_();
    _llk_sync_init_(ckernel::trisc::semaphore::MATH_PACK, 2 /*max*/, 0 /*init*/);
    tensix_sync();
    asm volatile("fence" ::: "memory");
#endif
    *trisc_run = RUN_SYNC_MSG_DONE;
    setup_isr_csrs();
    enable_cc_stack();
    DeviceProfilerInit();
    DPRINT("TRISC-FW: initialized\n");
    while (1) {
        WAYPOINT("W");
        while (*trisc_run != RUN_SYNC_MSG_GO) {
            invalidate_l1_cache();
            if constexpr (COMPILE_FOR_TRISC == 0) {
                if (*trisc_run == RUN_SYNC_MSG_INIT_SYNC_REGISTERS) {
                    init_sync_registers();
                    *trisc_run = RUN_SYNC_MSG_DONE;
                }
            }
        }
        // Scope the FW zone so finish_profiler flushes this TRISC's DEVICE_BUFFER_END_INDEX before
        // RUN_SYNC_MSG_DONE is signaled.
        {
            DeviceZoneScopedMainN("TRISC-FW");
            std::uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
            launch_msg_t* launch_msg = &(mailboxes->launch[launch_msg_rd_ptr]);

            uintptr_t kernel_config_base = launch_msg->kernel_config.kernel_config_base[ProgrammableCoreType::TENSIX];

#if DFB_TRISC_HAS_INTERFACE
            std::uint32_t tt_l1_ptr* dfb_l1_base =
                (std::uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg->kernel_config.local_cb_offset);
            std::uint32_t num_local_dfbs = launch_msg->kernel_config.local_cb_mask;
            const DfbPackerRemapperRange packer_rmp = setup_local_dfb_interfaces(dfb_l1_base, num_local_dfbs);
#else
            // Math sets up no DFBs, so there is no packer remapper window to clear.
            const DfbPackerRemapperRange packer_rmp{};
#endif

            // TODO: Remove MEM_L1_UNCACHED_BASE here and invalidate cache lines when PR #38124 is merged
            rta_l1_base = (std::uint32_t tt_l1_ptr*)(kernel_config_base +
                                                     launch_msg->kernel_config.rta_offset[hartid].rta_offset +
                                                     MEM_L1_UNCACHED_BASE);
            crta_l1_base = (std::uint32_t tt_l1_ptr*)(kernel_config_base +
                                                      launch_msg->kernel_config.rta_offset[hartid].crta_offset +
                                                      MEM_L1_UNCACHED_BASE);
            sem_l1_base[ProgrammableCoreType::TENSIX] =
                (std::uint32_t tt_l1_ptr*)(kernel_config_base +
                                           launch_msg->kernel_config.sem_offset[ProgrammableCoreType::TENSIX]);
#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
            // Initialize RTA count from L1 memory
            // Set to 0 if: 1. offset is sentinel (no args set)
            //              2. memory contains known garbage pattern 0xBEEF#### (uninitialized slot)
            if (launch_msg->kernel_config.rta_offset[hartid].rta_offset == RTA_CRTA_NO_ARGS_SENTINEL ||
                ((rta_l1_base[0] & 0xFFFF0000) == WATCHER_RTA_UNSET_PATTERN)) {
                rta_count = 0;
            } else {
                rta_count = rta_l1_base[0];
                rta_l1_base += 1;  // Skip count word
            }

            // Initialize CRTA count from L1 memory
            // Set to 0 if: 1. offset is sentinel (no common args set)
            //              2. memory contains known garbage pattern 0xBEEF#### (unicast mode, kernel has no CRTAs)
            if (launch_msg->kernel_config.rta_offset[hartid].crta_offset == RTA_CRTA_NO_ARGS_SENTINEL ||
                ((crta_l1_base[0] & 0xFFFF0000) == WATCHER_RTA_UNSET_PATTERN)) {
                crta_count = 0;
            } else {
                crta_count = crta_l1_base[0];
                crta_l1_base += 1;  // Skip count word
            }
#endif

            my_relative_x_ = my_logical_x_ - launch_msg->kernel_config.sub_device_origin_x;
            my_relative_y_ = my_logical_y_ - launch_msg->kernel_config.sub_device_origin_y;

            // A kernel lays Dest out in 32x32 slots until one of its math inits records another tile shape, whatever
            // the kernel before it left behind. Set on every TRISC, so the recorded stride is a valid one wherever it
            // is read.
            ckernel::trisc::dest_tile_shape_idx = ckernel::to_underlying(ckernel::trisc::DstTileShape::Tile32x32);

            WAYPOINT("R");
            uintptr_t kernel_lma =
                (kernel_config_base +
                 launch_msg->kernel_config.kernel_text_offset[hartid]);  // TODO verify if depends on kernel
            auto stack_free = reinterpret_cast<std::uint32_t (*)()>(kernel_lma)();
            record_stack_usage(stack_free);
            WAYPOINT("D");
            DEVICE_PRINT_KERNEL_FINISHED();

            // Signal completion
            DPRINT("SIGNALING COMPLETION {:x}\n", (std::uint32_t)*trisc_run);
            tensix_sync();

            dfb_clear_packer_remapper_window(trisc_id, trisc_run, packer_rmp.lo, packer_rmp.hi);
        }
        *trisc_run = RUN_SYNC_MSG_DONE;
        DPRINT("COMPLETION SIGNED OFF {:x}\n", (std::uint32_t)*trisc_run);
    }
}
