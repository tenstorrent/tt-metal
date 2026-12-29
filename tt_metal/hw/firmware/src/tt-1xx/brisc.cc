// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Main firmware code */

#include <cstdint>

// clang-format off
#undef PROFILE_NOC_EVENTS
#include "risc_common.h"
#include "tensix.h"
#include "tensix_types.h"
#include "noc.h"
#include "noc_overlay_parameters.h"
#include "stream_io_map.h"
#include "c_tensix_core.h"
#include "tdma_xmov.h"
#include "noc_nonblocking_api.h"
#include "internal/firmware_common.h"
#include "api/debug/kernel_profiler.hpp"
#include "internal/profiler/perf_counters.hpp"
#include "internal/profiler/tile_counters.hpp"
#include "hostdev/dev_msgs.h"
#include "hostdev/device_events.h"
#include "hostdev/l1_ecc_halt_constants.h"
#if defined(L1_ECC_HALT)
#include "arc_pmm.h"
#endif
#include "internal/risc_attribs.h"
#include "internal/circular_buffer_interface.h"
#include "internal/circular_buffer_init.h"
#include "internal/hw_thread.h"
#include "dev_mem_map.h"
#include "noc_overlay_parameters.h"

#include "internal/debug/watcher_common.h"
#include "api/debug/waypoint.h"
#include "api/debug/dprint.h"
#include "api/debug/device_print.h"
#include "internal/debug/stack_usage.h"
#include "api/debug/checkpoint.h"
#if defined(BLAZE_RUNTIME_RELOAD)
#include "runtime_reload.h"
#else
#include "internal/runtime_reload.h"
#endif

// clang-format on

// Global so triage can see these values.
uint8_t noc_index;
uint8_t noc_mode = DM_DEDICATED_NOC;

constexpr uint32_t RISCV_IC_BRISC_MASK = 0x1;
constexpr uint32_t RISCV_IC_NCRISC_MASK = 0x10;
constexpr uint32_t RISCV_IC_TRISC0_MASK = 0x2;
constexpr uint32_t RISCV_IC_TRISC1_MASK = 0x4;
constexpr uint32_t RISCV_IC_TRISC2_MASK = 0x8;
constexpr uint32_t RISCV_IC_TRISC_ALL_MASK = RISCV_IC_TRISC0_MASK | RISCV_IC_TRISC1_MASK | RISCV_IC_TRISC2_MASK;

tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE);
tt_l1_ptr subordinate_map_t* const subordinate_sync = (subordinate_map_t*)mailboxes->subordinate_sync.map;

c_tensix_core core;

volatile tt_l1_ptr uint32_t* instrn_buf[MAX_THREADS];
volatile tt_l1_ptr uint32_t* pc_buf[MAX_THREADS];
volatile tt_l1_ptr uint32_t* mailbox[MAX_THREADS];

uint8_t my_x[NUM_NOCS] __attribute__((used));
uint8_t my_y[NUM_NOCS] __attribute__((used));
uint8_t my_logical_x_ __attribute__((used));
uint8_t my_logical_y_ __attribute__((used));
uint8_t my_relative_x_ __attribute__((used));
uint8_t my_relative_y_ __attribute__((used));

uint32_t noc_reads_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_atomics_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_posted_writes_num_issued[NUM_NOCS] __attribute__((used));

CBInterface cb_interface[NUM_CIRCULAR_BUFFERS] __attribute__((used));

uint32_t tt_l1_ptr* rta_l1_base __attribute__((used));
uint32_t tt_l1_ptr* crta_l1_base __attribute__((used));
uint32_t tt_l1_ptr* sem_l1_base[ProgrammableCoreType::COUNT] __attribute__((used));

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
uint32_t rta_count __attribute__((used));
uint32_t crta_count __attribute__((used));
#endif

// These arrays are stored in local memory of FW, but primarily used by the kernel which shares
// FW symbols. Hence mark these as 'used' so that FW compiler doesn't optimize it out.
bank_noc_xy_t dram_bank_to_noc_xy[NUM_NOCS][NUM_DRAM_BANKS] __attribute__((used));
bank_noc_xy_t l1_bank_to_noc_xy[NUM_NOCS][NUM_L1_BANKS] __attribute__((used));
int32_t bank_to_dram_offset[NUM_DRAM_BANKS] __attribute__((used));
int32_t bank_to_l1_offset[NUM_L1_BANKS] __attribute__((used));
#ifdef ARCH_BLACKHOLE
uint32_t tensor_prefetcher_signal_noc_xy[NUM_DRAM_BANKS] __attribute__((used));
#endif
uint8_t prev_noc_mode = DM_DEDICATED_NOC;

// These arrays are used to store the worker logical to virtual coordinate mapping
// Round up to nearest multiple of 4 to ensure uint32_t alignment for L1 to local copies
uint8_t worker_logical_col_to_virtual_col[round_up_to_mult_of_4(noc_size_x)] __attribute__((used));
uint8_t worker_logical_row_to_virtual_row[round_up_to_mult_of_4(noc_size_y)] __attribute__((used));

#define MEM_MOVER_VIEW_IRAM_BASE_ADDR (0x4 << 12)

#if defined(PROFILE_KERNEL)
namespace kernel_profiler {
uint32_t wIndex __attribute__((used));
uint32_t stackSize __attribute__((used));
uint32_t sums[SUM_COUNT] __attribute__((used));
uint32_t sumIDs[SUM_COUNT] __attribute__((used));
uint32_t traceCount __attribute__((used));
}  // namespace kernel_profiler
#endif

void enable_power_management() {
    // Mask and Hyst taken from tb_tensix math_tests
    uint32_t pm_mask = 0xFFFF;
    uint32_t pm_hyst = 32;

#ifdef ARCH_BLACKHOLE
    uint32_t hyst_val = pm_hyst;
#else
    // Important: program hyteresis first then enable, otherwise the en_pulse will fail to latch the value
    uint32_t hyst_val = pm_hyst & 0x7f;
#endif

    {
        // Program slightly off values for each CG
        uint32_t hyst0_reg_data = ((hyst_val) << 24) | ((hyst_val) << 16) | ((hyst_val) << 8) | hyst_val;
        uint32_t hyst1_reg_data = ((hyst_val) << 24) | ((hyst_val) << 16) | ((hyst_val) << 8) | hyst_val;
        uint32_t hyst2_reg_data = ((hyst_val) << 24) | ((hyst_val) << 16) | ((hyst_val) << 8) | hyst_val;

        // Force slightly off values for each CG
        // uint32_t hyst0_reg_data = ((hyst_val+3) << 24) | ((hyst_val+2) << 16) | ((hyst_val+1) << 8) | (hyst_val+0);
        // uint32_t hyst1_reg_data = ((hyst_val-4) << 24) | ((hyst_val-3) << 16) | ((hyst_val-2) << 8) | (hyst_val-1);
        // uint32_t hyst2_reg_data = ((hyst_val-6) << 24) | ((hyst_val-5) << 16) | ((hyst_val+5) << 8) | (hyst_val+4);
        WRITE_REG(RISCV_DEBUG_REG_CG_CTRL_HYST0, hyst0_reg_data);
        WRITE_REG(RISCV_DEBUG_REG_CG_CTRL_HYST1, hyst1_reg_data);
        WRITE_REG(RISCV_DEBUG_REG_CG_CTRL_HYST2, hyst2_reg_data);
    }

#ifdef ARCH_BLACKHOLE
    /*FIXME: need to deal with srcb ctrl bit not fitting in 16 bits. For  */
    /*now just always turn it on */
    *((volatile uint32_t*)RISCV_DEBUG_REG_CG_CTRL_EN) = 0x10000 | (pm_mask);
#else
    // core.ex_setc16(CG_CTRL_EN_Hyst_ADDR32, command_data[1] >> 16, instrn_buf[0]);
    core.ex_setc16(CG_CTRL_EN_Regblocks_ADDR32, pm_mask, instrn_buf[0]);
#endif

    if (((pm_mask & 0x0100) >> 8) == 1) {  // enable noc clk gatting

        uint32_t hyst_val = pm_hyst & 0x7f;

        // FFB4_0090 - set bit 0 (overlay clkgt en)
        core.write_stream_register(
            0,
            STREAM_PERF_CONFIG_REG_INDEX,
            pack_field(1, CLOCK_GATING_EN_WIDTH, CLOCK_GATING_EN) |
                pack_field(hyst_val, CLOCK_GATING_HYST_WIDTH, CLOCK_GATING_HYST) |
                // XXX: This is a performance optimization for relay streams, not power management related
                pack_field(32, PARTIAL_SEND_WORDS_THR_WIDTH, PARTIAL_SEND_WORDS_THR));

        // FFB2_0100 - set bit 0 (NOC0 NIU clkgt en)
        uint32_t oldval;
        oldval = NOC_READ_REG(NOC0_REGS_START_ADDR + 0x100);
        oldval = (oldval & 0xFFFFFF00) | 1 | (hyst_val << 1);
        NOC_WRITE_REG(NOC0_REGS_START_ADDR + 0x100, oldval);

        // FFB2_0104 - set bit 0 (NOC0 router clkgt en)
        oldval = NOC_READ_REG(NOC0_REGS_START_ADDR + 0x104);
        oldval = (oldval & 0xFFFFFF00) | 1 | (hyst_val << 1);
        NOC_WRITE_REG(NOC0_REGS_START_ADDR + 0x104, oldval);

        // FFB3_0100 - set bit 0 (NOC1 NIU clkgt en)
        oldval = NOC_READ_REG(NOC1_REGS_START_ADDR + 0x100);
        oldval = (oldval & 0xFFFFFF00) | 1 | (hyst_val << 1);
        NOC_WRITE_REG(NOC1_REGS_START_ADDR + 0x100, oldval);

        // FFB3_0104 - set bit 0 (NOC1 router clkgt en)
        oldval = NOC_READ_REG(NOC1_REGS_START_ADDR + 0x104);
        oldval = (oldval & 0xFFFFFF00) | 1 | (hyst_val << 1);
        NOC_WRITE_REG(NOC1_REGS_START_ADDR + 0x104, oldval);
    }
}

void set_deassert_addresses() {
#ifdef ARCH_BLACKHOLE
    WRITE_REG(RISCV_DEBUG_REG_NCRISC_RESET_PC, MEM_NCRISC_FIRMWARE_BASE);
    WRITE_REG(RISCV_DEBUG_REG_TRISC0_RESET_PC, MEM_TRISC0_FIRMWARE_BASE);
    WRITE_REG(RISCV_DEBUG_REG_TRISC1_RESET_PC, MEM_TRISC1_FIRMWARE_BASE);
    WRITE_REG(RISCV_DEBUG_REG_TRISC2_RESET_PC, MEM_TRISC2_FIRMWARE_BASE);
    WRITE_REG(RISCV_DEBUG_REG_TRISC_RESET_PC_OVERRIDE, 0b111);
    WRITE_REG(RISCV_DEBUG_REG_NCRISC_RESET_PC_OVERRIDE, 0x1);
#else
    volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);

    cfg_regs[NCRISC_RESET_PC_PC_ADDR32] = MEM_NCRISC_FIRMWARE_BASE;
    cfg_regs[TRISC_RESET_PC_SEC0_PC_ADDR32] = MEM_TRISC0_FIRMWARE_BASE;
    cfg_regs[TRISC_RESET_PC_SEC1_PC_ADDR32] = MEM_TRISC1_FIRMWARE_BASE;
    cfg_regs[TRISC_RESET_PC_SEC2_PC_ADDR32] = MEM_TRISC2_FIRMWARE_BASE;
    cfg_regs[TRISC_RESET_PC_OVERRIDE_Reset_PC_Override_en_ADDR32] = 0b111;
    cfg_regs[NCRISC_RESET_PC_OVERRIDE_Reset_PC_Override_en_ADDR32] = 0x1;
#endif
}

#if defined(L1_ECC_HALT)
// Rows 3072-4095 have no SRAM. Any access to them (the scrubber walks all 4096 rows, a NoC read past the end of L1)
// reads back as false SBEs and DBEs.
constexpr uint32_t l1_ecc_populated_rows = MEM_L1_SIZE / (l1_ecc_banks * l1_ecc_word_bytes);

inline __attribute__((always_inline)) uint32_t read_ecc_view(EccView view) {
    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_ECC_CTRL) =
        l1_ecc_ctrl_irq_enables | static_cast<uint32_t>(view);
    // The view select must land before the ECC_STATUS load.
    asm volatile("fence" ::: "memory");
    return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_ECC_STATUS);
}

// Clears the interrupt, the counts and the last error.
inline __attribute__((always_inline)) void clear_l1_ecc_error() {
    volatile tt_reg_ptr uint32_t* ecc_ctrl = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_ECC_CTRL);
    *ecc_ctrl = l1_ecc_ctrl_armed | ECC_CTRL_COUNTS_CLR | ECC_CTRL_IRQ_CLR;
    *ecc_ctrl = l1_ecc_ctrl_armed;
}

// Announces the halt record to ARC with one PMM message on BRISC_WR_CMD_BUF. The interrupted code may have changed the
// MID registers and source coordinate, so they are reprogrammed.
inline __attribute__((always_inline)) void send_pmm_message(tt_l1_ptr l1_ecc_halt_slot_t* slot) {
    const uint32_t noc = noc_index;
    constexpr uint32_t cmd_buf = BRISC_WR_CMD_BUF;
    if (!arc_pmm_prepare_message<MEM_L1_ECC_HALT_BASE>(noc, &slot->pmm_message)) {
        return;
    }
    while (!noc_cmd_buf_ready(noc, cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc, cmd_buf, NOC_TARG_ADDR_MID, 0);
    NOC_CMD_BUF_WRITE_REG(noc, cmd_buf, NOC_RET_ADDR_MID, 0);
    noc_cmd_buf_set_targ_addr_coordinate(noc, cmd_buf, NOC_XY_COORD(my_x[noc], my_y[noc]));
    ncrisc_noc_fast_write<DM_DEDICATED_NOC, /*use_trid=*/true, /*update_counter=*/false>(
        noc,
        cmd_buf,
        reinterpret_cast<uint32_t>(&slot->pmm_message),
        NOC_XY_ADDR(arc_noc_x, arc_noc_y, arc_pmm_message_addr),
        sizeof(slot->pmm_message),
        NOC_UNICAST_WRITE_VC,
        /*mcast=*/false,
        /*linked=*/false,
        /*num_dests=*/1,
        /*multicast_path_reserve=*/false);
}

// Records the ECC state for the host and ARC, and halts the core until the next device open releases it.
inline __attribute__((always_inline, noreturn)) void halt_on_ecc_error(uint32_t last_l1_error_banks_0_15) {
    tt_l1_ptr l1_ecc_halt_slot_t* const slot = reinterpret_cast<tt_l1_ptr l1_ecc_halt_slot_t*>(MEM_L1_ECC_HALT_BASE);
    slot->record.type = DEVICE_EVENT_L1_ECC_HALT;
    slot->record.ecc_ctrl = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_ECC_CTRL);
    slot->record.l1_counts = read_ecc_view(EccView::L1_COUNTS);
    slot->record.last_l1_error_banks_0_15 = last_l1_error_banks_0_15;
    slot->record.last_l1_error_banks_16_31 = read_ecc_view(EccView::LAST_L1_ERROR_BANKS_16_31);
    slot->record.program_id = mailboxes->launch[mailboxes->launch_msg_rd_ptr].kernel_config.host_assigned_id;
    asm volatile("fence" ::: "memory");
    // A valid last error here is in a populated row and is treated as a DBE: a DBE in the last error's word interrupts
    // without counting, so the DBE count can be 0. Without one, IRQ 3 came from another source (the watchdog).
    bool l1_dbe = last_l1_error_banks_0_15 & ECC_LAST_ERR_VALID_MASK;
    // The host takes a known reason, and ARC a set magic, as a complete record.
    slot->record.reason = l1_dbe ? L1_ECC_HALT_REASON_DBE : L1_ECC_HALT_REASON_UNEXPECTED;
    slot->record.magic = tile_event_record_magic;
    WAYPOINT("ECCH");
    // When both kernels share one NOC (SHARED_DISJOINT_TRAFFIC), NCRISC can write through the command buffer the PMM
    // message borrows; left running, it could change the message or send its own stateful writes to ARC. NCRISC is in
    // reset once the register reads back with its bit set. Register writes it sent before then reach the NIU ahead of
    // BRISC's, since one region processes requests in order.
    WRITE_REG(RISCV_DEBUG_REG_SOFT_RESET_0, READ_REG(RISCV_DEBUG_REG_SOFT_RESET_0) | RISCV_SOFT_RESET_0_NCRISC);
    while ((READ_REG(RISCV_DEBUG_REG_SOFT_RESET_0) & RISCV_SOFT_RESET_0_NCRISC) == 0) {
    }
    send_pmm_message(slot);
    while (true) {
    }
}

// Called from l1_ecc_irq_entry on PIC IRQ 3. False DBEs from unpopulated rows are cleared and return; anything else
// halts the core. PIC handlers do not nest, so nothing can change the ECC_CTRL view between a select and its read.
extern "C" __attribute__((noinline, used)) void l1_ecc_check() {
    // The valid bit and row cover an error in any of the 32 banks.
    uint32_t last_l1_error_banks_0_15 = read_ecc_view(EccView::LAST_L1_ERROR_BANKS_0_15);
    if ((last_l1_error_banks_0_15 & ECC_LAST_ERR_VALID_MASK) &&
        (last_l1_error_banks_0_15 & ECC_LAST_ERR_ROW_MASK) >= l1_ecc_populated_rows) {
        // Without the IRQ clear, mret re-enters the handler. Without the last error clear, a later IRQ 3 from another
        // source (the watchdog) would find this error still valid and return here forever.
        clear_l1_ecc_error();
        return;
    }
    halt_on_ecc_error(last_l1_error_banks_0_15);
}

// IRQ 3 handler. Saves the caller-saved registers around l1_ecc_check.
// BRISC can skip an mret: a branch predictor (BTB) entry whose hashed PC matches mret's makes the core treat mret
// as a mispredicted non-branch, so it continues at mret + 4 still inside the handler. The jump there runs mret
// again; the first attempt removes that BTB entry, so the retry returns.
__attribute__((naked)) void l1_ecc_irq_entry() {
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
        "call l1_ecc_check\n"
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

// After a power cycle, flops in the L1 ECC error logic hold stale banks that no reset clears, and while they do, a
// false error from an unpopulated row is logged at a stale bank's last access: a populated row, so the core halts.
// Only an ECC error on the read-modify-write path flushes them, so this stores 4 B (a read-modify-write) into each
// word of the first unpopulated row.
void flush_l1_ecc_error_banks() {
    for (uint32_t bank = 0; bank < l1_ecc_banks; bank++) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_L1_SIZE + bank * l1_ecc_word_bytes) = 0;
    }
    // A fence alone lets a later store to another region (ECC_CTRL) land first. L1 processes this core's requests in
    // order, so reading back the last word waits for every store, and the fence waits for the read.
    (void)*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_L1_SIZE + (l1_ecc_banks - 1) * l1_ecc_word_bytes);
    asm volatile("fence" ::: "memory");
}
#endif

void arm_l1_ecc_halt() {
#if defined(L1_ECC_HALT)
    volatile tt_reg_ptr uint32_t* ecc_ctrl = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_ECC_CTRL);
    // ECC_CTRL survives RISC soft reset. Nothing else enables its interrupts today (ARC firmware leaves it at 0), so
    // any enable outside our own means another owner, such as future ARC firmware, and arming is skipped. The clears
    // are ours too: a reset between the handler's two ECC_CTRL writes leaves them set.
    if (*ecc_ctrl & ~(ECC_CTRL_VIEW_MASK | l1_ecc_ctrl_irq_enables | ECC_CTRL_COUNTS_CLR | ECC_CTRL_IRQ_CLR)) {
        return;
    }
    // Only once ECC_CTRL is ours: the clear below drops the errors the flush raises.
    flush_l1_ecc_error_banks();
    // Arm in this order: clear stale state, enable the ECC sources, install the handler, and enable BRISC at the
    // PIC last. Only that last write lets BRISC take IRQ 3, so the handler is always installed first (both PIC
    // writes land in order), and an ECC error raised before it stays latched until then.

    // Clear the counts, the last error and the IRQ.
    *ecc_ctrl = ECC_CTRL_COUNTS_CLR | ECC_CTRL_IRQ_CLR;
    *ecc_ctrl = 0;
    *ecc_ctrl = l1_ecc_ctrl_armed;
    asm volatile("fence" ::: "memory");
    RISC_PIC_INT_PCS[pic_num_sw_ints + pic_hw_int_err] = reinterpret_cast<uint32_t>(l1_ecc_irq_entry);
    // Only BRISC takes IRQ 3. NCRISC needs no masking: it is still in soft reset here, which holds its PIC
    // enables at 0, and nothing sets them later. Of the IRQ 3 sources, only the L1 DBE and the NoC errors (off at the
    // NIU, NIU_CFG_0[11:9]) are armed.
    *RISC_PIC_BRISC_HW_INT_EN |= 1u << pic_hw_int_err;
#endif
}

void device_setup() {
    instrn_buf[0] = core.instrn_buf_base(0);
    instrn_buf[1] = core.instrn_buf_base(1);
    instrn_buf[2] = core.instrn_buf_base(2);

    pc_buf[0] = core.pc_buf_base(0);
    pc_buf[1] = core.pc_buf_base(1);
    pc_buf[2] = core.pc_buf_base(2);

    volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);

    // FIXME MT: enable later
    // enable_power_management();

#ifdef ARCH_BLACKHOLE
    // Disable DEST CG
    *((volatile uint32_t*)RISCV_DEBUG_REG_DEST_CG_CTRL) = 0;
#endif

    WRITE_REG(RISCV_TDMA_REG_CLK_GATE_EN, 0x3f);  // Enable clock gating

    noc_set_active_instance(0);
    uint32_t niu_cfg0 = noc_get_cfg_reg(NIU_CFG_0);
    noc_set_cfg_reg(NIU_CFG_0, niu_cfg0 | 0x1);
    uint32_t router_cfg0 = noc_get_cfg_reg(ROUTER_CFG_0);
    noc_set_cfg_reg(ROUTER_CFG_0, router_cfg0 | 0x1);

    noc_set_active_instance(1);
    uint32_t niu_cfg1 = noc_get_cfg_reg(NIU_CFG_0);
    noc_set_cfg_reg(NIU_CFG_0, niu_cfg1 | 0x1);
    uint32_t router_cfg1 = noc_get_cfg_reg(ROUTER_CFG_0);
    noc_set_cfg_reg(ROUTER_CFG_0, router_cfg1 | 0x1);
    noc_set_active_instance(0);

    set_deassert_addresses();

    wzeromem(MEM_ZEROS_BASE, MEM_ZEROS_SIZE);

    // Invalidate tensix icache for all 4 risc cores
    cfg_regs[RISCV_IC_INVALIDATE_InvalidateAll_ADDR32] =
        RISCV_IC_BRISC_MASK | RISCV_IC_TRISC_ALL_MASK | RISCV_IC_NCRISC_MASK;

#ifdef RISC_PREFETCH_CTRL_VALUE
    // The I$ prefetchers reset to off. This is a global config register, so one write at boot covers every launch.
    cfg_regs[RISC_PREFETCH_CTRL_Enable_Trisc_ADDR32] = RISC_PREFETCH_CTRL_VALUE;
#endif

    // Clear destination registers
    core.ex_zeroacc(instrn_buf[0]);

    // Enable CC stack
    core.ex_encc(instrn_buf[0]);

    // Set default sfpu constant register state
    core.ex_load_const(instrn_buf[0]);

    // Enable ECC scrubber
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Enable_RMW, 1);
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Scrub_On_Error_RMW, 1);
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Delay_RMW, 0x100);

    core.initialize_tensix_semaphores(instrn_buf[0]);

    // // unpacker semaphore
    // core.ex_sem_init(semaphore::UNPACK_MISC, 1, 1, instrn_buf[0]);

    // // unpacker sync semaphore
    // core.ex_sem_init(semaphore::UNPACK_SYNC, 2, 0, instrn_buf[0]);

    // // config state semaphore
    // core.ex_sem_init(semaphore::CFG_STATE_BUSY, MAX_CONFIG_STATES, 0, instrn_buf[0]);
}

inline void deassert_ncrisc_trisc() {
    // Below sets ncrisc to go so we can wait until it is cleared on first iteration
    subordinate_sync->all = RUN_SYNC_MSG_ALL_INIT;

    // Bring ncrisc/triscs out of reset
    deassert_all_reset();
}

// Waits until the messages BRISC has stored to subordinate_sync, the last of them to `last`, have reached L1. A load
// waits for an earlier store only if it starts at the same address on Wormhole (overlapping is enough on Blackhole),
// so this loads back the last byte stored, and using the value waits for the load. subordinate_sync's bytes share
// one 16-byte column, whose stores reach L1 in program order, so the earlier ones have landed too
// (tt-isa-documentation BabyRISCV/MemoryOrdering.md).
inline void wait_for_sync_stores(volatile tt_l1_ptr uint8_t* last) {
    uint32_t landed;
    asm volatile("lbu %[landed], 0(%[last])\n\tand x0, x0, %[landed]"
                 : [landed] "=r"(landed)
                 : [last] "r"(last)
                 : "memory");
}

// Wakes the TRISCs in `trisc_mask` (bit i = TRISCi), which park on their PC buffers (trisc.cc). The push only wakes
// them, and they then read subordinate_sync, so call this once the message stored there has landed
// (wait_for_sync_stores()): a PC buffer write isn't ordered after earlier L1 stores (BabyRISCV/PCBufs.md).
inline void wake_triscs(uint32_t trisc_mask) {
    for (uint32_t trisc = 0; trisc < 3; trisc++) {
        if (trisc_mask & (1u << trisc)) {
            *pc_buf[trisc] = 0;
        }
    }
}

// TRISC0 parks once idle only on Blackhole, where a parked TRISC's clock gater stops its clock. On Wormhole the clock
// keeps running, so parking TRISC0 would save nothing and its wake path costs launch latency; TRISC0 keeps polling
// there. Defined the same in brisc.cc and trisc.cc.
#if defined(ARCH_BLACKHOLE)
constexpr bool TRISC0_PARKS_WHEN_IDLE = true;
#else
constexpr bool TRISC0_PARKS_WHEN_IDLE = false;
#endif

// Pushes TRISC0's PC buffer if TRISC0 is parked. Call once the message to TRISC0 has landed (wait_for_sync_stores()):
// TRISC0 sets mailboxes->trisc0_parked and then checks for a message, so one of the two sides sees the other's store.
inline void wake_trisc0_if_parked() {
    invalidate_l1_cache();
    if (mailboxes->trisc0_parked) {
        *pc_buf[0] = 0;
    }
}

inline void run_triscs(uint32_t enables) {
    // Wait for init_sync_registers to complete. TRISC0 polls for the request while launches keep coming, so it is
    // done by now or about to be. Where TRISC0 parks once idle, it may instead have parked without seeing the
    // request, having set trisc0_parked first, so after a wait far longer than the request takes, wake it. Checking
    // here rather than with the request keeps the load-back off the end of every launch (+45 ns per traced
    // single-core launch on Blackhole), and only after the wait keeps it off launches that find TRISC0 still busy
    // (checking at once cost +11 ns per traced single-core launch, measured on Wormhole).
    [[maybe_unused]] uint32_t wait_polls = 0;
    while (subordinate_sync->trisc0 != RUN_SYNC_MSG_DONE) {
        if constexpr (TRISC0_PARKS_WHEN_IDLE) {
            constexpr uint32_t WAIT_POLLS_BEFORE_WAKE = 128;
            if (++wait_polls == WAIT_POLLS_BEFORE_WAKE) {
                wait_for_sync_stores(&subordinate_sync->trisc0);
                wake_trisc0_if_parked();
            }
        }
        invalidate_l1_cache();
    }

    if (enables & (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::MATH0))) {
        subordinate_sync->trisc0 = RUN_SYNC_MSG_GO;
        subordinate_sync->trisc1 = RUN_SYNC_MSG_GO;
        subordinate_sync->trisc2 = RUN_SYNC_MSG_GO;
        // TRISC1 and TRISC2 are parked; TRISC0 polls while launches keep coming (trisc.cc).
        wait_for_sync_stores(&subordinate_sync->trisc2);
        wake_triscs(0b110);
        if constexpr (TRISC0_PARKS_WHEN_IDLE) {
            wake_trisc0_if_parked();
        }
    }
}

inline void start_ncrisc_kernel_run_early(uint32_t enables) {
    // On Wormhole, start_ncrisc_kernel_run will reset NCRISC to start the
    // kernel running. We delay it until later to give the NCRISC time to load
    // CBs before we wait on it.
#if !defined(ARCH_WORMHOLE)
    if (enables & (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM1))) {
        subordinate_sync->dm1 = RUN_SYNC_MSG_GO;
    }
#endif
}

inline void start_ncrisc_kernel_run(uint32_t enables) {
#if defined(ARCH_WORMHOLE)
    if (enables & (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM1))) {
        // The NCRISC behaves badly if it jumps from L1 to IRAM, so instead halt it and then reset it to the IRAM
        // address it provides.
        while (subordinate_sync->dm1 != RUN_SYNC_MSG_WAITING_FOR_RESET);
        subordinate_sync->dm1 = RUN_SYNC_MSG_GO;
        volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);
        cfg_regs[NCRISC_RESET_PC_PC_ADDR32] = mailboxes->ncrisc_halt.resume_addr;
        assert_just_ncrisc_reset();
        // Wait a bit to ensure NCRISC has time to actually reset (otherwise it
        // may just continue where it left off). This wait value was chosen
        // empirically.
        riscv_wait(5);
        deassert_all_reset();
    }
#endif
}

inline void wait_ncrisc_trisc() { wait_subordinates_done(subordinate_sync); }

// A TRISC0 that parked without seeing this request is woken at the next launch (run_triscs).
inline void trigger_sync_register_init() { subordinate_sync->trisc0 = RUN_SYNC_MSG_INIT_SYNC_REGISTERS; }

inline void barrier_remote_cb_interface_setup(uint8_t noc_index, uint32_t noc_mode, uint32_t end_cb_index) {
#if defined(ARCH_BLACKHOLE)
    // cq_dispatch does not update noc transaction counts so skip this barrier on the dispatch core
    if (end_cb_index != NUM_CIRCULAR_BUFFERS) {
        WAYPOINT("NABW");
        if (noc_mode == DM_DYNAMIC_NOC) {
            do {
                invalidate_l1_cache();
            } while (!ncrisc_dynamic_noc_nonposted_atomics_flushed(noc_index));
        } else {
            while (!ncrisc_noc_nonposted_atomics_flushed(noc_index));
        }
        invalidate_l1_cache();
        WAYPOINT("NABD");
    }
#endif
}

int main() {
    configure_csr();
    WAYPOINT("I");

    do_crt1((uint32_t*)MEM_BRISC_INIT_LOCAL_L1_BASE_SCRATCH);

    noc_bank_table_init(MEM_BANK_TO_NOC_SCRATCH);
#ifdef ARCH_BLACKHOLE
    tensor_prefetcher_signal_table_init(MEM_BANK_TO_NOC_SCRATCH);
#endif
    noc_worker_logical_to_virtual_map_init(MEM_LOGICAL_TO_VIRTUAL_SCRATCH);

    mailboxes->launch_msg_rd_ptr = 0;  // Initialize the rdptr to 0
    noc_index = 0;
    my_logical_x_ = mailboxes->core_info.absolute_logical_x;
    my_logical_y_ = mailboxes->core_info.absolute_logical_y;

    risc_init();
    device_setup();
    arm_l1_ecc_halt();
    DEVICE_PRINT_INITIALIZE_LOCK();

    // Set ncrisc's resume address to 0 so we know when ncrisc has overwritten it
    mailboxes->ncrisc_halt.resume_addr = 0;
    deassert_ncrisc_trisc();

    // Wait for all cores to be finished initializing before reporting initialization done.
    wait_ncrisc_trisc();
    clear_go_messages(mailboxes->go_messages);

    // Initialize the NoCs to a safe state
    // This ensures if we send any noc txns without running a kernel setup are valid
    // ex. Immediately after starting, we send a RUN_MSG_RESET_READ_PTR signal
    noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    noc_local_state_init(noc_index);
    noc_clear_all_packet_tags();
    trigger_sync_register_init();

    DeviceProfilerInit();
    while (1) {
        WAYPOINT("GW");
        uint8_t go_message_signal = RUN_MSG_DONE;
        // kernel_configs.preload is last in the launch message. so other data is
        // valid by the time it's set. All multicast data from the dispatcher is
        // written in order, so it will arrive in order. We also have a barrier
        // before mcasting the launch message (as a hang workaround), which
        // ensures that the unicast data will also have been received.
        // The go message is looked up again on every pass: a sub-device reconfigure rewrites go_message_index, and a
        // reset moves the launch message read pointer, while this core waits here.
        volatile tt_l1_ptr go_msg_t* go_message;
        while (
            ((go_message_signal = (go_message = current_go_message(mailboxes))->signal) != RUN_MSG_GO) &&
            !(mailboxes->launch[mailboxes->launch_msg_rd_ptr].kernel_config.preload & DISPATCH_ENABLE_FLAG_PRELOAD)) {
            invalidate_l1_cache();
            __builtin_riscv_pause();  // waiting; see trisc.cc
            // While the go signal for kernel execution is not sent, check if the worker was signalled
            // to reset its launch message read pointer.
            if (go_message_signal == RUN_MSG_RESET_READ_PTR_FROM_HOST) {
                // The host writes this into slot 0 and then overwrites it with the next go.
                mailboxes->launch_msg_rd_ptr = 0;
            } else if (go_message_signal == RUN_MSG_RESET_READ_PTR || go_message_signal == RUN_MSG_REPLAY_TRACE) {
                if (go_message_signal == RUN_MSG_REPLAY_TRACE) {
                    DeviceIncrementTraceCount();
                    DeviceTraceOnlyProfilerInit();
                }
                // Querying the noc_index is safe here, since the RUN_MSG_RESET_READ_PTR go signal is currently
                // guaranteed to only be seen after a RUN_MSG_GO signal, which will set the noc_index to a valid
                // value. For future proofing, the noc_index value is initialized to 0, to ensure an invalid NOC txn
                // is not issued.
                uint64_t dispatch_addr = calculate_dispatch_addr(go_message);
                // Free the slot the reset arrived in before the dispatcher, seeing the ack, sends the next go.
                go_message->signal = RUN_MSG_DONE;
                mailboxes->launch_msg_rd_ptr = 0;
                // Notify dispatcher that this has been done
                DEBUG_SANITIZE_NOC_ADDR(noc_index, dispatch_addr, 4);
                notify_dispatch_core_done(dispatch_addr, noc_index);
            }
        }

        WAYPOINT("GD");

        {
            // Only include this iteration in the device profile if the launch message is valid. This is because all
            // workers get a go signal regardless of whether they're running a kernel or not. We don't want to profile
            // "invalid" iterations.
            DeviceZoneScopedMainN("BRISC-FW");
            uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
            launch_msg_t* launch_msg_address = &(mailboxes->launch[launch_msg_rd_ptr]);
            DeviceValidateProfiler(launch_msg_address->kernel_config.enables);
            DeviceZoneSetCounter(launch_msg_address->kernel_config.host_assigned_id);

            uint32_t reload_stage = 0;
            uint32_t reload_round = 0;
            do {
                uint32_t enables = launch_msg_address->kernel_config.enables;
                // Trigger the NCRISC to start loading CBs and IRAM as soon as possible.
                if (enables &
                    (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM1))) {
                    subordinate_sync->dm1 = RUN_SYNC_MSG_LOAD;
                }
                // Copies from L1 to IRAM on chips where NCRISC has IRAM
                uint32_t kernel_config_base =
                    firmware_config_init(mailboxes, ProgrammableCoreType::TENSIX, internal_::get_hw_thread_idx());
                // Invalidate the i$ now the kernels have loaded and before running
                volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);
                cfg_regs[RISCV_IC_INVALIDATE_InvalidateAll_ADDR32] =
                    RISCV_IC_BRISC_MASK | RISCV_IC_TRISC_ALL_MASK | RISCV_IC_NCRISC_MASK;

#ifdef DEBUG_CHECKPOINT_ENABLED
                debug_checkpoint_init(enables);
#endif
                // The tile counter windows open before any core of the launch can issue a request.
                TileCountersBegin();
                run_triscs(enables);

                noc_index = launch_msg_address->kernel_config.brisc_noc_id;
                noc_mode = launch_msg_address->kernel_config.brisc_noc_mode;
                my_relative_x_ = my_logical_x_ - launch_msg_address->kernel_config.sub_device_origin_x;
                my_relative_y_ = my_logical_y_ - launch_msg_address->kernel_config.sub_device_origin_y;

                // re-initialize the NoCs
                uint8_t cmd_buf;
                if (noc_mode == DM_DEDICATED_NOC) {
                    if (prev_noc_mode != noc_mode) {
                        noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
                    }
#ifdef ARCH_BLACKHOLE
                    // Need to add this to allow adding barrier after setup_remote_cb_interfaces
                    noc_local_state_init(noc_index);
#endif
                    cmd_buf = BRISC_AT_CMD_BUF;
                } else {
                    if (prev_noc_mode != noc_mode) {
                        dynamic_noc_init();
                    }
                    dynamic_noc_local_state_init();
                    cmd_buf = DYNAMIC_NOC_BRISC_AT_CMD_BUF;
                }
                prev_noc_mode = noc_mode;

                uint32_t tt_l1_ptr* cb_l1_base =
                    (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg_address->kernel_config.local_cb_offset);
                // Before either data movement kernel can issue on a NOC.
                CLEAR_NOC_CMD_BUF_USAGE_FOR_WATCHER();
                start_ncrisc_kernel_run_early(enables);

                // Run the BRISC kernel
                WAYPOINT("R");
                int index = static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM0);
                if (enables & (1u << index)) {
                    // Split 64-bit CB mask into 32-bit halves for efficient RISC-V processing
                    // Wormhole: lower half only (TRISC memory constraint), Blackhole: both halves

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_CB_SANITIZE)
                    // Zero all CB interfaces so stale entries from previous programs
                    // don't cause false positives in the CB sanitize check.
                    for (uint32_t i = 0; i < NUM_CIRCULAR_BUFFERS; i++) {
                        get_local_cb_interface(i).fifo_size = 0;
                    }
#endif
                    uint64_t local_cb_mask = launch_msg_address->kernel_config.local_cb_mask;
                    uint32_t local_cb_mask_low = static_cast<uint32_t>(local_cb_mask & 0xFFFFFFFFULL);
                    setup_local_cb_read_write_interfaces<true, true, false, false>(cb_l1_base, 0, local_cb_mask_low);
#ifdef ARCH_BLACKHOLE
                    uint32_t local_cb_mask_upper = static_cast<uint32_t>(local_cb_mask >> 32);
                    setup_local_cb_read_write_interfaces<true, true, false, false>(cb_l1_base, 32, local_cb_mask_upper);
#endif
                    cb_l1_base =
                        (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg_address->kernel_config.remote_cb_offset);
                    uint32_t end_cb_index = launch_msg_address->kernel_config.min_remote_cb_start_index;
                    experimental::setup_remote_cb_interfaces<true>(
                        cb_l1_base, end_cb_index, noc_index, noc_mode, true, cmd_buf);
                    barrier_remote_cb_interface_setup(noc_index, noc_mode, end_cb_index);
                    start_ncrisc_kernel_run(enables);
                    uint32_t kernel_lma =
                        (kernel_config_base + launch_msg_address->kernel_config.kernel_text_offset[index]);
                    auto stack_free = reinterpret_cast<uint32_t (*)()>(kernel_lma)();
                    record_stack_usage(stack_free);
                } else {
#if defined(PROFILE_KERNEL)
                    // This was not initialized in the kernel
                    // Currently FW does not issue a barrier except when using profiler
                    if (noc_mode == DM_DEDICATED_NOC) {
                        noc_local_state_init(noc_index);
                    }
#endif
                    // Brisc is responsible for issuing any noc cmds needed when initializing remote cbs
                    // So have brisc setup remote cb interfaces even when brisc is not in use
                    if (launch_msg_address->kernel_config.enables) {
                        cb_l1_base = (uint32_t tt_l1_ptr*)(kernel_config_base +
                                                           launch_msg_address->kernel_config.remote_cb_offset);
                        uint32_t end_cb_index = launch_msg_address->kernel_config.min_remote_cb_start_index;
                        experimental::setup_remote_cb_interfaces<true>(
                            cb_l1_base, end_cb_index, noc_index, noc_mode, true, cmd_buf);
                        barrier_remote_cb_interface_setup(noc_index, noc_mode, end_cb_index);
                    }
                    start_ncrisc_kernel_run(enables);
                    wait_for_go_message();
                }
                WAYPOINT("D");

                wait_ncrisc_trisc();

                // BRISC stops and reads perf counters after TRISCs finish (BRISC has NOC access for DRAM push).
                StopPerfCounters();
                ReadPerfCounters(enables);

                trigger_sync_register_init();

                if constexpr (ASSERT_ENABLED) {
                    if (noc_mode == DM_DYNAMIC_NOC) {
                        WAYPOINT("NKFW");
                        // Assert that no noc transactions are outstanding, to ensure that all reads and writes have
                        // landed and the NOC interface is in a known idle state for the next kernel.
                        invalidate_l1_cache();
                        for (int noc = 0; noc < NUM_NOCS; noc++) {
                            ASSERT(ncrisc_dynamic_noc_reads_flushed(noc));
                            ASSERT(ncrisc_dynamic_noc_nonposted_writes_sent(noc));
                            ASSERT(ncrisc_dynamic_noc_nonposted_writes_flushed(noc));
                            ASSERT(ncrisc_dynamic_noc_nonposted_atomics_flushed(noc));
                            ASSERT(ncrisc_dynamic_noc_posted_writes_sent(noc));
                            ASSERT(ncrisc_noc_packet_tags_cleared(noc), DebugAssertNCriscNOCPacketTagClearedTripped);
#ifdef ARCH_BLACKHOLE
                            // dynamic_noc_init only re-zeros MID on a noc mode change, so PCIe routing left
                            // by one dynamic kernel reaches the next one. Every RISC has finished here, so
                            // no command buffer should still hold it. Buffers alias in this mode, hence all
                            // four rather than a per-RISC subset.
                            for (uint32_t cmd_buf = 0; cmd_buf < NUM_NOC_CMD_BUFS; cmd_buf++) {
                                ASSERT(noc_cmd_buf_mid_clear(noc, cmd_buf), DebugAssertNocMidNotClearedTripped);
                            }
#endif
                        }
                        WAYPOINT("NKFD");
                    }
                }

#if defined(PROFILE_KERNEL)
                if (noc_mode == DM_DYNAMIC_NOC) {
                    // re-init for profiler to able to run barrier in dedicated noc mode
                    noc_local_state_init(noc_index);
                }
#endif

            } while (reload_next_stage(launch_msg_address, reload_stage, reload_round));

            // Look the go message up again: a preloaded launch can leave the wait loop holding the row from before a
            // sub-device reconfigure, and its go then arrives on the new row.
            go_message = current_go_message(mailboxes);
            go_message->signal = RUN_MSG_DONE;
            DEVICE_PRINT_KERNEL_FINISHED();

            // Notify dispatcher core that tensix has completed running kernels, if the launch_msg was populated
            if (launch_msg_address->kernel_config.mode == DISPATCH_MODE_DEV) {
                // Set launch message to invalid, so that the next time this slot is encountered, kernels are only run
                // if a valid launch message is sent.
                launch_msg_address->kernel_config.enables = 0;
                launch_msg_address->kernel_config.preload = 0;
                uint64_t dispatch_addr = calculate_dispatch_addr(go_message);
                DEBUG_SANITIZE_NOC_ADDR(noc_index, dispatch_addr, 4);
                // Only executed if watcher is enabled. Ensures that we don't report stale data due to invalid launch
                // messages in the ring buffer. Must be executed before the atomic increment, as after that the launch
                // message is no longer owned by us.
                CLEAR_PREVIOUS_LAUNCH_MESSAGE_ENTRY_FOR_WATCHER();
                notify_dispatch_core_done(dispatch_addr, noc_index);
                mailboxes->launch_msg_rd_ptr = (launch_msg_rd_ptr + 1) & (launch_msg_buffer_num_entries - 1);
            }
        }
    }

    return 0;
}
