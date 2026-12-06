// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "barrier.h"
#include "ckernel.h"
#include "perf.h" // the PERF_COUNTERS_* L1 region constants
// START_PERF_MEASURE expands to ZONE_SCOPED, so the zone layer must be in scope here; self-guarded on LLK_PROFILER.
#include "profiler.h"

// Counter inventory, register map and register primitives are shared with the metal profiler. On Quasar
// bank_regs() defaults to the TRISC-local window, so every thread reaches the block of its own NEO.
#include <array>

#include "perf_counters/hw.h"
#include "perf_counters/inventory.h"
#include "perf_counters/registers.h"

// Optional families next to PERF_COUNTERS_COMPILED: LLK_PERF_RISCV_PMC (per zone, each TRISC), LLK_PERF_NOC_GROUPS and
// LLK_PERF_ROUTER_OPTION (per launch, BRISC); the arch checks below follow what each arch has.
#if defined(LLK_PERF_RISCV_PMC)
#ifndef LLK_PERF_RISCV_EV3
#define LLK_PERF_RISCV_EV3 0
#endif
#ifndef LLK_PERF_RISCV_EV4
#define LLK_PERF_RISCV_EV4 0
#endif
#include "perf_counters/riscv_pmc_hw.h"
#endif
#if defined(LLK_PERF_NOC_GROUPS) || defined(LLK_PERF_ROUTER_OPTION)
#if defined(ARCH_QUASAR)
#error "LLK_PERF_NOC_GROUPS and LLK_PERF_ROUTER_OPTION: on Quasar the tile's NoC registers are read from a data-movement core, which the harness does not start"
#endif
#endif
#if defined(LLK_PERF_NOC_GROUPS)
#include "perf_counters/noc_counters_hw.h"
#endif
#if defined(LLK_PERF_ROUTER_OPTION)
#include "perf_counters/router_counters_hw.h"
#endif

namespace llk_perf
{

// Both builds, before the TRISCs run, as metal's firmware does before each kernel: zero the debug feature chicken bits
// (L1 arbitration among them) an earlier program may have left set. Not counter work.
inline void clear_debug_features()
{
#if !defined(TT_METAL_TTSIM)
    llk::perf::clear_debug_feature_disable();
#endif
}

// Counters on (PERF_COUNTERS_COMPILED, set only by --enable-perf-counters builds) counts the zones the host names for a
// launch. Counters off compiles no counter code: a zone keeps only its rendezvous, the same barriers in both builds.
#if defined(PERF_COUNTERS_COMPILED)

using llk::perf::Bank;
using llk::perf::PerfCounterType;

constexpr std::uint32_t PERF_COUNTERS_MAX_ZONES = 8;
constexpr std::uint32_t SYNC_ZONE_COMPLETE      = 0xFFu; // written after readout; host polls for it

// A zone block: the Tensix bank cycles and counts, 40 bytes of sync, then one RISC-V monitor block per thread.
constexpr std::uint32_t PERF_COUNTERS_ZONE_DATA_BYTES   = (PERF_COUNTERS_BANK_CYCLES_WORDS + PERF_COUNTERS_DATA_WORDS) * 4;
constexpr std::uint32_t PERF_COUNTERS_RISCV_ZONE_OFFSET = PERF_COUNTERS_ZONE_DATA_BYTES + 40;
constexpr std::uint32_t PERF_COUNTERS_RISCV_BYTES       = PERF_COUNTERS_RISCV_THREADS * PERF_COUNTERS_RISCV_THREAD_WORDS * 4;
constexpr std::uint32_t PERF_COUNTERS_ZONE_SIZE         = PERF_COUNTERS_RISCV_ZONE_OFFSET + PERF_COUNTERS_RISCV_BYTES;

// A thread's RISC-V monitor block in words; cycles and instret hold the window start until it ends, then the deltas.
constexpr std::uint32_t RISCV_WORD_FLAG    = 0;
constexpr std::uint32_t RISCV_WORD_EVENT3  = 1;
constexpr std::uint32_t RISCV_WORD_EVENT4  = 2;
constexpr std::uint32_t RISCV_WORD_CYCLES  = 3;
constexpr std::uint32_t RISCV_WORD_INSTRET = 4;
constexpr std::uint32_t RISCV_WORD_PMC3    = 5;
constexpr std::uint32_t RISCV_WORD_PMC4    = 6;

constexpr std::uint32_t PERF_COUNTERS_SHARED_CONFIG_ADDR = PERF_COUNTERS_BASE_ADDR;
constexpr std::uint32_t PERF_COUNTERS_ZONES_BASE         = PERF_COUNTERS_BASE_ADDR + PERF_COUNTERS_CONFIG_WORDS * 4;

constexpr std::uint32_t perf_counters_zone_data_addr(std::uint32_t zone)
{
    return PERF_COUNTERS_ZONES_BASE + zone * PERF_COUNTERS_ZONE_SIZE;
}

constexpr std::uint32_t perf_counters_riscv_slot_addr(std::uint32_t zone, std::uint32_t thread)
{
    return perf_counters_zone_data_addr(zone) + PERF_COUNTERS_RISCV_ZONE_OFFSET + thread * PERF_COUNTERS_RISCV_THREAD_WORDS * 4;
}

// +0 holds the SYNC_ZONE_COMPLETE flag the host polls.
constexpr std::uint32_t perf_counters_sync_ctrl_addr(std::uint32_t zone)
{
    return perf_counters_zone_data_addr(zone) + PERF_COUNTERS_ZONE_DATA_BYTES;
}

// +4 of the zone 0 sync block: the frozen zone still waiting for its readout, stored as zone + 1 so 0 means none.
constexpr std::uint32_t PERF_COUNTERS_PENDING_ZONE_ADDR = perf_counters_sync_ctrl_addr(0) + 4;

// Quasar's launch word (it has no stream registers): the word after the zone blocks.
constexpr std::uint32_t PERF_COUNTERS_LAUNCH_WORD_ADDR = PERF_COUNTERS_ZONES_BASE + PERF_COUNTERS_MAX_ZONES * PERF_COUNTERS_ZONE_SIZE;

// The launch block after the launch word: NoC flag and group mask, router flag and option, then the NoC and router values.
constexpr std::uint32_t PERF_COUNTERS_LAUNCH_BLOCK_ADDR = PERF_COUNTERS_LAUNCH_WORD_ADDR + 4;
constexpr std::uint32_t TILE_WORD_NOC_FLAG              = 0;
constexpr std::uint32_t TILE_WORD_NOC_SELECT            = 1;
constexpr std::uint32_t TILE_WORD_ROUTER_FLAG           = 2;
constexpr std::uint32_t TILE_WORD_ROUTER_SELECT         = 3;
constexpr std::uint32_t TILE_WORD_NOC_VALUES            = 4;
constexpr std::uint32_t TILE_WORD_ROUTER_VALUES         = TILE_WORD_NOC_VALUES + PERF_COUNTERS_TILE_VALUE_WORDS;
constexpr std::uint32_t PERF_COUNTERS_LAYOUT_END        = PERF_COUNTERS_LAUNCH_BLOCK_ADDR + PERF_COUNTERS_LAUNCH_BLOCK_WORDS * 4;
static_assert(TILE_WORD_ROUTER_VALUES + PERF_COUNTERS_TILE_VALUE_WORDS == PERF_COUNTERS_LAUNCH_BLOCK_WORDS, "launch block layout");

// A literal because BRISC has no llk_profiler namespace; the LLK_PROFILER section asserts it symbolically.
static_assert(PERF_COUNTERS_LAYOUT_END <= 0x16AFF0u, "Perf counter L1 layout overflows into the profiler region");

// On-wire bank IDs are llk::perf::Bank; the order is a contract with the host.
constexpr std::uint32_t COUNTER_BANK_COUNT = llk::perf::NUM_BANKS;

// Unbounded, a corrupt config word would hang every thread and surface only as TENSIX TIMED OUT.
constexpr std::uint32_t MODE_REG_POLL_LIMIT = 1024;
// On Quasar, TRISCs access the local debug-reg window directly; RISC-V store-then-load ordering guarantees the
// mode register read sees the written value, so one attempt is sufficient and the poll cost is O(1) per slot.
#if defined(ARCH_QUASAR)
constexpr std::uint32_t SELECT_POLL_LIMIT = 1;
#else
constexpr std::uint32_t SELECT_POLL_LIMIT = MODE_REG_POLL_LIMIT;
#endif
// Stored when the mode register never confirms the selection: a stale count would look plausible, 2^32-1 does not.
constexpr std::uint32_t COUNTER_SELECT_MISSED = 0xFFFFFFFFu;
constexpr std::uint32_t COUNTER_SLOT_COUNT    = PERF_COUNTERS_CONFIG_WORDS;

constexpr std::uint32_t PERF_CFG_VALID_BIT     = 1u << 31; // bit 31: slot active
constexpr std::uint32_t PERF_CFG_L1_MUX_SHIFT  = 17;       // bits 19:17
constexpr std::uint32_t PERF_CFG_L1_MUX_MASK   = 0x7u;
constexpr std::uint32_t PERF_CFG_COUNTER_SHIFT = 8; // bits 16:8 (9-bit counter_sel)
constexpr std::uint32_t PERF_CFG_COUNTER_MASK  = 0x1FFu;
constexpr std::uint32_t PERF_CFG_BANK_MASK     = 0xFFu; // bits 7:0

// The arch header is the authority and L1_MUX_MASK arrives already shifted (0 on Quasar, which has no L1 mux).
constexpr std::uint32_t PERF_L1_MUX_MAX = llk::perf::L1_MUX_MASK >> llk::perf::L1_MUX_SHIFT;

#if defined(ARCH_QUASAR)
// No L1 counter bank: slot 3 carries the l1_client CSR instead. -1 leaves it out; otherwise subport*8 + event, the
// selection metal takes in bits 16-24 of TT_METAL_PROFILE_PERF_COUNTERS.
#ifndef LLK_PERF_L1_CLIENT_SEL
#define LLK_PERF_L1_CLIENT_SEL (-1)
#endif
constexpr int L1_CLIENT_SEL      = LLK_PERF_L1_CLIENT_SEL;
constexpr bool L1_CLIENT_ENABLED = L1_CLIENT_SEL >= 0;
static_assert(
    !L1_CLIENT_ENABLED || llk::perf::l1_client_selection_is_valid(static_cast<std::uint32_t>(L1_CLIENT_SEL)),
    "LLK_PERF_L1_CLIENT_SEL is subport*8 + event below 296 with event not 0; THCON events 1-3 alias selections 1-3");
#endif

constexpr std::uint32_t _perf_cfg(std::uint8_t bank, std::uint16_t cid, std::uint8_t mux = 0)
{
    return PERF_CFG_VALID_BIT | (static_cast<std::uint32_t>(mux & PERF_CFG_L1_MUX_MASK) << PERF_CFG_L1_MUX_SHIFT) |
           (static_cast<std::uint32_t>(cid & PERF_CFG_COUNTER_MASK) << PERF_CFG_COUNTER_SHIFT) | static_cast<std::uint32_t>(bank);
}

// bank_regs() hands out a reference into a table on tt-1xx and a value (offset plus window) on Quasar; use this
// alias for every local so each arch keeps its own form.
#if defined(ARCH_QUASAR)
using BankRegsRef = llk::perf::BankRegs;
#else
using BankRegsRef = const llk::perf::BankRegs&;
#endif

// Only 8 physical L1 counters exist, and the mux selects which group feeds them while they count,
// not at read time, so a run sees one group and the groups have to be swept across runs.
#ifndef LLK_PERF_L1_MUX_GROUP
#define LLK_PERF_L1_MUX_GROUP 0
#endif

constexpr std::uint8_t L1_MUX_GROUP = LLK_PERF_L1_MUX_GROUP;

#if defined(ARCH_QUASAR)
constexpr std::uint32_t l1_group_size(std::uint8_t)
{
    return L1_CLIENT_ENABLED ? 1u : 0u;
}
#else
constexpr std::uint32_t l1_group_size(std::uint8_t mux)
{
    return llk::perf::table_for(Bank::L1, mux).size;
}

static_assert(L1_MUX_GROUP <= PERF_L1_MUX_MAX, "LLK_PERF_L1_MUX_GROUP does not fit this architecture's PERF_CNT_MUX_CTRL mux field");
static_assert(L1_MUX_GROUP < llk::perf::L1_MUX_POSITIONS, "LLK_PERF_L1_MUX_GROUP is past the L1 mux positions this architecture decodes");
static_assert(l1_group_size(L1_MUX_GROUP) > 0, "LLK_PERF_L1_MUX_GROUP selects an L1 mux group this architecture does not expose");
#endif

constexpr std::uint32_t builtin_counter_count()
{
    return llk::perf::table_for(Bank::INSTRN_THREAD).size + llk::perf::table_for(Bank::FPU).size + llk::perf::table_for(Bank::TDMA_UNPACK).size +
           llk::perf::table_for(Bank::TDMA_PACK).size + l1_group_size(L1_MUX_GROUP);
}

// Fixed order, matched by the readout: INSTRN, FPU, TDMA_UNPACK, TDMA_PACK, selected L1 group.
constexpr std::array<std::uint32_t, builtin_counter_count()> build_builtin_config()
{
    std::array<std::uint32_t, builtin_counter_count()> cfg {};
    std::uint32_t k = 0;
    const auto emit = [&](Bank bank, std::uint8_t mux)
    {
        const llk::perf::Table table = llk::perf::table_for(bank, mux);
        for (std::size_t i = 0; i < table.size; ++i)
        {
            cfg[k++] = _perf_cfg(static_cast<std::uint8_t>(bank), table.data[i].second, mux);
        }
    };
    emit(Bank::INSTRN_THREAD, 0);
    emit(Bank::FPU, 0);
    emit(Bank::TDMA_UNPACK, 0);
    emit(Bank::TDMA_PACK, 0);
#if defined(ARCH_QUASAR)
    if constexpr (L1_CLIENT_ENABLED)
    {
        cfg[k++] = _perf_cfg(static_cast<std::uint8_t>(Bank::L1), static_cast<std::uint16_t>(L1_CLIENT_SEL), 0);
    }
#else
    emit(Bank::L1, L1_MUX_GROUP);
#endif
    return cfg;
}

constexpr auto BUILTIN_COUNTER_CONFIG         = build_builtin_config();
constexpr std::uint32_t BUILTIN_COUNTER_COUNT = BUILTIN_COUNTER_CONFIG.size();

static_assert(BUILTIN_COUNTER_COUNT <= COUNTER_SLOT_COUNT, "Counter inventory overflows the shared config region into zone 0 data");
static_assert(COUNTER_SLOT_COUNT <= PERF_COUNTERS_DATA_WORDS, "A zone holds fewer counter counts than the shared config has slots");

// The host's word for a launch, written before it (test_config.py _write_launch_word): the zones it counts (a bit per
// zone id, 0 for none), and above them a token the readouts store with the results (at the same shift in the sync word).
constexpr std::uint32_t LAUNCH_TOKEN_SHIFT = 8;
constexpr std::uint32_t LAUNCH_ZONES_MASK  = (1u << LAUNCH_TOKEN_SHIFT) - 1;
constexpr std::uint32_t LAUNCH_WORD_MASK   = 0xFFFFFFu; // the stream registers are 24 bits wide
static_assert(LAUNCH_TOKEN_SHIFT == PERF_COUNTERS_MAX_ZONES, "one launch word bit per zone id, the token above them");
#if defined(ARCH_QUASAR)
constexpr std::uint32_t COUNTED_ZONES_REG = PERF_COUNTERS_LAUNCH_WORD_ADDR;
#else
// STREAM_SCRATCH_1 of overlay stream 0 (metal's noc_overlay_parameters.h, not included: boot.h declares names it defines)
constexpr std::uint32_t LAUNCH_WORD_OVERLAY_BASE = 0xFFB40000;
#if defined(ARCH_WORMHOLE)
constexpr std::uint32_t LAUNCH_WORD_SCRATCH_INDEX = 249;
#elif defined(ARCH_BLACKHOLE)
constexpr std::uint32_t LAUNCH_WORD_SCRATCH_INDEX = 37;
#endif
constexpr std::uint32_t COUNTED_ZONES_REG = LAUNCH_WORD_OVERLAY_BASE + LAUNCH_WORD_SCRATCH_INDEX * 4;
#endif

inline __attribute__((always_inline)) std::uint32_t launch_word()
{
#if defined(TT_METAL_TTSIM) // ttsim models no counter registers
    return 0;
#else
    return *reinterpret_cast<volatile std::uint32_t*>(COUNTED_ZONES_REG) & LAUNCH_WORD_MASK;
#endif
}

inline __attribute__((always_inline)) std::uint32_t counted_zones()
{
    return launch_word() & LAUNCH_ZONES_MASK;
}

namespace detail
{
// The launch's counted zones and each zone's arm command (START if counted, 0 = no command if not), copied once per
// kernel by load_counted_zones: every launch runs the same arm and freeze instructions.
inline std::uint32_t counted                                    = 0;
inline std::uint32_t token                                      = 0;
inline volatile std::uint32_t arm_cmds[PERF_COUNTERS_MAX_ZONES] = {};
#if defined(ARCH_QUASAR)
// The l1_client selection per zone, with the enable bit only when the zone is counted.
inline volatile std::uint32_t l1_client_cmds[PERF_COUNTERS_MAX_ZONES] = {};
#endif

// value if bit, else 0, without a branch: a branch on launch data would leave launches with different predictor state.
__attribute__((always_inline)) inline std::uint32_t when(bool bit, std::uint32_t value)
{
    return value & (0u - static_cast<std::uint32_t>(bit));
}
} // namespace detail

inline __attribute__((always_inline)) bool counts(std::uint32_t zone_id)
{
    return (detail::counted >> zone_id) & 1u;
}

// Before the kernel (trisc.cpp), in every launch.
inline void load_counted_zones()
{
    const std::uint32_t word = launch_word();
    detail::counted          = word & LAUNCH_ZONES_MASK;
    detail::token            = word >> LAUNCH_TOKEN_SHIFT;
    for (std::uint32_t zone = 0; zone < PERF_COUNTERS_MAX_ZONES; ++zone)
    {
        detail::arm_cmds[zone] = detail::when(counts(zone), llk::perf::START);
#if defined(ARCH_QUASAR)
        if constexpr (L1_CLIENT_ENABLED)
        {
            const std::uint32_t ctrl     = llk::perf::l1_client_ctrl_word(static_cast<std::uint32_t>(L1_CLIENT_SEL));
            detail::l1_client_cmds[zone] = (ctrl & ~llk::perf::L1_CLIENT_ENABLE) | detail::when(counts(zone), llk::perf::L1_CLIENT_ENABLE);
        }
#endif
    }
}

#if defined(ARCH_QUASAR)
// Route the selection and clear the counter: the l1_client CSR is clear-on-read.
inline __attribute__((always_inline)) void route_l1_client(std::uint32_t cmd)
{
    llk::perf::write(llk::perf::l1_client_regs().ctrl, cmd);
    (void)llk::perf::l1_client_read(llk::perf::l1_client_regs());
}
#endif

#if !defined(ARCH_QUASAR) // Quasar has no BRISC: the host configures its banks (counters.py)
// The bank registers the readout needs: reference period, continuous mode and the L1 mux group. Registers only: BRISC's
// reads of an L1 config before the release alone moved the TRISCs' timing.
inline void configure_hardware()
{
#if defined(TT_METAL_TTSIM) // ttsim models no counter registers
    return;
#endif
    llk::perf::configure(llk::perf::bank_regs(Bank::INSTRN_THREAD));
    llk::perf::configure(llk::perf::bank_regs(Bank::FPU));
    llk::perf::configure(llk::perf::bank_regs(Bank::TDMA_UNPACK));
    llk::perf::configure(llk::perf::bank_regs(Bank::TDMA_PACK));
    llk::perf::set_l1_mux(L1_MUX_GROUP);
    llk::perf::configure(llk::perf::bank_regs(Bank::L1));
}

#if defined(LLK_PERF_NOC_GROUPS)
constexpr std::uint32_t NOC_VALUE_COUNT = llk::perf::noc::value_count<LLK_PERF_NOC_GROUPS>();
static_assert(NOC_VALUE_COUNT != 0, "LLK_PERF_NOC_GROUPS selects no NoC counter");
static_assert(NOC_VALUE_COUNT <= PERF_COUNTERS_TILE_VALUE_WORDS, "LLK_PERF_NOC_GROUPS selects more NoC counters than the launch block holds");
#endif
#if defined(LLK_PERF_ROUTER_OPTION)
constexpr std::uint32_t ROUTER_VALUE_COUNT = llk::perf::router::value_count(LLK_PERF_ROUTER_OPTION);
static_assert((LLK_PERF_ROUTER_OPTION & ~llk::perf::router::OPTION_VALID) == 0, "LLK_PERF_ROUTER_OPTION has bits outside the router option mask");
static_assert(ROUTER_VALUE_COUNT != 0, "LLK_PERF_ROUTER_OPTION selects no router bank or virtual channel this architecture has");
static_assert(ROUTER_VALUE_COUNT <= PERF_COUNTERS_TILE_VALUE_WORDS, "LLK_PERF_ROUTER_OPTION selects more router values than the launch block holds");
static_assert(PERF_COUNTERS_TILE_VALUE_WORDS >= llk::perf::router::MAX_VALUES, "the launch block holds fewer values than the host accepts for a router option");
#endif

#if defined(LLK_PERF_NOC_GROUPS) || defined(LLK_PERF_ROUTER_OPTION)
inline volatile std::uint32_t* tile_block()
{
    return reinterpret_cast<volatile std::uint32_t*>(PERF_COUNTERS_LAUNCH_BLOCK_ADDR);
}
#endif

// The tile counters have no zone: BRISC reads them around the launch. The start readings stay in BRISC local memory so
// BRISC makes no L1 access before the release; the end readings become deltas in the launch block.
#if defined(LLK_PERF_NOC_GROUPS)
static std::uint32_t noc_start[NOC_VALUE_COUNT];
#endif
#if defined(LLK_PERF_ROUTER_OPTION)
static std::uint32_t router_start[ROUTER_VALUE_COUNT];
#endif

inline void tile_counters_begin()
{
#if defined(LLK_PERF_NOC_GROUPS)
    llk::perf::noc::capture<LLK_PERF_NOC_GROUPS>(noc_start, false);
#endif
#if defined(LLK_PERF_ROUTER_OPTION)
    llk::perf::router::capture<LLK_PERF_ROUTER_OPTION>(router_start, false);
#endif
}

inline void tile_counters_end()
{
#if defined(LLK_PERF_NOC_GROUPS)
    for (std::uint32_t i = 0; i < NOC_VALUE_COUNT; i++)
    {
        tile_block()[TILE_WORD_NOC_VALUES + i] = noc_start[i];
    }
    llk::perf::noc::capture<LLK_PERF_NOC_GROUPS>(tile_block() + TILE_WORD_NOC_VALUES, true);
    tile_block()[TILE_WORD_NOC_SELECT] = LLK_PERF_NOC_GROUPS;
    tile_block()[TILE_WORD_NOC_FLAG]   = SYNC_ZONE_COMPLETE | (launch_word() & ~LAUNCH_ZONES_MASK);
#endif
#if defined(LLK_PERF_ROUTER_OPTION)
    for (std::uint32_t i = 0; i < ROUTER_VALUE_COUNT; i++)
    {
        tile_block()[TILE_WORD_ROUTER_VALUES + i] = router_start[i];
    }
    llk::perf::router::capture<LLK_PERF_ROUTER_OPTION>(tile_block() + TILE_WORD_ROUTER_VALUES, true);
    tile_block()[TILE_WORD_ROUTER_SELECT] = LLK_PERF_ROUTER_OPTION;
    tile_block()[TILE_WORD_ROUTER_FLAG]   = SYNC_ZONE_COMPLETE | (launch_word() & ~LAUNCH_ZONES_MASK);
#endif
}

// Runs on BRISC before it releases the TRISCs. The zone arms start the counters and the readouts write the results and
// the config they used.
inline void configure_from_brisc()
{
    if (counted_zones() != 0)
    {
        configure_hardware();
        tile_counters_begin();
    }
}

// Runs on BRISC once every TRISC is done, before the host is told.
inline void finish_from_brisc()
{
    if (counted_zones() != 0)
    {
        tile_counters_end();
    }
}
#endif

#else
// Counters off: the launch hooks brisc.cpp and trisc.cpp call compile to nothing.
__attribute__((always_inline)) inline void configure_from_brisc()
{
}

__attribute__((always_inline)) inline void finish_from_brisc()
{
}

__attribute__((always_inline)) inline void load_counted_zones()
{
}

__attribute__((always_inline)) inline void read_last_zone()
{
}
#endif // PERF_COUNTERS_COMPILED

namespace detail
{
#ifndef _LLK_PERF_ZONE_ALLOCATOR_DEFINED_
#define _LLK_PERF_ZONE_ALLOCATOR_DEFINED_

constexpr std::uint32_t zone_name_hash(const char* s)
{
    std::uint32_t h = 5381u;
    while (*s)
    {
        h = h * 33u + static_cast<std::uint32_t>(*s++);
    }
    return h ? h : 1u;
}
#endif
} // namespace detail

#if defined(PERF_COUNTERS_COMPILED)
namespace detail
{
static std::uint32_t zone_hashes[PERF_COUNTERS_MAX_ZONES];
static std::uint32_t next_zone_id;
} // namespace detail

// INIT and TILE_LOOP get fixed ids (the host maps ZONE_0 and ZONE_1 to them by index), resolved at compile time:
// an id kept live across the measured loop cost math_matmul a reload per iteration. Other names are allocated after.
constexpr std::uint32_t ZONE_ID_INIT       = 0;
constexpr std::uint32_t ZONE_ID_TILE_LOOP  = 1;
constexpr std::uint32_t FIRST_DYNAMIC_ZONE = 2;

constexpr std::uint32_t fixed_zone_id(std::uint32_t hash_val)
{
    return hash_val == detail::zone_name_hash("INIT")        ? ZONE_ID_INIT
           : hash_val == detail::zone_name_hash("TILE_LOOP") ? ZONE_ID_TILE_LOOP
                                                             : PERF_COUNTERS_MAX_ZONES;
}

__attribute__((always_inline)) inline std::uint32_t get_zone_id(std::uint32_t hash_val)
{
    if (fixed_zone_id(hash_val) < PERF_COUNTERS_MAX_ZONES) // a constant for the two fixed names
    {
        return fixed_zone_id(hash_val);
    }
    std::uint32_t n = detail::next_zone_id < FIRST_DYNAMIC_ZONE ? FIRST_DYNAMIC_ZONE : detail::next_zone_id;
    for (std::uint32_t i = FIRST_DYNAMIC_ZONE; i < n; ++i)
    {
        if (detail::zone_hashes[i] == hash_val)
        {
            return i;
        }
    }
    if (n < PERF_COUNTERS_MAX_ZONES)
    {
        detail::zone_hashes[n] = hash_val;
        detail::next_zone_id   = n + 1;
        return n;
    }
    return 0;
}

#endif // PERF_COUNTERS_COMPILED

// The per-zone measurement layer also needs LLK_PROFILER; BRISC builds only the config above.
#if defined(LLK_PROFILER)

#if defined(PERF_COUNTERS_COMPILED)
static_assert(PERF_COUNTERS_LAYOUT_END <= llk_profiler::EPOCH_ADDR, "Perf counter L1 layout overflows into the profiler region");

// PERF_CNT_ALL reaches only INSTRN_THREAD and FPU; the other banks take the pulse on their own control register.
inline __attribute__((always_inline)) void arm_all_counters(std::uint32_t zone_id)
{
#if defined(TT_METAL_TTSIM)
    return;
#endif
    ckernel::fence_compiler();
    const std::uint32_t arm_cmd = detail::arm_cmds[zone_id];
    llk::perf::write(llk::perf::PERF_CNT_ALL, arm_cmd);
    llk::perf::write(llk::perf::bank_regs(Bank::TDMA_UNPACK).control, arm_cmd);
#if defined(ARCH_QUASAR)
    if constexpr (L1_CLIENT_ENABLED)
    {
        route_l1_client(detail::l1_client_cmds[zone_id]);
    }
#else
    llk::perf::write(llk::perf::bank_regs(Bank::L1).control, arm_cmd);
#endif
    llk::perf::write(llk::perf::bank_regs(Bank::TDMA_PACK).control, arm_cmd);
    ckernel::fence_compiler();
}

inline __attribute__((always_inline)) void freeze_all_counters()
{
#if defined(TT_METAL_TTSIM)
    return;
#endif
    ckernel::fence_compiler();
    llk::perf::stop_all();
    llk::perf::write(llk::perf::bank_regs(Bank::TDMA_UNPACK).control, llk::perf::STOP);
#if defined(ARCH_QUASAR)
    // Stopped before the readout touches L1, or a TRISC-port selection counts the readout into a frozen window.
    if constexpr (L1_CLIENT_ENABLED)
    {
        llk::perf::l1_client_stop(llk::perf::l1_client_regs());
    }
#else
    llk::perf::write(llk::perf::bank_regs(Bank::L1).control, llk::perf::STOP);
#endif
    llk::perf::write(llk::perf::bank_regs(Bank::TDMA_PACK).control, llk::perf::STOP);
    ckernel::fence_compiler();
}

// Register hungry: inlined into a measured window it would reshuffle the registers of the loop (one reload per loop level
// in math_matmul), so it runs only after the windows: in a rendezvous, or on the measured thread in read_last_zone.
inline __attribute__((always_inline)) void read_all_counters([[maybe_unused]] std::uint32_t zone_id)
{
#if defined(TT_METAL_TTSIM)
    return;
#endif
    ckernel::fence_compiler();
    std::uint32_t cycles_base              = PERF_COUNTERS_ZONES_BASE + zone_id * PERF_COUNTERS_ZONE_SIZE;
    volatile std::uint32_t* bank_cycles    = reinterpret_cast<volatile std::uint32_t*>(cycles_base);
    volatile std::uint32_t* counter_counts = bank_cycles + PERF_COUNTERS_BANK_CYCLES_WORDS;
    for (std::uint32_t b = 0; b < COUNTER_BANK_COUNT; ++b)
    {
#if defined(ARCH_QUASAR)
        // Slot 3 has no reference counter; it is armed within cycles of INSTRN, so it borrows the INSTRN reference.
        const BankRegsRef regs = llk::perf::bank_regs(static_cast<Bank>(b));
        bank_cycles[b]         = regs.out_l ? llk::perf::read_ref(regs) : bank_cycles[0];
#else
        bank_cycles[b] = llk::perf::read_ref(llk::perf::bank_regs(static_cast<Bank>(b)));
#endif
    }

    volatile std::uint32_t* cfg = reinterpret_cast<volatile std::uint32_t*>(PERF_COUNTERS_SHARED_CONFIG_ADDR);
    std::uint32_t out_idx       = 0;
#pragma GCC unroll 0
    for (std::uint32_t i = 0; i < COUNTER_SLOT_COUNT; ++i)
    {
        // The built-in config, stored for the host's decode next to the counts it describes.
        const std::uint32_t cw = i < BUILTIN_COUNTER_COUNT ? BUILTIN_COUNTER_CONFIG[i] : 0;
        cfg[i]                 = cw;
        if (!(cw & PERF_CFG_VALID_BIT))
        {
            continue;
        }
        std::uint32_t bank_id    = cw & PERF_CFG_BANK_MASK;
        std::uint32_t counter_id = (cw >> PERF_CFG_COUNTER_SHIFT) & PERF_CFG_COUNTER_MASK;
        if (bank_id >= COUNTER_BANK_COUNT)
        {
            continue; // corrupt config word: do not index the register table out of range
        }
#if defined(ARCH_QUASAR)
        if (bank_id == static_cast<std::uint32_t>(Bank::L1))
        {
            counter_counts[out_idx] = llk::perf::l1_client_read(llk::perf::l1_client_regs()); // clear-on-read
            ++out_idx;
            continue;
        }
#endif
        const BankRegsRef regs = llk::perf::bank_regs(static_cast<Bank>(bank_id));
        // No mux write: it is fixed once before the launch and cannot be re-aimed afterwards.
        // Without the readback the read samples the previous counter; a poll that does not converge within SELECT_POLL_LIMIT
        // reads stores the sentinel.
        const bool selected     = llk::perf::select<SELECT_POLL_LIMIT>(regs, static_cast<std::uint16_t>(counter_id));
        counter_counts[out_idx] = selected ? llk::perf::read_count(regs) : COUNTER_SELECT_MISSED;
        ++out_idx;
    }

    std::uint32_t sync_addr                               = perf_counters_sync_ctrl_addr(zone_id);
    *reinterpret_cast<volatile std::uint32_t*>(sync_addr) = SYNC_ZONE_COMPLETE | (detail::token << LAUNCH_TOKEN_SHIFT); // this launch's
    ckernel::fence_compiler();
}

#if defined(LLK_PERF_RISCV_PMC)
// One thread's window of a zone. The start and the sample stay in registers and the stack (local memory), and the block
// is stored only after the zone's Tensix counters are frozen, so the window adds no L1 data access to the Tensix L1 counters.
struct riscv_window
{
    llk::perf::riscv::Reference start;
    std::uint32_t pmc3, pmc4, cycles, instret;

    inline __attribute__((always_inline)) void begin()
    {
        llk::perf::riscv::arm(LLK_PERF_RISCV_EV3, LLK_PERF_RISCV_EV4);
        llk::perf::riscv::drain();
        start = llk::perf::riscv::reference();
    }

    inline __attribute__((always_inline)) void end()
    {
        llk::perf::riscv::drain();
        llk::perf::riscv::sample(start, pmc3, pmc4, cycles, instret);
    }

    inline __attribute__((always_inline)) void store(std::uint32_t zone_id) const
    {
        volatile std::uint32_t* slot = reinterpret_cast<volatile std::uint32_t*>(perf_counters_riscv_slot_addr(zone_id, llk_barrier::THREAD_ID));
        slot[RISCV_WORD_CYCLES]      = cycles;
        slot[RISCV_WORD_INSTRET]     = instret;
        slot[RISCV_WORD_PMC3]        = pmc3;
        slot[RISCV_WORD_PMC4]        = pmc4;
        slot[RISCV_WORD_EVENT3]      = LLK_PERF_RISCV_EV3;
        slot[RISCV_WORD_EVENT4]      = LLK_PERF_RISCV_EV4;
        slot[RISCV_WORD_FLAG]        = SYNC_ZONE_COMPLETE | (detail::token << LAUNCH_TOKEN_SHIFT);
    }
};
#endif // LLK_PERF_RISCV_PMC

inline __attribute__((always_inline)) void freeze_zone(std::uint32_t zone_id)
{
    freeze_all_counters();
    volatile std::uint32_t* pending = reinterpret_cast<volatile std::uint32_t*>(PERF_COUNTERS_PENDING_ZONE_ADDR);
    *pending                        = zone_id + 1;
    (void)*pending; // landed in L1 before this thread arrives at the rendezvous the reader waits in
}

// Runs only once every thread is past the frozen zone: inside a rendezvous or in read_last_zone after run_kernel.
inline __attribute__((always_inline)) void read_pending_zone()
{
    volatile std::uint32_t* pending = reinterpret_cast<volatile std::uint32_t*>(PERF_COUNTERS_PENDING_ZONE_ADDR);
    const std::uint32_t zone        = *pending;
    if (zone != 0)
    {
        *pending = 0;
        read_all_counters(zone - 1);
    }
}
#endif // PERF_COUNTERS_COMPILED

constexpr bool is_single_thread_runtype(PerfRunType run_type)
{
    return run_type == PerfRunType::UNPACK_ISOLATE || run_type == PerfRunType::MATH_ISOLATE || run_type == PerfRunType::PACK_ISOLATE ||
           run_type == PerfRunType::SFPU_ISOLATE;
}

// A single thread run type freezes on its measured thread; peers held in an exit barrier would spin through its
// whole measured window. A span needs every thread stopped before the read, so those keep the barrier.
constexpr bool exit_barrier_for(PerfRunType run_type)
{
    return !is_single_thread_runtype(run_type);
}

constexpr bool is_measured_thread(PerfRunType run_type)
{
#if defined(LLK_TRISC_UNPACK)
    return run_type == PerfRunType::UNPACK_ISOLATE;
#elif defined(LLK_TRISC_MATH)
    return run_type == PerfRunType::MATH_ISOLATE;
#elif defined(LLK_TRISC_PACK)
    return run_type == PerfRunType::PACK_ISOLATE;
#elif defined(LLK_TRISC_ISOLATE_SFPU)
    return run_type == PerfRunType::SFPU_ISOLATE;
#else
    return false;
#endif
}

// The thread that reads the last zone of a single thread run type after run_kernel: the measured thread itself, whose
// window has ended, so no peer polls for it. Span run types read in their exit rendezvous.
constexpr bool is_reader_thread(PerfRunType run_type)
{
    return is_single_thread_runtype(run_type) && is_measured_thread(run_type);
}

#if defined(PERF_COUNTERS_COMPILED)
namespace detail
{
// A run time flag because trisc.cpp has no PERF_RUN_TYPE of its own; the first zone object of the kernel sets it.
static bool reader_here;
} // namespace detail

// After run_kernel on the measured thread: read back the zone it froze last, if the launch counts it.
inline void read_last_zone()
{
    if (detail::reader_here && counts(ZONE_ID_TILE_LOOP))
    {
        read_pending_zone();
    }
}
#endif // PERF_COUNTERS_COMPILED

// The zone object of both builds: the same rendezvous, with the counter work only in counters on.
template <PerfRunType RUN_TYPE>
struct perf_counter_scoped
{
    std::uint32_t zone_id;
#if defined(PERF_COUNTERS_COMPILED) && defined(LLK_PERF_RISCV_PMC)
    // A single thread run type's other threads end their zones inside the measured window, where their stores would
    // reach its L1 counters, so only the measured thread keeps a RISC-V window there.
    static constexpr bool riscv_here = !is_single_thread_runtype(RUN_TYPE) || is_measured_thread(RUN_TYPE);
    riscv_window riscv;
#endif

    perf_counter_scoped(const perf_counter_scoped&)            = delete;
    perf_counter_scoped(perf_counter_scoped&&)                 = delete;
    perf_counter_scoped& operator=(const perf_counter_scoped&) = delete;
    perf_counter_scoped& operator=(perf_counter_scoped&&)      = delete;

    inline __attribute__((always_inline)) explicit perf_counter_scoped(std::uint32_t zid) : zone_id(zid)
    {
        ckernel::fence_compiler();
#if defined(PERF_COUNTERS_COMPILED)
        if constexpr (is_reader_thread(RUN_TYPE))
        {
            detail::reader_here = true;
        }
#endif
        llk_barrier::rendezvous(
            llk_barrier::is_action_thread(),
            [zid]
            {
#if defined(PERF_COUNTERS_COMPILED)
                // Span run types read at their exit rendezvous, so this read would be dead for them.
                if constexpr (is_single_thread_runtype(RUN_TYPE))
                {
                    // An earlier zone's readout: only a launch that counts one (INIT's own launch) takes it.
                    if (detail::counted & ((1u << zid) - 1u))
                    {
                        read_pending_zone();
                    }
                }
                arm_all_counters(zid); // START, or 0 (no command) when the zone is not counted
#endif
            });
#if defined(PERF_COUNTERS_COMPILED) && defined(LLK_PERF_RISCV_PMC)
        if constexpr (riscv_here)
        {
            riscv.begin();
        }
#endif
        ckernel::fence_compiler();
    }

    inline __attribute__((always_inline)) ~perf_counter_scoped()
    {
        ckernel::fence_compiler();
        [[maybe_unused]] const std::uint32_t zid = zone_id;
#if defined(PERF_COUNTERS_COMPILED) && defined(LLK_PERF_RISCV_PMC)
        if constexpr (riscv_here)
        {
            riscv.end();
        }
#endif
        static_assert(
            exit_barrier_for(RUN_TYPE) || is_single_thread_runtype(RUN_TYPE),
            "a run type that skips the exit barrier needs a measured thread in is_measured_thread() to freeze the counters");
        if constexpr (!exit_barrier_for(RUN_TYPE))
        {
#if defined(PERF_COUNTERS_COMPILED)
            if constexpr (is_measured_thread(RUN_TYPE))
            {
                // Every launch: STOP to counters that never started changes nothing.
                freeze_zone(zid);
            }
#endif
        }
        else
        {
            llk_barrier::rendezvous(
                llk_barrier::is_action_thread(),
                [zid]
                {
#if defined(PERF_COUNTERS_COMPILED)
                    freeze_all_counters();
                    if (counts(zid))
                    {
                        read_all_counters(zid);
                    }
#endif
                });
        }
#if defined(PERF_COUNTERS_COMPILED) && defined(LLK_PERF_RISCV_PMC)
        if constexpr (riscv_here)
        {
            riscv.store(zid);
        }
#endif
        ckernel::fence_compiler();
    }
};

// A stage the launch never counts: only the zone's rendezvous, so read_last_zone still reads the last counted zone.
template <PerfRunType RUN_TYPE>
struct perf_counter_rendezvous
{
    perf_counter_rendezvous(const perf_counter_rendezvous&)            = delete;
    perf_counter_rendezvous(perf_counter_rendezvous&&)                 = delete;
    perf_counter_rendezvous& operator=(const perf_counter_rendezvous&) = delete;
    perf_counter_rendezvous& operator=(perf_counter_rendezvous&&)      = delete;

    inline __attribute__((always_inline)) perf_counter_rendezvous()
    {
        ckernel::fence_compiler();
        llk_barrier::rendezvous(llk_barrier::is_action_thread());
        ckernel::fence_compiler();
    }

    inline __attribute__((always_inline)) ~perf_counter_rendezvous()
    {
        ckernel::fence_compiler();
        if constexpr (exit_barrier_for(RUN_TYPE))
        {
            llk_barrier::rendezvous(llk_barrier::is_action_thread());
        }
        ckernel::fence_compiler();
    }
};
#endif // LLK_PROFILER

#if !defined(LLK_PROFILER) && defined(PERF_COUNTERS_COMPILED)
// Without the profiler there are no zones, so there is nothing to read after run_kernel.
inline void read_last_zone()
{
}
#endif

} // namespace llk_perf

#if defined(LLK_PROFILER)
#define PERF_COUNTER_VAR_CONCAT_(a, b) a##b
#define PERF_COUNTER_VAR_(line)        PERF_COUNTER_VAR_CONCAT_(_perf_ctr_, line)
#if defined(PERF_COUNTERS_COMPILED)
#define LLK_PERF_ZONE_ID_(zone_name) llk_perf::get_zone_id(llk_perf::detail::zone_name_hash(zone_name))
#else
#define LLK_PERF_ZONE_ID_(zone_name) 0u // counters off: no zone needs an id
#endif
#define MEASURE_PERF_COUNTERS(zone_name) const llk_perf::perf_counter_scoped<PERF_RUN_TYPE> PERF_COUNTER_VAR_(__LINE__)(LLK_PERF_ZONE_ID_(zone_name));
#else
#define MEASURE_PERF_COUNTERS(zone_name)
#endif

// One measured scope: the zone's timing and, counters on, its counter window. Without the profiler there is no zone.
#if defined(LLK_PROFILER)
#define START_PERF_MEASURE(zone_name) \
    MEASURE_PERF_COUNTERS(zone_name)  \
    ZONE_SCOPED(zone_name)
#else
#define START_PERF_MEASURE(zone_name) MEASURE_PERF_COUNTERS(zone_name)
#endif
