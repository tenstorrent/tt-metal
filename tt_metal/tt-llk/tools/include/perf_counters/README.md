# Tensix performance counters

Header-only description of the hardware performance counters, namespace `llk::perf`.

- `types.h`: `PerfCounterType` (counter names, ordinal is the wire format), `Bank`, `Entry`.
- `blackhole.h`, `wormhole.h`, `quasar.h`: per-bank `{name, select}` tables and the L1 mux width.
- `inventory.h`: picks the arch table from `ARCH_*` and exposes `table_for(bank, l1_mux)`.
- `registers.h`: `BankRegs`, `bank_regs(bank)`, shared register addresses and bit constants.
- `hw.h`: register primitives (`configure`, `start`, `stop`, `select`, `read_table`, `set_l1_mux`).

RISC-V performance monitor (the counters inside the cores, not the Tensix banks above), namespace
`llk::perf::riscv`:

- `riscv_pmc_types.h`: `CoreKind` (select encoding of a core family), `PmcEvent` (event names), `Entry`.
- `riscv_pmc_blackhole.h`, `riscv_pmc_wormhole.h`, `riscv_pmc_quasar.h`: per-core-kind `{event, select}` tables:
  `baby_events` with a one-line behavioural meaning per event, Quasar's `trisc_extra_events` (its TRISCs add two events to the
  baby-core table) and `dm_events`; Wormhole's is empty because those cores have no counters.
- `riscv_pmc_hw.h`: the CSR addresses, `read_csr<csr>()`, `write_csr<csr>(value)`, `select` and `zero_counters`, and
  `select_upper` and `zero_counters_upper` for counters 5 and 6 of the Quasar data-movement cores; the capture steps
  built on them, `arm`, `arm_upper`, `reference`, `sample` and `sample_upper`.

NoC interface (NIU) event counters, namespace `llk::perf::noc`:

- `noc_counters_types.h`: `NocCounter` (names), `NocGroup`, group masks, `Entry` = `{counter, register index, group}`
  and the `noc_counters` table in capture order, the same on every architecture, and the profiler marker ids.
- `noc_counters_tt1xx.h`: `NIU_STATUS_BASE`, `NIU_NOC_STRIDE` and `NIU_NOCS` of Wormhole and Blackhole.
  `noc_counters_blackhole.h`, `noc_counters_wormhole.h` and `noc_counters_quasar.h` add `NIU_DATA_WORD_BYTES`; the
  Quasar one also has the three constants above.
- `noc_counters_inventory.h`: picks the arch header from `ARCH_*`, `selected_regs<GroupMask>()`, `selected_offsets<GroupMask>()`.
- `noc_counters_hw.h`: the capture step `capture<GroupMask>(values, delta)` (start readings, then deltas with wrap) and
  `value_count<GroupMask>()`.

Reference: `docs/performance_counters/noc_counters.md`.

Flag bits that every tt-metal host capture family shares (`host_capture_types.h`, namespace `llk::perf::host_capture`):
overlapped, not finished, service active.

DRAM channel tile counters (read by the host, not by a core), namespace `llk::perf::dram`:

- `dram_counters_types.h`: `Arch`, `Layout`, `CapturedCounter` (the counters the capture reads and whether they count
  read data), and the file names and flag bits of the tt-metal capture. The counters are the slave side entries of
  `noc_counters_types.h`.
- `dram_counters_blackhole.h`, `dram_counters_wormhole.h`, `dram_counters_quasar.h`: `layout`, zero on Quasar because
  its register map is not known.
- `dram_counters_inventory.h`: `layout_for(arch)`, `niu_address(arch, noc, tile_noc0_y, reg)`.

Reference: `docs/performance_counters/dram_counters.md`.

NoC router counters (per output or input port and virtual channel), namespace `llk::perf::router`:

- `router_counters_types.h`: `RouterPort` (names), `CountKind`, `Bank` = `{port, offset}`, `NUM_VCS` and the layout of the
  profiler option mask.
- `router_counters_blackhole.h`, `router_counters_wormhole.h`, `router_counters_quasar.h`: the `router_banks` table in
  capture order plus `ROUTER_REGS_BASE`, `ROUTER_NOC_STRIDE`, `ROUTER_NOCS`, `ROUTER_VC_STRIDE`, `COUNTER_BITS` and
  `COUNT_KIND`. Wormhole's table is empty.
- `router_counters_inventory.h`: picks the arch table from `ARCH_*`, `selected_bank_offsets<Option>()`,
  `selected_vcs<Option>()`, `value_count(option)`.
- `router_counters_hw.h`: `read(noc, bank_offset, vc)` and the capture step `capture<Option>(values, delta)` (start readings, then deltas with wrap).

Reference: `docs/performance_counters/router_counters.md`.

Ethernet core counters (read by the host, not by a core), namespace `llk::perf::eth`:

- `eth_counters_types.h`: `EthCounter` (names), `Arch`, `QueueEntry` = `{counter, offset}`, `L1Entry`, `Layout`, and the
  capture's file names, CSV headers and flag bits.
- `eth_counters_blackhole.h`, `eth_counters_wormhole.h`, `eth_counters_quasar.h`: `layout`, `tx_queue_counters`,
  `rx_queue_counters`, `l1_counters`; Quasar's are empty because its register map is not known.
- `eth_counters_inventory.h`: `tables_for(arch)`, `tx_queue_address(arch, queue, offset)`,
  `rx_queue_address(arch, queue, offset)`.

Reference: `docs/performance_counters/eth_counters.md`.

A profiler record carries the raw mhpmevent select, not an ordinal, so `PmcEvent` is only for names: append new
names, the host decodes a select by looking it up in the arch table. Reference: `docs/performance_counters/riscv_pmc.md`.

Two consumers use these headers and nothing else describes the counters:

- the metal profiler (`tt_metal/hw/inc/internal/profiler/{perf_counters,riscv_pmc,noc_counters,router_counters,tile_counters}.hpp`),
  which adds its record format, group bit contract and emission into the profiler buffer;
- the LLK perf harness (`tt_metal/tt-llk/tests/helpers/include/counters.h`, with `tests/python_tests/helpers/counters.py`
  on the host), which adds its L1 ABI, zones and barriers. It captures the Tensix banks and the RISC-V monitor per zone and
  the NoC interface and router counters per launch, with the same primitives and capture steps as the profiler; DRAM
  tile and ethernet counters are read by the host and the harness runs no DRAM or ethernet traffic, so it has no part in them.

A capture sequence both consumers need (arm, snapshot, delta with wrap) is a function in the `*_hw.h` header, not code in a
consumer: `riscv::arm`, `riscv::reference`, `riscv::sample`, `noc::capture` and `router::capture`.

Adding a counter: append the name to the end of `PerfCounterType` (never reorder or remove, the
ordinals are decoded by position on the host), add one `{PerfCounterType::NAME, select}` entry to the
right bank table in the arch header, and bump the size in that table declaration. Adding a RISC-V event: append the name to `PmcEvent`, add `{PmcEvent::NAME, select}` to the right table and
bump its size. The Python side
(`tt_metal/tt-llk/tools/python/tt_llk_perf`) parses names and tables from these headers, so nothing
else has to change.

Quasar has one debug block per NEO and two ways to reach it: a TRISC uses the local window
(`LOCAL_REGS_WINDOW`, the default), the DM cores use the NoC window (`neo_window(n)`); every register
primitive takes the window as its last argument. There is no L1 counter bank (`table_for(Bank::L1)` is
empty, `L1_MUX_POSITIONS` is 0); instead one clear-on-read l1_client CSR counts one `subport*8 + event`
selection (`l1_client_regs`, `l1_client_start/stop/read`, validity in `l1_client_selection_is_valid`).
Metal defines `LLK_PERF_TABLES_IN_TEXT` before including the headers so the DM firmware keeps the
tables out of its 4 KB data region.
