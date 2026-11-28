#!/usr/bin/env python3
"""t873: build the four kernel packs of the swap on/off profile from #840's packs (never pushed).

  cut     #840's unprofiled control (main + row-max cut), unchanged: the cross-chip row-block swap on
  nsw     cut with the balance kernel's swappable count forced to 0: the swap off
  sprofg  #840's profiled pack (mprofg) plus t873's marks in the balance kernel, the SDPA reader and the gather
          writers' exchange: the swap on
  nprofg  sprofg with the swappable count forced to 0

Usage: mkpack873.py <#840 pack dir> <new pack dir>   (writes <new>/<arm>/{sdpa,gather} and prints the edits made)
"""
import os
import shutil
import sys

SRC, DST = sys.argv[1], sys.argv[2]
BAL = "sdpa/dataflow/sparse_ring_balance.cpp"
RD = "sdpa/dataflow/sparse_ring_reader.cpp"
EX = "gather/ring_attention_balance.hpp"


def edit(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old[:80])
        s = s.replace(old, new)
    open(path, "w").write(s)
    print(f"{path}: {len(pairs)} edits")


SWAP_OFF = [
    (
        'constexpr uint32_t swappable = get_named_compile_time_arg_val("balance_swappable");',
        "constexpr uint32_t swappable = 0;  // t873: the cross-chip row-block swap off (test only)",
    )
]

# Balance kernel (id 9). Sums: 16 wait for every SDPA core's unit costs, 17 own page read + row sums, 18 row tail
# write + writer flag 1, 19 wait for the other devices' pages (tables_arrived), 20 read them, 21 row copy + sort per
# device, 22 place_swaps, 23 partner page write + writer flag 2 + imported unit costs, 24 plan_unit_tables, 25 unit
# table writes + sem_table release, 26 wait imports_arrived + sem_import release, 27 wait for the imports' outputs,
# 28 writer flag 3 + wait returns_arrived, 29 wait tables_read; slot 30's count = this device's swapped slots.
# Timeline kind 0: 0 costs in, 1 pages in, 2 flag 2 up, 3 unit tables out, 4 imports in, 5 outputs done,
# 6 returns in, 7 pages read by all.
BALANCE = [
    (
        "    Semaphore<>(sem_costs).wait_min(active);\n",
        "T767_T0(b16);\n    Semaphore<>(sem_costs).wait_min(active);\nT767_ADD(16, b16); T767_MARK(0);\n",
    ),
    ("    read_page(mine);\n", "T767_T0(b17);\n    read_page(mine);\n"),
    (
        "    uint32_t* const partners = base + layout.partners;\n",
        "T767_ADD(17, b17);\n    uint32_t* const partners = base + layout.partners;\n",
    ),
    (
        "        volatile uint32_t* const tail = tables + me * page_words + row_offset;\n",
        "T767_T0(b18);\n        volatile uint32_t* const tail = tables + me * page_words + row_offset;\n",
    ),
    (
        "        signal_writers();\n        take_global(tables_arrived, devices - 1);\n",
        "        signal_writers();\nT767_ADD(18, b18);\nT767_T0(b19);\n        take_global(tables_arrived, devices - 1);\n"
        "T767_ADD(19, b19); T767_MARK(0);\nT767_T0(b20);\n",
    ),
    (
        "        uint32_t* const row_costs = base + layout.row_costs;\n",
        "T767_ADD(20, b20);\nT767_T0(b21);\n        uint32_t* const row_costs = base + layout.row_costs;\n",
    ),
    (
        "        sparse_balance::place_swaps(\n",
        "T767_ADD(21, b21);\nT767_T0(b22);\n        sparse_balance::place_swaps(\n",
    ),
    (
        "        volatile uint32_t* const partner_page = base + layout.partner_page;\n",
        "T767_ADD(22, b22);\nT767_T0(b23);\n        volatile uint32_t* const partner_page = base + layout.partner_page;\n",
    ),
    (
        "        signal_writers();\n\n        // A swapped slot takes its partner unit's cost.\n",
        "        signal_writers();\nT767_MARK(0);\n\n        // A swapped slot takes its partner unit's cost.\n",
    ),
    (
        "    }\n\n    uint32_t* const unit_tables = base + layout.unit_tables;\n",
        "T767_ADD(23, b23);\n    }\n\nT767_T0(b24);\n    uint32_t* const unit_tables = base + layout.unit_tables;\n",
    ),
    (
        "    // cb_balance has the same address on every core.\n",
        "T767_ADD(24, b24);\nT767_T0(b25);\n    // cb_balance has the same address on every core.\n",
    ),
    (
        "    noc.async_write_barrier();\n\n    if constexpr (remote) {\n        if (swaps_here > 0) {\n",
        "    noc.async_write_barrier();\nT767_ADD(25, b25); T767_MARK(0);\n\n    if constexpr (remote) {\n"
        "T767_T0(b26);\n        if (swaps_here > 0) {\n",
    ),
    (
        "            noc.async_atomic_barrier();\n            Semaphore<>(sem_outputs).wait_min(swaps_here * heads);\n"
        "        }\n        signal_writers();\n",
        "            noc.async_atomic_barrier();\n        }\nT767_ADD(26, b26); T767_MARK(0);\nT767_T0(b27);\n"
        "        if (swaps_here > 0) {\n            Semaphore<>(sem_outputs).wait_min(swaps_here * heads);\n        }\n"
        "T767_ADD(27, b27); T767_MARK(0);\nT767_T0(b28);\n        signal_writers();\n",
    ),
    (
        "        // Every other device has read this device's page, so the next call may overwrite it.\n"
        "        take_global(tables_read, devices - 1);\n",
        "T767_ADD(28, b28); T767_MARK(0);\nT767_T0(b29);\n"
        "        // Every other device has read this device's page, so the next call may overwrite it.\n"
        "        take_global(tables_read, devices - 1);\nT767_ADD(29, b29); T767_MARK(0);\n"
        "#ifdef T767_ON\n        if (t767::acc != nullptr) {\n"
        "            t767::acc[30 * t767::WORDS_PER_ENTRY] = t767::acc[30 * t767::WORDS_PER_ENTRY] + swaps_here;\n"
        "        }\n#endif\n",
    ),
]

# SDPA reader (id 1): slot 32 = the wait for this device's imported row blocks (balance_sem_import).
READER = [
    (
        '                            Semaphore<>(get_named_compile_time_arg_val("balance_sem_import")).wait_min(1);\n',
        "T767_T0(imp);\n"
        '                            Semaphore<>(get_named_compile_time_arg_val("balance_sem_import")).wait_min(1);\n'
        "T767_ADD(32, imp);\n",
    )
]

# Gather writers (ids 4 and 20), inside slot 19 (close): 20 = the rest of states 1 and 2 (wait for writer flags 1 and
# 2, send the table / the swapped-out Q blocks and mask rows), 21 = wait for writer flag 3, 22 = send the swapped-in
# outputs home; 23 = advance() calls made between K/V packets (inside the gather's slots 17 and 18).
EXCHANGE = [
    (
        '#include "api/dataflow/dataflow_api.h"\n',
        '#include "api/dataflow/dataflow_api.h"\n'
        '#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/t767_prof.hpp"\n',
    ),
    (
        "            if (state_ < 2 && Semaphore<>(arg(kFlagSemaphore)).value() > state_) {\n"
        "                advance(conn);\n            }\n",
        "            if (state_ < 2 && Semaphore<>(arg(kFlagSemaphore)).value() > state_) {\nT767_T0(pl);\n"
        "                advance(conn);\nT767_ADD(23, pl);\n            }\n",
    ),
    (
        "            while (state_ < 2) {\n                flag.wait_min(state_ + 1);\n                advance(conn);\n"
        "            }\n            flag.wait_min(3);\n",
        "T767_T0(st);\n            while (state_ < 2) {\n                flag.wait_min(state_ + 1);\n"
        "                advance(conn);\n            }\nT767_ADD(20, st);\nT767_T0(f3);\n            flag.wait_min(3);\n"
        "T767_ADD(21, f3);\nT767_T0(ret);\n",
    ),
    (
        "                increment(conn, arg(kReturnsArrived));\n            });\n        }\n    }\n\nprivate:\n",
        "                increment(conn, arg(kReturnsArrived));\n            });\nT767_ADD(22, ret);\n        }\n    }\n\n"
        "private:\n",
    ),
]

assert not os.path.exists(DST), DST
shutil.copytree(f"{SRC}/cut", f"{DST}/cut")
shutil.copytree(f"{SRC}/cut", f"{DST}/nsw")
edit(f"{DST}/nsw/{BAL}", SWAP_OFF)
shutil.copytree(f"{SRC}/mprofg", f"{DST}/sprofg")
edit(f"{DST}/sprofg/{BAL}", BALANCE)
edit(f"{DST}/sprofg/{RD}", READER)
edit(f"{DST}/sprofg/{EX}", EXCHANGE)
shutil.copytree(f"{DST}/sprofg", f"{DST}/nprofg")
edit(f"{DST}/nprofg/{BAL}", SWAP_OFF)
