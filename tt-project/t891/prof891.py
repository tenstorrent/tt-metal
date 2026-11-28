# FastH3 t891: profile marks inside the sparse ring balance kernel, on top of t840's marks (t767_prof.hpp).
# Profiling only, never pushed.   usage: python prof891.py <sdpa kernels folder>...
# The folder is ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels of a tree, or <arm>/sdpa of a t840 kernel
# pack. Its sparse_ring_reader.cpp must carry t840's marks (prof840.py); its sparse_ring_balance.cpp may carry
# t840's two lines (include, T767_INIT) or none.
#
# Balance kernel (id 9), timeline marks = cycles since the kernel's start:
#   kind 0 (slots 0-7, 34-41), one mark at the end of each stage:
#     e0  set-up (arguments, scratch buffer)                       e8  per-chip loads, rows sorted heaviest first
#     e1  wait for every SDPA core's unit costs (sem_costs)        e9  place_swaps
#     e2  read of this chip's cost page                            e10 partner page written (DRAM)
#     e3  costs copied, row sums                                   e11 writers signalled (they send the swapped rows)
#     e4  row costs written to this chip's page (DRAM)             e12 imported slots take their partner's costs
#     e5  writers signalled (they pass the cost pages round)       e13 plan_unit_tables
#     e6  wait for the 7 other chips' pages (tables_arrived)       e14 unit tables written to the SDPA cores
#     e7  read of the 7 other pages                                e15 unit tables released (sem_table)
#   kind 1 (slots 8-13): f0 imports arrived, f1 SDPA cores told (sem_import), f2 this chip's outputs of imported
#     rows done (sem_outputs), f3 writers signalled (outputs go home), f4 returns arrived, f5 every other chip has
#     read this chip's page. A chip without swaps marks f0-f2 at once, so the indexes stay the same.
#   slot 32: count 1, cycles field = swaps_here (row blocks this chip imports).
# Reader (id 1), slot 32: the wait for the unit table (balance_sem_table) inside slot 29. Its count field is the
#   wait's start and its cycles field the wait's end, both in cycles since the reader's start.
import sys

INC = '#include "ttnn/operations/transformer/sdpa/device/kernels/t767_prof.hpp"'
M0, M1 = "T767_MARK(0);", "T767_MARK(1);"
SWAPS = """#ifdef T767_ON
    if (t767::acc != nullptr) {
        volatile tt_l1_ptr uint32_t* const t891_e = t767::acc + 32 * t767::WORDS_PER_ENTRY;
        t891_e[0] = t891_e[0] + 1;
        t891_e[1] = swaps_here;
    }
#endif"""
# (line of the unmarked file at origin/ltx-rt d7b4928b5cae, text expected on it, inserted after it)
BALANCE = [
    (12, "sparse_ring_balance_plan.hpp", INC),
    (21, "void kernel_main() {", "T767_INIT(); T767_ID(9);"),
    (99, "};", M0),  # e0
    (101, "Semaphore<>(sem_costs).wait_min(active);", M0),  # e1
    (114, "invalidate_l1_cache();", M0),  # e2
    (136, "}", M0),  # e3
    (152, "noc.async_write_barrier();", M0),  # e4
    (153, "signal_writers();", M0),  # e5
    (154, "take_global(tables_arrived, devices - 1);", M0),  # e6
    (161, "invalidate_l1_cache();", M0),  # e7
    (182, "}", M0),  # e8
    (193, "reinterpret_cast<uint8_t*>(base + layout.moved));", M0),  # e9
    (210, "noc.async_write_barrier();", M0),  # e10
    (211, "signal_writers();", M0),  # e11
    (224, "}", M0),  # e12
    (237, "local.head());", M0),  # e13
    (251, "noc.async_write_barrier();", M0),  # e14
    (256, "noc.async_write_barrier();", M0 + "\n" + SWAPS),  # e15
    (260, "take_global(imports_arrived, swaps_here);", M1),  # f0
    (264, "noc.async_atomic_barrier();", M1),  # f1
    (265, "Semaphore<>(sem_outputs).wait_min(swaps_here * heads);", M1),  # f2
    (266, "}", "else { %s %s %s }" % (M1, M1, M1)),
    (267, "signal_writers();", M1),  # f3
    (270, "}", M1),  # f4
    (272, "take_global(tables_read, devices - 1);", M1),  # f5
]
WAIT = 'Semaphore<>(get_named_compile_time_arg_val("balance_sem_table")).wait_min(1);'
WAIT_T0 = """#ifdef T767_ON
        const uint32_t t891_w0 = t767::now() - t767::t_start;
#endif"""
WAIT_END = """#ifdef T767_ON
        if (t767::acc != nullptr) {
            volatile tt_l1_ptr uint32_t* const t891_e = t767::acc + 32 * t767::WORDS_PER_ENTRY;
            t891_e[1] = t767::now() - t767::t_start;
            t891_e[0] = t891_e[0] + (t891_w0 & 0xFFFFFFu);
        }
#endif"""


def balance(path):
    lines = [l for l in open(path).read().split("\n") if l != INC and not l.startswith("T767_INIT();")]
    if any("T767_" in l for l in lines):
        sys.exit(f"{path}: has marks other than t840's two lines")
    for n, want, text in sorted(BALANCE, reverse=True):
        got = lines[n - 1].strip()
        if got != want and not (len(want) > 3 and want in got):
            sys.exit(f"{path}:{n}: expected {want!r}, found {got!r}")
        lines.insert(n, text)
    open(path, "w").write("\n".join(lines))


def reader(path):
    lines = open(path).read().split("\n")
    at = [i for i, l in enumerate(lines) if l.strip() == WAIT]
    if len(at) != 1 or INC not in lines or any("t891_" in l for l in lines):
        sys.exit(f"{path}: needs t840's marks, one table wait and no t891 mark")
    lines[at[0] : at[0] + 1] = [WAIT_T0, lines[at[0]], WAIT_END]
    open(path, "w").write("\n".join(lines))


for k in sys.argv[1:]:
    balance(f"{k}/dataflow/sparse_ring_balance.cpp")
    reader(f"{k}/dataflow/sparse_ring_reader.cpp")
    print(f"{k}: balance {len(BALANCE) - 2} mark lines, reader table wait")
