import shutil

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad/ptrisc/"
D = "/home/pjosipovic/tt-metal-worktrees/kvd-ptrisc/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels/"
shutil.copy(S + "kvd3_origin.hpp", D + "kvd3_origin.hpp")


def edit(f, pairs):
    s = open(D + f).read()
    for old, new in pairs:
        assert s.count(old) == 1, (f, old, s.count(old))
        s = s.replace(old, new)
    open(D + f, "w").write(s)


origin = open(S + "worker_origin_block.cpp").read()
prologue = open(S + "worker_prologue_block.cpp").read()
call = """    if (wpar == 0) {
        origin_prologue();  // the slices' headers, summaries and lines, then the params for the TRISCs
    }
#endif
"""
assert origin.count(call) == 1
origin = origin.replace(call, prologue + call)
edit(
    "kvd3_worker.cpp",
    [
        ('#include "kvd3_common.hpp"\n', '#include "kvd3_common.hpp"\n#include "kvd3_origin.hpp"\n'),
        (
            """    // classes this RISC serves (lands, routes""",
            """#ifdef KVD3_PTRISC
    // the planner's tensors (PTRISC), after the rank table's accessor
    constexpr auto pt_rank_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
    constexpr auto pt_input_args = TensorAccessorArgs<pt_rank_args.next_compile_time_args_offset()>();
    constexpr auto pt_inbox_args = TensorAccessorArgs<pt_input_args.next_compile_time_args_offset()>();
    constexpr auto pt_table_args = TensorAccessorArgs<pt_inbox_args.next_compile_time_args_offset()>();
    constexpr auto pt_batch_args = TensorAccessorArgs<pt_table_args.next_compile_time_args_offset()>();
#endif
    // classes this RISC serves (lands, routes""",
        ),
        (
            """        noc_semaphore_inc(get_noc_addr(bar_x, bar_y, barrier_addr), 1);
        noc_async_atomic_barrier();
""",
            """        noc_semaphore_inc(get_noc_addr(bar_x, bar_y, barrier_addr), 1);
        noc_async_atomic_barrier();
#ifdef KVD3_PTRISC
        if (get_arg_val<uint32_t>(25) == 0) {  // planner 0 (this core): every core is in: release them all
            auto* count_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
            noc_semaphore_wait_min(count_in, KVD3_PT_NCORES);
            noc_semaphore_set(count_in, 0);
            for (uint32_t i = 0; i < KVD3_PT_NCORES; ++i) {
                noc_semaphore_inc(
                    get_noc_addr(
                        get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * P + 2 * i),
                        get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * P + 2 * i + 1),
                        go_addr),
                    1);
            }
            noc_async_atomic_barrier();
        }
#endif
""",
        ),
        (
            """            cb_reserve_back(KVD3_CB_WPLAN, 1);""",
            """#ifdef KVD3_PTRISC
            {  // the origin params and rings (kvd3_origin.hpp): not ready, empty
                auto* ob = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl0 + KVD3_ORIGIN_OFF);
                ob[kOpReady] = 0;
                for (uint32_t r = 0; r < kOrRings; ++r) {
                    for (uint32_t w = 0; w < kOrRingHdr / 4; ++w) {
                        ob[(kOrParamsBytes + r * kOrRingBytes) / 4 + w] = 0;
                    }
                }
            }
#endif
            cb_reserve_back(KVD3_CB_WPLAN, 1);""",
        ),
        (
            """    uint32_t idle = 0;
""",
            origin
            + """    uint32_t idle = 0;
""",
        ),
        (
            """        if (progress) {
            idle = 0;
            continue;
        }""",
            """#ifdef KVD3_PTRISC
        // this core's own rows (class 0): a few between forwarded slots, more when nothing landed
        if (origin_step(progress ? 4 : 32) && !progress) {
            idle = 0;
            continue;
        }
#endif
        if (progress) {
            idle = 0;
            continue;
        }""",
        ),
        (
            """            if (all_pulled) {
                break;
            }""",
            """#ifdef KVD3_PTRISC
            all_pulled = all_pulled && or_done && origin_pulled();
#endif
            if (all_pulled) {
                break;
            }""",
        ),
    ],
)
route = open(S + "trisc_route_block.cpp").read()
edit(
    "kvd3_worker_trisc.cpp",
    [
        ('#include "kvd3_common.hpp"\n', '#include "kvd3_common.hpp"\n#include "kvd3_origin.hpp"\n'),
        (
            """    uint32_t done[G];""",
            route
            + """#ifndef KVD3_PTRISC
    constexpr bool r_done = true;
#endif
    uint32_t done[G];""",
        ),
        (
            """    while (left != 0) {
        for (uint32_t c = 0; c < G; ++c) {
            if (ended[c] || cw[w_arrived(c)] == done[c]) {
                continue;
            }""",
            """    while (left != 0 || !r_done) {
        bool did = false;
        for (uint32_t c = 0; c < G; ++c) {
            if (ended[c] || cw[w_arrived(c)] == done[c]) {
                continue;
            }
            did = true;""",
        ),
        (
            """            pl[0] = done[c] + 1;  // (the plan is the worker's now)
            ++done[c];
        }
    }""",
            """            pl[0] = done[c] + 1;  // (the plan is the worker's now)
            ++done[c];
        }
#ifdef KVD3_PTRISC
        route_step(did ? 2 : 32);  // (decoding first: the forwarded traffic)
#else
        (void)did;
#endif
    }""",
        ),
    ],
)
print("ok")
