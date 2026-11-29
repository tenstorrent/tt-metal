D = "/home/pjosipovic/tt-metal-worktrees/kvd-strip/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels/"


def edit(f, pairs):
    s = open(D + f).read()
    for old, new in pairs:
        assert s.count(old) == 1, (f, old, s.count(old))
        s = s.replace(old, new)
    open(D + f, "w").write(s)


edit(
    "kvd3_common.hpp",
    [
        (
            """#ifdef KERNEL_BUILD
// zero a control block""",
            """#if defined(KERNEL_BUILD) && !defined(COMPILE_FOR_TRISC)
// zero a control block""",
        ),
        (
            """// Producers of TX(d, l): planners 0..P-1""",
            """// KVD3=WTRISC=1: the worker's CPU work on a landed slot (entry decode, turn / span routing, onward entry words, the
// gather page) runs on the core's TRISCs (kvd3_worker_trisc.cpp; class c on TRISC c % 3), which write a plan a landing
// slot (index pool_offset(c, s, pool, 1)) in the plan CB; the worker (BRISC / NCRISC) only moves rows over the NoC.
// Plan: header words [0] = the slot's packet number + 1 (written last; the worker zeroes it before the TRISCs' release),
// [1] END, [2] entries, [4..7] rows a port gets (capacity); then per row: meta (outs | out port o << (2 + 2 o) | gather
// << 8), the outs' entry words 0 (up to 3), the gather page.
constexpr uint32_t kPlanHdrWords = 8, kPlanRowWords = 5;
constexpr uint32_t plan_slot_bytes(uint32_t B) { return ((kPlanHdrWords + B * kPlanRowWords) * 4 + 15) & ~15u; }

// Producers of TX(d, l): planners 0..P-1""",
        ),
    ],
)
edit(
    "kvd3_worker.cpp",
    [
        (
            """        if (wsplit == 2) {
            *wgo = 1;
        }
    } else {""",
            """#ifdef KVD3_WTRISC
        if (present) {  // the TRISCs' release: no plan of an earlier call may read as this call's
            const uint32_t pl0 = align64(get_write_ptr(KVD3_CB_WPLAN));
            for (uint32_t i = 0; i < KVD3_WPLAN_SLOTS; ++i) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl0 + i * plan_slot_bytes(B))[0] = 0;
            }
            cb_reserve_back(KVD3_CB_WPLAN, 1);
            cb_push_back(KVD3_CB_WPLAN, 1);
        }
#endif
        if (wsplit == 2) {
            *wgo = 1;
        }
    } else {""",
        ),
        (
            """    const uint32_t pool_base = align64(get_write_ptr(cb_pool));
    const Routing<R, C, WX, WY> rt{kXRing, kYRing};""",
            """    const uint32_t pool_base = align64(get_write_ptr(cb_pool));
#ifdef KVD3_WTRISC
    // (the plan CB's base: its write pointer moved one page with the release, which BRISC pushed)
    const uint32_t plan_base = align64(get_write_ptr(KVD3_CB_WPLAN)) - (wpar == 0 ? 64 : 0);
#endif
    const Routing<R, C, WX, WY> rt{kXRing, kYRing};""",
        ),
        (
            """            if (!own(c) || cw[w_arrived(c)] == processed[c]) {
                continue;
            }
            const uint32_t tw = stats_clock();
            const uint32_t slot_l1 = pool_base + pool_offset(c, processed[c] % pool_depth(c, pool), pool, sbytes);
            auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);
#ifdef KVD_SEQ""",
            """#ifdef KVD3_WTRISC
            if (!own(c)) {
                continue;
            }
            auto* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                plan_base + pool_offset(c, processed[c] % pool_depth(c, pool), pool, 1) * plan_slot_bytes(B));
            if (pl[0] != processed[c] + 1) {  // (the TRISC has seen the packet land and planned it)
                continue;
            }
            asm volatile("fence" ::: "memory");
#else
            if (!own(c) || cw[w_arrived(c)] == processed[c]) {
                continue;
            }
#endif
            const uint32_t tw = stats_clock();
            const uint32_t slot_l1 = pool_base + pool_offset(c, processed[c] % pool_depth(c, pool), pool, sbytes);
            auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);
#if defined(KVD_SEQ) && !defined(KVD3_WTRISC)""",
        ),
        (
            """            uint32_t need[4] = {0, 0, 0, 0};
            uint32_t e_w0[B], e_m[B], e_sp[B];
            for (uint32_t i = 0; i < n; ++i) {""",
            """            uint32_t need[4] = {0, 0, 0, 0};
            uint32_t e_w0[B], e_m[B], e_sp[B];
#ifdef KVD3_WTRISC
            for (uint32_t td = 0; td < 4; ++td) {
                need[td] = pl[4 + td];
            }
#if defined(KVD_COMPACT)
            for (uint32_t i = 0; i < n; ++i) {  // (the compact gather below)
                e_w0[i] = ents[2 * i];
                e_m[i] = ents[2 * i + 1];
            }
#endif
            (void)e_sp;
#else
            for (uint32_t i = 0; i < n; ++i) {""",
        ),
        (
            """                    need[tp + 1] += span_bwd(sp) ? 1 : 0;
                }
            }
            bool fits = true;""",
            """                    need[tp + 1] += span_bwd(sp) ? 1 : 0;
                }
            }
#endif
            bool fits = true;""",
        ),
        (
            """#ifdef KVD_STATS
            {  // cut-through candidates""",
            """#if defined(KVD_STATS) && !defined(KVD3_WTRISC)
            {  // cut-through candidates""",
        ),
        (
            """            // the rows
            uint32_t to_publish[4] = {0, 0, 0, 0};
            for (uint32_t i = 0; i < n; ++i) {""",
            """            // the rows
            uint32_t to_publish[4] = {0, 0, 0, 0};
#ifdef KVD3_WTRISC
            for (uint32_t i = 0; i < n; ++i) {  // (the TRISC's plan: the NoC writes and the onward entries only)
                const auto* pr = pl + kPlanHdrWords + i * kPlanRowWords;
                const uint32_t meta = pr[0], m = ents[2 * i + 1];
                const uint32_t src = slot_l1 + rows_off + i * row_bytes;
#if !defined(KVD_ABL_W_NOGATHER) && !defined(KVD_COMPACT)
                if (meta >> 8 & 1) {
                    noc_async_write(src, output.get_noc_addr(pr[4]), row_bytes);
                }
#endif
                const uint32_t no = meta & 3, cc = c + 1;
                for (uint32_t o = 0; o < no; ++o) {
                    const uint32_t td = (meta >> (2 + 2 * o)) & 3;
                    const uint32_t dst = open_slot(td, cc);
                    const uint32_t j = openn[td][cc];
                    auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
                    de[2 * j] = pr[1 + o];
                    de[2 * j + 1] = m;
#ifndef KVD_ABL_W_NOCOPY
                    noc_async_write(src, get_noc_addr(dst + rows_off + j * row_bytes), row_bytes);
                    ++n_writes;
#endif
                    if (++openn[td][cc] == B) {
                        close_slot(td, cc);
                        ++to_publish[td];
                    }
                }
                ++n_rows;
            }
#else
            for (uint32_t i = 0; i < n; ++i) {""",
        ),
        (
            """                ++n_rows;
            }
#if defined(KVD_COMPACT) && !defined(KVD_ABL_W_NOGATHER)""",
            """                ++n_rows;
            }
#endif
#if defined(KVD_COMPACT) && !defined(KVD_ABL_W_NOGATHER)""",
        ),
    ],
)
print("ok")
