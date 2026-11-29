// BRISC, before forwarding: the planner's start (kvd3_planner.cpp), for the 3 walkers of this core. Core 0 (planner
// 0) copies this chip's own slice into the inbox and waits for the other chips' (the slice exchange), then releases
// every planner core; each reads the slices' headers and summaries, deals the units over 3 P walkers, reads its
// walkers' lines, and hands the TRISCs the params.
auto origin_prologue = [&]() {
    constexpr uint32_t P3 = 3 * P;
    constexpr uint32_t inbox_slot_bytes = KVD3_PT_INBOX_SLOT;
    constexpr uint32_t owner_blocks_max = KVD3_PT_OWNER_BLOCKS;
    constexpr uint32_t wpb = stripe / 32;
    constexpr uint32_t bitmap_off = ::sparse_push::plan_table::kBitmapOff;
    constexpr uint32_t kSW = ::sparse_push::plan_table::kSummaryWords;
    const auto inbox = TensorAccessor(pt_inbox_args, get_common_arg_val<uint32_t>(2), inbox_slot_bytes);
    const uint32_t num_layers = get_common_arg_val<uint32_t>(5);
    const uint32_t layer_idx = get_common_arg_val<uint32_t>(6);
    uint32_t slot = get_common_arg_val<uint32_t>(7);
    bool bad_user = false;
#if KVD3_PT_HAS_BATCH
    {
        const auto batch = TensorAccessor(pt_batch_args, get_common_arg_val<uint32_t>(4));
        noc_async_read(batch.get_noc_addr(0), prow_l1, sizeof(uint32_t));
        noc_async_read_barrier();
        const uint32_t user = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prow_l1);
        bad_user = user >= KVD3_PT_NUM_SLOTS / num_layers;
        slot = bad_user ? 0 : user * num_layers + layer_idx;
    }
#else
    (void)num_layers;
    (void)layer_idx;
#endif
    const uint32_t mo = chip_owner(me);
    const uint32_t inbox_l0 = align64(get_write_ptr(KVD3_PT_CB_INBOX));
    auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KVD3_PT_SEM_GO));
    if (pi == 0) {
#if !KVD_SKIP_XCHG
        const auto table = TensorAccessor(pt_table_args, get_common_arg_val<uint32_t>(12), inbox_slot_bytes);
        noc_async_read(table.get_noc_addr(0), inbox_l0, 64);  // slot 0's header holds this call's extent
        noc_async_read_barrier();
        const auto* h0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_l0);
        const uint32_t active = h0[::sparse_push::plan_table::kWordActiveBlocks];
        const uint32_t has_split = h0[::sparse_push::plan_table::kWordHasSplit];
        const uint32_t split_block = h0[::sparse_push::plan_table::kWordSplitBlock];
        noc_async_read(table.get_noc_addr(mo), inbox_l0, inbox_slot_bytes);
        noc_async_read_barrier();
        auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_l0);
        h[::sparse_push::plan_table::kWordActiveBlocks] = active;
        h[::sparse_push::plan_table::kWordHasSplit] = has_split;
        h[::sparse_push::plan_table::kWordSplitBlock] = split_block;
        noc_async_write(inbox_l0, inbox.get_noc_addr(me), inbox_slot_bytes);
        noc_async_write_barrier();
        const uint32_t inbox_sem_addr = get_common_arg_val<uint32_t>(11);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_sem_addr), N - 1);
        noc_semaphore_inc(get_noc_addr(inbox_sem_addr), 0u - (N - 1));
#endif
        for (uint32_t p = 0; p < P; ++p) {
            noc_semaphore_inc(
                get_noc_addr(
                    get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * p),
                    get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * p + 1),
                    reinterpret_cast<uint32_t>(go)),
                1);
        }
        noc_async_atomic_barrier();
    }
    noc_semaphore_wait_min(go, 1);
    noc_semaphore_set(go, 0);

    // the slices' headers and nonzero-word summaries
    const uint32_t hdr_l1 = inbox_l0;
    const uint32_t sum_l1 = align64(ctrl + 1024);  // (control words 256..: no remote writes on a worker core)
    const uint32_t wm_l1 = sum_l1 + N * kSW * 4;
    constexpr uint32_t kMaxMaskWords = 512;
    static_assert(1024 + 63 + 32 * kSW * 4 + kMaxMaskWords * 4 <= 2048 * 4);
    for (uint32_t i = 0; i < N; ++i) {
        noc_async_read(inbox.get_noc_addr(i), hdr_l1 + i * 64, 64);
#ifndef KVD_ABL_NO_SUMMARY
        noc_async_read(
            inbox.get_noc_addr(i) + ::sparse_push::plan_table::kSummaryOff * 4, sum_l1 + i * kSW * 4, kSW * 4);
#endif
    }
    noc_async_read_barrier();
    uint32_t owned = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t act = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            hdr_l1 + i * 64)[::sparse_push::plan_table::kWordActiveBlocks];
        uint32_t o = act > mo ? (act - mo + N - 1) / N : 0;
        o = o < owner_blocks_max ? o : owner_blocks_max;
        o = bad_user ? 0 : o;
        op[kOpOwnedWords + i] = o * wpb;
        owned = o > owned ? o : owned;
    }
#ifdef KVD_ABL_NO_SUMMARY
    bool use_sum = false;
#else
    bool use_sum = true;
    for (uint32_t i = 0; i < N; ++i) {
        use_sum = use_sum &&
                  (op[kOpOwnedWords + i] == 0 || reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                                     hdr_l1 + i * 64)[::sparse_push::plan_table::kWordHasSummary] ==
                                                     ::sparse_push::plan_table::kSummaryMagic);
    }
#endif
    // the dealing (as the planner's, over 3 P walkers)
    constexpr uint32_t kGW = 2;
    constexpr uint32_t kHSplitMax = 8;
    const uint32_t a_lo = bitmap_off, a_hi = bitmap_off + owned * wpb;
    const uint32_t g_lo = a_lo / kGW, g_hi = (a_hi + kGW - 1) / kGW;
    uint32_t g_hot = g_hi;
    bool hot_straddles = false;
    const auto* hme = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_l1 + me * 64);
    const uint32_t has_split = hme[::sparse_push::plan_table::kWordHasSplit];
    const uint32_t split_block = hme[::sparse_push::plan_table::kWordSplitBlock];
    if (has_split != 0) {
        const uint32_t lb_hot = split_block > mo ? (split_block - mo + N - 1) / N : 0;
        const uint32_t a_hot = a_lo + lb_hot * wpb;
        g_hot = a_hot / kGW < g_lo ? g_lo : (a_hot / kGW > g_hi ? g_hi : a_hot / kGW);
        hot_straddles = a_hot % kGW != 0 && a_hot / kGW >= g_lo && a_hot / kGW < g_hi;
    }
    uint32_t cold_split = 0, hot_split = kHSplitMax;
    {
        const uint32_t cold = g_hot - g_lo;
        cold_split = cold * 4 <= 2 * P3 ? 4 : (cold * 2 <= 2 * P3 ? 2 : 1);
    }
    {  // (the core's line sets: 3 walkers' share at most KVD3_PLANNER_UNITS)
        const uint32_t n_all0 = (g_hot - g_lo) * cold_split + (g_hi - g_hot) * hot_split;
        if (3 * ((n_all0 + P3 - 1) / P3) > KVD3_PLANNER_UNITS) {
            cold_split = hot_split = 1;
        }
    }
    const uint32_t n_cold = (g_hot - g_lo) * cold_split;
    const uint32_t n_all = n_cold + (g_hi - g_hot) * hot_split;
#if KVD_PART == 2
    const uint32_t v_first = n_cold, n_units = n_all - n_cold;
#elif KVD_PART == 1
    const uint32_t v_first = 0, n_units = n_cold + (hot_straddles ? hot_split : 0);
#else
    const uint32_t v_first = 0, n_units = n_all;
    (void)hot_straddles;
#endif
    const Deal deal{v_first, n_cold, cold_split, hot_split, g_lo, g_hot};
    uint32_t jj_total = 0;
    for (uint32_t t = 0; t < 3; ++t) {
        const uint32_t w = 3 * pi + t;
        const uint32_t cnt = n_units > w ? (n_units - 1 - w) / P3 + 1 : 0;
        op[kOpJjBase + t] = jj_total;
        op[kOpJjCount + t] = cnt;
        jj_total += cnt;
    }
    if (jj_total * kGW > kMaxMaskWords) {
        use_sum = false;  // (more words than the mask scratch: all lines)
    }
    // the core's lines: unit jj's slice i at lines + (jj * N + i) * 64
    const uint32_t lines = hdr_l1 + N * 64;
    auto each_unit = [&](auto&& fn) {  // (jj, v) in the core's order: TRISC 0's units, then 1's, then 2's
        uint32_t jj = 0;
        for (uint32_t t = 0; t < 3; ++t) {
            for (uint32_t v = 3 * pi + t; v < n_units; v += P3, ++jj) {
                fn(jj, v);
            }
        }
    };
    if (use_sum) {
        uint64_t page[32];
        for (uint32_t i = 0; i < N; ++i) {
            page[i] = inbox.get_noc_addr(i);
        }
        const tt_l1_ptr uint32_t* sums = reinterpret_cast<const tt_l1_ptr uint32_t*>(sum_l1);
        auto* wm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wm_l1);
        constexpr uint32_t kGMask = (1u << kGW) - 1;
        each_unit([&](uint32_t jj, uint32_t v) {
            const uint32_t g = deal.group(v);
            const uint32_t first_u = g * kGW - a_lo;
            const uint32_t w32 = first_u / 32, sh = first_u % 32;
            uint32_t m[kGW] = {0, 0};
            for (uint32_t i = 0; i < N; ++i) {
                const uint32_t own = op[kOpOwnedWords + i];
                const uint32_t valid =
                    own > first_u ? (own - first_u >= kGW ? kGMask : (1u << (own - first_u)) - 1) : 0;
                const uint32_t bits = (sums[i * kSW + w32] >> sh) & valid;
                for (uint32_t b = 0; b < kGW; ++b) {
                    m[b] |= ((bits >> b) & 1) << i;
                }
            }
            uint32_t any = 0;
            for (uint32_t b = 0; b < kGW; ++b) {
                wm[jj * kGW + b] = m[b];
                any |= m[b];
            }
            for (; any != 0; any &= any - 1) {
                const uint32_t i = __builtin_ctz(any);
                noc_async_read(page[i] + ((g * kGW * 4) & ~63u), lines + (jj * N + i) * 64, 64);
            }
        });
    } else {
        for (uint32_t i = 0; i < N; ++i) {
            const uint64_t page = inbox.get_noc_addr(i);
            each_unit([&](uint32_t jj, uint32_t v) {
                const uint32_t g = deal.group(v);
                const uint32_t first_u = (g * kGW > a_lo ? g * kGW : a_lo) - a_lo;
                if (op[kOpOwnedWords + i] > first_u) {
                    noc_async_read(page + ((g * kGW * 4) & ~63u), lines + (jj * N + i) * 64, 64);
                }
            });
        }
    }
    noc_async_read_barrier();
    op[kOpNUnits] = n_units;
    op[kOpVFirst] = v_first;
    op[kOpNCold] = n_cold;
    op[kOpColdSplit] = cold_split;
    op[kOpHotSplit] = hot_split;
    op[kOpGLo] = g_lo;
    op[kOpGHot] = g_hot;
    op[kOpALo] = a_lo;
    op[kOpAHi] = a_hi;
    op[kOpUseSum] = use_sum ? 1 : 0;
    op[kOpMeO] = mo;
    op[kOpHasSplit] = has_split;
    op[kOpSplitBlock] = split_block;
    op[kOpPortsPresent] = pports;
    op[kOpLines] = lines;
    op[kOpWm] = wm_l1;
    op[kOpSlotBase] = slot * KVD3_PT_PAGES_PER_SLOT;
    asm volatile("fence" ::: "memory");
    op[kOpReady] = 1;
};
