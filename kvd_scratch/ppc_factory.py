f = "/home/pjosipovic/tt-metal-worktrees/kvd-strip/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/sparse_kv_dispatch_program_factory.cpp"
s = open(f).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old, s.count(old))
    s = s.replace(old, new)


rep(
    """    uint32_t K = 3, pool = 5, stage = 2, idle = 64, pstage = 0, lanes = 1, wsplit = 2;
    bool K_set""",
    """    uint32_t K = 3, pool = 5, stage = 2, idle = 64, pstage = 0, lanes = 1, wsplit = 2;
    // planners a core (PPC=2: planner i on planner core i / 2, BRISC for even i, NCRISC for odd; P stays the planner
    // count, so P / 2 planner cores)
    uint32_t ppc = 1;
    bool K_set""",
)
rep(
    """                } else if (key == "WSPLIT") {
                    k.wsplit = v;
                }""",
    """                } else if (key == "WSPLIT") {
                    k.wsplit = v;
                } else if (key == "PPC") {
                    TT_FATAL(v == 1 || v == 2, "sparse_kv_dispatch: KVD3=PPC= must be 1 or 2, got {}", v);
                    k.ppc = v;
                }""",
)
rep(
    """    if (kn.pstage == 0) {  // automatic: 2 (the old default), up to 8 while the stage CB keeps its 4 G stage slots
        kn.pstage = std::clamp<uint32_t>(G * kn.stage / kvd::kMaxLinks, 2u, 8u);
    }""",
    """    // automatic: 2 (the old default), up to 8 while the stage CB keeps its 4 G stage slots (PPC=2: both planners of a
    // core in them, so half the depth each)
    const bool pstage_auto = kn.pstage == 0;
    auto auto_pstage = [&]() { return std::clamp<uint32_t>(G * kn.stage / (kvd::kMaxLinks * kn.ppc), 2u, 8u); };
    if (pstage_auto) {
        kn.pstage = auto_pstage();
    }
    const uint32_t P_cores = p.planners / kn.ppc;  // planner cores
    TT_FATAL(
        kn.ppc == 1 || (p.planners % 2 == 0 && !t.plan_indices.has_value()),
        "sparse_kv_dispatch v3: PPC=2 needs an even planner count ({}) and no fused plan",
        p.planners);""",
)
rep(
    """               ports * (1 + kn.K + (kn.lanes == 2 ? 1 : 0)) + p.planners + spare > p.core_grid.num_cores()) {""",
    """               ports * (1 + kn.K + (kn.lanes == 2 ? 1 : 0)) + P_cores + spare > p.core_grid.num_cores()) {""",
)
rep(
    """    auto choose_planners = [&](const std::set<CoreKey>& used) -> std::optional<std::vector<CoreCoord>> {
        std::vector<CoreCoord> pl{cores.back()};
        for (const auto& c : cores) {
            if (pl.size() == P) {
                break;
            }
            if (c != cores.back() && !used.contains(key_of(c))) {
                pl.push_back(c);
            }
        }
        return pl.size() == P ? std::optional(pl) : std::nullopt;
    };""",
    """    // P / ppc planner cores; planner i on core i / ppc (PPC=2: each core listed twice, BRISC's planner then NCRISC's)
    auto choose_planners = [&](const std::set<CoreKey>& used) -> std::optional<std::vector<CoreCoord>> {
        std::vector<CoreCoord> pl{cores.back()};
        for (const auto& c : cores) {
            if (pl.size() == P_cores) {
                break;
            }
            if (c != cores.back() && !used.contains(key_of(c))) {
                pl.push_back(c);
            }
        }
        if (pl.size() != P_cores) {
            return std::nullopt;
        }
        std::vector<CoreCoord> per_planner;
        for (const auto& c : pl) {
            per_planner.insert(per_planner.end(), kn.ppc, c);
        }
        return per_planner;
    };""",
)
rep(
    """        if (!pl || (t.plan_indices.has_value() && used.size() + P + 1 > cores.size())) {""",
    """        if (!pl || (t.plan_indices.has_value() && used.size() + P_cores + 1 > cores.size())) {""",
)
rep(
    """        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        static_cast<const void*>(mesh_device),""",
    """        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        static_cast<const void*>(mesh_device),""",
)
rep(
    """        P,
        K,
        kn.lanes,
        g_own_placement""",
    """        P,
        kn.ppc,
        K,
        kn.lanes,
        g_own_placement""",
)
rep(
    """    all_cores.insert(all_cores.end(), mine.planners.begin(), mine.planners.end());""",
    """    std::vector<CoreCoord> planner_cores;  // (unique: PPC=2 lists each planner core twice in mine.planners)
    for (uint32_t i = 0; i < P; i += kn.ppc) {
        planner_cores.push_back(mine.planners[i]);
    }
    all_cores.insert(all_cores.end(), planner_cores.begin(), planner_cores.end());""",
)
rep(
    """    const auto planner_range = to_range_set(mine.planners);""",
    """    const auto planner_range = to_range_set(planner_cores);""",
)
rep(
    """    constexpr uint32_t kCtrl = 0, kStage = 1, kPool = 2, kSend = 3, kInbox = 4, kRow = 5, kRank = 6, kRec = 7;""",
    """    constexpr uint32_t kCtrl = 0, kStage = 1, kPool = 2, kSend = 3, kInbox = 4, kRow = 5, kRank = 6, kRec = 7;
    // PPC=2: the NCRISC planner's own inbox, row and record CBs, and its scratch (the BRISC's is in the control block)
    constexpr uint32_t kInbox2 = 8, kRow2 = 9, kRec2 = 10, kPscr2 = 11;
    constexpr uint32_t kPscrBytes = 4 * kvd3::kCtrlWords - 1024;  // (control words 256.. as kvd3_planner.cpp's)
    // the stage CB: the workers' 4 G stage slots, or the planners' 4 kMaxLinks ports of pstage (PPC=2: twice)
    auto stage_pages = [&]() { return std::max(4 * G * kn.stage, kn.ppc * 4 * kvd::kMaxLinks * kn.pstage); };""",
)
rep(
    """            const uint64_t stage = cb(uint64_t{sbytes} * std::max(4 * G * kn.stage, 4 * kvd::kMaxLinks * kn.pstage));""",
    """            const uint64_t stage = cb(uint64_t{sbytes} * stage_pages());""",
)
rep(
    """            const uint64_t planner = ctrl + rank + rec + stage + inbox + rows + 64;""",
    """            // (PPC=2: the NCRISC planner's inbox, rows, record and scratch too)
            const uint64_t planner = ctrl + rank + rec + stage + kn.ppc * (inbox + rows + 64) +
                                     (kn.ppc == 2 ? rec + cb(kPscrBytes + 64) : 0);""",
)
rep(
    """                --kn.stage;
                kn.pstage = std::clamp<uint32_t>(G * kn.stage / kvd::kMaxLinks, 2u, 8u);""",
    """                --kn.stage;
                kn.pstage = kn.ppc == 1 ? std::clamp<uint32_t>(G * kn.stage / kvd::kMaxLinks, 2u, 8u)
                                        : (pstage_auto ? auto_pstage() : kn.pstage);""",
)
rep(
    """    add_cb(desc, grid_range, kStage, sbytes, std::max(4 * G * kn.stage, 4 * kvd::kMaxLinks * kn.pstage));""",
    """    add_cb(desc, grid_range, kStage, sbytes, stage_pages());""",
)
rep(
    """        add_cb(desc, planner_range, kRow, std::max(row_bytes, 64u), row_pages);
    }""",
    """        add_cb(desc, planner_range, kRow, std::max(row_bytes, 64u), row_pages);
        if (kn.ppc == 2) {  // the NCRISC planner's (planner cores only: no other core addresses them)
            add_cb(desc, planner_range, kInbox2, std::max(inbox_slot, N * 64 + planner_units * N * 64), 1);
            add_cb(desc, planner_range, kRow2, std::max(row_bytes, 64u), row_pages);
            if (p.replay != 0) {
                add_cb(desc, planner_range, kRec2, 64, kRecBytes / 64 + 1);
            }
            add_cb(desc, planner_range, kPscr2, 64, kPscrBytes / 64 + 1);
        }
    }""",
)
rep(
    """    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = kSemGo, .core_type = tt::CoreType::WORKER, .core_ranges = planner_range, .initial_value = 0});
    constexpr uint32_t kSemTxGo""",
    """    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = kSemGo, .core_type = tt::CoreType::WORKER, .core_ranges = planner_range, .initial_value = 0});
    constexpr uint32_t kSemGo2 = 6;  // PPC=2: the NCRISC planner's go
    if (kn.ppc == 2) {
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = kSemGo2, .core_type = tt::CoreType::WORKER, .core_ranges = planner_range, .initial_value = 0});
    }
    constexpr uint32_t kSemTxGo""",
)
rep(
    """    ring_defines.emplace_back("KVD3_PLANNER_UNITS", std::to_string(planner_units));""",
    """    ring_defines.emplace_back("KVD3_PLANNER_UNITS", std::to_string(planner_units));
    if (kn.ppc == 2) {  // (every kernel: the TX readers address the NCRISC planners' staging and freed words)
        ring_defines.emplace_back("KVD3_PPC", "2");
        ring_defines.emplace_back("KVD3_SEM_GO2", std::to_string(kSemGo2));
    }""",
)
rep(
    """    auto txr = make_kernel(
        "kvd3_txr.cpp",""",
    """    // PPC=2: the planner cores' NCRISC planners (odd indices), with their own inbox, row, record and scratch CBs
    auto planner_ct2 = planner_ct;
    planner_ct2[16] = kInbox2;
    planner_ct2[18] = kRow2;
    auto planner2_defines = ring_defines;
    if (kn.ppc == 2) {
        for (auto& [name, value] : planner2_defines) {
            if (name == "KVD_CB_REC") {
                value = std::to_string(kRec2);
            }
        }
        planner2_defines.emplace_back("KVD3_PLANNER_SECOND", "1");
        planner2_defines.emplace_back("KVD3_CB_PSCR", std::to_string(kPscr2));
    }
    auto planner2 = make_kernel(
        "kvd3_planner.cpp",
        planner_range,
        planner_ct2,
        planner2_defines,
        tt::tt_metal::DataMovementProcessor::RISCV_1,
        tt::tt_metal::NOC::RISCV_1_default);
    auto txr = make_kernel(
        "kvd3_txr.cpp",""",
)
rep(
    """    common_args(planner, p, t);

    const auto bar""",
    """    common_args(planner, p, t);
    common_args(planner2, p, t);

    const auto bar""",
)
rep(
    """        std::vector<uint32_t> a = {i, me, kSemGo, ports_present};""",
    """        const bool second = kn.ppc == 2 && (i & 1) != 0;  // (the NCRISC planner of core i / 2)
        std::vector<uint32_t> a = {i, me, second ? kSemGo2 : kSemGo, ports_present};""",
)
rep(
    """        planner.emplace_runtime_args(mine.planners[i], rt);""",
    """        (second ? planner2 : planner).emplace_runtime_args(mine.planners[i], rt);""",
)
rep(
    """        for (auto* k : {&tx, &wk, &planner, &txr, &hlp}) {""",
    """        for (auto* k : {&tx, &wk, &planner, &txr, &hlp, &planner2}) {""",
)
rep(
    """        planner.defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(planner.common_runtime_args.size()));
        planner.emplace_common_runtime_args(c);""",
    """        planner.defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(planner.common_runtime_args.size()));
        planner.emplace_common_runtime_args(c);
        planner2.defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(planner2.common_runtime_args.size()));
        planner2.emplace_common_runtime_args(c);""",
)
rep(
    """        desc.kernels.push_back(std::move(wk1));  // (handle 4, or 5 after the helpers: common args patched)
    }""",
    """        desc.kernels.push_back(std::move(wk1));  // (handle 4, or 5 after the helpers: common args patched)
    }
    if (kn.ppc == 2) {
        desc.kernels.push_back(std::move(planner2));  // (after the helpers and NCRISC workers: common args patched)
    }""",
)
rep(
    """        if (kn.wsplit == 2) {  // the NCRISC workers
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, h++), p, t);
        }""",
    """        if (kn.wsplit == 2) {  // the NCRISC workers
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, h++), p, t);
        }
        if (kn.ppc == 2) {  // the NCRISC planners (no fused plan with PPC=2)
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, h++), p, t);
        }""",
)
open(f, "w").write(s)
print("ok")
