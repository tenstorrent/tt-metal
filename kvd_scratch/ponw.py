D = "/home/pjosipovic/tt-metal-worktrees/kvd-strip/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/"
f = D + "sparse_kv_dispatch_program_factory.cpp"
s = open(f).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old, s.count(old))
    s = s.replace(old, new)


# A knob
rep(
    """    uint32_t place = 1;
    bool K_set""",
    """    uint32_t place = 1;
    // planners on workers (PONW=1): no planner cores; planner i on the NCRISC of worker core i (the workers on their
    // BRISCs serve every class: WSPLIT=1), as sparse_dispatch_2d's one core type a port
    uint32_t ponw = 0;
    bool K_set""",
)
rep(
    """                } else if (key == "PPC") {""",
    """                } else if (key == "PONW") {
                    TT_FATAL(v <= 1, "sparse_kv_dispatch: KVD3=PONW= must be 0 or 1, got {}", v);
                    k.ponw = v;
                } else if (key == "PPC") {""",
)
# B resolve_ppc
rep(
    """    if (k.ppc != 0) {
        TT_FATAL(k.ppc == 1 || !copy_late, "sparse_kv_dispatch: KVD_ABL=COPY_LATE needs KVD3=PPC=1");""",
    """    if (k.ponw != 0) {  // (planners on workers: one a worker core's NCRISC)
        TT_FATAL(
            k.ppc != 2 && !copy_late && !t.plan_indices.has_value(),
            "sparse_kv_dispatch: KVD3=PONW=1 runs without PPC=2, KVD_ABL=COPY_LATE and the fused plan");
        return 1;
    }
    if (k.ppc != 0) {
        TT_FATAL(k.ppc == 1 || !copy_late, "sparse_kv_dispatch: KVD_ABL=COPY_LATE needs KVD3=PPC=1");""",
)
# C
rep(
    """    auto auto_pstage = [&]() { return std::clamp<uint32_t>(G * kn.stage / (kvd::kMaxLinks * kn.ppc), 2u, 8u); };""",
    """    // (PONW: 2, its staging is extra L1 on every core of the stage CB, after the workers')
    auto auto_pstage = [&]() {
        return kn.ponw ? 2u : std::clamp<uint32_t>(G * kn.stage / (kvd::kMaxLinks * kn.ppc), 2u, 8u);
    };""",
)
rep(
    """    const uint32_t P_cores = p.planners / kn.ppc;  // planner cores (resolve_ppc: PPC=2 only with P even)""",
    """    if (kn.ponw) {
        kn.wsplit = 1;  // (the worker cores' NCRISCs run the planners)
    }
    // planner cores (resolve_ppc: PPC=2 only with P even; PONW: none, the planners are on worker cores)
    const uint32_t P_cores = kn.ponw ? 0u : p.planners / kn.ppc;
    const bool reserve_back = !kn.ponw;  // cores.back() is planner 0's core, never a port core""",
)
# D
rep(
    """            if (taken.contains(k) || blocked.contains(k) || cand == cores.back()) {  // (cores.back(): planner 0)""",
    """            if (taken.contains(k) || blocked.contains(k) || (reserve_back && cand == cores.back())) {  // (planner 0)""",
)
rep(
    """                        c == cores.back() ? kForbidden""",
    """                        reserve_back && c == cores.back() ? kForbidden""",
)
rep(
    """            for (uint32_t j = 0; j + 1 < cores.size(); ++j) {""",
    """            for (uint32_t j = 0; j + (reserve_back ? 1 : 0) < cores.size(); ++j) {""",
    2,
)
# E
rep(
    """    auto choose_planners = [&](const std::set<CoreKey>& used) -> std::optional<std::vector<CoreCoord>> {
        std::vector<CoreCoord> pl{cores.back()};""",
    """    auto choose_planners = [&](const std::set<CoreKey>& used) -> std::optional<std::vector<CoreCoord>> {
        if (kn.ponw) {
            return std::vector<CoreCoord>{};  // (on the worker cores: chip_planners below)
        }
        std::vector<CoreCoord> pl{cores.back()};""",
)
# N memo key
rep(
    """        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        static_cast<const void*>(mesh_device),""",
    """        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        static_cast<const void*>(mesh_device),""",
)
rep(
    """        kn.place,
        K,""",
    """        kn.place,
        kn.ponw,
        K,""",
)
# G chip_planners
rep(
    """    const Chip& mine = place(coord);""",
    """    const Chip& mine = place(coord);
    // the planners' cores, planner i on [i] (PPC=2: each core twice); PONW: the first P worker cores of the program
    // (the role's cores over the chips: the same on every chip), each worker core's NCRISC
    std::vector<CoreCoord> chip_planners = mine.planners;
    if (kn.ponw) {
        chip_planners.clear();
        for (const auto& [x, y] : role_cores[1]) {
            if (chip_planners.size() < P) {
                chip_planners.emplace_back(x, y);
            }
        }
        TT_FATAL(
            chip_planners.size() == P,
            "sparse_kv_dispatch v3: PONW=1 needs a worker core a planner ({} planners, {} worker cores)",
            P,
            role_cores[1].size());
    }""",
)
# replace mine.planners with chip_planners within the v3 function only (after the definition, before create_descriptor_v2 region)
start = s.index("std::vector<CoreCoord> chip_planners = mine.planners;") + len(
    "std::vector<CoreCoord> chip_planners = mine.planners;"
)
end = s.index("using namespace CMAKE_UNIQUE_NAMESPACE;")
body = s[start:end]
# v3 ends before 'create_descriptor_v2' or 'SparseKvDispatchProgramFactory::create_descriptor'? check where v3 function ends: next 'tt::tt_metal::ProgramDescriptor ' definition
nxt = body.find("\ntt::tt_metal::ProgramDescriptor ")
v3body = body if nxt < 0 else body[:nxt]
rest = "" if nxt < 0 else body[nxt:]
print("replacing", v3body.count("mine.planners"), "in v3; rest has", rest.count("mine.planners"))
s = s[:start] + v3body.replace("mine.planners", "chip_planners") + rest + s[end:]
# H
rep(
    """    all_cores.insert(all_cores.end(), planner_cores.begin(), planner_cores.end());""",
    """    if (!kn.ponw) {  // (PONW: the planners' cores are worker cores, already in)
        all_cores.insert(all_cores.end(), planner_cores.begin(), planner_cores.end());
    }""",
)
# I
rep(
    """    auto stage_pages = [&]() { return std::max(4 * G * kn.stage, kn.ppc * 4 * kvd::kMaxLinks * kn.pstage); };""",
    """    // (PONW: the workers' slots, then the planner's 4 kMaxLinks ports at KVD3_PONW_STAGE_OFF)
    auto stage_pages = [&]() {
        return kn.ponw ? 4 * G * kn.stage + 4 * kvd::kMaxLinks * kn.pstage
                       : std::max(4 * G * kn.stage, kn.ppc * 4 * kvd::kMaxLinks * kn.pstage);
    };""",
)
rep(
    """            return std::max(port, planner);""",
    """            // (PONW: a worker core also holds its planner's inbox and rows; no planner cores)
            return kn.ponw ? port + inbox + rows + 64 : std::max(port, planner);""",
)
rep(
    """                kn.pstage = kn.ppc == 1 ? std::clamp<uint32_t>(G * kn.stage / kvd::kMaxLinks, 2u, 8u)
                                        : (pstage_auto ? auto_pstage() : kn.pstage);""",
    """                kn.pstage = kn.ppc == 1 && !kn.ponw ? std::clamp<uint32_t>(G * kn.stage / kvd::kMaxLinks, 2u, 8u)
                                                    : (pstage_auto ? auto_pstage() : kn.pstage);""",
)
# J defines
rep(
    """    if (kn.ppc == 2) {  // (every kernel: the TX readers address the NCRISC planners' staging and freed words)""",
    """    if (kn.ponw) {  // (every kernel: the TX readers address the planners' staging and freed words on worker cores)
        ring_defines.emplace_back("KVD3_PONW", "1");
        ring_defines.emplace_back("KVD3_PONW_STAGE_OFF", std::to_string(4 * G * kn.stage * sbytes) + "u");
    }
    if (kn.ppc == 2) {  // (every kernel: the TX readers address the NCRISC planners' staging and freed words)""",
)
open(f, "w").write(s)
print("ok")
