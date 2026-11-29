D = "/home/pjosipovic/tt-metal-worktrees/kvd-ptrisc/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/"
f = D + "sparse_kv_dispatch_program_factory.cpp"
s = open(f).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old, s.count(old))
    s = s.replace(old, new)


rep(
    """    uint32_t wtrisc = 0;
    bool K_set""",
    """    uint32_t wtrisc = 0;
    // the planners on the worker cores' TRISCs (PTRISC=1, kvd3_origin.hpp): no planner cores, no planner kernel; the
    // TRISCs route this chip's own rows, BRISC and NCRISC (both forwarding, WSPLIT=2) place them; implies WTRISC and
    // PONW=2 (each worker core a class-0 producer with its own staging)
    uint32_t ptrisc = 0;
    bool K_set""",
)
rep(
    """                } else if (key == "WTRISC") {""",
    """                } else if (key == "PTRISC") {
                    TT_FATAL(v <= 1, "sparse_kv_dispatch: KVD3=PTRISC= must be 0 or 1, got {}", v);
                    k.ptrisc = v;
                } else if (key == "WTRISC") {""",
)
rep(
    """    if (k.ponw) {
        k.wsplit = 1;  // (planners on workers: the worker cores' NCRISCs run the planners)
    }
    return k;""",
    """    if (k.ptrisc) {
        k.ponw = 2;
        k.wtrisc = 1;
    }
    if (k.ponw && !k.ptrisc) {
        k.wsplit = 1;  // (planners on workers: the worker cores' NCRISCs run the planners)
    }
    return k;""",
)
# L1 fit: origin area in the plan CB
rep(
    """            const uint64_t wplan = kn.wtrisc ? cb(uint64_t{kvd3::plan_slot_bytes(B)} * G * kn.pool + 64) : 0;""",
    """            const uint64_t wplan =
                kn.wtrisc ? cb(uint64_t{kvd3::plan_slot_bytes(B)} * G * kn.pool + 64 + 64 +
                               (kn.ptrisc ? kvd3::origin_bytes() : 0))
                          : 0;""",
)
rep(
    """        add_cb(desc, w_range, kWplan, 64, tt::div_up(pool_pages * kvd3::plan_slot_bytes(B), 64u));""",
    """        const uint32_t origin_off = tt::round_up(pool_pages * kvd3::plan_slot_bytes(B), 64u);
        add_cb(desc, w_range, kWplan, 64, tt::div_up(origin_off + (kn.ptrisc ? kvd3::origin_bytes() : 0u), 64u));""",
)
rep(
    """        ring_defines.emplace_back("KVD3_WPLAN_SLOTS", std::to_string(pool_pages));
    }""",
    """        ring_defines.emplace_back("KVD3_WPLAN_SLOTS", std::to_string(pool_pages));
    }
    if (kn.ptrisc) {
        bool abl_deal = false;
        for (const auto& [name, value] : abl_defs) {
            abl_deal = abl_deal || name == "KVD_ABL_PSPLIT" || name == "KVD_ABL_HSPLIT" || name == "KVD_ABL_PDEAL" ||
                       name == "KVD_ABL_PFLUSH" || name == "KVD_ABL_PDEFER";
        }
        TT_FATAL(
            p.replay == 0 && !compact && !abl_deal && P == w_cores.size(),
            "sparse_kv_dispatch v3: PTRISC=1 (first cut) needs no replay, no compact landing, no planner KVD_ABL "
            "knobs, a planner a worker core ({} planners, {} worker cores)",
            P,
            w_cores.size());
        ring_defines.emplace_back("KVD3_PTRISC", "1");
        ring_defines.emplace_back(
            "KVD3_ORIGIN_OFF", std::to_string(tt::round_up(pool_pages * kvd3::plan_slot_bytes(B), 64u)));
        ring_defines.emplace_back("KVD3_PT_P", std::to_string(P));
        ring_defines.emplace_back("KVD3_PT_L", std::to_string(L));
        ring_defines.emplace_back("KVD3_PT_LANES3", std::to_string(kn.lanes));
        ring_defines.emplace_back("KVD3_PT_PSTAGE", std::to_string(kn.pstage));
        ring_defines.emplace_back("KVD3_PT_NCORES", std::to_string(n_cores));
        ring_defines.emplace_back("KVD3_PT_SEM_GO", std::to_string(kSemGo));
        ring_defines.emplace_back("KVD3_PT_INBOX_SLOT", std::to_string(inbox_slot));
        ring_defines.emplace_back("KVD3_PT_PAGES_PER_SLOT", std::to_string(pages_per_slot));
        ring_defines.emplace_back("KVD3_PT_HAS_BATCH", has_batch ? "1" : "0");
        ring_defines.emplace_back("KVD3_PT_NUM_SLOTS", std::to_string(num_slots));
        ring_defines.emplace_back("KVD3_PT_OWNER_BLOCKS", std::to_string(owner_blocks));
        ring_defines.emplace_back("KVD3_PT_CB_INBOX", std::to_string(kInbox));
        ring_defines.emplace_back("KVD3_PT_CB_ROW", std::to_string(kRow));
    }""",
)
rep(
    """    acc(w_ct, compact ? *t.rank_table : t.output_tensor);  // (the rank table; any valid accessor without one)""",
    """    acc(w_ct, compact ? *t.rank_table : t.output_tensor);  // (the rank table; any valid accessor without one)
    if (kn.ptrisc) {  // (the planner's tensors: kvd3_worker.cpp pt_*_args)
        acc(w_ct, t.input_tensor);
        acc(w_ct, t.inbox);
        acc(w_ct, t.table);
        acc(w_ct, batch_or_dummy);
    }""",
)
rep(
    """                w_rt[key_of(mine.w[d][l][k])] = w;""",
    """                if (kn.ptrisc) {  // this core as planner pi: its index, the ports, its lane reader of each port
                    uint32_t pi = 0;
                    while (pi < P && !(chip_planners[pi] == mine.w[d][l][k])) {
                        ++pi;
                    }
                    TT_FATAL(pi < P, "sparse_kv_dispatch v3: PTRISC: worker core {} is no planner", mine.w[d][l][k]);
                    uint32_t pp = 0;
                    for (uint32_t dd = 0; dd < 4; ++dd) {
                        for (uint32_t ll = 0; ll < L; ++ll) {
                            pp |= (mine.dir[dd] ? 1u : 0u) << (dd * L + ll);
                        }
                    }
                    w.push_back(pi);
                    w.push_back(pp);
                    for (uint32_t q = 0; q < 4 * kvd::kMaxLinks; ++q) {
                        const uint32_t dq = q / L, lq = q % L;
                        const bool plane1 = kn.lanes == 2 && (pi & 1) != 0;
                        const auto c = !(q < 4 * L && mine.dir[dq]) ? CoreCoord{0, 0}
                                       : plane1                     ? virt(mine.hlp[dq][lq])
                                                                    : virt(mine.tx[dq][lq]);
                        w.push_back(c.x);
                        w.push_back(c.y);
                    }
                }
                w_rt[key_of(mine.w[d][l][k])] = w;""",
)
rep(
    """    common_args(planner, p, t);
    common_args(planner2, p, t);""",
    """    common_args(planner, p, t);
    common_args(planner2, p, t);
    if (kn.ptrisc) {
        common_args(wk1, p, t);  // (early: the planners' coordinates follow)
    }""",
)
rep(
    """        planner2.defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(planner2.common_runtime_args.size()));
        planner2.emplace_common_runtime_args(c);
    }""",
    """        planner2.defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(planner2.common_runtime_args.size()));
        planner2.emplace_common_runtime_args(c);
        if (kn.ptrisc) {  // (the workers: planner 0's release and the slice exchange)
            for (auto* k : {&wk, &wk1}) {
                k->defines.emplace_back("KVD_XY_COMMON_BASE", std::to_string(k->common_runtime_args.size()));
                k->emplace_common_runtime_args(c);
            }
        }
    }""",
)
rep(
    """    desc.kernels.push_back(std::move(wk));
    desc.kernels.push_back(std::move(planner));
    desc.kernels.push_back(std::move(txr));  // (handle 3: no common args to patch)""",
    """    desc.kernels.push_back(std::move(wk));
    if (kn.ptrisc) {  // (no planner kernel: the NCRISC workers take handle 2, their common args patched as its)
        if (std::getenv("KVD3_OS") == nullptr) {
            wk1.opt_level = tt::tt_metal::KernelBuildOptLevel::O3;
        }
        desc.kernels.push_back(std::move(wk1));
    } else {
        desc.kernels.push_back(std::move(planner));
    }
    desc.kernels.push_back(std::move(txr));  // (handle 3: no common args to patch)""",
)
rep(
    """    if (kn.wsplit == 2) {
        if (!fused) {
            common_args(wk1, p, t);
        }""",
    """    if (kn.wsplit == 2 && !kn.ptrisc) {
        if (!fused) {
            common_args(wk1, p, t);
        }""",
)
rep(
    """        if (kn.wsplit == 2) {  // the NCRISC workers
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, h++), p, t);
        }""",
    """        if (kn.wsplit == 2 && !kn.ptrisc) {  // the NCRISC workers (PTRISC: handle 2, patched above)
            patch_common(tt::tt_metal::GetCommonRuntimeArgs(program, h++), p, t);
        }""",
)
rep(
    """        emit(tx, tx_rt);""",
    """        if (kn.ptrisc) {  // (every worker core is a planner: it must run here, not idle as another chip's)
            for (const auto& [c, v] : w_rt) {
                TT_FATAL(v[0] == 1, "sparse_kv_dispatch v3: PTRISC=1 needs every worker core present on every chip");
            }
        }
        emit(tx, tx_rt);""",
)
open(f, "w").write(s)
print("ok")
