f = "/home/pjosipovic/tt-metal-worktrees/kvd-strip/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/sparse_kv_dispatch_program_factory.cpp"
s = open(f).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old, s.count(old))
    s = s.replace(old, new)


# 1. Hungarian
rep(
    """CoreRangeSet to_range_set(const std::vector<CoreCoord>& cores) {""",
    """// Min-cost assignment of n rows to distinct columns of an n x m cost matrix (n <= m), Hungarian method with potentials
// (O(n^2 m)). Returns each row's column; *total gets the cost.
std::vector<int> min_cost_assignment(const std::vector<std::vector<int64_t>>& a, int64_t* total) {
    const int n = static_cast<int>(a.size());
    const int m = n == 0 ? 0 : static_cast<int>(a[0].size());
    TT_FATAL(n <= m, "min_cost_assignment: {} rows, {} columns", n, m);
    constexpr int64_t kInf = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> u(n + 1, 0), v(m + 1, 0);
    std::vector<int> pcol(m + 1, 0), way(m + 1, 0);  // pcol[j]: the row (1-based) on column j
    for (int i = 1; i <= n; ++i) {
        pcol[0] = i;
        int j0 = 0;
        std::vector<int64_t> minv(m + 1, kInf);
        std::vector<char> used(m + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = pcol[j0];
            int64_t delta = kInf;
            int j1 = 0;
            for (int j = 1; j <= m; ++j) {
                if (!used[j]) {
                    const int64_t cur = a[i0 - 1][j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[pcol[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (pcol[j0] != 0);
        do {
            const int j1 = way[j0];
            pcol[j0] = pcol[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    std::vector<int> col(n, -1);
    int64_t sum = 0;
    for (int j = 1; j <= m; ++j) {
        if (pcol[j] != 0) {
            col[pcol[j] - 1] = j - 1;
            sum += a[pcol[j] - 1][j - 1];
        }
    }
    if (total != nullptr) {
        *total = sum;
    }
    return col;
}

CoreRangeSet to_range_set(const std::vector<CoreCoord>& cores) {""",
)

# 2. knob
rep(
    """    uint32_t ppc = 1;
    bool K_set""",
    """    uint32_t ppc = 1;
    // port placement (PLACE=greedy|opt|optchip): greedy nearest free core role by role (the default); opt: min-cost
    // assignment of every port role to its own Ethernet core's NoC 1 hops (TX x2), one program for the mesh (a role
    // label per core, the same on every chip, searched for the least hops over the chips); optchip: per-chip programs,
    // each chip's own min-cost assignment
    uint32_t place = 0;
    bool K_set""",
)
rep(
    """            if (eq != std::string::npos) {
                const std::string key = item.substr(0, eq);
                const unsigned long raw""",
    """            if (eq != std::string::npos && item.substr(0, eq) == "PLACE") {
                const std::string v = item.substr(eq + 1);
                TT_FATAL(
                    v == "greedy" || v == "opt" || v == "optchip",
                    "sparse_kv_dispatch: KVD3=PLACE= must be greedy, opt or optchip, got {}",
                    v);
                k.place = v == "greedy" ? 0 : (v == "opt" ? 1 : 2);
            } else if (eq != std::string::npos) {
                const std::string key = item.substr(0, eq);
                const unsigned long raw""",
)

# 3. opt placement lambdas, before PlacementMemo
rep(
    """    // Placement walks the fabric of every chip""",
    """    // ---- PLACE=opt / optchip: every port role (TX(d, l) weight 2, its K workers and helper weight 1) costs its NoC 1
    // hops to the port's own Ethernet core (as nearest_free measures them); roles are assigned jointly (min-cost
    // assignment) instead of greedily one by one. Planner 0's core (cores.back()) is never a port core.
    const uint32_t n_roles_types = kn.lanes == 2 ? 3u : 2u;
    struct RoleRef {
        uint32_t d, l, k;
    };
    auto chip_roles = [&](const Chip& ch, uint32_t role) {  // this chip's roles of a type
        std::vector<RoleRef> v;
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                for (uint32_t k = 0; k < (role == 1 ? K : 1u); ++k) {
                    v.push_back({d, l, k});
                }
            }
        }
        return v;
    };
    constexpr int64_t kForbidden = 1'000'000;
    // hops[q][i]: core i's hops to port q = d * L + l's Ethernet core (absent ports: empty)
    auto port_hops = [&](const MeshCoordinate& at, const Chip& ch) {
        std::vector<std::vector<int64_t>> h(4 * L);
        auto* dev = tt::tt_metal::internal::get_device(*mesh_device, at);
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t l = 0; l < L && ch.dir[d]; ++l) {
                const auto eth = *eth_of(at, ch, d, l);
                const auto closest =
                    tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(*dev, eth, tt::tt_metal::NOC::NOC_1);
                auto& row = h[d * L + l];
                for (const auto& c : cores) {
                    row.push_back(
                        c == cores.back() ? kForbidden
                                          : static_cast<int64_t>(
                                                (c == closest.logical_coord
                                                     ? 0u
                                                     : tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                                           dev, c, closest.logical_coord, tt::tt_metal::NOC::NOC_1)) +
                                                closest.distance_in_noc_hops));
                }
            }
        }
        return h;
    };
    auto role_weight = [](uint32_t role) -> int64_t { return role == 0 ? 2 : 1; };
    auto set_role = [&](Chip& ch, uint32_t role, const RoleRef& r, const CoreCoord& c) {
        (role == 0 ? ch.tx[r.d][r.l] : role == 1 ? ch.w[r.d][r.l][r.k] : ch.hlp[r.d][r.l]) = c;
    };
    // a chip's roles of one type onto the given core indices: min-cost; returns the cost (and places them when asked)
    auto assign_type = [&](Chip* ch,
                           const Chip& chip,
                           const std::vector<std::vector<int64_t>>& hop,
                           uint32_t role,
                           const std::vector<uint32_t>& on) -> int64_t {
        const auto roles = chip_roles(chip, role);
        if (roles.empty()) {
            return 0;
        }
        if (roles.size() > on.size()) {
            return kForbidden * 1000;
        }
        std::vector<std::vector<int64_t>> a(roles.size(), std::vector<int64_t>(on.size()));
        for (size_t r = 0; r < roles.size(); ++r) {
            for (size_t j = 0; j < on.size(); ++j) {
                a[r][j] = role_weight(role) * hop[roles[r].d * L + roles[r].l][on[j]];
            }
        }
        int64_t total = 0;
        const auto col = min_cost_assignment(a, &total);
        if (ch != nullptr) {
            for (size_t r = 0; r < roles.size(); ++r) {
                set_role(*ch, role, roles[r], cores[on[col[r]]]);
            }
        }
        return total;
    };
    // per chip (own programs): all of the chip's port roles at once over the grid's cores, planners on the rest
    auto place_own_opt = [&]() {
        placed.clear();
        for (auto& r : role_cores) {
            r.clear();
        }
        for (const auto& at : mesh_coords) {
            Chip& ch = placed[{at[0], at[1]}];
            ch.dir = dirs_of(at);
            const auto hop = port_hops(at, ch);
            std::vector<std::pair<uint32_t, RoleRef>> roles;
            for (uint32_t role = 0; role < n_roles_types; ++role) {
                for (const auto& r : chip_roles(ch, role)) {
                    roles.emplace_back(role, r);
                }
            }
            TT_FATAL(roles.size() + P_cores <= cores.size(), "sparse_kv_dispatch v3: too few grid cores for the port cores");
            std::vector<std::vector<int64_t>> a(roles.size(), std::vector<int64_t>(cores.size()));
            for (size_t r = 0; r < roles.size(); ++r) {
                for (size_t j = 0; j < cores.size(); ++j) {
                    const auto& [role, rr] = roles[r];
                    a[r][j] = role_weight(role) * hop[rr.d * L + rr.l][j];
                }
            }
            const auto col = min_cost_assignment(a, nullptr);
            std::set<CoreKey> tk;
            for (size_t r = 0; r < roles.size(); ++r) {
                const auto& [role, rr] = roles[r];
                set_role(ch, role, rr, cores[col[r]]);
                tk.insert(key_of(cores[col[r]]));
                if (at == coord) {
                    role_cores[role].insert(key_of(cores[col[r]]));
                }
            }
            const auto pl = choose_planners(tk);
            TT_FATAL(pl.has_value(), "sparse_kv_dispatch v3: too few cores for {} planners", P);
            ch.planners = *pl;
        }
    };
    // one program for the mesh: a role label per core (TX, worker, helper or none), the same on every chip; each chip
    // assigns its roles of a type to that type's cores (min-cost). The labels start from the chip with the most ports'
    // own optimum and improve by pairwise swaps while the hops summed over the chips fall. False: does not fit.
    auto place_union_opt = [&]() -> bool {
        placed.clear();
        for (auto& r : role_cores) {
            r.clear();
        }
        std::vector<Chip> chips;
        std::vector<std::vector<std::vector<int64_t>>> hops;
        for (const auto& at : mesh_coords) {
            Chip ch;
            ch.dir = dirs_of(at);
            hops.push_back(port_hops(at, ch));
            chips.push_back(ch);
        }
        std::array<uint32_t, 3> need{};
        size_t richest = 0;
        for (size_t c = 0; c < chips.size(); ++c) {
            for (uint32_t role = 0; role < n_roles_types; ++role) {
                need[role] = std::max<uint32_t>(need[role], chip_roles(chips[c], role).size());
            }
            if (chip_roles(chips[c], 0).size() > chip_roles(chips[richest], 0).size()) {
                richest = c;
            }
        }
        const uint32_t n_port = need[0] + need[1] + need[2];
        if (n_port + P_cores > cores.size()) {
            return false;
        }
        // initial labels: the richest chip's own optimum over all roles (3: no port role)
        std::vector<uint32_t> label(cores.size(), 3);
        {
            std::vector<std::pair<uint32_t, uint32_t>> slots;  // (role, port q) per needed role slot
            std::vector<std::vector<int64_t>> a;
            for (uint32_t role = 0; role < n_roles_types; ++role) {
                const auto roles = chip_roles(chips[richest], role);
                for (const auto& r : roles) {
                    std::vector<int64_t> row(cores.size());
                    for (size_t j = 0; j < cores.size(); ++j) {
                        row[j] = role_weight(role) * hops[richest][r.d * L + r.l][j];
                    }
                    a.push_back(row);
                    slots.emplace_back(role, 0);
                }
            }
            const auto col = min_cost_assignment(a, nullptr);
            for (size_t r = 0; r < col.size(); ++r) {
                label[col[r]] = slots[r].first;
            }
        }
        // cost cache per (chip, type)
        auto on_type = [&](uint32_t role) {
            std::vector<uint32_t> on;
            for (uint32_t j = 0; j < cores.size(); ++j) {
                if (label[j] == role) {
                    on.push_back(j);
                }
            }
            return on;
        };
        auto type_cost = [&](uint32_t role) {
            const auto on = on_type(role);
            int64_t t = 0;
            for (size_t c = 0; c < chips.size(); ++c) {
                t += assign_type(nullptr, chips[c], hops[c], role, on);
            }
            return t;
        };
        std::array<int64_t, 4> cost{};
        for (uint32_t role = 0; role < n_roles_types; ++role) {
            cost[role] = type_cost(role);
        }
        auto total = [&]() { return cost[0] + cost[1] + cost[2]; };
        const int64_t start = total();
        for (uint32_t pass = 0; pass < 8; ++pass) {
            bool better = false;
            for (uint32_t i = 0; i + 1 < cores.size(); ++i) {  // (cores.back(): planner 0, fixed)
                for (uint32_t j = i + 1; j + 1 < cores.size(); ++j) {
                    if (label[i] == label[j]) {
                        continue;
                    }
                    const uint32_t ri = label[i], rj = label[j];
                    std::swap(label[i], label[j]);
                    const int64_t ci = ri < 3 ? type_cost(ri) : 0, cj = rj < 3 ? type_cost(rj) : 0;
                    const int64_t before = (ri < 3 ? cost[ri] : 0) + (rj < 3 ? cost[rj] : 0);
                    if (ci + cj < before) {
                        if (ri < 3) {
                            cost[ri] = ci;
                        }
                        if (rj < 3) {
                            cost[rj] = cj;
                        }
                        better = true;
                    } else {
                        std::swap(label[i], label[j]);
                    }
                }
            }
            if (!better) {
                break;
            }
        }
        size_t c = 0;
        std::set<CoreKey> used;
        for (const auto& at : mesh_coords) {
            Chip ch = chips[c];
            for (uint32_t role = 0; role < n_roles_types; ++role) {
                assign_type(&ch, chips[c], hops[c], role, on_type(role));
            }
            ++c;
            placed[{at[0], at[1]}] = ch;
        }
        for (uint32_t j = 0; j < cores.size(); ++j) {
            if (label[j] < 3) {
                role_cores[label[j]].insert(key_of(cores[j]));
                used.insert(key_of(cores[j]));
            }
        }
        const auto pl = choose_planners(used);
        if (!pl) {
            return false;
        }
        for (auto& [_, ch] : placed) {
            ch.planners = *pl;
        }
        log_info(
            tt::LogOp,
            "sparse_kv_dispatch PLACE=opt union: weighted hops over {} chips {} -> {} (TX x2)",
            chips.size(),
            start,
            total());
        return true;
    };
    // Placement walks the fabric of every chip""",
)
rep(
    """        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        static_cast<const void*>(mesh_device),""",
    """        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        static_cast<const void*>(mesh_device),""",
)
rep(
    """        kn.ppc,
        K,""",
    """        kn.ppc,
        kn.place,
        K,""",
)
open(f, "w").write(s)
print("ok")
