# SFPLOADMACRO schedule feasibility search for the trunc_fast lm6 op graph (usage: python3 schedule_search.py <period>).
# Result on this graph: period 6 feasible (the lm6 schedule in kernels/trunc_sfpu.hpp), period 5 infeasible.
# Brute-force search for a SFPLOADMACRO schedule of the trunc ALG-F' op graph (see trunc_fast design notes).
import itertools, sys

P = int(sys.argv[1]) if len(sys.argv) > 1 else 6
# ops: name -> (unit, latency, chain)  chain: 'a' (in-place on A's reg), 'b' (on B's reg), 'x' (explicit-only)
OPS = {
    "AND": ("S", 1),
    "MY": ("M", 2),
    "EE": ("S", 1),
    "SK": ("R", 1),
    "EM": ("S", 1),
    "S7": ("R", 1),
    "MU": ("M", 2),
    "SG": ("S", 1),
    "CA": ("S", 1),
    "ST": ("St", 1),
}
CAN = {  # allowed placements
    "AND": ["A", "X"],
    "MY": ["A", "X"],
    "EE": ["A", "X"],
    "SK": ["A", "X"],
    "EM": ["X"],
    "S7": ["X"],
    "MU": ["B", "X"],
    "SG": ["X"],
    "CA": ["B", "X"],
    "ST": ["A", "B"],
}
# deps: op -> list of (producer, ...) ; 'LA' / 'LB' are the loads
DEPS = {
    "AND": ["LA"],
    "MY": ["AND"],
    "EE": ["MY"],
    "SK": ["EE", "S7"],
    "S7": ["EM"],
    "MU": ["LB"],
    "SG": ["SK", "MU"],
    "CA": ["SG"],
    "ST": ["CA"],
}
LAT = {k: v[1] for k, v in OPS.items()}
LAT["LA"] = 1
LAT["LB"] = 1
best = []
for rB in range(1, P):
    xres = [r for r in range(P) if r not in (0, rB)]
    for place in itertools.product(*[CAN[o] for o in OPS]):
        pl = dict(zip(OPS, place))
        # per macro at most one op per unit
        ok = True
        for m in "AB":
            units = [OPS[o][0] for o in OPS if pl[o] == m]
            if len(units) != len(set(units)):
                ok = False
                break
        if not ok:
            continue
        nx = sum(1 for o in OPS if pl[o] == "X")
        if nx > len(xres):
            continue
        sched = [o for o in OPS if pl[o] in "AB" and o != "ST"]
        kinds = set(sched)
        if "MY" in kinds and "MU" in kinds:
            kinds = (kinds - {"MY", "MU"}) | {"MAD"}
        if len(kinds) > 4:
            continue
        # time assignment by DFS in topological order
        order = ["EM", "S7", "AND", "MY", "EE", "SK", "MU", "SG", "CA", "ST"]
        lm = {"A": 0, "B": rB}

        def cand_times(o, t_min):
            if pl[o] == "X":
                return [t for t in range(t_min, t_min + 3 * P) if t % P in xres]
            base = lm[pl[o]]
            return [t for t in range(max(t_min, base + 1), base + 9)]

        def ready(o, T):
            if o == "EM":
                return 1  # refined below via x-source check
            t = 0
            for d in DEPS[o]:
                if d == "LA":
                    t = max(t, 0 + 1)
                elif d == "LB":
                    t = max(t, rB + 1)
                else:
                    t = max(t, T[d] + LAT[d])
            return t

        def check(T):
            # unit residues
            use = {}
            for o, t in T.items():
                u = OPS[o][0]
                key = (u, t % P)
                if key in use:
                    return False
                use[key] = o
            # explicit residues distinct (also from LM slots)
            ex = [T[o] % P for o in T if pl[o] == "X"]
            if len(ex) != len(set(ex)):
                return False
            # Simple/Round collision rule (CA scheduled writes L16)
            for r in range(P):
                s = use.get(("S", r))
                rr = use.get(("R", r))
                if s and rr:
                    if not (s == "CA" and pl["CA"] == "B"):
                        return False
            # EM x-source: from A's reg before AND executes (strictly before), or B's reg after LB, before MU result
            t = T["EM"]
            src_a = t >= 1 and t < T["AND"] + (0 if pl["AND"] == "A" else 1) and t <= T["AND"]
            src_a = t >= 1 and t < T["AND"]
            src_b = t >= rB + 1 and t < T["MU"] + 2
            if not (src_a or src_b):
                return False
            # MU reading B's reg must happen before anything else overwrites (nothing else on b before SG)
            return True

        def dfs(i, T):
            if i == len(order):
                return dict(T) if check(T) else None
            o = order[i]
            tmin = ready(o, T)
            for t in cand_times(o, tmin):
                T[o] = t
                # prune unit residue collisions early
                u = OPS[o][0]
                if any(OPS[p][0] == u and T[p] % P == t % P for p in T if p != o):
                    continue
                r = dfs(i + 1, T)
                if r:
                    return r
            T.pop(o, None)
            return None

        T = dfs(0, {})
        if T:
            best.append((rB, pl, T))
print(f"P={P}: {len(best)} feasible placements")
for rB, pl, T in best[:8]:
    print("rB", rB, {o: (pl[o], T[o]) for o in OPS})
