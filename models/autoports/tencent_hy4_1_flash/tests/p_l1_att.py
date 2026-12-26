"""Models of the attentions' kernels for p_l1.py: p_k_* (sliding window), p_d1_*, p_d2_*, p_d3_* (sparse). Written by hand from the kernels.
Their circular buffers all lie on the control block and are only counted: by eye, not checked here."""
ALL4, GRID = range(4), [(x, y) for y in range(10) for x in range(11)]

T8, T16, T32 = 1088, 2048, 4096
CASE = dict(start=8192, end=None)  # the chunk; end None: start + T. Set by the driver


LAST, ROW = {}, {}


def chunk(T):
    s = CASE["start"]
    return s, s + (CASE["end"] or T)


def span(i, each, n):
    return min(i * each, n), min(i * each + each, n)


def model(b, P, name, ps, last):
    LAST.update(last)
    s = P[0].src
    fn = swa if s == "p_k_a.cpp" else d1 if s.startswith("p_d1") else d2a if s == "p_d2_a.cpp" else d2b if s == "p_d2_m.cpp" else d3a if s in ("p_d3_s.cpp", "p_d3_a.cpp") else d3b if s == "p_d3_o.cpp" else None
    assert fn, (name, s)
    fn(b, P)


def swa(b, P):
    """phases: 0 rows to their owners, norms; 1 behind barrier 1: gates out, q, products; 2 behind barrier 2 (all gates in DRAM): K, V,
    scores, values; 3 (second pass) q and products again, 4 behind barrier 3: its scores and values, and the output"""
    k = P[0]
    D = {n: int(v) for n, v in k.d.items()}
    B, base = k.common[0] - b.base, 0
    R, PER, G, PASSES, ATT, cols = (D["PK_" + n] for n in ("R", "PER", "G", "PASSES", "ATT", "COLS"))
    WPAGE, LPAGE, QPAGE, OPAGE, KRPAGE = 16 * T8, 20 * T16, 32 * T16, 8 * T16, 2 * T32
    QROW, KROW, VROW = 6 * T16 + 2 * T32, 6 * T8, 8 * T16
    start, end = chunk(R * 32)
    prior = min(16, start // 32)
    core_of = lambda g, j: j * 11 + g if g < 11 else (g - 3) * 11 + j
    rows = lambda x: span(x, PER, R)[1] - span(x, PER, R)[0]
    first = lambda i: max(0, min(i * ATT, R) + prior - 16)
    kvr = (R + prior + G - 1) // G
    last = 2 if PASSES == 1 else 4
    # multicasts: each sender waits for its own acknowledgements; a core asks for the next train only when the count of the last is here
    line = lambda c, d: (*GRID[c], *GRID[d])
    for g0 in (0,) if PASSES == 2 else (0, G):
        for j in range(8):
            b.cast("p_k_a.cpp", 0, core_of(g0, j), line(core_of(g0 + 1, j), core_of(min(g0 + G, 11) - 1, j)), ("own", core_of(g0, j)), receipt=True)
    for g in range(13 if PASSES == 2 else 12):
        b.cast("p_k_a.cpp", 0, core_of(g, 0), line(core_of(g, 1), core_of(g, 7)), ("own", core_of(g, 0)), receipt=True)
    b.cast("p_k_b.cpp", 1, 109, (0, 0, 10, 9), "barrier")
    for i, (x, y) in enumerate(GRID):
        a = lambda kind, label, off, size, src, p, **v: b.add(kind, label, v.pop("core", i), B + off, size, "p_k_" + src, p, **v)
        n = rows(x)
        a("R", ("image", "zero"), 0x200, 0x300, "*", (0, last))
        for z, v in ((0x00, "bar"), (0x10, "raw"), (0x20, "raw"), (0x30, "raw"), (0x40, "weights"), (0x50, "group"), (0x60, "kv"), (0x80, "bar"), (0x90, "weights"), (0xA0, "group"), (0xB0, "out"), (0xC0, "out"), (0xD0, "out"), (0x510, "chunk")):
            a("R", ("zero",), z, 16, "counters", 0, sync=v)
            a("W", "counters k", z, 16, "counters", (0, last), sync=v)
        a("W", "counters k", 0xE0, 0x20, "sources of flags", (0, last), sync="flags")
        a("W", "stamps", 0x100, 0x100, "*", (0, last), sync="stamps")
        a("W", "chunk", D["P_CHUNK"], 64, "a", 0, own=True)
        a("W", "chunk", 0x500, 16, "a", 0, sync="chunk")
        for r in range(n):
            a("R", ("raw",), D["P_IN"] + r * cols * T32, len(LAST["mm"].P[y][1]) * T32, "b/c", (0, 1))
        q, nk = y < n, 0 if y < 6 else (n + 9 - y) // 4
        assert not (q and nk)
        pr = 22 <= i < 22 + prior
        assert not (pr and False)
        # stage 1
        if q:
            a("W", "nw", D["P_NW"], 4 * T32, "a", 0, sync="in")
            a("R", ("nw",), D["P_NW"], 4 * T32, "c", 0, sync="in")
            a("W", "qraw", D["P_QRAW"], 32 * T32, "b", 0, sync="raw")
            a("R", ("qraw",), D["P_QRAW"], 32 * T32, "c", 0, sync="raw")
            a("W", "qn", D["P_QN"], QPAGE, "c", 0, sync="done")
        if nk:
            a("W", "nw", D["P_NW"] + 4 * T32, 2 * T32, "a", 0, sync="in")
            a("R", ("nw",), D["P_NW"] + 4 * T32, 2 * T32, "c", 0, sync="in")
            for j in range(nk):
                a("W", "kraw", D["P_KRAW"] + j * 18 * T32, 18 * T32, "b", 0, sync="raw")
                a("R", ("kraw",), D["P_KRAW"] + j * 18 * T32, 18 * T32, "c", 0, sync="raw")
                a("W", "ln", D["P_LN"] + j * (LPAGE + KRPAGE), LPAGE + KRPAGE, "c", 0, sync="done")
                a("W", "rope", D["P_ROPE"] + j * KRPAGE, KRPAGE, "a", 0, sync="in")
        a("W", "sink", D["P_NW"] + 6 * T32, 64, "a", 0, own=True)
        if pr:
            a("W", "prior", D["P_PRIOR"], LPAGE, "a", 0, sync="prior")
            a("W", "prior", D["P_PRIOR"] + LPAGE, KRPAGE, "c", 0, sync="prior")
        if q or nk:
            a("W", "acc", D["P_ACC"], 2 * T32, "c", 0, own=True)
        if n:
            a("W", "gn", D["P_GN"], 16 * T16, "c", (0, 1), sync="gn")
        # passes
        g, j = (x, y) if y < 8 else (3 + y, x) if x < 8 else (99, 0)
        for p in range(PASSES):
            if not (g < 13 if PASSES == 2 else g < 12):
                continue
            gi = g if PASSES == 2 else g % G
            g0, p1, p2, pw, pk, late_ = g - gi, (1, 3)[p], (2, 4)[p], ((1, 2), (3, 3))[p], (2, 3)[p], (2, (3.5, 4))[p]
            r0, r1 = span(gi, ATT, R)
            k0, k1 = span(gi, kvr, R + prior)
            late = D["PK_LATE"]
            pre = (0, 1) if p == 0 else (2, 3)
            if p == 0:
                a("W", "wq", D["P_WQ"], 16 * WPAGE, "a", pre, sync="weights")
            else:
                a("W", "wq", D["P_WQ"], late * WPAGE, "a", 3, sync="weights")
                a("W", "wq", D["P_WQ"] + late * WPAGE, (16 - late) * WPAGE, "a", (2, 3), sync="weights")
            if r1 > r0:
                a("R", ("wq",), D["P_WQ"], 16 * WPAGE, "c", p1, sync="weights")
            for q_ in range(min(2, r1 - r0)):
                a("W", "qrope", D["P_QROPE"] + q_ * KRPAGE, KRPAGE, "a", p1, sync="q rows")
                a("W", "qa", D["P_QA"] + q_ * QPAGE, QPAGE, "a", p1, sync="q rows")
            a("W", "q", D["P_Q"], (r1 - r0) * QROW, "c", p1, own=True)
            a("W", "wkv", D["P_WKV"], 14 * WPAGE, "a", pw, sync="weights")
            for q_ in range(min(2, k1 - k0)):
                a("W", "lat", D["P_LAT"] + q_ * 16 * T16, 16 * T16, "a", pw, sync="q rows")
            a("W", "prod", D["P_PROD"], min(3, k1 - k0) * (KROW + VROW), "c", pw, sync="q rows")
            for v in range(k0, k1):
                for c in range(G):
                    c0, c1 = span(c, ATT, R)
                    f = first(c)
                    if c1 > c0 and f <= v < c1 + prior:
                        to = core_of(g0 + c, j)
                        a("W", "kv", D["P_K"] + (v - f) * KROW, KROW, "b", pk, sync="kv", core=to)
                        a("W", "kv", D["P_V"] + (v - f) * VROW, VROW, "b", pk, sync="kv", core=to)
            if r1 > r0:
                v0 = first(gi)
                nv = r1 + prior - v0
                a("W", "kr", D["P_KR"], nv * KRPAGE, "a", late_, sync="q rows")
                a("R", ("kr",), D["P_KR"], nv * KRPAGE, "c", late_, sync="q rows")
                for w in range(nv):
                    a("R", ("kv",), D["P_K"] + w * KROW, KROW, "c", late_, sync="kv")
                    a("R", ("kv",), D["P_V"] + w * VROW, VROW, "c", late_, sync="kv")
                a("R", ("q",), D["P_Q"], (r1 - r0) * QROW, "c", late_, own=True)
                m = min(2, r1 - r0)
                # own core: behind the last use of the weights of this pass, before those of the next (its first pages wait for L_OUT)
                a("W", "e", D["P_E"], m * 17 * T16, "c", late_, sync="weights" if p == 0 and D["P_E"] + m * 17 * T16 <= D["P_WQ"] + late * WPAGE or p == 1 or PASSES == 1 else None)
                a("W", "ones", D["P_ONES"], T16 + T32, "c", late_, sync="weights")
                a("W", "out", D["P_OUT"], m * OPAGE, "c", late_, sync="weights")
                a("W", "gate", D["P_GATE"], m * OPAGE, "a", late_, sync="weights")
            if p == PASSES - 1:
                h = (p if PASSES == 2 else g // G) * 8 + j
                for r in range(r0, r1):
                    rx = r // PER
                    a("W", "attention", D["P_HOME"] + (h // 10 * rows(rx) + r % PER) * OPAGE, OPAGE, "b", last, core=h % 10 * 11 + rx)
        if PASSES == 2 and y < 8:
            a("W", "attention", D["P_HOME"], n * OPAGE, "a", 4)
        nr = (end - start + 31) // 32
        if i < 32 and i < nr:
            a("W", "ring page", D["P_E"], LPAGE, "b", last, sync="weights")  # behind L_A


def d1(b, P):
    k = P[0]
    D = {n: int(v) for n, v in k.d.items()}
    B, R, PER, cols = k.common[0] - b.base, D["PD_R"], D["PD_PER"], D["PD_COLS"]
    for i, (x, y) in enumerate(GRID):
        a = lambda kind, label, off, size, src, p=0, **v: b.add(kind, label, v.pop("core", i), B + off, size, "p_d1_" + src, p, **v)
        n = span(x, PER, R)[1] - span(x, PER, R)[0]
        q, kk = y < n, 4 <= y < 4 + n
        a("R", ("image", "zero"), 0x200, 0x1C0, "*", fresh=False)
        a("R", ("image", "zero"), 0x600, cols * 4, "*")
        for z in (0x10, 0x20, 0x30, 0x40):
            a("R", ("zero",), z, 16, "counters", sync="counters")
            a("W", "counters d", z, 16, "counters", sync="counters")
        a("W", "chunk", 0x80, 64, "a", sync="counters")
        a("W", "stamps", 0x140, 0xC0, "*", sync="stamps")
        for r in range(n):
            a("R", ("raw",), D["P_IN"] + r * cols * T32, len(LAST["mm"].P[y][1]) * T32, "a/c")
        if n:
            a("W", "zero tile", D["P_ZERO"], T32, "c", own=True)
            a("W", "gn", D["P_GN"], 16 * T16, "c", sync="gn")
        if q or kk:
            a("W", "const", D["P_CONST"], 27 * T32, "a", sync="task")
            a("W", "acc", D["P_ACC"], T32, "c", own=True)
        if q:
            a("W", "qraw", D["P_QRAW"], 32 * T32, "a", sync="raw")
            a("R", ("qraw",), D["P_QRAW"], 32 * T32, "c", sync="raw")
            a("W", "qn", D["P_QN"], 32 * T16, "c", sync="done")
        if kk:
            a("W", "kraw", D["P_KRAW"], 23 * T32, "a", sync="raw")
            a("R", ("kraw",), D["P_KRAW"], 23 * T32, "c", sync="raw")
            for nme, size, src in (("P_ROPE", 2 * T32, "a"), ("P_ROPEK", 2 * T32, "a"), ("P_LN", 18 * T16, "c"), ("P_TK", 4 * T16, "c"), ("P_PV", 4 * T32, "c"), ("P_PG", 4 * T32, "c"), ("P_PO", 4 * T32, "c"), ("P_HW", T32, "c"), ("P_PAGE", 2 * 4608 + 1024, "b"), ("P_KEYPG", 2176, "b")):
                a("W", nme, D[nme], size, src, sync=nme)
            to = 99 + ((x * PER + y - 4) >> 3)
            a("W", "keyout", D["P_KEYOUT"], 2176, "b", sync="keyout", core=to)
        if kk or y == 9 and x < (R + 7) // 8:
            a("W", "pt", D["P_PT"], 128, "b", own=True)


def d2_me(D, i, chip, start, end, row0):
    R = D["PD_R"]
    team = 110 // R
    perq = -(-32 // team)
    r, j = i // team, i % team
    s = start + row0 * 32
    on = r < R and s + r * 32 < end
    own = lambda q: (s + r * 32 + q) // 4
    scored = own(31) > 511
    tiles = (((own(31) + 3 - chip) >> 2) + 31) >> 5 if scored else 0
    return dict(team=team, perq=perq, r=r, j=j, on=on, scored=scored, tiles=tiles, mine=max(0, (tiles - j + team - 1) // team), heads=0 if not scored or j >= 16 else (16 - j + team - 1) // team, q0=min(j * perq, 32), q1=min(j * perq + perq, 32), lists=max(0, min(j * perq + perq, 32, end - s - r * 32) - min(j * perq, 32)), own=own)  # lists: its tokens in front of the end


def with_lists(chip, row0):
    """cores that made lists"""
    R = min(CASE["T"] // 32, 16)
    v = {i: d2_me(dict(PD_R=R), i, chip, *chunk(CASE["T"]), row0) for i in range(110)}
    return {i for i, m in v.items() if m["on"] and m["scored"] and m["q0"] < m["q1"]}


def d2a(b, P):
    """phases: 0 queries, 1 scores: a team's member sends or keeps scores only when all 16 heads' queries are with every member"""
    k = P[0]
    D = {n: int(v) for n, v in k.d.items()}
    ROW["row0"] = k.common[9]
    B, row0, WPAGE, port, scr = k.common[0] - b.base, k.common[9], 16 * T8, D["PD_PI"] * (110 // D["PD_R"]), D["PD_SCR"]
    start, end = chunk(CASE["T"])
    for i in range(110):
        for chip in ALL4:
            me = d2_me(D, i, chip, start, end, row0)
            a = lambda kind, label, off, size, src, p=0, **v: b.add(kind, label, v.pop("core", i), B + off, size, "p_d2_" + src, p, chips=[chip], **v)
            a("R", ("image", "zero"), 0x200, 0x1C0, "*", (0, 1), fresh=False)
            for z in (0x100, 0x110, 0x120, 0x130):
                a("R", ("zero", "zero word"), z, 16, "counters", 0, sync="counters", fresh=False)
                a("W", "counters d", z, 16, "counters", (0, 1), sync="counters")
            a("W", "chunk", 0x80, 64, "a", 0, sync="counters")
            a("W", "stamps", 0x140, 0xC0, "*", (0, 1), sync="stamps")
            if not (me["on"] and me["scored"]):
                continue
            if me["heads"]:
                a("W", "qn", D["P_QN"], 32 * T16, "a", 0, sync="in")
                a("W", "rope", D["P_ROPE"], 2 * T32, "a", 0, sync="in")
                a("W", "wq", D["P_WQ"], min(2, me["heads"]) * 8 * WPAGE, "a", 0, sync="w")
                a("R", ("wq",), D["P_WQ"], min(2, me["heads"]) * 8 * WPAGE, "c", 0, sync="w")
                for h in range(me["heads"]):
                    for t in range(me["team"]):
                        a("W", "iq", D["P_IQ"] + (me["j"] + h * me["team"]) * 4 * T16, 4 * T16, "b/c", 0, core=me["r"] * me["team"] + t)
            a("R", ("iq",), D["P_IQ"], 64 * T16, "c", 1)
            for nme, size, src, p in (("P_ONES", 16 * T16, "a", 0), ("P_HW", T32, "a", 0), ("P_WT", 16 * T32, "c", 0), ("P_PT", 8192, "a", 0), ("P_KRAW", 4 * 2176, "a", (0, 1)), ("P_KEYS", 6 * 4 * T8, "a", (0, 1))):
                a("W", nme, D[nme], size, src, p, sync=nme)
            a("W", "sc", D["P_SC"], min(scr, me["mine"]) * T32, "c", 1, sync="sc")
            for q in range(32):
                to, per = me["r"] * me["team"] + q // me["perq"], D["P_SCIN"] + q % me["perq"] * port * 128
                for s in range(me["j"], min(me["tiles"], port), me["team"]):
                    a("W", "scin", per + s * 128, 128, "b", 1, sync="portion", core=to)
            if me["q0"] < me["q1"]:
                a("W", "P_SORT", D["P_SORT"], D["P_EX"] - D["P_SORT"], "a/b", 1, own=True)
                a("W", "ex", D["P_EX"] + chip * me["perq"] * 3136, me["lists"] * 3136, "a/b", 1, own=True)
                for q in range(me["lists"]):
                    a("R", ("scin",), D["P_SCIN"] + q * port * 128, min(me["tiles"], port) * 128, "a/b", 1, sync="portion")


def d2b(b, P):
    k = P[0]
    D = {n: int(v) for n, v in k.d.items()}
    B, row0 = k.common[0] - b.base, k.common[9]
    start, end = chunk(CASE["T"])
    for i in range(110):
        for chip in ALL4:
            me = d2_me(D, i, chip, start, end, row0)
            a = lambda kind, label, off, size, p=0, **v: b.add(kind, label, i, B + off, size, "p_d2_m", p, chips=[chip], **v)
            a("Z", "zero", 0x100, 0x40, 0)
            a("W", "chunk", 0x80, 128, 0, own=True)
            a("W", "stamps", 0x180, 0x40, 0, sync="stamps")
            if not me["on"] or not me["lists"]:
                continue
            a("W", "P_SORT", D["P_SORT"], D["P_EX"] - D["P_SORT"], 0, own=True)
            a("W", "list", D["P_LIST"], me["lists"] * 1088, 0, own=True)
            for q in range(me["q0"], me["q0"] + me["lists"]):
                if me["own"](q) > 511:
                    for c in range(4):
                        a("R", ("ex",), D["P_EX"] + (c * me["perq"] + q - me["q0"]) * 3136, 3136, 0)


def head_core(s, h):
    return (s * 4 + h // 8) * 11 + h % 8 if s < 2 else (8 + h // 8) * 11 + h % 8 if h < 16 else (h - 16) // 2 * 11 + 8 + h % 2


def sender_core(s, i):
    s = s * 4 + i
    return s * 11 + 10 if s < 10 else (8 + (s - 10) // 2) * 11 + 8 + (s - 10) % 2


def d3a(b, P):
    k = P[0]
    D = {n: int(v) for n, v in k.d.items()}
    B, R, HALF = k.common[0] - b.base, D["PD_R"], D["PD_HALF"]
    BLOCK, WPAGE, PART = 19 * T16, 16 * T8, 9 * T16
    for s in range(3):
        n = (R - s + 2) // 3 if R > s else 0
        for h in range(32):
            a = lambda kind, label, off, size, src, p=0, **v: b.add(kind, label, head_core(s, h), B + off, size, "p_d3_" + src, p, **v)
            a("R", ("image", "zero"), 0x200, 0x1C0, "*", fresh=False)
            for z in (0x50C - 12, 0x510, 0x520, 0x530, 0x540, 0x550):
                a("R", ("zero", "sink"), z, 16, "counters", sync="counters", fresh=False)
                a("W", "counters d", z, 16, "counters", sync="counters")
            a("W", "stamps", 0x140, 0xC0, "*", sync="stamps")
            if not n:
                continue
            a("W", "ring3", D["P_RING"], 2 * HALF * BLOCK, "s", sync="half")
            a("R", ("ring3",), D["P_RING"], 2 * HALF * BLOCK, "c", sync="half", fresh=False)
            for nme, size, src in (("P_W", 30 * WPAGE, "b"), ("P_QN", 32 * T16, "b"), ("P_ROPE", 2 * T32, "b"), ("P_ONES", T16, "b"), ("P_Q", 6 * T16, "c"), ("P_QV", 18 * T16, "c"), ("P_E", HALF * T16, "c"), ("P_N", 17 * T32, "c")):
                a("W", nme, D[nme], size, src, sync=nme)
            a("W", "part", D["P_PART"], n * PART, "c", own=True)
        for m in range(4 if n else 0):  # nothing orders them: a sender waits for half N - 2, not for the one before it, and the sets do not wait
            for box in ((0, 8, 7, 9), (8, 0, 9, 7)) if s == 2 else ((0, s * 4, 7, s * 4 + 3),):
                b.cast("p_d3_s.cpp", 0, sender_core(s, m), box, ("sender", s, m, box))
        for m in range(4):
            a = lambda kind, label, off, size, src, p=0, **v: b.add(kind, label, sender_core(s, m), B + off, size, "p_d3_" + src, p, **v)
            a("R", ("image", "zero"), 0x200, 0x1C0, "*", fresh=False)
            for z in (0x510, 0x540, 0x550, 0x5A0, 0x5B0, 0x5C0):  # C_CR, F_HALF on sender 0, F_JOIN, C_JOIN
                a("R", ("zero", "sink"), z, 16, "counters", sync="counters", fresh=False)
                a("W", "counters d", z, 16, "counters", sync="counters")
            a("W", "source of F_JOIN", 0x5D0, 16, "j", own=True)
            a("W", "chunk", 0x80, 128, "s/j", own=True)
            a("W", "stamps", 0x140, 0xC0, "*", sync="stamps")
            a("W", "flags d", 0x560, 0x40, "s", own=True)  # F_SRC: two of 32 bytes
            if n:
                # senders 1 to 3: blocks they make; sender 0: the halves they bring, half N once N - 2 has been sent on
                a("W", "blocks", D["P_RING"], 2 * HALF * BLOCK, "s", **(dict(own=True) if m else dict(sync="half")))
                if not m:
                    a("R", ("blocks",), D["P_RING"], 2 * HALF * BLOCK, "s", sync="half", fresh=False)
                for nme, size, src in (("S_PT", 8192, "s"), ("S_ZERO", 128, "s"), ("S_MASK", D["S_GROUPS"] * 4, "j"), ("S_LISTS", 32 * 1088, "j")):
                    a("W", nme, D[nme], size, src, sync=nme)
                # places 0 and 1: row i of whoever joins it, once the three makers have used row i - 2; place 2: the core's own rows before they are given
                J = D["S_JOINB"]
                for w in range(2):
                    a("W", "joined", D["S_JOIN"] + w * J, J, "j", sync="join")
                    a("R", ("joined",), D["S_JOIN"] + w * J, J, "s", sync="join", fresh=False)
                a("W", "S_JOIN own", D["S_JOIN"] + 2 * J, J, "j", own=True)


def d3b(b, P):
    k = P[0]
    D = {n: int(v) for n, v in k.d.items()}
    B, R, PER, out, row0, PART = k.common[0] - b.base, D["PD_R"], D["PD_PER"], k.common[10], k.common[11], 9 * T16
    for i, (x, y) in enumerate(GRID):
        a = lambda kind, label, off, size, src, p=0, **v: b.add(kind, label, i, B + off, size, "p_d3_" + src, p, **v)
        a("Z", "zero", 0x510, 0x50, "o", 0)
        a("Z", "zero", 0x5A0, 0x30, "o", 0)
        a("Z", "zero", 0x500, 16, "o", 0, sync="sink")
        c0 = x * PER
        lo, hi = max(c0, row0), min(c0 + PER, row0 + R)
        if y >= 8 or lo >= hi:
            continue
        a("W", "chunk", 0xC0, 64, "o", 0, own=True)
        a("W", "sink", 0x500, 16, "o", 0, sync="sink")
        a("W", "gate3", D["P_GATE"], min(2, hi - lo) * 8 * T16, "o", 0, sync="gate")
        a("W", "rec", D["P_REC"], T32, "oc", 0, own=True)
        a("W", "tmp", D["P_TMP"], T32, "oc", 0, own=True)
        a("R", ("sum",), D["P_SUM"] + (lo - c0) * 4 * PART, (hi - lo) * 4 * PART, "oc", 0)
        a("W", "attention", out + (lo - c0) * 8 * T16, (hi - lo) * 8 * T16, "oc", 0)
