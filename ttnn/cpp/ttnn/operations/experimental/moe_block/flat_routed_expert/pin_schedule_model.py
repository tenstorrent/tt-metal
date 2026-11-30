"""Host model of expert_schedule.hpp::pin_hot_expert + assign_ring_regions (pin_hot_experts 1 / 2, auto cold): which routings
slice one or two hot experts and whether the ring regions can be assigned (else the kernel falls back to the plain order).
Plain order = experts with tokens, most sub-blocks first (ties: expert order). usage: import and call schedule(...)."""

REGIONS = 2


def plain_order(counts, sb_rows):
    ex = [(e, -(-c // sb_rows)) for e, c in enumerate(counts) if c > 0]
    return sorted(ex, key=lambda t: (-t[1], t[0]))  # (expert, sub_blocks)


def assign_regions(entries):
    """entries: list of (load, last_use). True if a region can be assigned to every load (see assign_ring_regions)."""
    loads = max(l for l, _ in entries) + 1
    first_use = {}
    retire = []  # (entry index, load)
    for i, (l, last) in enumerate(entries):
        first_use.setdefault(l, i)
        if last:
            retire.append((i, l))
    for load in range(loads):
        if load < REGIONS:
            continue
        if retire[load - REGIONS][0] >= first_use[load]:
            return False
    return True


def pin(plain, ratio=4, chunk=1, cold_mode=0, hot_count=1):
    """plain: [(expert, sub_blocks)] in plain order. Returns (entries, info): entries = [(expert, sub_blocks, load, last_use)]."""
    n = len(plain)
    sbk = [s for _, s in plain]
    plain_entries = [(e, s, i, True) for i, (e, s) in enumerate(plain)]
    if n < 2:
        return plain_entries, "plain"
    cold_lim = cold_mode
    if cold_mode == 0:
        few = sum(1 for s in sbk if s <= 1)
        cold_lim = 1 if few * 4 >= n else 2
    hot = max(range(n), key=lambda i: (sbk[i], -i))  # first max (strict > in the loop)
    hot = min(i for i in range(n) if sbk[i] == max(sbk))
    h1 = sbk[hot]
    if ratio > 0 and h1 * (n - 1) < ratio * (sum(sbk) - h1):
        return plain_entries, "plain (ratio)"
    hot2 = None
    if hot_count >= 2:
        cand = [i for i in range(n) if i != hot]
        best = None
        for i in cand:
            if best is None or sbk[i] > sbk[best]:
                best = i
        if best is not None and sbk[best] > cold_lim and n >= 3:
            rest = sum(sbk) - h1 - sbk[best]
            if sbk[best] * (n - 2) >= ratio * rest:
                hot2 = best
    others = [i for i in range(n) if i != hot and sbk[i] <= cold_lim] + [
        i for i in range(n) if i != hot and sbk[i] > cold_lim
    ]
    cold = sum(1 for i in range(n) if i != hot and sbk[i] <= cold_lim)
    cold1, chunks2 = cold, 0
    if hot2 is not None:
        h2 = sbk[hot2]
        cold1 = (cold * h1 + (h1 + h2) // 2) // (h1 + h2)
        cold1 = 1 if cold1 < 1 else (cold - 1 if cold1 + 1 > cold else cold1)
        chunks2 = min(h2 // chunk, (cold - cold1) + 1) if cold >= 1 else 0
        if cold < 2 or chunks2 < 2:
            hot2, cold1 = None, cold
        else:
            others.remove(hot2)
    chunks = min(h1 // chunk, cold1 + 1)
    if chunks < 2:
        return plain_entries, "plain (chunks)"
    entries, st = [], {"next_other": 0, "next_load": 0}

    def put_other():
        src = others[st["next_other"]]
        st["next_other"] += 1
        entries.append((plain[src][0], sbk[src], st["next_load"], True))
        st["next_load"] += 1

    def slice_(h_entry, n_chunks, cold_slots):
        load = st["next_load"]
        st["next_load"] += 1
        total = sbk[h_entry]
        for c in range(n_chunks):
            sbs = total // n_chunks + (1 if c < total % n_chunks else 0)
            entries.append((plain[h_entry][0], sbs, load, c + 1 == n_chunks))
            if c < cold_slots and st["next_other"] < len(others):
                put_other()

    slice_(hot, chunks, cold1)
    if hot2 is not None:
        slice_(hot2, chunks2, cold - cold1)
    while st["next_other"] < len(others):
        put_other()
    if not assign_regions([(l, last) for _, _, l, last in entries]):
        return plain_entries, "plain (regions)"
    return entries, "sliced 2" if hot2 is not None else "sliced 1"
