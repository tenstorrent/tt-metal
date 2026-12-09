# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX v2 cases (W1 / G1 / DB / NW / TR / CH): ONE implementation shared by the ttsim mutation harness (c-idx/idx_mut_v2.py: the auditors' W1 / G1 mutants vs these cases) and by the first silicon window
(c-idx/idx_probe_v1.py), so the cells the window runs on silicon are exactly the cells the simulator rungs were mutation-tested with.  No import-time side effects (no chdir, no simulator test).
Written after the independent audit of W1 / G1 (c-idx/AUDIT_IDX_W1_G1.md, conditions C-1 .. C-5, advisories A-1 .. A-3); the v1 rungs (sim_idx_rungs.py / sim_idx_gather.py) are unchanged.

W1  ``w1_run``: the paged decode writers (``index_tail4(tile_ids=)``) vs the shipped slab path (K1, default build) bit for bit: iq, ring, every mapped tile read back through the page table, every OTHER page
    bit-equal to its initial random bytes, the scratch page 0 written iff a lane is idle.  Families (``w1_specs``): the 32 v1 cases (pool <= 38 pages); ``big_*`` = a 16,640-page pool with the mapped pages at the
    top (tile id 4 * page + c in [65,440, 66,560): straddles 65,536: audit A-2a); ``edge_*`` = position schedules that cross the page edges 127/128, 255/256 and sit on the last page of a 3-page table
    (383), rotated by the phase so that every lane index sees an edge (audit A-2b); ``rpu3_*`` / ``rpu1_*`` = rows_per_user 3 / 1.  C-1: ``tile_tensor`` asserts 0 <= tile < pool_pages for all 32 entries and
    builds the vector from a zero-filled torch tensor before every launch.
NW  ``nw_run``: ``lanes=[]`` (the MTP draft's query-only launch) WITH ``tile_ids``: no write anywhere (the whole pool bit-unchanged), iq equal to the slab path's.
DB  ``db_run``: the default-build regression: the K1 launch vs the K0 row programs (both the DEFAULT build of the changed writers, tile_ids=None), the P1 silicon comparison of k1_silicon_smoke stage 1.
TR  ``tr_run``: program cache + trace: three eager launches with three different tile vectors (two tensors, one rewritten in place) give the right pages with ONE program cache entry; then (silicon, a trace
    region) a captured launch replayed twice with the vector (and the ring) rewritten in place before each replay.
CH  ``ch_run``: W1 decode writes into a ZERO pool, then G1 gathers each user's pages: bit-equal to ``idx_pool.write_decode`` + ``gather_stage`` (the keys = the slab path's rows).
G1  ``g1_run``: ``idx_page_gather`` vs ``pool[table]`` (entry >= pool_pages or negative -> page 0), every output page, plus a GUARD tensor allocated right after ``out`` that must stay bit-unchanged
    (audit A-3: a one-page over-write).  Cases (``g1_specs``): n1 .. n64 (n14: the over-write detector, see g1_specs), padded, n1937 (16 * 121 + 1 groups: the multi-group-per-core loop), n8192 (the 1M tier), pooledge (entries == pool_pages, pool_pages -+ 1),
    int32neg (an INT32 table with -1 / INT32_MIN), and (garbage=True) 1000 / 0xFFFFFFFF.
"""

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import sim_k1_rungs as k1
from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

TILE, BF, U32, I32, RM = ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.uint32, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
BIG_POOL = 16640
EDGE = {  # first position of each user's rows, by rows_per_user: page edges 127/128, 255/256, the last position 383 of a 3-page table
    1: [127, 128, 255, 256, 383, 0, 130, 63],
    2: [127, 255, 126, 254, 125, 253, 380, 382],
    3: [126, 127, 254, 255, 380, 381],
}
PATTERN = 0x5A5A


# ------------------------------------------------------------------------------------------------------------------ helpers
def bits(x):
    return x.to(torch.bfloat16).contiguous().view(torch.int16)


def up(dev, x, dt, lay):
    return ttnn.from_torch(x, dtype=dt, layout=lay, device=dev, memory_config=DRAM)


def tile_vec(tiles, pages):
    """C-1: the uint32 [1,1,1,32] tile vector of a launch: 32 entries, each 0 <= tile < pool_pages (idle / non-pool rows = 0), built from a zero-filled tensor."""
    tiles = torch.as_tensor(tiles, dtype=torch.int64).reshape(-1)
    assert tiles.numel() == 32, f"tile vector of {tiles.numel()} entries"
    assert (
        int(tiles.min()) >= 0 and int(tiles.max()) < pages
    ), f"C-1: tile id out of the pool: [{int(tiles.min())}, {int(tiles.max())}] pages={pages}"
    z = torch.zeros(1, 1, 1, 32, dtype=torch.int64)
    z.view(-1)[:] = tiles
    return k1.u32t(z)


def tile_host(tiles, pages):
    return ttnn.from_torch(tile_vec(tiles, pages), dtype=U32, layout=RM)


def tile_tensor(dev, tiles, pages):
    return up(dev, tile_vec(tiles, pages), U32, RM)


def free(x):
    for t in x if isinstance(x, (tuple, list)) else (x,):
        if t is not None and hasattr(t, "deallocate"):
            ttnn.deallocate(t)


# ------------------------------------------------------------------------------------------------------------------ W1
def w1_specs():
    s = {}
    for phase in range(4):
        for users in (1, 2, 4, 8, 16):
            s[f"u{users}_p{phase}_perm"] = dict(users=users, rpu=2, tpu=2, phase=phase, kind="perm")
        s[f"u4_p{phase}_ident"] = dict(users=4, rpu=2, tpu=2, phase=phase, kind="ident")
        s[f"u4_p{phase}_idle"] = dict(users=4, rpu=2, tpu=2, phase=phase, kind="idle")
        s[f"u8_p{phase}_idle"] = dict(users=8, rpu=2, tpu=2, phase=phase, kind="idle")
    for users in (4, 16):
        for phase in (0, 3):
            for kind in ("perm", "idle"):
                s[f"big_u{users}_p{phase}_{kind}"] = dict(
                    users=users, rpu=2, tpu=2, phase=phase, kind=kind, pool=BIG_POOL
                )
    for phase in range(4):
        s[f"edge_u8_p{phase}_perm"] = dict(users=8, rpu=2, tpu=3, phase=phase, kind="perm", edge=True)
        s[f"edge_u16_p{phase}_perm"] = dict(users=16, rpu=2, tpu=3, phase=phase, kind="perm", edge=True)
        s[f"edge_u8_p{phase}_idle"] = dict(users=8, rpu=2, tpu=3, phase=phase, kind="idle", edge=True)
        s[f"rpu3_u4_p{phase}"] = dict(users=4, rpu=3, tpu=3, phase=phase, kind="perm", edge=True)
    for phase in (0, 2):
        s[f"rpu1_u8_p{phase}"] = dict(users=8, rpu=1, tpu=3, phase=phase, kind="perm", edge=True)
    return s


W1_SPECS = w1_specs()
W1_REPEAT_CASES = ("u16_p0_perm", "u8_p1_idle")


def w1_setup(spec, seed):
    """Host side of a W1 case: (h, tbl, init, tiles, idle, pages)."""
    users, rpu, tpu, kind = spec["users"], spec["rpu"], spec["tpu"], spec["kind"]
    h = k1.host_inputs(users, rpu, spec["phase"], seed)
    if tpu != 2:
        h["cache"] = torch.randn(users, 1, 32 * tpu, 128, generator=torch.Generator().manual_seed(seed + 2)).bfloat16()
    if spec.get("edge"):
        lst = EDGE[rpu]
        pos = torch.full((32,), 7, dtype=torch.int64)
        for u in range(users):
            for r in range(rpu):
                pos[rpu * u + r] = lst[(u + spec["phase"]) % len(lst)] + r
        h["pos"] = pos
    g = torch.Generator().manual_seed(seed + 1)
    pages = spec.get("pool") or (1 + tpu * users + 5)
    init = torch.randn(pages, 1, 32, 128, generator=g).bfloat16()
    n = users * tpu
    if kind == "ident":
        ids = torch.arange(1, 1 + n)
    elif spec.get("pool"):
        ids = torch.randperm(260, generator=g)[:n] + (pages - 260)  # tile ids 4 * id in [65,440, 66,560)
    else:
        ids = torch.randperm(pages - 1, generator=g)[:n] + 1
    tbl = ids.reshape(users, tpu)
    for u in range(users):
        for t in range(tpu):
            init[tbl[u, t], 0] = h["cache"][u, 0, 32 * t : 32 * t + 32]
    idle = {1, 3} if kind == "idle" else set()
    tiles = torch.zeros(32, dtype=torch.int64)  # lanes outside the users: scratch
    for u in range(users):
        for r in range(rpu):
            p = int(h["pos"][rpu * u + r])
            assert (p >> 7) < tpu, f"position {p} outside the {tpu}-page table"
            tiles[rpu * u + r] = 0 if u in idle else int(tbl[u, p >> 7])
    return h, tbl, init, tiles, idle, pages


def w1_stage(dev, h):
    """The host -> device uploads of one W1 launch (every input except the pool, the ring and the tile vector).  A host write is NOT allowed while a trace is being captured (TT_FATAL
    "Writes are not supported during trace capture": the first silicon window's TR cell died on exactly this), so ``tr_run`` stages BEFORE ``begin_trace_capture``; the eager cells go through
    ``w1_launch`` (stage + launch)."""
    t = lambda x, lay=TILE, dt=BF: up(dev, x, dt, lay)  # noqa: E731
    pos = type("P", (), {})()
    pos.kv_block_start = t(k1.u32t(h["pos"]).reshape(1, 1, 1, 32), RM, U32)
    pos.kv_row_hit = t(torch.zeros(1, 32, 32, 1).bfloat16())
    return (t(h["y"]), pos, t(h["g128"]), t(h["g128"]), t(h["cos"]), t(h["sin"]), t(h["bcos"]), t(h["bsin"]))


def w1_unstage(staged):
    y, pos, *rest = staged
    free([y, pos.kv_block_start, pos.kv_row_hit, *rest])


def w1_launch_staged(staged, users, rpu, pool, ring, tile_ids, lanes=None):
    """ONE ``index_tail4`` launch on staged tensors: no host write, no upload (the only call the trace capture of ``tr_run`` contains)."""
    lane_list = [rpu * u for u in range(users)] if lanes is None else lanes
    return qsa_q4.index_tail4(
        *staged,
        ring,
        pool,
        heads=4,
        index_q_first=0,
        index_k_first=16,
        lanes=lane_list,
        user_of=list(range(len(lane_list))),
        query=True,
        rows_per_user=rpu,
        tile_ids=tile_ids,
    )


def w1_launch(dev, h, users, rpu, pool, ring, tile_ids, lanes=None):
    return w1_launch_staged(w1_stage(dev, h), users, rpu, pool, ring, tile_ids, lanes)


def w1_check(got_pool, ref, init, tbl, idle, pages, users, tpu):
    """The mismatch counts of a pool read back after a launch: mapped tiles (live users == the slab result, idle users == untouched), every other page, the scratch page."""
    bad = {"cache": 0}
    for u in range(users):
        want = init[tbl[u], 0].reshape(32 * tpu, 128) if u in idle else ref["cache"][u, 0]
        bad["cache"] += int((bits(got_pool[tbl[u], 0].reshape(32 * tpu, 128)) != bits(want)).sum())
    keep = torch.ones(pages, dtype=torch.bool)
    keep[0] = False
    keep[tbl.reshape(-1)] = False
    bad["other_pages"] = int((bits(got_pool[keep]) != bits(init[keep])).sum())
    scratch_changed = bool((bits(got_pool[0]) != bits(init[0])).any())
    bad["scratch_not_written"] = int(
        bool(idle) and not scratch_changed
    )  # idle lanes MUST have written the scratch page
    bad["scratch_written_without_idle"] = int((not idle) and scratch_changed)
    return bad


def w1_run(dev, name, seed=7, repeats=1):
    """-> (ok, mismatching dict)."""
    spec = W1_SPECS[name]
    users, rpu, tpu = spec["users"], spec["rpu"], spec["tpu"]
    h, tbl, init, tiles, idle, pages = w1_setup(spec, seed)
    ref = k1.launch(dev, h, users, rpu, k1=True)  # the shipped slab path: iq, ring, cache
    worst = {}
    for _ in range(repeats):
        pool, ring = up(dev, init, BF, TILE), up(dev, h["ring"], BF, TILE)
        tv = tile_tensor(dev, tiles, pages)
        iq = w1_launch(dev, h, users, rpu, pool, ring, tv)
        got = {"iq": ttnn.to_torch(iq).float(), "ring": ttnn.to_torch(ring).float()}
        bad = {k: int((bits(got[k]) != bits(ref[k])).sum()) for k in ("iq", "ring")}
        bad.update(w1_check(ttnn.to_torch(pool), ref, init, tbl, idle, pages, users, tpu))
        worst = {k: max(worst.get(k, 0), v) for k, v in bad.items()}
        free([pool, ring, iq, tv])
    return not any(worst.values()), worst


# ------------------------------------------------------------------------------------------------------------------ NW: lanes=() with tile_ids
def nw_run(dev, seed=7):
    users, rpu, tpu = 4, 2, 2
    spec = dict(users=users, rpu=rpu, tpu=tpu, phase=1, kind="perm")
    h, tbl, init, tiles, idle, pages = w1_setup(spec, seed)
    # the slab path with no lane: no write (the slab cache comes back as it went in), the iq it produces
    cache = up(dev, h["cache"], BF, TILE)
    ring0 = up(dev, h["ring"], BF, TILE)
    iq_ref = w1_launch(dev, h, users, rpu, cache, ring0, None, lanes=[])
    ref_iq = ttnn.to_torch(iq_ref).float()
    slab_clean = int((bits(ttnn.to_torch(cache)) != bits(h["cache"])).sum())
    pool, ring = up(dev, init, BF, TILE), up(dev, h["ring"], BF, TILE)
    tv = tile_tensor(dev, torch.zeros(32, dtype=torch.int64), pages)
    iq = w1_launch(dev, h, users, rpu, pool, ring, tv, lanes=[])
    bad = dict(
        pool_changed=int((bits(ttnn.to_torch(pool)) != bits(init)).sum()),
        ring_changed=int((bits(ttnn.to_torch(ring)) != bits(h["ring"])).sum()),
        iq_vs_slab=int((bits(ttnn.to_torch(iq).float()) != bits(ref_iq)).sum()),
        slab_cache_changed=slab_clean,
    )
    free([cache, ring0, iq_ref, pool, ring, iq, tv])
    return not any(bad.values()), bad


# ------------------------------------------------------------------------------------------------------------------ DB: the default build
DB_CASES = ("l2_p0", "l8_p1", "l16_p2", "l32_p3", "r3u2_p1", "r4u2_p3")


def db_run(dev, name, seed=7):
    return bool(k1.run_case(dev, name, repeat=2, seed=seed))


# ------------------------------------------------------------------------------------------------------------------ TR: program cache + trace
def tr_run(dev, trace, seed=7):
    """-> (ok, info).  ``trace`` False on the simulator (no trace region, slow dispatch)."""
    users, rpu, tpu, n_map = 4, 2, 2, 5
    spec = dict(users=users, rpu=rpu, tpu=tpu, phase=1, kind="perm")
    h, _, _, _, _, _ = w1_setup(spec, seed)
    ref = k1.launch(dev, h, users, rpu, k1=True)
    g = torch.Generator().manual_seed(seed + 3)
    pages = 1 + n_map * users * tpu + 7
    init = torch.randn(pages, 1, 32, 128, generator=g).bfloat16()
    ids = torch.randperm(pages - 1, generator=g)[: n_map * users * tpu] + 1
    maps = [ids[m * users * tpu : (m + 1) * users * tpu].reshape(users, tpu) for m in range(n_map)]
    for tb in maps:
        for u in range(users):
            for t in range(tpu):
                init[tb[u, t], 0] = h["cache"][u, 0, 32 * t : 32 * t + 32]

    def tiles_of(tb):
        v = torch.zeros(32, dtype=torch.int64)
        for u in range(users):
            for r in range(rpu):
                v[rpu * u + r] = int(tb[u, int(h["pos"][rpu * u + r]) >> 7])
        return v

    def state_bad(
        done,
    ):  # the pool must equal: mapped pages of the launched mappings = the slab result, the rest = init
        got = ttnn.to_torch(pool)
        bad = 0
        keep = torch.ones(pages, dtype=torch.bool)
        for m, tb in enumerate(maps):
            keep[tb.reshape(-1)] = False
            for u in range(users):
                want = ref["cache"][u, 0] if m in done else init[tb[u], 0].reshape(32 * tpu, 128)
                bad += int((bits(got[tb[u], 0].reshape(32 * tpu, 128)) != bits(want)).sum())
        bad += int((bits(got[keep]) != bits(init[keep])).sum())
        return bad

    info, ok = {}, True
    pool = up(dev, init, BF, TILE)
    cache_entries = []
    tv_a, tv_b = tile_tensor(dev, tiles_of(maps[0]), pages), tile_tensor(dev, tiles_of(maps[1]), pages)
    done = set()
    for step, (m, tv) in enumerate(
        ((0, tv_a), (1, tv_b), (2, tv_a))
    ):  # launch 3: the SAME tensor as launch 1 rewritten in place with mapping 2
        if step == 2:
            ttnn.copy_host_to_device_tensor(tile_host(tiles_of(maps[2]), pages), tv_a)
        ring = up(dev, h["ring"], BF, TILE)
        iq = w1_launch(dev, h, users, rpu, pool, ring, tv)
        iq_bad = int((bits(ttnn.to_torch(iq).float()) != bits(ref["iq"])).sum())
        free([ring, iq])
        done.add(m)
        info[f"eager{step}_pool_bad"], info[f"eager{step}_iq_bad"] = state_bad(done), iq_bad
        cache_entries.append(dev.num_program_cache_entries())
    info["cache_entries"] = cache_entries
    ok = all(v == 0 for k, v in info.items() if k.endswith("_bad")) and len(set(cache_entries)) == 1
    if trace:
        # TRACE DISCIPLINE: allocate / upload EVERYTHING before the capture; the capture contains the launch and nothing else (a host write inside it is a TT_FATAL); inputs change between replays
        # with copy_host_to_device_tensor OUTSIDE the capture; every tensor the captured program touches stays alive until the trace is released (its output too).
        ring_t = up(dev, h["ring"], BF, TILE)
        tv_t = tile_tensor(dev, tiles_of(maps[3]), pages)
        staged = w1_stage(dev, h)
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        out_t = w1_launch_staged(staged, users, rpu, pool, ring_t, tv_t)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        # the capture only RECORDS: the pool is unchanged until the first replay (m 3 = the capture's own tile vector, then m 4 after an in-place rewrite)
        info["trace_after_capture_pool_bad"] = state_bad(done)
        for step, m in enumerate((3, 4)):
            ttnn.copy_host_to_device_tensor(tile_host(tiles_of(maps[m]), pages), tv_t)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(h["ring"], dtype=BF, layout=TILE), ring_t)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            done.add(m)
            info[f"replay{step}_pool_bad"] = state_bad(done)
        ttnn.release_trace(dev, tid)
        free([out_t, ring_t, tv_t])
        w1_unstage(staged)
        ok = ok and all(v == 0 for k, v in info.items() if k.endswith("_bad"))
    else:
        info["trace"] = "skipped (simulator)"
    free([pool, tv_a, tv_b])
    return ok, info


# ------------------------------------------------------------------------------------------------------------------ G1
def g1_specs():
    s = {
        f"n{n}": dict(n=n, pool=80) for n in (1, 5, 14, 16, 17, 33, 64)
    }  # n14: 4 * 14 = 56 tiles = a multiple of 7 and 8 DRAM banks, a PARTIAL group: the one-page over-write lands in the guard
    s["padded"] = dict(n=20, pool=80)
    s["n1937"] = dict(n=16 * 121 + 1, pool=16 * 121 + 1 + 40)
    s["n8192"] = dict(n=8192, pool=8192 + 100, dry_n=1100)
    s["pooledge"] = dict(n=20, pool=80)
    s["int32neg"] = dict(n=20, pool=80, int32=True)
    return s


G1_SPECS = g1_specs()


def g1_run(dev, name, seed=5, garbage=False, dry=False):
    """-> (ok, mismatching elements, guard mismatches)."""
    spec = G1_SPECS["padded" if garbage else name]
    n, pool_pages = (spec.get("dry_n", spec["n"]), spec["pool"]) if dry else (spec["n"], spec["pool"])
    if dry and "dry_n" in spec:
        pool_pages = n + 100
    if garbage:
        n = 20
    g = torch.Generator().manual_seed(seed)
    pool0 = torch.randn(pool_pages, 1, 32, 128, generator=g).bfloat16()
    ids = torch.randperm(pool_pages - 1, generator=g)[:n] + 1
    wd = -(-n // 16) * 16
    tab = torch.zeros(wd, dtype=torch.int64)
    tab[:n] = ids
    if name == "padded":
        tab[11:] = 0
    if garbage:
        tab[3], tab[7] = 1000, 0xFFFFFFFF
    if name == "pooledge":
        tab[2], tab[5], tab[9], tab[13] = pool_pages, pool_pages - 1, pool_pages + 1, pool_pages
    if name == "int32neg":
        tab[2], tab[5], tab[9], tab[13] = -1, -(2**31), pool_pages, pool_pages - 1
    want = torch.empty(n, 32, 128, dtype=torch.bfloat16)
    for j in range(n):
        p = int(tab[j]) & 0xFFFFFFFF  # the kernel compares the entry as a u32
        want[j] = pool0[p if p < pool_pages else 0, 0]
    pool = up(dev, pool0, BF, TILE)
    if spec.get("int32"):
        tb = up(dev, tab.to(torch.int32).reshape(1, 1, 1, wd), I32, RM)
    else:
        tb = up(dev, k1.u32t(tab).reshape(1, 1, 1, wd), U32, RM)
    out = up(dev, torch.zeros(1, 1, 32 * n, 128).bfloat16(), BF, TILE)
    guard = up(
        dev, torch.full((1, 1, 64, 128), PATTERN, dtype=torch.int16).view(torch.bfloat16), BF, TILE
    )  # allocated right after out
    qsa_q4.idx_page_gather(pool, tb, out)
    got = ttnn.to_torch(out).reshape(n, 32, 128)
    bad = int((got.view(torch.int16) != want.view(torch.int16)).sum())
    gbad = int((ttnn.to_torch(guard).reshape(64, 128).contiguous().view(torch.int16) != PATTERN).sum())
    free([pool, tb, out, guard])
    return bad == 0 and gbad == 0, bad, gbad


# ------------------------------------------------------------------------------------------------------------------ CH: W1 -> G1
def ch_run(dev, seed=7):
    users, rpu, tpu = 4, 2, 3
    spec = dict(
        users=users, rpu=rpu, tpu=tpu, phase=0, kind="idle", edge=True
    )  # user 1 and 3 idle (their pages must stay zero)
    h, tbl, _, tiles, idle, pages = w1_setup(spec, seed)
    ref = k1.launch(dev, h, users, rpu, k1=True)
    zeros = torch.zeros(pages, 1, 32, 128).bfloat16()
    pool, ring = up(dev, zeros, BF, TILE), up(dev, h["ring"], BF, TILE)
    tv = tile_tensor(dev, tiles, pages)
    iq = w1_launch(dev, h, users, rpu, pool, ring, tv)
    host = ip.IdxPool(pages)
    live = [rpu * u + r for u in range(users) if u not in idle for r in range(rpu)]
    keys = []
    for lane in live:
        u, p = lane // rpu, int(h["pos"][lane])
        keys.append(ref["cache"][u, 0, 32 * (p >> 7) + ((p >> 2) & 31)].numpy())
    ip.write_decode(host, tiles[live].numpy(), h["pos"][live].numpy(), keys)
    bad, gbad = 0, 0
    for u in range(users):
        row = torch.zeros(16, dtype=torch.int64)
        row[:tpu] = tbl[u]
        tb = up(dev, k1.u32t(row).reshape(1, 1, 1, 16), U32, RM)
        out = up(dev, torch.zeros(1, 1, 32 * tpu, 128).bfloat16(), BF, TILE)
        qsa_q4.idx_page_gather(pool, tb, out)
        want = torch.from_numpy(ip.gather_stage(host, tbl[u].numpy(), 32 * tpu)).bfloat16()
        bad += int((bits(ttnn.to_torch(out).reshape(32 * tpu, 128)) != bits(want)).sum())
        free([tb, out])
    free([pool, ring, iq, tv])
    return bad == 0, bad
