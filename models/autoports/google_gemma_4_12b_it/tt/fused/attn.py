"""Fused decode attention (P2): paged SDPA decode for every user and kv head of a layer plus the head concat, in one
generic_op program. Replaces stock paged_scaled_dot_product_attention_decode + to_memory_config +
nlp_concat_heads_decode (the KV cache update stays the stock paged_update_cache for now).

Work: items (user u, kv head g, split j), j < S. A user's keys [lo, pos] (lo = pos - window + 1 on sliding layers,
0 on global ones) are cut into S splits of c key tiles each, c = ceil(n / (S * CK)) * CK (n = key tiles of the
range), so split boundaries depend on pos only. Each split is an independent flash-attention partial (row max m,
row sum l, unnormalized O) over all 32 rows of the user's q tile (rows = q heads). The partials of (u, g) are merged
by a fixed binary tree over j (an empty right child passes the left one through), so the result is the same
whichever core computes which node: batch invariant (the core count and assignment depend on B, the arithmetic does
not). Worker w holds items [w * ipw, (w + 1) * ipw) (ipw a power of two): it folds its leaves with a binary counter
(one level CB per tree level), then, when a reduction spans several workers, the block results meet in log2(R)
rounds over the NoC (block b sends to b - 2^l at the round of its lowest set bit). The root normalizes (O / l) and
writes the rows of the group's q heads straight into the concat-heads layout P4 reads: [32, 8 * hd] width-sharded
over 8 cores, core n = q head n, row u = user u.

Masks: only split 0's first chunk (lo not tile aligned) and the last active split's last chunk (keys past pos, and
chunk padding: a chunk is always CK tiles; slots past the range re-read the last valid tile and are masked).
"""
import os

import ttnn

KDIR = "models/autoports/google_gemma_4_12b_it/tt/kernels"
TB = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}

SPLITS = {"sliding": 4, "global": 32}  # splits per (user, kv head): fixed, so the reduction tree is too
CHUNK = {"sliding": 4, "global": 8}  # key tiles per flash chunk (best in the tests/test_attn.py sweeps)
NW = 64  # max worker cores
MAXLEV = 5  # binary-counter levels (ipw <= 16)
MAXROUNDS = 6  # cross-worker rounds (R <= 64)
IDLE = 0xFFFFFFFF  # runtime arg w of a core in the program's range that is not a worker
SCALE_ONE = 0x3F800000  # sdpa scale 1.0 (fp32 bits)


def plan(B, G, S, nw=NW):
    items = B * G * S
    ipw = 1
    while items // ipw > nw:
        ipw *= 2
    assert items % ipw == 0
    W = items // ipw
    R = max(1, S // ipw)  # workers per reduction
    rounds = R.bit_length() - 1
    nlev = ipw.bit_length()  # levels 0..log2(ipw)
    return items, ipw, W, R, rounds, nlev


def worker_cores(mesh, W, exclude=()):
    """W cores spread evenly over the grid (row-major) minus exclude: the KV reads come from all 8 banks, and readers
    packed into a few grid rows contend on the NoC (measured: 32 workers in rows 0-2 read 5.6 GB/s each)."""
    g = mesh.compute_with_storage_grid_size()
    ex = set(exclude)
    allowed = [(i % g.x, i // g.x) for i in range(g.x * g.y) if (i % g.x, i // g.x) not in ex]
    n = len(allowed)
    return [allowed[i * n // W] for i in range(W)]


def build_program(
    mesh,
    kind,
    B,
    cfg,
    q,
    k_cache,
    v_cache,
    page_table,
    pos,
    out,
    user_cores,
    nw=NW,
    fidelity=ttnn.MathFidelity.HiFi4,
    splits=None,
    chunk=None,
    v_on_writer=True,
    rb=None,
    th=16,
    k_new=None,
    v_new=None,
    pre=None,
    keep_blocks=0,
):
    """k_new / v_new: the step's new K / V rows as P1's bfp8 copies (pre_attn.kv8_tensors: [16, 32] tiles, page
    head * DHt + d, row = user). Given, the program also writes them into the cache (AT_KV_UPDATE, replaces
    paged_update_cache): needs V on the writer.
    pre: (W4, tag, k, tag_block): on the next P4's 24 weight-streaming cores (not P2 workers then) read the first k
    blocks of that P4's weight stream (post_attn weights W4) into its ring's L1, tag at block tag_block (at_reader.cpp
    AT_PRE, p4_reader.cpp PRE_IN): P2 leaves DRAM mostly idle at small B.
    keep_blocks: P1 left blocks of the next P4's weight stream in P4's ring on its 24 cores: P2 keeps off those cores
    and its first CB covers keep_blocks ring blocks there (nothing of P2 is placed in them)."""
    glob = kind == "global"
    hd = cfg.g_head_dim if glob else cfg.s_head_dim
    DHt = hd // 32
    G = 1 if glob else cfg.s_kv_heads // cfg.tp  # kv heads per chip
    NQ = 8  # q heads per chip
    HPG = NQ // G
    S = splits or SPLITS[kind]
    # q-row tile height: 16-row half tiles as the stock decode kernel (half the matmul/SFPU work of 32 rows). 8 rows
    # would hold the chip's 8 q heads, but the stock helpers give inf/NaN on 8-row faces (measured); the writer's
    # scaler/mask/output layouts assume 2 faces, so only 16 is supported.
    TH = th
    assert TH == 16, TH
    CK = chunk or CHUNK[kind]
    BT = k_cache.shape[2] // 32  # key tiles per cache block
    NKV = k_cache.shape[1]
    WIN = 0 if glob else cfg.window
    gx = mesh.compute_with_storage_grid_size()
    nw = min(nw, gx.x * gx.y)
    items, ipw, W, R, rounds, nlev = plan(B, G, S, nw)
    assert rounds <= MAXROUNDS and nlev <= MAXLEV and ipw <= S, (items, ipw, S)
    from . import post_attn as p4

    p4ws, p4banks = p4.workers()
    avoid = pre is not None or keep_blocks > 0
    workers = worker_cores(mesh, W, exclude=p4ws if avoid else ())
    # The program spans the whole grid: one rectangle lets dispatch multicast binaries and config (a range per spread
    # worker made it unicast them to every core at each launch: +14 us per layer at B=1, measured); cores that are not
    # workers get w = IDLE and return at once.
    gfull = mesh.compute_with_storage_grid_size()
    wcrs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gfull.x - 1, gfull.y - 1))})
    v = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))

    def row_runs(cores):
        runs = []
        for x, y in sorted(cores, key=lambda c: (c[1], c[0])):
            if runs and runs[-1][1] == y and runs[-1][2] == x - 1:
                runs[-1][2] = x
            else:
                runs.append([x, y, x])
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, y), ttnn.CoreCoord(b, y)) for a, y, b in runs])

    # avoid: P2's own buffers only on the cores that are not P4's workers (the CB allocator places per core range, so
    # they start at the L1 base there); on P4's workers only the "pre" buffer over P4's ring (preloaded blocks)
    p4set = set(map(tuple, p4ws))
    own_crs = (
        row_runs([(x, y) for y in range(gfull.y) for x in range(gfull.x) if (x, y) not in p4set]) if avoid else wcrs
    )
    kv_df = k_cache.dtype
    ktb = TB[kv_df]
    MAXE = 256  # page-table scratch (int32 entries, incl. 64 B alignment slack)

    # ---- circular buffers
    bf = ttnn.bfloat16
    ids = {}
    cbs = []

    tdesc = ttnn.TileDescriptor(TH, 32)

    def cb(name, ntiles, df=bf, page=None, tiny=True, crs=None):
        """tiny: a q-row buffer ([TH, 32] bf16 tiles: rows = this chip's q heads)."""
        i = len(ids)
        ids[name] = i
        if tiny and df == bf and page is None:
            pg = TH * 64
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=pg, tile=tdesc)
        else:
            pg = page or TB[df]
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=pg)
        cbs.append(ttnn.CBDescriptor(total_size=pg * ntiles, core_ranges=crs or own_crs, format_descriptors=[fmt]))

    if avoid:  # first: the L1 address of P4's weight ring
        p4tb, p4bt, _, p4page, _ = p4.ring_geometry(pre[0].wdtype if pre is not None else ttnn.bfloat8_b)
        pre_tag_off = pre[3] * p4bt * p4tb if pre is not None else 0
        cb(
            "pre",
            (max(pre_tag_off + 64, keep_blocks * p4bt * p4tb) + 63) // 64,
            ttnn.uint32,
            page=64,
            crs=row_runs(p4set),
        )
    cb("q", DHt)  # one (user, kv head) per worker: q is read once
    cb("k", 2 * CK * DHt, kv_df, tiny=False)
    cb("v", 2 * CK * DHt, kv_df, tiny=False)
    cb("mask", 2 * CK)
    cb("scale", 1)
    cb("ctrl", 2, ttnn.uint32, page=64)
    upd = k_new is not None
    assert not upd or (v_new is not None and v_on_writer)
    assert not upd or TH == 16, "the fused cache update reads P1's [16, 32] bfp8 k / v tiles"
    cb("scr", 1, ttnn.uint32, page=MAXE * 4 + 576 * DHt)  # reader: pos + page-table window (+ new K tiles)
    cb("wscr", 1, ttnn.uint32, page=MAXE * 4 + 576 * DHt)  # writer: pos + page-table window (+ new V tiles)
    cb("qk", CK)
    cb("oim", DHt)
    cb("acc", DHt)
    cb("cmax", 1)
    cb("pmax", 1)
    cb("csum", 1)
    cb("psum", 1)
    cb("ed1", 1)
    cb("ed2", 1)
    for L in range(nlev):
        cb(f"lo{L}", DHt)
        cb(f"lm{L}", 1)
        cb(f"ll{L}", 1)
    nr = max(1, rounds)
    cb("io", nr * DHt)
    cb("im", nr)
    cb("il", nr)
    cb("so", DHt)
    cb("sm", 1)
    cb("sl", 1)
    cb("fin", DHt)
    assert len(ids) <= 64

    sems = [ttnn.SemaphoreDescriptor(id=r, core_ranges=wcrs, initial_value=0) for r in range(nr)]

    ta = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
    common = [B, G, S, DHt, BT, NKV, WIN, CK, ipw, R, rounds, nlev, HPG, TH]

    nrd = W * (2 if v_on_writer else 1)  # reading RISCs
    RB = max(1, (512 // nrd) * 1152 // ktb) if rb is None else rb  # the stock SDPA reader's in-flight bound
    rd_ct = [ids[n] for n in ("q", "k", "v", "ctrl", "scr")] + common + [ktb, MAXE, RB]
    rd_ct += ta(k_cache) + ta(v_cache) + ta(page_table) + ta(pos) + (ta(k_new) if upd else [])
    wr_ct = [ids[n] for n in ("scale", "mask", "wscr", "io", "im", "il", "so", "sm", "sl", "fin", "v")] + common
    wr_ct += [ktb, MAXE, RB] + ta(pos) + ta(v_cache) + ta(page_table) + (ta(v_new) if upd else [])
    cp_names = ["q", "k", "v", "mask", "scale", "ctrl", "qk", "oim", "acc", "cmax", "pmax", "csum", "psum"]
    cp_names += ["ed1", "ed2", "io", "im", "il", "so", "sm", "sl", "fin"]
    lev = []
    for L in range(MAXLEV):
        n = min(L, nlev - 1)
        lev += [ids[f"lo{n}"], ids[f"lm{n}"], ids[f"ll{n}"]]
    cp_ct = [ids[n] for n in cp_names] + lev + common + [SCALE_ONE]

    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    ucs = []
    for c in user_cores:
        vc = v(c)
        ucs += [vc.x, vc.y]
    wxy = []
    for c in workers:
        vc = v(c)
        wxy += [vc.x, vc.y]
    g = mesh.compute_with_storage_grid_size()
    outc = []
    ocores = sorted(
        (
            (x, y)
            for r in out.memory_config().shard_spec.grid.ranges()
            for y in range(r.start.y, r.end.y + 1)
            for x in range(r.start.x, r.end.x + 1)
        ),
        key=lambda c: (c[1], c[0]),
    )
    assert len(ocores) == NQ, "head n is shard n of the output"
    for n in range(NQ):
        vc = v(ocores[n])
        outc += [vc.x, vc.y]
    wset = set(workers)
    for y in range(gfull.y):
        for x in range(gfull.x):
            if (x, y) not in wset:
                rd_rt[x][y] = [IDLE]
                wr_rt[x][y] = [IDLE]
                cp_rt[x][y] = [IDLE]
    if pre is not None:
        W4, tag, kpre, tag_block = pre[:4]
        start = pre[4] if len(pre) > 4 else 0
        assert 0 < kpre and start + kpre <= tag_block
        blk = p4bt * p4tb
        for i, c in enumerate(p4ws):
            segs, left, skip = [], kpre, start
            for addr, nb in p4.weight_segments(W4, i, p4tb, p4bt):
                if skip >= nb:
                    skip -= nb
                    continue
                if left == 0:
                    break
                n = min(nb - skip, left)
                segs += [addr + skip * blk, n * blk]
                left -= n
                skip = 0
            delay = int(float(os.environ.get("GEMMA4_PRE2_DELAY_US", "14")) * 1350)
            rd = [0xFFFFFFFE, p4banks[i], pre_tag_off, tag, kpre, p4page, delay, start * blk, start]
            rd_rt[c[0]][c[1]] = rd + [len(segs) // 2] + segs
    for w, c in enumerate(workers):
        rd_rt[c[0]][c[1]] = [
            w,
            q.buffer_address(),
            k_cache.buffer_address(),
            v_cache.buffer_address(),
            page_table.buffer_address(),
            pos.buffer_address(),
            page_table.shape[-1] * 4,
            k_new.buffer_address() if upd else 0,
        ] + ucs
        wr_rt[c[0]][c[1]] = (
            [
                w,
                pos.buffer_address(),
                out.buffer_address(),
                v_cache.buffer_address(),
                page_table.buffer_address(),
                page_table.shape[-1] * 4,
                v_new.buffer_address() if upd else 0,
            ]
            + outc
            + wxy
            + ucs
        )
        cp_rt[c[0]][c[1]] = [w]

    dm_defs = [("AT_V_WRITER", "1")] if v_on_writer else []
    if pre is not None:
        dm_defs.append(("AT_PRE", "1"))
    if upd:
        dm_defs.append(("AT_KV_UPDATE", "1"))
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/at_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=wcrs,
            compile_time_args=rd_ct,
            runtime_args=rd_rt,
            defines=dm_defs,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/at_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=wcrs,
            compile_time_args=wr_ct,
            runtime_args=wr_rt,
            defines=dm_defs,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/at_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=wcrs,
            compile_time_args=cp_ct,
            runtime_args=cp_rt,
            defines=[
                ("EXP_APPROX_MODE", "0"),
                ("DHT_GRANULARITY", "4"),
                ("SUB_EXP_GRANULARITY", str(min(CK, 4))),
                ("STATS_GRANULARITY", "1"),
            ],
            config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
