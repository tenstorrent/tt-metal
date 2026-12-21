# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""sdpa2: experiments on the decode key-split sparse_sdpa (tt/sparse_split.py). Gather-only floor bench + new variants (VARIANTS registry)."""
import os

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sdpa2_kernels")


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _core_set(n, gx):
    rngs, r = [], 0
    while n > 0:
        w = min(n, gx)
        rngs.append(ttnn.CoreRange(ttnn.CoreCoord(0, r), ttnn.CoreCoord(w - 1, r)))
        n -= w
        r += 1
    return ttnn.CoreRangeSet(rngs)


def gather_bench(kv, idx, S, G, depth, nocs, reps, mode, tag=0):
    """Pure gather: S rows x G cores, each core gathers 640/G keys REPS times. nocs: 1 (reader NoC only) | 2 (both)."""
    md = kv.device()
    grid = md.compute_with_storage_grid_size()
    n = S * G
    assert n <= grid.x * grid.y
    per = 640 // G
    cores = [(i % grid.x, i // grid.x) for i in range(n)]
    cs = _core_set(n, grid.x)
    cb = lambda i, page, k: ttnn.CBDescriptor(
        total_size=page * k,
        core_ranges=cs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=page)],
    )
    cbs = [cb(0, per * 512, 1), cb(1, 640 * 4, 1)]
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        rt[x][y] = [i // G, i % G]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )

    def kd(src, sel, cfg):
        ct = [640, G, depth, reps, mode, sel, 0, 1] + _acc(kv) + _acc(idx)
        return ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cs,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=[kv.buffer_address(), idx.buffer_address()],
            config=cfg,
        )

    ks = [kd("gather_bench.cpp", 1 if nocs == 2 else 2, ttnn.ReaderConfigDescriptor())]
    if nocs == 2:
        ks.append(kd("gather_bench.cpp", 0, ttnn.WriterConfigDescriptor()))
    prog = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
    prog.custom_program_hash = (0x5B2 << 40) | (hash((S, G, depth, nocs, reps, mode, tag)) & ((1 << 40) - 1))
    return ttnn.generic_op([kv, idx, out], prog)


def _bits(f):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


SS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sparse_split_kernels")


def _rect_width(n, G, grid):
    """Width of a full rectangle of n cores inside the grid, a multiple of G if possible (each query row's G cores share a grid row); 0 if none."""
    fits = [w for w in range(min(n, grid.x), 0, -1) if n % w == 0 and n // w <= grid.y]
    return next((w for w in fits if w % G == 0), fits[0] if fits else 0)


def sparse_sdpa_v2(
    q,
    kv,
    idx,
    v_dim,
    scale,
    k_chunk,
    split,
    ckc,
    sink,
    qface=1024,
    tag="v2",
    W=4,
    out_l1=False,
    out_rows=9,
    stream=True,
    fuse_m=True,
    post=None,
    qks=None,
    kc=None,
):
    """Variant 2: same inputs / outputs as sparse_split.sparse_sdpa_split (q must be the [1,S,32,512] TILE layout), kernels sdpa2_kernels/s2_*.cpp.

    post (DSV41_S2_POST, see post_ok): dict(c=, s=, nh=, compact=) = the inverse RoPE + head concat of attn_fused.rope_concat (fused form, T % 8 == 0
    or T <= 8) done by the mergers: the slice-3 merger rotates the tiles of dims 448..511 (x @ R, R built by its reader from row 0 of the cos /
    negated-sin table tiles exactly as attn_kernels/post_reader.cpp), and every merger writes its slice of the nh head rows straight into
    rope_concat's output layout (compact tiny tiles or the [1,1,32,nh*512] TILE tensor). Returns that output instead of [1,H,S,512].

    qks (DSV41_KF_ATTN_QKS, tt/kf_attn_qks.py): the program's parts are returned (dict) instead of run, the reader with define
    S2_QKS (waits for the index row, q_rot and the pool writes of the qk_heads + KV-step cores of the same program).

    kc (DSV41_FZ_SDPA_KC, tt/fz_sdpa_kc.py): dict(role="w" | "r", buf=<cache tensor>). Role w: every core whose chunk c >= 1 (top-k entries
    only) also writes its tilized K chunk + the chunk's 128 index entries to cache page t * 4 + c - 1. Role r: such a core reads that page
    and, when the stored entries equal its own, takes the tiles instead of gathering and tilizing (define S2_KC = 1 / 2).
    """
    md = q.device()
    H, S, D = 32, int(q.shape[1]), int(q.shape[3])
    topk = int(idx.shape[3])
    assert q.layout == ttnn.TILE_LAYOUT and D == v_dim == 512 and q.dtype == ttnn.bfloat16 and idx.dtype == ttnn.uint32
    assert kv.dtype in (ttnn.bfloat16, ttnn.fp8_e4m3)
    grid = md.compute_with_storage_grid_size()
    G = max(1, min(int(split), (grid.x * grid.y) // S))
    n_cores = S * G
    n_chunks_row = -(-topk // k_chunk)
    assert G == 1 or -(-n_chunks_row // G) <= 2
    DHt = vDHt = D // 32
    Skt = k_chunk // 32
    Sqt = 1
    fp8 = kv.dtype == ttnn.fp8_e4m3
    kv_b = 1 if fp8 else 2
    TILE = 2048
    k_in_tile = 1088 if fp8 else 2048
    k_in_df = ttnn.bfloat8_b if fp8 else ttnn.bfloat16
    bf = ttnn.bfloat16
    if post is not None:
        from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF

        assert post_fits(S, ckc) and W == 4 and out_rows == post["nh"], (S, W, out_rows)
        out = AF.rope_concat_out(md, S, post["nh"], post["compact"])
    else:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, H, S, v_dim]),
            bf,
            ttnn.ROW_MAJOR_LAYOUT,
            md,
            ttnn.L1_MEMORY_CONFIG
            if (out_l1 or os.environ.get("DSV41_SDPAOUT_L1", os.environ.get("DSV41_SDPA_L1")) == "1")
            else ttnn.DRAM_MEMORY_CONFIG,
        )
    # DSV41_L4_RANGES=1: the cores form one rectangle, so the dispatcher relays the 55 KB of binaries once, not once per grid row
    gw = _rect_width(n_cores, G, grid) if os.environ.get("DSV41_L4_RANGES", "0") == "1" else 0
    if gw:
        cores = [(i % gw, i // gw) for i in range(n_cores)]
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gw - 1, n_cores // gw - 1))])
    else:
        cores = [(i % grid.x, i // grid.x) for i in range(n_cores)]
        core_set = _core_set(n_cores, grid.x)
    (Q_RM, Q_IN, K_RM, K_IN, NEGINF, MASK_PART, SCALE, QK_IM, MAX_A, MAX_B, SUM_A, SUM_B, OUT_A, OUT_B, CORR, OUT_IM,
     OUT_RM, IDX, CTRL, COL_ID, RECIP, KREQ, KACK, K_ROPE_RM, K_SCALE_BC, K_LAT_T, K_ROPE_T, SINK, SINK_SCR, RECV_O,
     RECV_M, RECV_S, MA, MB, CORR_R) = range(35)  # fmt: skip

    def cb(i, page, n, df):
        return ttnn.CBDescriptor(
            total_size=page * n,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=page)],
        )

    nrecv = G
    assert G >= 16 // W, "sliced merge: at least vDHt / W cores per row"
    cbs = [
        cb(Q_RM, D * 2, 1, bf),
        cb(Q_IN, TILE, Sqt * DHt, bf),
        cb(K_RM, D * kv_b, k_chunk, kv.dtype),
        cb(K_IN, k_in_tile, Skt * DHt, k_in_df),
        cb(NEGINF, TILE, 1, bf),
        cb(MASK_PART, TILE, 1, bf),
        cb(SCALE, TILE, 1, bf),
        cb(QK_IM, TILE, Sqt * Skt, bf),
        cb(MAX_A, TILE, Sqt, bf),
        cb(MAX_B, TILE, Sqt, bf),
        cb(SUM_A, TILE, Sqt, bf),
        cb(SUM_B, TILE, Sqt, bf),
        cb(OUT_A, TILE, Sqt * vDHt, bf),
        cb(OUT_B, TILE, Sqt * vDHt, bf),
        cb(CORR, TILE, Sqt, bf),
        cb(OUT_IM, TILE, Sqt * vDHt, bf),
        cb(OUT_RM, TILE, Sqt * vDHt, bf),
        cb(IDX, topk * 4, 1, bf),
        cb(CTRL, 32, 2, bf),
        cb(COL_ID, TILE, 1, bf),
        cb(RECIP, TILE, 1, bf),
        cb(KREQ, 32, 2, bf),
        cb(KACK, 16, 2, bf),
        cb(SINK, TILE, Sqt, bf),
        cb(SINK_SCR, H * 2, 1, bf),
        cb(RECV_O, TILE, nrecv * W, bf),
        cb(RECV_M, TILE, nrecv * Sqt, bf),
        cb(RECV_S, TILE, nrecv * Sqt, bf),
        cb(MA, TILE, 1, bf),
        cb(MB, TILE, 1, bf),
        cb(CORR_R, TILE, nrecv, bf),
    ]
    if post is not None:
        RT, ROT, RSC = K_ROPE_RM, K_SCALE_BC, K_LAT_T  # (ids < 32: matmul operands)
        cbs += [cb(RT, TILE, 2, bf), cb(ROT, TILE, 2, bf), cb(RSC, 512, 1, bf)]
    QKS_POS = 35  # (qks: the pos row of the KV step, for the reader's hazard bounds)
    if qks is not None:
        cbs.append(cb(QKS_POS, (qks["rows"] * 4 + 63) // 64 * 64, 1, bf))
    KC_TOK = 36  # (kc role w: compute -> reader, the chunk's K tiles are packed)
    kch = False
    if kc is not None:
        from models.demos.blackhole.deepseek_v41_flash.tt import fz_sdpa_kc as _KC

        if not (fp8 and k_chunk == 128 and n_chunks_row <= G and S * (n_chunks_row - 1) <= _KC.MAX_PAGES):
            kc = None
    if kc is not None:
        # helpers (DSV41_FZ_SDPA_KCH): one chunk-0 slab per core g = 1..Skt of the row; the NORTA place gives core 0's coordinates
        kch = (
            bool(kc.get("helpers"))
            and G == Skt + 1
            and os.environ.get("DSV41_SDPA2_NORTA", "0") == "1"
            and kc["role"] != "w"
        )
        if kc["role"] == "n" and not kch:
            kc = None
    has_buf = kc is not None and kc["role"] in ("w", "r")
    if has_buf and kc["role"] == "w":
        cbs.append(cb(KC_TOK, 32, 1, bf))
    reader_ct = (
        [S, topk, k_chunk, D, K_RM, MASK_PART, IDX, CTRL, kv_b, KREQ, KACK, G, Q_IN, qface]
        + _acc(q)
        + _acc(kv)
        + _acc(idx)
        + ([RT, RSC, 16 // W - 1] + _acc(post["c"]) + _acc(post["s"]) if post is not None else [])
    )
    writer_ct = [S, vDHt, OUT_RM, SCALE, COL_ID, NEGINF, 2, kv_b, IDX, KREQ, KACK, SINK, SINK_SCR, G, RECV_O, RECV_M, RECV_S,
                 OUT_A, OUT_B, MAX_A, MAX_B, SUM_A, SUM_B, H, D, W, out_rows, int(stream)] + _acc(out) + _acc(kv) + _acc(sink)  # fmt: skip
    if post is not None:
        from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF

        writer_ct += [int(post["compact"]), AF.COMPACT_KSTRIDE, AF.compact_pb().bit_length() - 1, ROT]
    fid = getattr(ckc, "math_fidelity", ttnn.MathFidelity.HiFi4)
    approx = bool(getattr(ckc, "math_approx_mode", False))
    fp32 = bool(getattr(ckc, "fp32_dest_acc_en", True))
    dst_size = 4 if fp32 else 8
    qsb = 1
    compute_ct = [H, DHt, vDHt, Skt, _bits(scale), Q_RM, Q_IN, K_RM, K_IN, NEGINF, MASK_PART, SCALE, QK_IM, MAX_A, MAX_B,
                  SUM_A, SUM_B, OUT_A, OUT_B, CORR, OUT_IM, OUT_RM, CTRL, COL_ID, RECIP, 0, K_ROPE_RM, K_SCALE_BC, K_LAT_T,
                  K_ROPE_T, int(approx), qsb, 0, 1, SINK, G, RECV_O, RECV_M, RECV_S, 0, MA, MB, CORR_R, 1, 1, W, int(stream), int(fuse_m)]  # fmt: skip
    if post is not None:
        compute_ct += [RT, ROT]
    rt_r, rt_w, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    # DSV41_SDPA2_NORTA=1: the reader / writer derive (row, split) and the leader / merger coordinates from the core's place in the
    # layout (define S2_NORTA_W = layout width), so the program has no per-core runtime arguments (the compute kernel reads none)
    norta = os.environ.get("DSV41_SDPA2_NORTA", "0") == "1"
    nr_def = [("S2_NORTA_W", str(gw or grid.x))] if norta else []
    po_def = [("S2_POST", "1")] if post is not None else []
    for i, (cx, cy) in enumerate([] if norta else cores):
        t, g = i // G, i % G
        lx, ly = cores[t * G]
        ln = md.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))
        rt_r[cx][cy] = [t, g]
        extra = []
        for m in range(1, 16 // W):
            mx_, my_ = cores[t * G + m]
            mn = md.worker_core_from_logical_core(ttnn.CoreCoord(mx_, my_))
            extra += [mn.x, mn.y]
        rt_w[cx][cy] = [t, g, ln.x, ln.y] + extra
        rt_c[cx][cy] = [t, g]
    reader_common = [q.buffer_address(), kv.buffer_address(), idx.buffer_address()] + (
        [post["c"].buffer_address(), post["s"].buffer_address()] if post is not None else []
    )
    qks_def = []
    if qks is not None:
        qks_def = [
            ("S2_QKS", "1"),
            ("QKS_POS_CTA", str(len(reader_ct))),
            ("QKS_POS_ADDR", str(len(reader_common))),
            ("QKS_POS_CRTA", str(len(reader_common) + 1)),
            ("QKS_CB_POS", str(QKS_POS)),
        ] + [
            (f"QKS_{k.upper()}", str(int(qks[k])))
            for k in ("rows", "nq", "ring", "win", "lat", "ratio", "kvsplit", "sem_idx", "sem_q", "sem_pool", "nqsig")
        ]
        reader_ct = reader_ct + _acc(qks["pos"])
        reader_common = reader_common + [qks["pos"].buffer_address()]
        sx = qks.get("sidx")
        if sx is not None:  # DSV41_RFL_S2IDX: the reader builds its index entries (s2_reader.cpp S2_SIDX)
            qks_def += [
                ("S2_SIDX", "1"),
                ("SIDX_RATIO", str(int(sx["ratio"]))),
                ("SIDX_SRC_OFF", str(int(sx["src_off"]))),
                ("SIDX_PAGE_TOK", str(int(sx["page_tok"]))),
                ("SIDX_PAGE_ROWS", str(int(sx["page_rows"]))),
                ("SIDX_MAXP", str(int(sx["maxp"]))),
                ("SIDX_PT_B", str(int(sx.get("pt_b", 16384)))),
                ("SIDX_RB_ADDR", str(len(reader_common))),
                ("SIDX_PT_CTA", str(len(reader_ct))),
                ("SIDX_PT_ADDR", str(len(reader_common) + 1)),
                ("SIDX_PT_CRTA", str(len(reader_common) + 2)),
            ]
            reader_ct = reader_ct + _acc(sx["pt"])
            reader_common = reader_common + [int(sx["ring_base"]), sx["pt"].buffer_address()]
            qks_def += [
                ("SIDX_IDS_CTA", str(len(reader_ct))),
                ("SIDX_IDS_ADDR", str(len(reader_common))),
                ("SIDX_IDS_CRTA", str(len(reader_common) + 1)),
            ]
            reader_ct = reader_ct + _acc(sx["ids"])
            reader_common = reader_common + [sx["ids"].buffer_address()]
    kc_def, kch_def = [], []
    KCH_SEM0 = G + 4  # (0..G merge, G+1..G+3 qks)
    if kch:
        kch_def = [("S2_KCH", "1"), ("KCH_SEM0", str(KCH_SEM0))]
    if has_buf:
        kc_def = [
            ("S2_KC", "1" if kc["role"] == "w" else "2"),
            ("KC_CTA", str(len(reader_ct))),
            ("KC_ADDR", str(len(reader_common))),
            ("KC_CRTA", str(len(reader_common) + 1)),
            ("KC_PAGE", str(_KC.PAGE)),
            ("KC_TILE_BYTES", str(_KC.TILE_BYTES)),
            ("KC_CB_TOK", str(KC_TOK)),
            ("KC_CB_KIN", str(K_IN)),
            ("KC_NCH", str(n_chunks_row - 1)),
        ]
        reader_ct = reader_ct + _acc(kc["buf"])
        reader_common = reader_common + [kc["buf"].buffer_address()]
    reader = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/s2_reader.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=reader_ct,
        runtime_args=rt_r,
        common_runtime_args=reader_common,
        defines=nr_def + po_def + qks_def + kc_def + kch_def,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/s2_writer.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=writer_ct,
        runtime_args=rt_w,
        common_runtime_args=[out.buffer_address(), kv.buffer_address(), sink.buffer_address()],
        defines=nr_def + po_def + kc_def[:1] + kch_def[:1],
        config=ttnn.WriterConfigDescriptor(),
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, math_approx_mode=approx, fp32_dest_acc_en=fp32)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    if fp8:
        modes[K_RM] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/s2_compute.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=compute_ct,
        runtime_args=rt_c,
        common_runtime_args=[],
        defines=po_def + ([kc_def[0], ("KC_CB_TOK", str(KC_TOK))] if has_buf else []),
        config=cc,
    )
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(G + 1)]
    if kch:
        sems += [ttnn.SemaphoreDescriptor(id=KCH_SEM0 + s, core_ranges=core_set, initial_value=0) for s in range(Skt)]
    key = ((tag, W, out_l1, out_rows, stream, fuse_m, S, G, k_chunk, topk, int(fp8), str(fid), int(approx), int(fp32), _bits(scale), qface, tuple(_acc(q)),
            tuple(_acc(kv)), tuple(_acc(idx)), tuple(_acc(out)), tuple(_acc(sink)))
           + ((gw,) if gw else ()) + (("norta",) if norta else ())
           + (("post", post["nh"], bool(post["compact"]), tuple(_acc(post["c"])), tuple(_acc(post["s"]))) if post is not None else ())
           + (("kc", kc["role"], tuple(_acc(kc["buf"]))) if has_buf else ())
           + (("kch", KCH_SEM0) if kch else ()))  # fmt: skip
    if qks is not None:
        assert min(qks["sem_idx"], qks["sem_q"], qks["sem_pool"]) > G  # (0..G: the merge semaphores)
        sems += [
            ttnn.SemaphoreDescriptor(id=qks[k], core_ranges=core_set, initial_value=0)
            for k in ("sem_idx", "sem_q", "sem_pool")
        ]
        io = (
            [kv, idx, sink]
            + ([post["c"], post["s"]] if post is not None else [])
            + ([kc["buf"]] if has_buf else [])
            + [out]
        )  # (q: the caller's q_rot)
        return dict(
            kernels=[reader, writer, compute],
            cbs=cbs,
            sems=sems,
            io=io,
            out=out,
            cores=cores,
            G=G,
            key=key
            + (tuple(qks_def), tuple(_acc(qks["pos"])))
            + (
                (tuple(_acc(qks["sidx"]["pt"])), tuple(_acc(qks["sidx"]["ids"]))) if qks.get("sidx") is not None else ()
            ),
        )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    prog.custom_program_hash = (0x5C3 << 40) | (hash(key) & ((1 << 40) - 1))
    extra = [kc["buf"]] if has_buf else []
    if post is not None:
        return ttnn.generic_op([q, kv, idx, sink, post["c"], post["s"]] + extra + [out], prog)
    return ttnn.generic_op([q, kv, idx, sink] + extra + [out], prog)


def post_fits(S, ckc):
    """sdpa2 can also do rope_concat bit-identically to the two programs: rope_concat's fused rotation (T <= 8 or T % 8 == 0; its unfused
    addcmul path runs in bf16 DEST) at the rotation's own HiFi4 / fp32-DEST setting, which must then also be sdpa2's."""
    if not 1 <= S <= 32 or (S > 8 and S % 8 != 0):
        return False
    fid = getattr(ckc, "math_fidelity", ttnn.MathFidelity.HiFi4)
    return fid == ttnn.MathFidelity.HiFi4 and bool(getattr(ckc, "fp32_dest_acc_en", True))


def post_ok(S, ckc):
    """DSV41_S2_POST=1 (default off) and post_fits."""
    return os.environ.get("DSV41_S2_POST", "0") == "1" and post_fits(S, ckc)


def _v2(q, kv, idx, scale, ckc, sink, out_l1=False):
    return sparse_sdpa_v2(
        q,
        kv,
        idx,
        512,
        scale,
        int(os.environ.get("SS2_KC", "128")),
        int(os.environ.get("SS2_G", "5")),
        ckc,
        sink,
        qface=int(os.environ.get("SS2_QFACE", "1024")),
        W=int(os.environ.get("SS2_W", "4")),
        out_l1=out_l1,
        out_rows=int(os.environ.get("SS2_OUTROWS", "9")),
        stream=os.environ.get("SS2_STREAM", "1") == "1",
        fuse_m=os.environ.get("SS2_FUSEM", "1") == "1",
    )


VARIANTS = {"v2": _v2, "v2l1": lambda q, kv, idx, scale, ckc, sink: _v2(q, kv, idx, scale, ckc, sink, out_l1=True)}
