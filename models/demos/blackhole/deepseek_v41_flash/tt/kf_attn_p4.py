# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_KF_ATTN_P4=1 (default OFF, read at call time): two chains of the owner / indexer layers as one program each.

qpost_fp4   ol_idx.idx_qpost + pf_fp4.fp4_fused (DSV41_FP4_NB1 one-tile-per-core path). The two compute kernels cannot share a core:
            qpost runs with a 16-bit DEST (its SFPU multiply rounds to bf16 there, like the stock multiply) and fp4 with an fp32 DEST.
            So the program keeps both stages on their own cores with their stock compute kernels and configs: qpost core t (row-major
            core t) packs its bf16 tile as before, its writer puts that tile into the fp4 input CB of fp4 core nt + t // NBLK and
            counts it on that core's semaphore; the fp4 core runs fp4n_compute on it and writes the output page t.
keyrows_append
            ol_idx.key_rows + ol_kappend.key_append: the key-rows cores move to row 2 (the key-append cores hold rows 0 and 1), their
            writer counts its finished update-tile writes on the key-append cores' semaphore, and ka_reader waits for all of them
            before it reads a key row.

Same kernels, same arithmetic, same order: only the hand-over (L1 + semaphore instead of a program boundary) changes. Any shape, layout
or grid the stock programs would not take, or the fused layout does not fit, falls back to the stock programs (logged once per reason).
"""
import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ol_kernels")
TILE = 2048

# qpost cores: idx_qpost's CB indices (0..7); fp4 cores: pf_fp4's seven CBs moved to 16..22
Q_X, Q_RC, Q_SC, Q_XS, Q_O, Q_R2, Q_RI, Q_PP = range(8)
Q_MM = 8  # idx_qpost's (unused) compute argument, kept as stock
F_X, F_ONE, F_ABS, F_INV, F_SC, F_Q, F_OUT = range(16, 23)
# key-rows cores: key_rows' eight CBs moved to 16..23; key-append cores keep ka's 0..6
K_X, K_ONE, K_ABS, K_INV, K_SC, K_Q, K_OUT, K_Z = range(16, 24)
SEM = 0
KR_ROW = 2  # key-rows cores (0..3, KR_ROW)
KR_N = 4

_LOGGED = set()


def enabled():
    return os.environ.get("DSV41_KF_ATTN_P4", "0") == "1"


def _log_once(key, msg):
    if key not in _LOGGED:
        _LOGGED.add(key)
        print(f"DSV41_KF_ATTN_P4: {msg}", flush=True)


def _zdefs():
    return [("OL_ZONES", "1")] if os.environ.get("DSV41_OL_ZONES", "0") == "1" else []


def _kern(name, core_set, ct, cfg, common, defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/{name}",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=common,
        config=cfg,
        defines=_zdefs() + list(defines),
    )


def _v2():
    return "2" if os.environ.get("DSV41_OL_QPOST2", "0") == "1" else ""


def _grid(md):
    g = md.compute_with_storage_grid_size()
    return int(g.x), int(g.y)


def noc_maps(md, gx, gy, cores):
    """(xmap, ymap): NOC x of every logical column, NOC y of every logical row, or None when some core of ``cores`` is not
    (xmap[x], ymap[y]) (the kernels address a core by its row-major index through these two tables)."""
    xmap = [int(md.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(gx)]
    ymap = [int(md.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y) for y in range(gy)]
    for x, y in cores:
        p = md.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        if (int(p.x), int(p.y)) != (xmap[x], ymap[y]):
            return None
    return xmap, ymap


def qpost_fp4_layout(nt, gx, gy):
    """(NBLK, qpost cores, fp4 cores) in row-major logical order, or None: nt qpost cores from core 0, then nt / NBLK fp4 cores
    (NBLK = 1, or 2 when one fp4 core per tile does not fit, e.g. R = 16 on a 12 x 10 grid)."""
    allc = [(x, y) for y in range(gy) for x in range(gx)]
    for nblk in (1, 2):
        if nt % nblk == 0 and nt + nt // nblk <= len(allc):
            return nblk, allc[:nt], allc[nt : nt + nt // nblk]
    return None


def qpost_fp4_reason(qlin, C, S, R):
    """None when the fused qpost + fp4 program takes this call, else why not"""
    from models.demos.blackhole.deepseek_v41_flash.tt import ol_idx

    try:
        if not ol_idx.qpost_ok(qlin, C, S, R):
            return f"qpost_ok refuses R={R} {list(qlin.shape)} {qlin.dtype} {qlin.layout}"
        if os.environ.get("DSV41_FP4_NB1", "0") != "1":
            return "DSV41_FP4_NB1 off (stock fp4 runs the 4-tile blocks)"
        nt = R * 4
        if nt > int(os.environ.get("DSV41_PFA_FP4_CORES", "110")):
            return f"{nt} tiles > DSV41_PFA_FP4_CORES (stock fp4 is not one tile per core)"
        gx, gy = _grid(qlin.device())
        lay = qpost_fp4_layout(nt, gx, gy)
        if lay is None:
            return f"{nt} qpost + fp4 cores do not fit the {gx}x{gy} grid"
        if noc_maps(qlin.device(), gx, gy, lay[2]) is None:
            return "NOC coordinates are not separable per row / column"
    except Exception as e:  # noqa: BLE001 (anything unexpected: stock programs)
        return f"inspect failed ({type(e).__name__})"
    return None


def qpost_fp4_program(qlin, C, S, R, out, md):
    """ProgramDescriptor of the fused qpost + fp4 program (``out``: [R,1,32,128] bf16 TILE, the fp4 output)"""
    gx, gy = _grid(md)
    nt = R * 4
    nblk, qc, fc = qpost_fp4_layout(nt, gx, gy)
    xmap, ymap = noc_maps(md, gx, gy, fc)
    qset, fset, uset = _merged_set(qc), _merged_set(fc), _merged_set(qc + fc)
    bf = ttnn.bfloat16
    v2 = _v2()
    cbs = [
        # qpost cores: idx_qpost's CBs
        _cb(qset, Q_X, 1, TILE, bf),
        _cb(qset, Q_RC, 1, TILE, bf),
        _cb(qset, Q_SC, 1, 256, bf),
        _cb(qset, Q_XS, 1, 4096, bf),
        _cb(qset, Q_O, 1, TILE, bf),
        _cb(qset, Q_R2, 1, TILE, bf),
        _cb(qset, Q_RI, 1, TILE, bf),
        _cb(qset, Q_PP, 1, TILE, bf),
        # fp4 cores: fp4_fused's CBs (NB = 1); the input CB also on the qpost cores so its L1 address is known there
        _cb(uset, F_X, 2, TILE, bf),
        _cb(fset, F_ONE, 1, TILE, bf),
        _cb(fset, F_ABS, 1, TILE, bf),
        _cb(fset, F_INV, 1, TILE, bf),
        _cb(fset, F_SC, 1, TILE, bf),
        _cb(fset, F_Q, 1, TILE, bf),
        _cb(fset, F_OUT, 2, TILE, bf),
    ]
    q_reader = _kern(
        f"qpost{v2}_reader.cpp",
        qset,
        [Q_X, Q_RC, (int(qlin.memory_config().buffer_type == ttnn.BufferType.L1) if v2 else Q_SC), Q_XS, Q_R2, Q_RI]
        + _acc(qlin)
        + _acc(C)
        + _acc(S),
        ttnn.ReaderConfigDescriptor(),
        [qlin.buffer_address(), C.buffer_address(), S.buffer_address(), gx],
    )
    q_writer = _kern(
        "qpost_writer.cpp",
        qset,
        [Q_O, F_X, SEM, nt, nblk],
        ttnn.WriterConfigDescriptor(),
        [0, gx] + xmap + ymap,
        [("KFA_P4", "1")],
    )
    q_compute = _kern(
        f"qpost{v2}_compute.cpp",
        qset,
        [Q_X, Q_RC, Q_O, 1, Q_R2, Q_RI, Q_MM, Q_PP],
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
        [],
    )
    f_reader = _kern(
        "fp4n_reader.cpp",
        fset,
        [F_X, F_ONE, 1, SEM],
        ttnn.ReaderConfigDescriptor(),
        [],
        [("KFA_P4_SEMX", "1"), ("KFA_P4_NBLK", str(nblk))],
    )
    f_writer = _kern(
        "fp4n_writer.cpp",
        fset,
        [F_OUT, 1] + _acc(out),
        ttnn.WriterConfigDescriptor(),
        [out.buffer_address(), gx, nt],
        [("KFA_P4_NBLK", str(nblk))],
    )
    f_compute = _kern(
        "fp4n_compute.cpp",
        fset,
        [F_X, F_ONE, F_ABS, F_INV, F_SC, F_Q, F_OUT, 1],
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        [],
        [("KFA_P4_NBLK", str(nblk))],
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[q_reader, q_writer, q_compute, f_reader, f_writer, f_compute],
        semaphores=[ttnn.SemaphoreDescriptor(id=SEM, core_ranges=uset, initial_value=0)],
        cbs=cbs,
    )
    prog.custom_program_hash = _hash(
        0x0A7,
        "kfa_p4_qpost_fp4",
        os.environ.get("DSV41_OL_ZONES", "0"),
        v2,
        R,
        nblk,
        gx,
        gy,
        tuple(_acc(qlin)),
        tuple(_acc(C)),
        tuple(_acc(S)),
        tuple(_acc(out)),
        tuple(xmap),
        tuple(ymap),
    )
    return prog


def qpost_fp4(qlin, C, S, R, out_l1):
    """fp4_fused(idx_qpost(qlin, C, S, R)) as one program -> [R,1,32,128] bf16 TILE (L1 when ``out_l1``), or None (stock programs)"""
    why = qpost_fp4_reason(qlin, C, S, R)
    if why is not None:
        _log_once("q " + why, f"qpost + fp4 stock programs ({why})")
        return None
    md = qlin.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([R, 1, 32, 128]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        md,
        ttnn.L1_MEMORY_CONFIG if out_l1 else ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.generic_op([qlin, C, S, out], qpost_fp4_program(qlin, C, S, R, out, md))
    return out


# ---- owner key chain: key_rows + key_append ----------------------------------------------------------------------------------


def keyrows_append_reason(k, U, n, kcfg, k_cache, k_head, ents, ents_head):
    from models.demos.blackhole.deepseek_v41_flash.tt import ol_idx, ol_kappend

    try:
        if not ol_idx.keyrows_ok(k, U, n, kcfg):
            return f"keyrows_ok refuses {list(k.shape)} U={U} n={n}"
        if not ol_kappend.enabled():
            return "DSV41_KAPPEND off"
        if not (
            len(ents) == n
            and len(ents_head) == n
            and k_cache.dtype == ttnn.bfloat8_b
            and k_head.dtype == ttnn.bfloat8_b
            and k_cache.layout == ttnn.TILE_LAYOUT
            and k_head.layout == ttnn.TILE_LAYOUT
            and int(k_cache.shape[0]) == U
            and int(k_head.shape[0]) == U
            and int(k_cache.shape[-1]) == 128
            and int(k_head.shape[-1]) == 128
            and all(e.dtype == ttnn.int32 and e.layout == ttnn.ROW_MAJOR_LAYOUT for e in list(ents) + list(ents_head))
        ):
            return "kappend_ok refuses the slabs / entry lists"
        gx, gy = _grid(k.device())
        if gx < max(U, KR_N) or gy <= KR_ROW:
            return f"grid {gx}x{gy} has no row {KR_ROW} of {KR_N} cores next to {U} users"
        # key_rows / key_append address the update-tile shards as the cores (u, 0) (ol_kappend asserts it)
        uc = ttnn.corerange_to_cores(
            ttnn.num_cores_to_corerangeset(U, ttnn.CoreCoord(8, 8), row_wise=True), row_wise=True
        )
        if [(int(c.x), int(c.y)) for c in uc[:U]] != keyrows_append_layout(U)[0]:
            return "user shard cores are not (u, 0)"
    except Exception as e:  # noqa: BLE001
        return f"inspect failed ({type(e).__name__})"
    return None


def keyrows_append_layout(U):
    """(user cores = the kcfg shard cores (u, 0), key-append cores (u, 0) + (u, 1), key-rows cores (0..3, KR_ROW))"""
    ucores = [(u, 0) for u in range(U)]
    return ucores, [(u, y) for u in range(U) for y in (0, 1)], [(c, KR_ROW) for c in range(KR_N)]


def keyrows_append_program(k, U, n, outs, k_cache, k_head, ents, ents_head, md):
    gx, gy = _grid(md)
    ucores, kac, krc = keyrows_append_layout(U)
    kaset, krset, uset = _merged_set(kac), _merged_set(krc), _merged_set(kac + krc)
    bf, b8, u32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint32
    phys = lambda x, y: md.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    row0 = sum(([int(phys(u, 0).x), int(phys(u, 0).y)] for u in range(U)), [])
    row1 = sum(([int(phys(u, 1).x), int(phys(u, 1).y)] for u in range(U)), [])
    # key rows (ol_idx.key_rows), CBs renumbered
    cbs = [
        _cb(krset, K_X, 2, TILE, bf),
        _cb(krset, K_ONE, 1, TILE, bf),
        _cb(krset, K_ABS, 1, TILE, bf),
        _cb(krset, K_INV, 1, TILE, bf),
        _cb(krset, K_SC, 1, TILE, bf),
        _cb(krset, K_Q, 1, TILE, bf),
        _cb(krset, K_OUT, 2, TILE, bf),
        _cb(krset, K_Z, 1, TILE, bf),
    ]
    base = KR_ROW * gx
    wcommon = [o.buffer_address() for o in outs] + row0 + [gx, base] + row1
    kr_reader = _kern(
        "fp4n_reader.cpp",
        krset,
        [K_X, K_ONE, 1] + _acc(k),
        ttnn.ReaderConfigDescriptor(),
        [k.buffer_address(), gx, base],
        [("KFA_P4", "1")],
    )
    kr_writer = _kern(
        "keyrows_writer.cpp",
        krset,
        [K_OUT, K_Z, U, n],
        ttnn.WriterConfigDescriptor(),
        wcommon,
        [("KFA_P4", "1"), ("KFA_P4_SEM", str(SEM))],
    )
    kr_compute = _kern(
        "fp4n_compute.cpp",
        krset,
        [K_X, K_ONE, K_ABS, K_INV, K_SC, K_Q, K_OUT, 1],
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        [],
    )
    # key append (ol_kappend.key_append), unchanged CBs 0..6
    TB_IN, TB_C = 2048, 1088

    def cb(i, dt, page, npg):
        return _cb(kaset, i, npg, page, dt)

    ut = ttnn.CBDescriptor(
        total_size=TB_IN * 4,
        core_ranges=kaset,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=1, data_format=bf, page_size=TB_IN),
            ttnn.CBFormatDescriptor(buffer_index=2, data_format=bf, page_size=TB_IN),
        ],
    )
    cbs += [cb(0, b8, TB_C, 4), ut, cb(3, b8, TB_C, 4), cb(4, u32, 16, 2), cb(5, u32, 16, 2), cb(6, u32, 320, 1)]
    tpu_c = int(k_cache.shape[-2]) // 32 * 4
    tpu_h = int(k_head.shape[-2]) // 32 * 4
    idxs = list(ents) + list(ents_head)
    ka_reader = _kern(
        "ka_reader.cpp",
        kaset,
        [0, 1, 2, 4, 5, 6, U, n, TB_C, tpu_c, tpu_h] + _acc(k_cache) + _acc(k_head) + _acc(idxs[0]),
        ttnn.ReaderConfigDescriptor(),
        [k_cache.buffer_address(), k_head.buffer_address()]
        + [o.buffer_address() for o in outs]
        + row0
        + [e.buffer_address() for e in idxs],
        [("KFA_P4", "1"), ("KFA_P4_SEM", str(SEM)), ("KFA_P4_NKR", str(KR_N))],
    )
    ka_writer = _kern(
        "ka_writer.cpp",
        kaset,
        [3, 4, 5, n, TB_C] + _acc(k_cache) + _acc(k_head),
        ttnn.WriterConfigDescriptor(),
        [k_cache.buffer_address(), k_head.buffer_address()],
    )
    ka_compute = _kern(
        "ka_compute.cpp",
        kaset,
        [0, 1, 2, 3, n],
        ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False
        ),
        [],
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[kr_reader, kr_writer, kr_compute, ka_reader, ka_writer, ka_compute],
        semaphores=[ttnn.SemaphoreDescriptor(id=SEM, core_ranges=uset, initial_value=0)],
        cbs=cbs,
    )
    prog.custom_program_hash = _hash(
        0x0A8,
        "kfa_p4_keyrows_append",
        os.environ.get("DSV41_OL_ZONES", "0"),
        U,
        n,
        gx,
        tpu_c,
        tpu_h,
        tuple(_acc(k)),
        tuple(_acc(k_cache)),
        tuple(_acc(k_head)),
        tuple(_acc(idxs[0])),
        tuple(row0),
        tuple(row1),
    )
    return prog


def keyrows_append(k, U, n, kcfg, k_cache, k_head, ents, ents_head):
    """ol_kappend.key_append(ol_idx.key_rows(k, U, n, kcfg), ...) as one program; the slabs are updated in place. Returns True, or
    False when not covered (the caller runs the stock programs)."""
    why = keyrows_append_reason(k, U, n, kcfg, k_cache, k_head, ents, ents_head)
    if why is not None:
        _log_once("k " + why, f"key_rows + key_append stock programs ({why})")
        return False
    md = k.device()
    outs = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, U, 1, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, kcfg)
        for _ in range(n)
    ]
    prog = keyrows_append_program(k, U, n, outs, k_cache, k_head, ents, ents_head, md)
    ttnn.generic_op([k] + outs + list(ents) + list(ents_head) + [k_cache, k_head], prog)
    for o in outs:
        ttnn.deallocate(o)
    return True
