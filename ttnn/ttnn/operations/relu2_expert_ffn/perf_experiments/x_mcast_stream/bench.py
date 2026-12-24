# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated bench of relu2_expert_ffn's x stream: prep read + tilize + multicast to the 12x10 grid, receivers
consuming cb_x with a trivial consumer (no weights, no mm1, no gather/reduce).

Variants:
  baseline  - the op's protocol: ttnn.Mcast NOC_1 rotating sender over the 8 prep cores, Flag, handshake from all
              120 cores, prep cores receive the rounds they do not send.
  nohs_prep - same helper, McastConfig(handshake_cores=compute cores): prep cores neither ack nor receive.
  Raw-NoC variants (compute cores only ack; per-slot monotonic data-ready values), flags (preack, chain, dual):
  raw_serial (0,0,0) - raw re-statement of the baseline handshake (ack t, wait data t)
  preack     (1,0,0) - ack round a as soon as slot a % X_DEPTH is free, up to X_DEPTH-1 rounds ahead
  chain      (1,1,0) - preack + a sender->next-sender token so payloads never overlap on the NoC
  dual       (0,0,1) - serial handshake, payload split: first half NoC1 (prep writer), second half NoC0 (prep reader)
  dual_chain (1,1,1) - both
"""

RAW = {
    "raw_serial": (0, 0, 0),
    "preack": (1, 0, 0),
    "chain": (1, 1, 0),
    "dual": (0, 0, 1),
    "dual_chain": (1, 1, 1),
}


from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"
GRID = (12, 10)
PREP_RECT = ((8, 8), (11, 9))
N_PREP = 8
M_BLK = 4
TILE = 32
BF16_TILE = 2048
CB_X, CB_X_RM, CB_X_TILIZED = 1, 11, 12
CHECK_CORES = [(0, 0), (7, 9), (11, 7)]


def rounds_of(counts, L, kb):
    nkb = (L // TILE) // kb
    sched = []  # (round, e, c, b, row0, m_t)
    offs, o = [], 0
    for c in counts:
        offs.append(o)
        o += -(-c // TILE) * TILE
    for e, cnt in enumerate(counts):
        m_e = -(-cnt // TILE)
        for c in range(-(-m_e // M_BLK)):
            m_t = min(M_BLK, m_e - c * M_BLK)
            for b in range(nkb):
                sched.append((e, c, b, offs[e] + c * M_BLK * TILE, m_t))
    return offs, max(o, TILE), sched


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def _rect(r):
    (x0, y0), (x1, y1) = r
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _cb(idx, crs, pages):
    return ttnn.CBDescriptor(
        total_size=pages * BF16_TILE,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=BF16_TILE)],
    )


def build(device, x, out, counts, offs, *, variant, kb, x_depth=2, check=False, delay_cycles=0, n_rounds=None):
    L = int(x.shape[-1])
    Lt = L // TILE
    assert Lt % kb == 0
    all_cores = [(cx, cy) for cy in range(GRID[1]) for cx in range(GRID[0])]
    (px0, py0), (px1, py1) = PREP_RECT
    prep = [(cx, cy) for cy in range(py0, py1 + 1) for cx in range(px0, px1 + 1)]
    comp = [c for c in all_cores if c not in prep]
    all_crs = _rect(((0, 0), (GRID[0] - 1, GRID[1] - 1)))
    prep_crs = _rect(PREP_RECT)
    comp_crs = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 9)),
            ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(11, 7)),
        ]
    )
    xblk = M_BLK * kb
    cbs = [
        _cb(CB_X, all_crs, x_depth * xblk),
        _cb(CB_X_RM, prep_crs, 2 * xblk),
        _cb(CB_X_TILIZED, prep_crs, 2 * xblk),
    ]
    virt = {c: device.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in all_cores}
    common = [x.buffer_address(), out.buffer_address(), *offs, *counts]
    for q in range(N_PREP):
        v = virt[prep[q]]
        common += [v.x, v.y]

    named = [
        ("block_m_tiles", M_BLK),
        ("block_k_tiles", kb),
        ("lt", Lt),
        ("n_prep", N_PREP),
        ("row_bytes", L * 2),
        ("x_depth", x_depth),
        ("cb_x", CB_X),
        ("cb_x_rm", CB_X_RM),
        ("cb_x_tilized", CB_X_TILIZED),
        ("consumer_delay_cycles", delay_cycles),
        ("recv_others", 1 if variant == "baseline" else 0),
        ("sem_ack", 0),
        ("sem_rdy0", 1),
        ("sem_src", 1 + x_depth),
        ("n_ack", len(comp)),
        ("n_dest", len(all_cores) - 1),
        ("preack", RAW.get(variant, (0, 0, 0))[0]),
        ("chain", RAW.get(variant, (0, 0, 0))[1]),
        ("dual", RAW.get(variant, (0, 0, 0))[2]),
    ]

    def rt(cores, fn):
        r = ttnn.RuntimeArgs()
        for c in cores:
            r[c[0]][c[1]] = fn(c)
        return r

    vx0, vx1 = virt[(0, 0)], virt[(GRID[0] - 1, GRID[1] - 1)]
    prep_rt = rt(prep, lambda c: [prep.index(c), vx0.x, vx0.y, vx1.x, vx1.y])
    check_slot = {c: i for i, c in enumerate(CHECK_CORES)}
    n_tot = n_rounds

    def cons_args(c):
        if check and c in check_slot:
            return [1, check_slot[c] * n_tot * xblk]
        return [0, 0]

    comp_rt = rt(comp, cons_args)
    comp_rt0 = rt(comp, lambda c: [0])

    def k(src, crs, rta, ct, cfg):
        return ttnn.KernelDescriptor(
            kernel_source=str(KDIR / src),
            core_ranges=crs,
            compile_time_args=list(ct),
            named_compile_time_args=list(named),
            runtime_args=rta,
            common_runtime_args=list(common),
            config=cfg,
        )

    x_ct = ttnn.TensorAccessorArgs(x).get_compile_time_args()
    out_ct = ttnn.TensorAccessorArgs(out).get_compile_time_args()
    prep_reader = k("xs_prep_reader.cpp", prep_crs, prep_rt, x_ct, ttnn.ReaderConfigDescriptor())
    prep_compute = k("xs_prep_compute.cpp", prep_crs, prep_rt, [], ttnn.ComputeConfigDescriptor())
    consumer = k("xs_consumer.cpp", comp_crs, comp_rt, out_ct, ttnn.WriterConfigDescriptor())
    desc = ttnn.ProgramDescriptor(cbs=cbs)
    if variant in ("baseline", "nohs_prep"):
        recv = k("xs_recv_helper.cpp", comp_crs, comp_rt0, [], ttnn.ReaderConfigDescriptor())
        send = k("xs_send_helper.cpp", prep_crs, prep_rt, [], ttnn.WriterConfigDescriptor())
        cfg = (
            ttnn.McastConfig(noc=ttnn.NOC.NOC_1)
            if variant == "baseline"
            else ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake_cores=comp_crs)
        )
        mc = ttnn.Mcast(device, cfg, all_crs, len(all_cores), ttnn.McastRotatingSenderConfig(sender_cores=prep_crs))
        mc.attach(desc, "xmc", [recv, send], 0)
    elif variant in RAW:
        assert x_depth == 2
        recv = k("xs_recv_raw.cpp", comp_crs, comp_rt0, [], ttnn.ReaderConfigDescriptor())
        send = k("xs_send_raw.cpp", prep_crs, prep_rt, [], ttnn.WriterConfigDescriptor())
        if RAW[variant][2]:
            prep_reader = k("xs_prep_reader_dual.cpp", prep_crs, prep_rt, x_ct, ttnn.ReaderConfigDescriptor())
        desc.semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(11)]
    else:
        raise ValueError(variant)
    desc.kernels = [prep_reader, prep_compute, consumer, recv, send]
    return desc
