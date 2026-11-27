# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""One-chip bench of indexer_fused's two shared-operand multicast streams (Kimi S640 nope geometry).

qr channel: sender (0, 9) -> 64 Q cores (0..7, 1..8), 12 rounds of Rb x kb_q = 5 x 4 bf16 tiles; each Q core also reads
its wq_b block (bank_stride map) on NoC0 per round. [wk | wp] channel: sender (gx - 1, 0) -> the A cells, 4 wk rounds
(14 x 4 bf8) then 4 wp rounds (14 x 1 bf16); each cell reads its hidden band block per wk round. Compute is replaced by
a BRISC consumer that pops (optionally after a delay, optionally dumping every block to DRAM for the check).

Channel variants: "base" = the op's own kernels (RoundClass + Mcast helper, handshake=True), or a dict for the raw
stream (stream.hpp): S staging slots on the sender, D landing slots on the receivers, L ack lookahead, trid barriers.
"""

from pathlib import Path

import importlib

torch = importlib.import_module("torch")  # ttnn forbids a global torch import (pre-commit)
import ttnn

HERE = Path(__file__).parent
K = HERE / "kernels"
OPK = HERE.parent.parent / "kernels"

CB_QR, CB_WQB, CB_QR_STAGE, CB_QR_SIG = 0, 1, 2, 3
CB_HIDDEN, CB_WK, CB_WP, CB_WK_STAGE, CB_WP_STAGE, CB_KW_SIG = 4, 5, 6, 7, 8, 9
CB_DUMMY_A, CB_DUMMY_B, CB_DUMMY_C = 28, 29, 30

# Kimi S640 nope, one chip of the 1x4 ring
S, G, Q_DIM, HS, H = 640, 4, 1536, 1792, 32
RB = S // 32 // G
KT_Q, KB_Q = Q_DIM // 32, 4
NQ_T = 4 * H
KT_A, KB_A, HW = HS // 32, 14, H // 32
DEPTH_Q, DEPTH_WQB, DEPTH_WK, DEPTH_WP = 2, 2, 2, 4


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _cb(idx, dtype, pages, crs, page=None):
    page = page or ttnn.tile_size(dtype)
    return ttnn.CBDescriptor(
        total_size=pages * page,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
    )


def _ta(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _dm(risc, noc, defines=()):
    return ttnn.DataMovementConfigDescriptor(processor=risc, noc=noc), list(defines)


class Geo:
    def __init__(self, dev):
        grid = dev.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        self.q_cores = [ttnn.CoreCoord(x, 1 + y) for y in range(8) for x in range(8)]
        self.q_crs = _rect(0, 1, 7, 8)
        self.qr_sender = ttnn.CoreCoord(0, 9)
        self.C = NQ_T // 64
        banks = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).num_banks
        per_bank = NQ_T // banks
        self.col_stride = banks
        self.q_n0 = [(i * self.C % per_bank) * banks + i * self.C // per_bank for i in range(64)]
        s_t = S // 32
        a_h = self.gy - 1
        used = s_t
        aw = -(-used // a_h)
        ah = -(-used // aw)
        self.cells = [ttnn.CoreCoord(8 + c // ah, 1 + c % ah) for c in range(aw * ah)]
        self.cells_crs = _rect(8, 1, 8 + aw - 1, ah)
        self.rows = [1 if c < s_t else 0 for c in range(len(self.cells))]
        self.kw_sender = ttnn.CoreCoord(self.gx - 1, 0)


def make_tensors(dev, geo, seed=0):
    g = torch.Generator().manual_seed(seed)
    dram = ttnn.DRAM_MEMORY_CONFIG

    def mk(shape, dtype):
        t = torch.randn(shape, generator=g)
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dram)

    t = {
        "qr": mk((1, 1, RB * 32, Q_DIM), ttnn.bfloat16),
        "wqb": mk((Q_DIM, NQ_T * 32), ttnn.bfloat8_b),
        "hidden": mk((1, 1, S, HS), ttnn.bfloat16),
        "wk": mk((HS, 128), ttnn.bfloat8_b),
        "wp": mk((HS, H), ttnn.bfloat16),
    }
    nc = len(geo.cells)
    t["out_q"] = mk((64 * KT_Q * RB * 32, 32), ttnn.bfloat16)
    t["out_q_init"] = ttnn.to_torch(t["out_q"]).float().reshape(64, -1, 32, 32)
    t["out_wk"] = mk((nc * KT_A * 4 * 32, 32), ttnn.bfloat8_b)
    t["out_wp"] = mk((nc * KT_A * HW * 32, 32), ttnn.bfloat16)
    return t


def _tiles(x2d):
    h, w = x2d.shape[-2:]
    return x2d.reshape(h // 32, 32, w // 32, 32).permute(0, 2, 1, 3).reshape(-1, 32, 32)


def check(t, geo, cfg):
    """Every receiver got every round, in order, bit-exact (vs the input tensors read back)."""
    errs = []
    if cfg.get("qr"):
        qt = _tiles(ttnn.to_torch(t["qr"]).float()[0, 0]).reshape(RB, KT_Q, 32, 32)
        exp = torch.stack(
            [qt[i, kb * KB_Q + kk] for kb in range(KT_Q // KB_Q) for i in range(RB) for kk in range(KB_Q)]
        )
        out = ttnn.to_torch(t["out_q"]).float().reshape(64, -1, 32, 32)
        bad = [i for i in range(64) if not torch.equal(out[i], exp)]
        if bad:
            o = out[bad[0]]
            wrong = [j for j in range(o.shape[0]) if not torch.equal(o[j], exp[j])]
            src = []
            for j in wrong[:6]:
                m = [k for k in range(exp.shape[0]) if torch.equal(o[j], exp[k])]
                src.append((j, m[:3], torch.equal(o[j], t["out_q_init"][bad[0]][j])))
            errs.append(
                f"qr: {len(bad)} cores wrong, first {bad[:4]}; core {bad[0]}: {len(wrong)} tiles wrong, rounds {sorted(set(j // 20 for j in wrong))} {src}"
            )
    if cfg.get("kw"):
        nc = len(geo.cells)
        for name, key in (("wk", "out_wk"), ("wp", "out_wp")):
            exp = _tiles(ttnn.to_torch(t[name]).float())
            out = ttnn.to_torch(t[key]).float().reshape(nc, -1, 32, 32)
            bad = [i for i in range(nc) if not torch.equal(out[i], exp)]
            if bad:
                errs.append(f"{name}: {len(bad)} cells wrong, first {bad[:4]}")
    return errs


def _one(core, args):
    rt = ttnn.RuntimeArgs()
    rt[core.x][core.y] = list(args)
    return rt


def _other(noc):
    return ttnn.NOC.NOC_0 if noc == ttnn.NOC.NOC_1 else ttnn.NOC.NOC_1


def _virt(dev, c):
    return dev.worker_core_from_logical_core(c)


def _mc_rect(dev, crs_first, crs_last, noc):
    lo, hi = _virt(dev, crs_first), _virt(dev, crs_last)
    if noc == ttnn.NOC.NOC_1:
        return [hi.x, hi.y, lo.x, lo.y]
    return [lo.x, lo.y, hi.x, hi.y]


def build(dev, geo, t, cfg):
    """cfg: qr / kw = None | "base" | dict; wqb, hidden, verify (bool); delay_q, delay_a (cycles); qr_noc, kw_noc."""
    bf16, bf8 = ttnn.bfloat16, ttnn.bfloat8_b
    tile = ttnn.tile_size
    verify = int(bool(cfg.get("verify")))
    qr_noc = cfg.get("qr_noc", ttnn.NOC.NOC_1)
    kw_noc = cfg.get("kw_noc", ttnn.NOC.NOC_1)
    program = ttnn.ProgramDescriptor()
    program.semaphores = []
    kernels, cbs, attach, sems = [], [], [], []
    sem_next = [0]

    def sem(crs):
        i = sem_next[0]
        sem_next[0] += 1
        sems.append(ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0))
        return i

    def kd(src, crs, ct, cfgd, common=(), rt=None):
        conf, defines = cfgd
        k = ttnn.KernelDescriptor(
            kernel_source=str(src),
            core_ranges=crs,
            compile_time_args=list(ct),
            common_runtime_args=list(common),
            runtime_args=rt if rt is not None else ttnn.RuntimeArgs(),
            config=conf,
        )
        if defines:
            k.defines = [(d, "1") for d in defines]
        kernels.append(k)
        return k

    # ---------------- qr channel ----------------
    qv = cfg.get("qr")
    if qv:
        nkb = KT_Q // KB_Q
        blk = RB * KB_Q
        wblk = KB_Q * geo.C
        sender = geo.qr_sender
        q_group = _crs([sender]).merge(geo.q_crs)
        D = DEPTH_Q if qv == "base" else qv["D"]
        cbs += [_cb(CB_QR, bf16, D * blk, q_group), _cb(CB_WQB, bf8, DEPTH_WQB * wblk, geo.q_crs)]
        q_rt = ttnn.RuntimeArgs()
        c_rt = ttnn.RuntimeArgs()
        sv = _virt(dev, sender)
        for i, c in enumerate(geo.q_cores):
            q_rt[c.x][c.y] = [sv.x, sv.y, geo.q_n0[i]] if qv != "base" else [geo.q_n0[i]]
            c_rt[c.x][c.y] = [i]
        if qv == "base":
            s_k = kd(
                OPK / "qr_injector.cpp",
                _crs([sender]),
                [
                    CB_QR,
                    RB,
                    KB_Q,
                    KT_Q,
                    tile(bf16),
                    D,
                    0,
                    CB_DUMMY_A,
                    CB_DUMMY_B,
                    CB_DUMMY_C,
                    tile(bf16),
                    S,
                    1,
                    32,
                    RB,
                    1,
                ]
                + _ta(t["qr"]) * 6,
                _dm(ttnn.DataMovementProcessor.RISCV_1, qr_noc),
                common=[t["qr"].buffer_address(), 0, 0, 0, 0, 0, 0, 0],
            )
            r_k = kd(
                OPK / "q_reader.cpp",
                geo.q_crs,
                [CB_QR, CB_WQB, RB, KB_Q, geo.C, KT_Q, NQ_T, tile(bf8), 0, CB_DUMMY_A, CB_DUMMY_B, CB_DUMMY_C, RB]
                + [0, 1, geo.col_stride]
                + _ta(t["wqb"]),
                _dm(
                    ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0, () if cfg.get("wqb", True) else ("IF_ABL_WQB",)
                ),
                common=[t["wqb"].buffer_address()],
                rt=q_rt,
            )
            attach.append(("qr", geo.q_crs, 64, sender, qr_noc, [s_k, r_k], qv))
        else:
            res = D >= nkb
            ring = 1 if res else qv["L"] + 1
            credit = sem(q_group)
            for _ in range(ring - 1):
                sem(q_group)
            data = sem(q_group)
            Sd = qv["S"]
            cbs += [
                _cb(CB_QR_STAGE, bf16, Sd * blk, _crs([sender])),
                _cb(CB_QR_SIG, ttnn.uint32, 16 * (nkb + 2), _crs([sender]), page=16),
            ]
            cls = [nkb, RB, KB_Q, KT_Q, tile(bf16), CB_QR, D, CB_QR_STAGE, Sd, qv.get("pf", Sd)]
            skip = bool(cfg.get("skip_qr_recv"))
            kd(
                K / ("raw_sender.cpp" if not skip else "idle.cpp"),
                _crs([sender]),
                [1, 64, int(qv.get("hs", True)), int(qv.get("trid", True)), credit, data, CB_QR_SIG]
                + [ring, int(res), int(bool(cfg.get("noread"))), qv.get("rnoc", int(qr_noc == ttnn.NOC.NOC_1))]
                + [int(bool(qv.get("split")))]
                + cls
                + cls
                + _ta(t["qr"]) * 2,
                _dm(ttnn.DataMovementProcessor.RISCV_1, qr_noc),
                rt=_one(
                    sender, _mc_rect(dev, geo.q_cores[0], geo.q_cores[-1], qr_noc) + [t["qr"].buffer_address()] * 2
                ),
            )
            if qv.get("split"):
                rc = [nkb, RB, KB_Q, KT_Q, tile(bf16), CB_QR_STAGE, Sd]
                kd(
                    K / "raw_reader.cpp",
                    _crs([sender]),
                    [1] + rc + rc + _ta(t["qr"]) * 2,
                    _dm(ttnn.DataMovementProcessor.RISCV_0, _other(qr_noc)),
                    rt=_one(sender, [t["qr"].buffer_address()] * 2),
                )
            kd(
                K / "raw_q_recv.cpp",
                geo.q_crs,
                [qv["L"], int(qv.get("hs", True)), credit, data, CB_QR, blk, nkb, int(cfg.get("wqb", True)), CB_WQB]
                + [KB_Q, geo.C, NQ_T, tile(bf8), geo.col_stride, ring]
                + _ta(t["wqb"]),
                _dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0, ("MCS_SKIP_RECV",) if skip else ()),
                common=[t["wqb"].buffer_address()],
                rt=q_rt,
            )
        kd(
            K / "consumer.cpp",
            geo.q_crs,
            [0, CB_QR, blk, CB_WQB, wblk, CB_QR, blk, nkb, verify, cfg.get("delay_q", 0), tile(bf16), tile(bf8), 1]
            + _ta(t["out_q"]) * 2,
            _dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
            common=[t["out_q"].buffer_address()] * 2,
            rt=c_rt,
        )

    # ---------------- [wk | wp] channel ----------------
    kv = cfg.get("kw")
    if kv:
        nkb = KT_A // KB_A
        wk_blk, wp_blk = KB_A * 4, KB_A * HW
        sender = geo.kw_sender
        a_group = _crs([sender]).merge(geo.cells_crs)
        Dk = DEPTH_WK if kv == "base" else kv["Dk"]
        Dp = DEPTH_WP if kv == "base" else kv["Dp"]
        cbs += [
            _cb(CB_HIDDEN, bf16, KT_A, geo.cells_crs),
            _cb(CB_WK, bf8, Dk * wk_blk, a_group),
            _cb(CB_WP, bf16, Dp * wp_blk, a_group),
        ]
        sv = _virt(dev, sender)
        a_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(geo.cells):
            a_rt[c.x][c.y] = [sv.x, sv.y, min(i, S // 32 - 1), geo.rows[i]]
            c_rt[c.x][c.y] = [i]
        a_ct = [CB_WK, wk_blk, CB_WP, wp_blk, nkb, CB_HIDDEN, KB_A, KT_A, tile(bf16), int(cfg.get("hidden", True))]
        a_ct += _ta(t["hidden"])
        n_cells = len(geo.cells)
        if kv == "base":
            s_k = kd(
                OPK / "wkwp_injector.cpp",
                _crs([sender]),
                [CB_WK, CB_WP, KB_A, KT_A, HW, tile(bf8), tile(bf16), Dk, 0, CB_DUMMY_A, CB_DUMMY_B, tile(bf16), Dp]
                + _ta(t["wk"])
                + _ta(t["wp"])
                + _ta(t["wk"]) * 2,
                _dm(ttnn.DataMovementProcessor.RISCV_1, kw_noc),
                common=[t["wk"].buffer_address(), t["wp"].buffer_address(), 0, 0],
            )
            r_k = kd(
                K / "base_a_recv.cpp",
                geo.cells_crs,
                [0, 0, 0, 0] + a_ct,
                _dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
                common=[t["hidden"].buffer_address()],
                rt=a_rt,
            )
            attach.append(("kw", geo.cells_crs, n_cells, sender, kw_noc, [s_k, r_k], kv))
        else:
            res = Dk >= nkb and Dp >= nkb
            ring = 1 if res else kv["L"] + 1
            credit = sem(a_group)
            for _ in range(ring - 1):
                sem(a_group)
            data = sem(a_group)
            Sk, Sp = kv["Sk"], kv["Sp"]
            cbs += [
                _cb(CB_WK_STAGE, bf8, Sk * wk_blk, _crs([sender])),
                _cb(CB_WP_STAGE, bf16, Sp * wp_blk, _crs([sender])),
                _cb(CB_KW_SIG, ttnn.uint32, 16 * (2 * nkb + 2), _crs([sender]), page=16),
            ]
            ck = [nkb, 1, wk_blk, 0, tile(bf8), CB_WK, Dk, CB_WK_STAGE, Sk, Sk]
            cp = [nkb, 1, wp_blk, 0, tile(bf16), CB_WP, Dp, CB_WP_STAGE, Sp, kv.get("pf_wp", Sp)]
            kd(
                K / "raw_sender.cpp",
                _crs([sender]),
                [2, n_cells, int(kv.get("hs", True)), int(kv.get("trid", True)), credit, data, CB_KW_SIG]
                + [ring, int(res), int(bool(cfg.get("noread"))), kv.get("rnoc", int(kw_noc == ttnn.NOC.NOC_1))]
                + [int(bool(kv.get("split")))]
                + ck
                + cp
                + _ta(t["wk"])
                + _ta(t["wp"]),
                _dm(ttnn.DataMovementProcessor.RISCV_1, kw_noc),
                rt=_one(
                    sender,
                    _mc_rect(dev, geo.cells[0], geo.cells[-1], kw_noc)
                    + [t["wk"].buffer_address(), t["wp"].buffer_address()],
                ),
            )
            if kv.get("split"):
                kd(
                    K / "raw_reader.cpp",
                    _crs([sender]),
                    [2, nkb, 1, wk_blk, 0, tile(bf8), CB_WK_STAGE, Sk, nkb, 1, wp_blk, 0, tile(bf16), CB_WP_STAGE, Sp]
                    + _ta(t["wk"])
                    + _ta(t["wp"]),
                    _dm(ttnn.DataMovementProcessor.RISCV_0, _other(kw_noc)),
                    rt=_one(sender, [t["wk"].buffer_address(), t["wp"].buffer_address()]),
                )
            kd(
                K / "raw_a_recv.cpp",
                geo.cells_crs,
                [kv["L"], int(kv.get("hs", True)), credit, data] + a_ct[:10] + [ring] + a_ct[10:],
                _dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
                common=[t["hidden"].buffer_address()],
                rt=a_rt,
            )
        kd(
            K / "consumer.cpp",
            geo.cells_crs,
            [
                1,
                CB_WK,
                wk_blk,
                CB_WP,
                wp_blk,
                CB_HIDDEN,
                KB_A,
                nkb,
                verify,
                cfg.get("delay_a", 0),
                tile(bf8),
                tile(bf16),
                1,
            ]
            + _ta(t["out_wk"])
            + _ta(t["out_wp"]),
            _dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
            common=[t["out_wk"].buffer_address(), t["out_wp"].buffer_address()],
            rt=c_rt,
        )

    ro = cfg.get("read_only")
    if ro:
        nsend, depth, rnoc = ro
        senders = [ttnn.CoreCoord(x, 9) for x in range(nsend)]
        cbs.append(_cb(CB_QR_STAGE, bf16, depth * RB * KB_Q, _crs(senders)))
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(senders):
            rt[c.x][c.y] = [t["qr"].buffer_address(), i, nsend]
        kd(
            K / "read_only.cpp",
            _crs(senders),
            [KT_Q // KB_Q, RB, KB_Q, KT_Q, tile(bf16), CB_QR_STAGE, depth, rnoc] + _ta(t["qr"]),
            _dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
            rt=rt,
        )
    program.cbs = cbs
    program.semaphores = sems
    first = sem_next[0]
    for name, crs, n, sender, noc, ks, _ in attach:
        mc = ttnn.Mcast(
            dev, ttnn.McastConfig(noc=noc, handshake=True), crs, n, ttnn.McastExplicitFixedSenderConfig([sender])
        )
        mc.attach(program, name, ks, first)
        first = mc.next_semaphore_id()
    program.kernels = kernels
    return program


def run(dev, t, program):
    return ttnn.generic_op(
        [t["qr"], t["wqb"], t["hidden"], t["wk"], t["wp"], t["out_wk"], t["out_wp"], t["out_q"]], program
    )
