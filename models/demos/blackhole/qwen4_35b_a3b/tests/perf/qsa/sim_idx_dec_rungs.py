# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX decode wiring rung ``s_idx_dec_parity`` (ttsim ONLY, ``bin/sim.sh run c-idx -- ... python sim_idx_dec_rungs.py``; kernels EXECUTE; a dry run refuses without the simulator env).

The REAL ``QsaChipStock`` chain (layer-3 weights, MTP k=1 lanes = rows_per_user 2, FAST chain) twice on one simulated chip: the static slab chain (base tree behaviour) and the paged-index chain
(``QWEN4_PAGED_IDX`` wiring: ``index_tail4(tile_ids=it_tile)`` + ``index_score_paged`` + the pad), same random projection ``y``, same raw-key ring, same random compressed keys (the slab's rows at the
mapped pages of a SHUFFLED pool, random bytes everywhere else), same lane positions (they cross 128-token page edges and complete blocks).  Steps run: ``index_tail``, ``score``, ``gather_diag``
(``f_s1_score`` / ``f_s1_sel`` on the paged chain).  Checked per case (``SUMMARY sim=1 case=<name> ok=<0|1> ...``):

* the index query ``iqr`` and the ring: bit-equal;
* the compressed rows the step wrote: slab row == pool row through the page table, bit for bit; no other page of the pool changed (the scratch page may);
* ``sel`` ([1,1,32,W] fed to the top-k): live rows, columns < valid_rows: bf16 close to the stock wide score (``--tol``, the max relative error is printed); every other column of a live row is the finite NEG
  in both; an INACTIVE user's rows are all NEG on the paged chain and its pages are untouched.

Cases: ``ph{0..3}`` (phase = which lane completes a block / crosses a page edge) x ``perm`` (all users live) and ``idle`` (user 1 parked).  ``--mutant``: a BROKEN host feed / call, expected DETECTED
(``valid_plus1``, ``valid_all``, ``tile_static``, ``table_shift``, ``idle_not_scratch``, ``bound_small``).  Time: one chain build per flavour (the sim uploads the weights twice).
``--users 2`` = 2 users per chip (4 lanes, the B = 4 shape; default 4 users = 8 lanes).  ``--ksplit`` builds both chains with K-split on (``QWEN4_QSA_KSPLIT``, the B = 4 default): the index ops take no K-split argument, so the same cases must pass bit for bit.
Run: ``bin/sim.sh run c-idx -t 3000 -- bash -c '<built tree env>; python sim_idx_dec_rungs.py [--cases ph0_perm ...] [--mutant NAME]'`` (stock ``pad`` needs the built tree's runtime, see ``sim_paged_rungs.py``).
"""

import argparse
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
if not os.environ.get("TT_METAL_SIMULATOR") and not os.environ.get(
    "IDX_RUNG_MOCK_FLOW"
):  # IDX_RUNG_MOCK_FLOW=1: flow check on the mock device (values are zeros: the verdict is meaningless)
    sys.exit("sim_idx_dec_rungs.py: refuses to run without TT_METAL_SIMULATOR (use bin/sim.sh run c-idx -- ...)")
signal.signal(signal.SIGTERM, signal.SIG_DFL)  # SIM.md D-95: no Python handler under the simulator

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import host_feed  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import BlockMapTable, PagedKV  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, SCRATCH  # noqa: E402

CTX, U, RPU = 4224, 4, 2
TILE, BF = ttnn.TILE_LAYOUT, ttnn.bfloat16
NEG = qs.NEG
BASES = {  # lane position of user u, row 0; row 1 = +1.  (P + 1) % 4 == 0 completes a block; 127 / 131: the page edge; 3000+: more than 512 blocks
    0: [3, 127, 251, 3003],
    1: [2, 126, 250, 3002],  # row 1 (P + 1) completes the block
    2: [0, 100, 500, 1500],
    3: [131, 255, 1019, 4000],
}
MUTANTS = ("valid_plus1", "valid_all", "tile_static", "table_shift", "idle_not_scratch", "bound_small")


def bf16_bits(t):
    return t.contiguous().view(torch.int16)


class Rig:
    def __init__(self, mesh, ws, cfg, paged: bool, mutant: str | None, ksplit: bool = False):
        self.mesh, self.paged, self.idle, self.mutant = mesh, paged, False, mutant
        self.pk = PagedKV(h=U, pool_users=U, ctx=CTX, shuffle_seeds=(1, 2))
        for lane in range(U):
            self.pk.reserve(lane, CTX - 8)  # every page of every lane mapped (positions up to 4000)
        self.px = pi.PagedIdx(self.pk, layers=1) if paged else None
        self.shape = QsaShape.from_dims(
            ws.dims, users=U, ctx=CTX, rowmap=self.pk.rowmaps[0] if paged else None, pad_to=2112 if ksplit else 0
        )  # K-split: the sparse row is BODY + TAIL = 2112 wide
        self.chain = QsaChipStock(
            mesh, ws, self.shape, 0, wdtype="bf8", sdpa_chunk=32, fused=True, mask_out=False, kv_mode="row",
            rows_per_user=RPU, idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True, ksplit=ksplit,
            **(dict(pidx=self.px) if paged else {}),
        )  # fmt: skip
        if paged:
            width = pi.s1_width(self.shape.block_rows)
            BlockMapTable(mesh, self.pk, 0, RPU, width)
            self.pk.attach(self.chain)
            self.tab = pi.IdxTable(mesh, self.px, 0, RPU, self.shape.block_rows)
            self.px.attach(self.chain)
            if (
                mutant == "table_shift"
            ):  # lane k reads the table row of lane k + 1 (a pair-local table used with an offset)
                host = self.tab.host_table(0)
                shifted = torch.roll(host, shifts=-1, dims=2)
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(shifted, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.tab.table
                )
        cos, sin = qd.rope_table(cfg, CTX)
        self.si = qs.StepInputs(self.shape, 0, cos.float(), sin.float(), U, RPU)
        self.cos = cos

    def set_idle(self, idle: bool):
        self.idle = idle
        self.pk.set_live(
            ([1, 0] + [1] * (U - 2) if idle else [1] * U) + [0] * U
        )  # user 1 of pair 0 parked (an idle lane of the server); pair 1 is empty

    def init_state(self, idx0, pool0, ring0, y0):
        ch = self.chain
        ch.free_all()  # nothing of the previous case
        up = lambda t, dst: ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(t, dtype=BF, layout=TILE), dst
        )  # noqa: E731
        up(pool0 if self.paged else idx0, ch.idx)
        up(ring0, ch.ring)
        ch.t["y"] = ttnn.from_torch(y0, dtype=BF, layout=TILE, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def feed(self, lp):
        host = self.si.host_lanes(lp)
        if self.paged:
            extra = host_feed.LaneTables(self.si, host_feed.PIDX_NAMES)(lp)
            vr = extra["valid_rows"]
            if self.mutant == "valid_plus1":
                v64 = vr[0].to(torch.int64)
                extra["valid_rows"] = (
                    (v64 + (v64 > 0).to(torch.int64)).to(torch.uint32),
                    vr[1],
                    vr[2],
                )  # one more column than complete (live lanes only)
            elif self.mutant == "valid_all":
                extra["valid_rows"] = (torch.full_like(vr[0], pi.s1_width(self.shape.block_rows)), vr[1], vr[2])
            elif self.mutant == "tile_static":  # the writers keep the slab arithmetic
                it, P = extra["it_tile"], host["it_pos"][0].reshape(32).to(torch.int64)
                t = torch.zeros(32, dtype=torch.int64)
                for lane in range(U * RPU):
                    t[lane] = (lane // RPU) * (CTX // PAGE + 1) + (P[lane] >> 7)
                extra["it_tile"] = (t.to(torch.uint32).reshape(1, 1, 1, 32), it[1], it[2])
            elif self.mutant == "idle_not_scratch":  # a parked lane writes its own page as if live
                it, P = extra["it_tile"], host["it_pos"][0].reshape(32).to(torch.int64)
                t = it[0].reshape(32).to(torch.int64).clone()
                for lane in (2, 3):
                    t[lane] = int(self.pk.pools[0].table[1, int(P[lane]) >> 7])
                extra["it_tile"] = (t.to(torch.uint32).reshape(1, 1, 1, 32), it[1], it[2])
            host.update(extra)
        self.chain.set_inputs(host)
        self.chain.set_hidden(torch.zeros(32, 2048))

    def run(self, names):
        steps = dict(self.chain.steps())
        outs = {}
        for n in names:
            steps[n]()
            if n == "index_tail":
                outs["iqr"] = ttnn.to_torch(self.chain.t["iqr"]).clone()
            if n == "gather_diag":
                outs["sel"] = ttnn.to_torch(self.chain.t["sel"]).clone()
        return outs


def run_case(mesh, rig_s, rig_p, name, idle, mutant, tol, ovl_gate):
    phase = int(name[2])
    lp = [BASES[phase][lane // RPU] + lane % RPU for lane in range(U * RPU)]
    g = torch.Generator().manual_seed(7 + phase)
    br = CTX // 4 + 32
    rig_p.set_idle(idle)
    idx0 = torch.randn(U, 1, br, 128, generator=g).bfloat16()
    ring0 = torch.randn(1, U, 32, 128, generator=g).bfloat16()
    y0 = torch.randn(1, 1, 32, 5248, generator=g).bfloat16()
    pool0 = torch.randn(rig_p.pk.n_pages, 1, 32, 128, generator=g).bfloat16()
    pool = rig_p.pk.pools[0]
    for u in range(U):
        for j in range(pool.max_pages):
            pool0[int(pool.table[u, j])] = idx0[u, 0, 32 * j : 32 * j + 32]
    pool_before = pool0.clone()
    for rig in (rig_s, rig_p):
        rig.init_state(idx0, pool0, ring0, y0)
        rig.feed(lp)
    if mutant == "bound_small":
        real = qsa_q4.index_score_paged
        bound = ttnn.from_torch(
            torch.tensor([[pi.MIN_BOUND]], dtype=torch.int64).to(torch.uint32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )  # fmt: skip
        qsa_q4.index_score_paged = lambda *a, **k: real(*a, bound=bound, **k)
    try:
        t0 = time.time()
        out_s = rig_s.run(["index_tail", "score", "gather_diag"])
        out_p = rig_p.run(["index_tail", "score", "gather_diag"])
        dt = time.time() - t0
    finally:
        if mutant == "bound_small":
            qsa_q4.index_score_paged = real
    live = [u for u in range(U) if not (idle and u == 1)]
    problems = []
    if not torch.equal(bf16_bits(out_s["iqr"]), bf16_bits(out_p["iqr"])):
        problems.append("iqr")
    if not torch.equal(bf16_bits(ttnn.to_torch(rig_s.chain.ring)), bf16_bits(ttnn.to_torch(rig_p.chain.ring))):
        problems.append("ring")
    slab, got = ttnn.to_torch(rig_s.chain.idx), ttnn.to_torch(rig_p.chain.idx)
    touched = set()
    for p in range(got.shape[0]):
        if not torch.equal(bf16_bits(got[p]), bf16_bits(pool_before[p])):
            touched.add(p)
    owned = {int(pool.table[u, j]) for u in range(U) for j in range(pool.max_pages)}
    for u in live:  # the live users' pages: slab == pool through the table (their new rows included), bit for bit
        for j in range(pool.max_pages):
            if not torch.equal(
                bf16_bits(slab[u, 0, 32 * j : 32 * j + 32]), bf16_bits(got[int(pool.table[u, j])].reshape(32, -1))
            ):
                a_, b_ = slab[u, 0, 32 * j : 32 * j + 32].float(), got[int(pool.table[u, j])].reshape(32, -1).float()
                rows_bad = [r for r in range(32) if not torch.equal(a_[r], b_[r])]
                i0 = idx0[u, 0, 32 * j : 32 * j + 32].float()
                problems.append(
                    f"rows u{u} page{j} rows_bad={rows_bad[:6]} slab_vs_init_changed={[r for r in range(32) if not torch.equal(a_[r], i0[r])][:6]} pool_vs_init_changed={[r for r in range(32) if not torch.equal(b_[r], i0[r])][:6]}"
                )
                break
    if idle:
        if touched & {int(pool.table[1, j]) for j in range(pool.max_pages)}:
            problems.append("idle user's pages written")
    stray = touched - owned - {SCRATCH}
    if stray:
        problems.append(f"stray pages {sorted(stray)[:4]}")
    sel_s, sel_p = out_s["sel"].reshape(32, -1).float(), out_p["sel"].reshape(32, -1).float()
    rel_max, bad_cols, ovl_min = 0.0, 0, 1.0
    for lane in range(U * RPU):
        u = lane // RPU
        valid = (lp[lane] + 1) // 4
        if idle and u == 1:
            if not (sel_p[lane] == NEG).all():
                problems.append(f"idle lane {lane} not all NEG")
            continue
        a, b = sel_s[lane, :valid], sel_p[lane, :valid]
        err = ((a - b).abs() / (a.abs().clamp_min(1e-2))).max().item() if valid else 0.0
        rel_max = max(rel_max, err)
        if err > tol:
            problems.append(f"lane {lane} scores rel err {err:.3g}")
        if (
            valid > 512
        ):  # the selection the top-k would make (k = 512) from the two score rows: ulp-level noise may swap near-ties only
            k = 512
            ia, ib = set(torch.topk(a, k).indices.tolist()), set(torch.topk(b, k).indices.tolist())
            ov = len(ia & ib) / k
            ovl_min = min(ovl_min, ov)
        tail_s, tail_p = sel_s[lane, valid:], sel_p[lane, valid:]
        bad_cols += int((tail_s != NEG).sum()) + int((tail_p != NEG).sum())
    if bad_cols:
        problems.append(f"{bad_cols} masked columns are not NEG")
    if ovl_min < ovl_gate:
        problems.append(f"top-512 overlap {ovl_min:.4f} < {ovl_gate}")
    ok = not problems
    print(
        f"SUMMARY sim=1 case={name} mutant={mutant or '-'} ok={int(ok)} rel_max={rel_max:.4g} top512_overlap_min={ovl_min:.4f} problems={problems[:8]} secs={dt:.0f}",
        flush=True,
    )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--mutant", choices=MUTANTS, default=None)
    ap.add_argument(
        "--users",
        type=int,
        choices=(2, 4),
        default=4,
        help="users per chip (rows_per_user 2): 4 = the B = 8 window (8 lanes), 2 = the B = 4 shape (4 lanes)",
    )
    ap.add_argument(
        "--ksplit",
        action="store_true",
        help="both chains with K-split on (B = 4 default): the index path must not notice",
    )
    ap.add_argument(
        "--ovl", type=float, default=0.98
    )  # top-512 set overlap of the two score rows (lanes with more than 512 blocks)
    ap.add_argument(
        "--tol", type=float, default=2**-6
    )  # per-score relative error vs the stock wide scorer (bf16 sums of 4 heads)
    a = ap.parse_args()
    global U
    U = a.users
    cases = a.cases or [f"ph{p}_{k}" for p in range(4) for k in ("perm", "idle")]
    ws_all, cfg = qd.load_weights(3)
    ws = ws_all.chip_shard(cfg.per_chip(4).qsa, 0)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    oks = []
    try:
        rig_s = Rig(mesh, ws, cfg, paged=False, mutant=None, ksplit=a.ksplit)
        rig_p = Rig(mesh, ws, cfg, paged=True, mutant=a.mutant, ksplit=a.ksplit)
        if a.ksplit:
            assert rig_s.chain.ks is not None and rig_p.chain.ks is not None, "K-split did not engage"
            print(f"K-SPLIT k={rig_p.chain.ks.k} rows={rig_p.chain.ks.rows} kv_cols={rig_p.chain.kv_cols}", flush=True)
        for c in cases:
            oks.append(run_case(mesh, rig_s, rig_p, c, c.endswith("idle"), a.mutant, a.tol, a.ovl))
    finally:
        ttnn.close_mesh_device(mesh)
    ok = all(oks)
    if a.mutant:
        print("RESULT", "MUTANT SURVIVED" if ok else "MUTANT DETECTED", flush=True)
        sys.exit(1 if ok else 0)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
