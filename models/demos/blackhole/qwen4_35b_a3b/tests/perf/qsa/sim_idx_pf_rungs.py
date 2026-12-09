# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX prefill wiring rungs ``s_idx_pf_parity`` and ``s_idx_hit_eq`` (ttsim ONLY, ``bin/sim.sh run b-p4 -- ... python sim_idx_pf_rungs.py``; kernels EXECUTE; a dry run refuses without the simulator env).

The REAL ``QsaChipStock`` + ``QsaPrefill`` (layer-3 weights, one simulated chip, pair 0) run the index half of a cold prefill, ``index_state`` -> ``score`` -> ``topk`` of the real step closures, on injected
tensors (random raw index keys ``rk`` per chunk, random roped index queries ``iqr``: the projection / attention are not under test), twice: the static slab chain and the paged-index chain
(``QWEN4_PAGED_IDX``: ``chain.idx`` = the page pool, ``paged_fill_cache`` writes, G1 gather -> staging slab -> ``indexer_score_dsa(cache_batch_idx=None)``, seam top-k) on a SHUFFLED pool
(``SharedPairPool``).  Chunks (every start a multiple of 128): (0, 1024), (1024, 1024) dense, (2048, 100) sparse with a PARTIAL last page (25 blocks, kv_len 544), on the lane ``--user`` (default 1).
The top-k op itself is NOT run: the simulator cannot execute ``topk_large_indices`` (``UnsupportedFunctionality: tensix_sfpconfig: instr_mod1=14``, the first run of this rung died there); the seam top-k is
covered by the mock-device validation and the silicon gates, here the top-512 ids are taken on the host from the two score blocks (bit-equal scores give the same ids by any deterministic rule).

``par`` (s_idx_pf_parity), checked per run (``SUMMARY sim=1 case=<name> ok=<0|1> ...``):
* the raw-key ring of the lane: bit-equal; the lane's index rows: slab row == pool row THROUGH THE PAGE TABLE, bit for bit (all 544 blocks), no page outside the lane's own changed (the scratch page may);
* the score row block ``sc[:, :kv_len]`` of the sparse chunk: bit-equal to the stock static score (so the host top-512 ids are equal too).
``nonowner``: a request owned by pair 1 on the device of pair 0 (the one simulated chip stands for a device of the other pair): the chunk tables are all-scratch, so EVERY real page of the pool stays zero
(only the scratch page may change) and the scores are finite (-inf where masked, no NaN: the owner multiplier would turn a non-owner NaN into NaN).
``hit`` (s_idx_hit_eq): lane A is prefilled cold (all three chunks); its first 16 pages (2048 tokens) are kept by the prefix index, A is released, lane B resumes from the SAME page ids
(``reserve_shared``) and prefills ONLY the suffix chunk (2048, 128) with the same keys / queries: B's index rows (shared pages + its own suffix pages) equal A's bit for bit, the shared pages were never
written (pool bytes equal before / after), B's score block and ids equal A's.
``--mutant`` (a BROKEN host table / call, expected DETECTED): ``write_page_shift`` (the chunk table names the next page), ``stage_lane_swap`` (the gather table is another lane's), ``stage_tail_scratch``
(pages >= 8 of the gather table are the scratch page), ``hit_writes_shared`` (the hit lane's suffix chunk starts one page early, with other keys: it overwrites the last shared page),
``nonowner_real_pages`` (the other pair's device gets the OWNER's chunk table: it writes real pages).
Run: ``bin/sim.sh run b-p4 -t 3000 -- bash -c '<built tree env>; python sim_idx_pf_rungs.py [--cases par hit] [--mutant NAME]'`` (see ``idx_dec_rungs_v1.sh`` of agent C for the env recipe).
``IDX_RUNG_MOCK_FLOW=1``: flow check on the mock device (every value is zero: the verdict is meaningless).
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
MOCK_FLOW = bool(os.environ.get("IDX_RUNG_MOCK_FLOW"))
if not os.environ.get("TT_METAL_SIMULATOR") and not MOCK_FLOW:
    sys.exit("sim_idx_pf_rungs.py: refuses to run without TT_METAL_SIMULATOR (use bin/sim.sh run b-p4 -- ...)")
signal.signal(signal.SIGTERM, signal.SIG_DFL)  # SIM.md D-95: no Python handler under the simulator

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import BlockMapTable, PagedKV  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, SCRATCH  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool  # noqa: E402

CTX, U, RPU = 2304, 4, 2  # 18 pages per lane; 4 users, MTP k=1 lanes (the chain the server builds)
PLAN = [
    (0, 1024),
    (1024, 1024),
    (2048, 100),
]  # every start a page boundary; the last chunk is sparse (p0 + t > 2051) and ends inside a page (nb = 25 < 32)
TILE, BF = ttnn.TILE_LAYOUT, ttnn.bfloat16
MUTANTS = ("write_page_shift", "stage_lane_swap", "stage_tail_scratch", "hit_writes_shared", "nonowner_real_pages")
SHARED_PAGES = 16  # the cached prefix of the hit case: tokens 0 .. 2047


def bits(t):
    return t.contiguous().view(torch.int16)


class Rig:
    def __init__(self, mesh, ws, cos, sin, cfg, paged: bool):
        self.mesh, self.paged = mesh, paged
        self.pk = PagedKV(h=U, pool_users=U, ctx=CTX, shuffle_seeds=(1, 2), pool_cls=SharedPairPool)
        for lane in range(U):
            self.pk.reserve(lane, CTX - 8)
        self.px = pi.PagedIdx(self.pk, layers=1) if paged else None
        self.shape = QsaShape.from_dims(ws.dims, users=U, ctx=CTX, rowmap=self.pk.rowmaps[0] if paged else None)
        self.chain = QsaChipStock(
            mesh, ws, self.shape, 0, wdtype="bf8", sdpa_chunk=32, fused=True, mask_out=False, kv_mode="row",
            rows_per_user=RPU, idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True,
            **(dict(pidx=self.px) if paged else {}),
        )  # fmt: skip
        if paged:
            BlockMapTable(mesh, self.pk, 0, RPU, pi.s1_width(self.shape.block_rows))
            self.pk.attach(self.chain)
            pi.IdxTable(mesh, self.px, 0, RPU, self.shape.block_rows)
            self.px.attach(self.chain)
        self.pre = QsaPrefill(mesh, self.chain, ws, cos, sin, sparse=True, expand="repeat", glue="nlp")
        if paged:
            self.pre.rowmaps, self.pre.rm = self.pk.rowmaps, self.pk.rowmaps[0]
        self.hd = ws.dims.index_head_dim
        self.ih = ws.dims.index_query_heads

    def up(self, x):
        return ttnn.from_torch(x, dtype=BF, layout=TILE, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def chunk(self, user, p0, t, rk, iq, want_sparse=False):
        """index_state of the chunk (+ score when sparse and ``want_sparse``) on the injected tensors; -> (sc rows [sq, kv_len] bf16, host top-512 ids [sq, 512])."""
        pre = self.pre
        steps = dict(pre.steps(None, user, p0, t))
        pr = pre.prepare(p0, t)
        tp = pre._pad_rows(t)
        pre.t["rk"] = self.up(rk[p0 : p0 + tp].reshape(1, 1, tp, self.hd).bfloat16())
        steps["index_state"]()
        sc = ids = None
        if "kvl" in pr and want_sparse:
            sq = pr["sq"]
            pre.t["iqr"] = self.up(iq.reshape(1, self.ih, sq, self.hd).bfloat16())
            steps["score"]()
            kvl = pr["kvl"]
            sc = ttnn.to_torch(pre.t["sc"])[0, 0, :, :kvl].clone()
            ids = (
                torch.topk(sc.float(), 512, dim=-1).indices.sort(dim=-1).values
            )  # the simulator cannot run topk_large_indices
        pre._free(*list(pre.t))
        return sc, ids

    def index_rows(self, user, nb):
        got = ttnn.to_torch(self.chain.idx)
        if self.paged:
            return self.px.read_keys(got, 0, user, nb)
        return got[user, 0, :nb].float()

    def ring(self, user):
        return ttnn.to_torch(self.chain.ring)[0, user].clone()


def streams(seed=3):
    g = torch.Generator().manual_seed(seed)
    total = sum(t for _, t in PLAN)
    rk = torch.randn(total + 64, 128, generator=g)
    iq = torch.randn(4, 128, 128, generator=g)  # [heads, sq, dim] of the sparse chunk (sq = 128)
    return rk, iq


def run_par(rig_s, rig_p, user, mutant):
    rk, iq = streams()
    if mutant == "write_page_shift":
        real = rig_p.px.chunk_tables
        rig_p.px.chunk_tables = lambda o, u, p0, nb, pairs: [
            torch.roll(t, 1, dims=1) if t.shape[1] > 1 else t for t in real(o, u, p0, nb, pairs)
        ]
    if mutant == "stage_lane_swap":
        real_s = rig_p.px.stage_tables
        rig_p.px.stage_tables = lambda o, u, kvl, pairs: real_s(o, (u + 1) % U, kvl, pairs)
    if mutant == "stage_tail_scratch":
        real_t = rig_p.px.stage_tables

        def tail(o, u, kvl, pairs):
            out = real_t(o, u, kvl, pairs)
            for t in out:
                t[..., 8:] = SCRATCH
            return out

        rig_p.px.stage_tables = tail
    t0 = time.time()
    out = {}
    for rig, key in ((rig_s, "s"), (rig_p, "p")):
        for p0, t in PLAN:
            r = rig.chunk(user, p0, t, rk, iq, want_sparse=(p0, t) == PLAN[-1])
            if r[0] is not None:
                out[key] = r
    dt = time.time() - t0
    nb = sum(t for _, t in PLAN) // 4
    problems = []
    if not torch.equal(bits(rig_s.ring(user)), bits(rig_p.ring(user))):
        problems.append("ring")
    a, b = rig_s.index_rows(user, nb), rig_p.index_rows(user, nb)
    if not torch.equal(a, b):
        bad = (a != b).any(dim=1).nonzero().flatten()
        problems.append(f"index rows differ at {len(bad)} blocks (first {bad[:6].tolist()})")
    px, pool = rig_p.px, rig_p.pk.pools[0]
    got = ttnn.to_torch(rig_p.chain.idx)
    own = {int(p) for p in px.lane_pages(0, user)}
    changed = {p for p in range(got.shape[0]) if got[p].abs().sum() > 0}  # the pool starts at zero
    if changed - own - {SCRATCH}:
        problems.append(f"pages outside the lane written: {sorted(changed - own - {SCRATCH})[:6]}")
    sc_s, ids_s = out["s"]
    sc_p, ids_p = out["p"]
    if not torch.equal(bits(sc_s), bits(sc_p)):
        d = (sc_s.float() - sc_p.float()).abs()
        d[torch.isnan(d)] = 0
        problems.append(f"score block differs (max abs {float(d.max()):.3g}, {int((d != 0).sum())} elements)")
    if not torch.equal(ids_s, ids_p):
        problems.append(f"top-k ids differ in {int((ids_s != ids_p).sum())} entries")
    if torch.isnan(sc_p.float()).any():
        problems.append("NaN in the paged score block")
    fin = sc_s.float()[torch.isfinite(sc_s.float())]
    if not MOCK_FLOW and not (
        a.abs().sum() > 0 and fin.numel() > 0 and fin.std() > 0
    ):  # a vacuous (all-zero / constant) parity would pass for any wiring
        problems.append("vacuous: the static index rows / scores carry no signal")
    ok = not problems
    print(
        f"SUMMARY sim=1 case=par mutant={mutant or '-'} user={user} ok={int(ok)} blocks={nb} problems={problems[:6]} secs={dt:.0f}",
        flush=True,
    )
    return ok


def run_nonowner(rig, user, mutant):
    """A request owned by pair 1 on the device of pair 0: nothing real is written, the gather reads the scratch page, the scores stay finite."""
    rk, iq = streams()
    rig.pk.reserve(U + user, CTX - 8)  # the lane of pair 1
    rig.pre.rm = rig.pk.rowmaps[1]
    rig.px.table.pairs = [
        0,
        1,
    ]  # one simulated device = device 0 = pair 0; the owner pair 1 is "on the mesh" (its device is not simulated)
    if mutant == "nonowner_real_pages":
        real = rig.px.chunk_tables
        rig.px.chunk_tables = lambda o, u, p0, nb, pairs: real(o, u, p0, nb, [o] * len(pairs))
    t0 = time.time()
    out = None
    try:
        for p0, t in PLAN:
            r = rig.chunk(user, p0, t, rk, iq, want_sparse=(p0, t) == PLAN[-1])
            if r[0] is not None:
                out = r
    finally:
        rig.px.table.pairs = None
        rig.pre.rm = rig.pk.rowmaps[0]
    got = ttnn.to_torch(rig.chain.idx)
    real_pages = [p for p in range(got.shape[0]) if p != SCRATCH and got[p].abs().sum() > 0]
    problems = []
    if real_pages:
        problems.append(f"{len(real_pages)} real pages written on a non-owner device (first {real_pages[:6]})")
    if torch.isnan(out[0].float()).any():
        problems.append("NaN in the non-owner score block")
    ok = not problems
    print(
        f"SUMMARY sim=1 case=nonowner mutant={mutant or '-'} user={user} ok={int(ok)} scratch_written={int(got[SCRATCH].abs().sum() > 0)} problems={problems[:6]} secs={time.time() - t0:.0f}",
        flush=True,
    )
    return ok


def run_hit(rig, user, mutant):
    """Cold lane ``user`` then a hit lane on the SAME page ids, on the paged rig (SharedPairPool)."""
    rk, iq = streams()
    pool = rig.pk.pools[0]
    t0 = time.time()
    last = PLAN[-1]
    for p0, t in PLAN:
        r = rig.chunk(user, p0, t, rk, iq, want_sparse=(p0, t) == last)
        if r[0] is not None:
            sc_a, ids_a = r
    nb = sum(t for _, t in PLAN) // 4
    rows_a = rig.index_rows(user, nb)
    assert MOCK_FLOW or rows_a.abs().sum() > 0, "vacuous: the cold lane wrote no index rows"
    shared = rig.px.lane_pages(0, user)[:SHARED_PAGES].tolist()
    for p in shared:
        pool.hold(p)  # the prefix index keeps them
    rig.pk.release(user)
    hit = (user + 1) % U
    rig.pk.release(hit)
    rig.pk.reserve_shared(hit, shared, CTX - 8)
    before = ttnn.to_torch(rig.chain.idx).clone()
    start = last[0] - (PAGE if mutant == "hit_writes_shared" else 0)  # resume point (the mutant: one page early)
    problems = []
    if (
        start != last[0]
    ):  # the mutant's chunk covers the last shared page with DIFFERENT keys, so a write to it changes its bytes
        rig.chunk(hit, start, last[0] + last[1] - start, torch.cat([rk[:start], rk[start:] * 1.5]), iq)
    else:
        sc_b, ids_b = rig.chunk(hit, last[0], last[1], rk, iq, want_sparse=True)
    after = ttnn.to_torch(rig.chain.idx)
    for p in shared:
        if not torch.equal(bits(before[p]), bits(after[p])):
            problems.append(f"shared page {p} was written")
            break
    if start == last[0]:
        rows_b = rig.index_rows(hit, nb)
        if not torch.equal(rows_a, rows_b):
            bad = (rows_a != rows_b).any(dim=1).nonzero().flatten()
            problems.append(f"index rows differ at {len(bad)} blocks (first {bad[:6].tolist()})")
        if not torch.equal(bits(sc_a), bits(sc_b)):
            problems.append("score block differs")
        if not torch.equal(ids_a, ids_b):
            problems.append(f"top-k ids differ in {int((ids_a != ids_b).sum())} entries")
    ok = not problems
    print(
        f"SUMMARY sim=1 case=hit mutant={mutant or '-'} user={user} hit_lane={hit} ok={int(ok)} problems={problems[:6]} secs={time.time() - t0:.0f}",
        flush=True,
    )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["par", "hit", "nonowner"], choices=["par", "hit", "nonowner"])
    ap.add_argument("--mutant", choices=MUTANTS, default=None)
    ap.add_argument("--user", type=int, default=1)
    a = ap.parse_args()
    ws_all, cfg = qd.load_weights(3)
    ws = ws_all.chip_shard(cfg.per_chip(4).qsa, 0)
    cos, sin = qd.rope_table_cfg(ws.dims, CTX + 8)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    oks = []
    try:
        if "par" in a.cases and a.mutant in (None, "write_page_shift", "stage_lane_swap", "stage_tail_scratch"):
            rig_s = Rig(mesh, ws, cos, sin, cfg, paged=False)
            rig_p = Rig(mesh, ws, cos, sin, cfg, paged=True)
            oks.append(run_par(rig_s, rig_p, a.user, a.mutant))
        if "hit" in a.cases and a.mutant in (None, "hit_writes_shared"):
            oks.append(run_hit(Rig(mesh, ws, cos, sin, cfg, paged=True), a.user, a.mutant))
        if "nonowner" in a.cases and a.mutant in (None, "nonowner_real_pages"):
            oks.append(run_nonowner(Rig(mesh, ws, cos, sin, cfg, paged=True), a.user, a.mutant))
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
