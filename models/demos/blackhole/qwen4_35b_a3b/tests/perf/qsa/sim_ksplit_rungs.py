# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-QSA K-split kernel rungs R1-R4 (functional, single chip): each new ``*_ks`` kernel ALONE against its host reference / its plain control, on a chip
OR on the ttsim simulator (``bin/sim.sh run b2-qsa -- python sim_ksplit_rungs.py``: kernels EXECUTE; on the sim a hang is a timeout, UB errors are findings).
One ``SUMMARY`` line per case (sim=1 when TT_METAL_SIMULATOR is set).

  R1 selection_row_ks      vs ``ksplit.selection_split_ref`` (exact, uint32)
  R2 index_tail4 key-less  U = 2 / 3 users (heads 4) vs the 4-user program on the same lanes (query rows, ring, compressed cache: bit-equal)
  R3 kv_row_writer_ks + main_tail_writer_*_live_ks  vs the plain (K = 1) programs on the same inputs (pool row 544 = [V | 1 | K] with strip == plain row,
     the sparse query rows [0 | q] replicated on the lane's k rows, bit-equal; ones columns == 1)
  R4 post_attention_ks     vs ``ksplit.merge_matmul_ref`` x sigmoid(gate) (PCC / max error, exact zeros off the lane rows, finite)
"""

import argparse
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4  # noqa: E402

U32, BF, RM, TILE = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
Y_WIDTH = 5248  # proj output: index_q 512 | index_k 128 | qg 4096 | k 256 | v 256
O_QG, O_K, O_V = 640 // 32, (640 + 4096) // 32, (640 + 4096 + 256) // 32
SIM = int(bool(os.environ.get("TT_METAL_SIMULATOR")))
CTX = 8320


def summary(rung, ok, **kw):
    print(
        "SUMMARY "
        + " ".join([f"sim={SIM}", f"rung={rung}", f"ok={int(bool(ok))}"] + [f"{k}={v}" for k, v in kw.items()]),
        flush=True,
    )
    return bool(ok)


SAVE = (
    COMPARE
) = None  # --save-dir (sim run: outputs of every case) / --compare-dir (silicon run: bit-compare with the saved sim outputs, D-83)


def store(name, **tensors):
    """Save the kernel outputs of a case (sim) or bit-compare them with the saved ones (chip). A mismatch is a finding (sim vs silicon)."""
    tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    if SAVE:
        torch.save(tensors, Path(SAVE) / f"{name}.pt")
    if COMPARE:
        ref = torch.load(Path(COMPARE) / f"{name}.pt")
        bad = {k: int((ref[k].view(torch.int16 if ref[k].dtype == torch.bfloat16 else ref[k].dtype) != v.view(torch.int16 if v.dtype == torch.bfloat16 else v.dtype)).sum())
               for k, v in tensors.items()}  # fmt: skip
        return summary("SIMCMP", not any(bad.values()), case=name, mismatching_elements=bad)
    return True


def up(mesh, t, dt, lay):
    return ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def u32t(t):
    return t.to(torch.int64).to(torch.uint32)


def down(t):
    return ttnn.to_torch(t)


def u32(t):
    return down(t).to(torch.int64) & 0xFFFFFFFF


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    if a.std() == 0 or b.std() == 0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


# ------------------------------------------------------------------------------------------------------------------------------------ R1
def r1(mesh, lanes, k, row0):
    g = torch.Generator().manual_seed(1)
    ks = ksp.KSplit(k, lanes)
    user_of = list(range(lanes))
    ids = torch.randint(0, 4096, (32, ksp.TOPK), generator=g)
    keep = torch.randint(0, 2**32, (32, ksp.BODY + ksp.TAIL), generator=g)
    fill = torch.randint(0, 2**32, (32, ksp.BODY + ksp.TAIL), generator=g)
    keep[:, ::3] = ksp.SENT  # a realistic mix: pass-through columns, masked columns, random bits
    fill[:, ::3] = 0
    want = ksp.selection_split_ref(ids, row0, CTX, user_of, keep, fill, ks) & 0xFFFFFFFF
    kv, fv = ksp.split_tables(keep, fill, row0, ks, CTX)
    offs = ksp.split_offsets(CTX, user_of, ks)
    t = lambda x, r, c: up(mesh, u32t(x).reshape(1, 1, r, c), U32, RM)  # noqa: E731
    out = qsa_q4.selection_row_ks(
        t(ids, 32, ksp.TOPK),
        t(offs, ks.rows, ks.body_cols),
        t(kv, ks.rows, ks.cols),
        t(fv, ks.rows, ks.cols),
        row0=row0,
        ks=ks,
    )
    got = u32(out).reshape(ks.rows, ks.cols)
    bad = int((got != want).sum())
    store(f"R1_l{lanes}_k{k}_r{row0}", out=got)
    return summary(
        "R1",
        bad == 0,
        kernel="selection_row_ks",
        lanes=lanes,
        k=k,
        row0=row0,
        rows=ks.rows,
        width=ks.cols,
        mismatches=bad,
    )


# ------------------------------------------------------------------------------------------------------------------------------------ R2
def r2(mesh, users, query, pos):
    g = torch.Generator().manual_seed(2)
    heads = 4
    y = torch.randn(1, 1, 32, Y_WIDTH, generator=g).bfloat16()
    gam = (torch.rand(1, 1, 1, 128, generator=g) + 0.5).bfloat16()
    cs = [torch.randn(1, 1, 32, 64, generator=g).bfloat16() for _ in range(4)]
    ring0 = torch.randn(1, 4, 32, 128, generator=g).bfloat16()
    cache0 = torch.randn(4, 1, 64, 128, generator=g).bfloat16()

    def run(n):
        p = SimpleNamespace(
            kv_block_start=up(mesh, u32t(torch.full((1, 1, 1, 32), pos)), U32, RM),
            kv_row_hit=up(mesh, torch.zeros(1, 32, 32, 1).bfloat16(), BF, TILE),
        )
        ring, cache = up(mesh, ring0[:, :n].contiguous(), BF, TILE), up(mesh, cache0[:n].contiguous(), BF, TILE)
        out = qsa_q4.index_tail4(
            up(mesh, y, BF, TILE), p, up(mesh, gam, BF, TILE), up(mesh, gam, BF, TILE), *[up(mesh, c, BF, TILE) for c in cs], ring, cache,
            lanes=range(n), heads=heads, index_q_first=0, index_k_first=16, query=query,
        )  # fmt: skip
        return down(out).float(), down(ring).float(), down(cache).float()

    ctl = run(4)  # the 4-user program: every pair has a key
    got = run(users)  # users < heads: key-less query-only pairs
    nq = heads if query else 1
    q_eq = torch.equal(got[0][:, :nq, :users], ctl[0][:, :nq, :users])
    ring_eq = torch.equal(got[1][:, :users], ctl[1][:, :users])
    cache_eq = torch.equal(got[2][:users], ctl[2][:users])
    fin = bool(torch.isfinite(got[0]).all())
    store(f"R2_u{users}_q{int(query)}_p{pos}", query=got[0], ring=got[1], cache=got[2])
    return summary("R2", q_eq and ring_eq and cache_eq and fin, kernel="index_tail4_keyless", users=users, query=int(query), pos=pos,
                   query_bit_equal=int(q_eq), ring_bit_equal=int(ring_eq), cache_bit_equal=int(cache_eq))  # fmt: skip


# ------------------------------------------------------------------------------------------------------------------------------------ R3
def r3(mesh, lanes, k):
    g = torch.Generator().manual_seed(3)
    ks = ksp.KSplit(k, lanes)
    y = up(mesh, torch.randn(1, 1, 32, Y_WIDTH, generator=g).bfloat16(), BF, TILE)
    gq = up(mesh, (torch.rand(1, 1, 1, 256, generator=g) + 0.5).bfloat16(), BF, TILE)
    gk = up(mesh, (torch.rand(1, 1, 1, 256, generator=g) + 0.5).bfloat16(), BF, TILE)
    ang = torch.rand(32, 32, generator=g) * 6.2
    cos, sin = up(mesh, torch.cat([ang.cos()] * 2, -1).reshape(1, 1, 32, 64).bfloat16(), BF, TILE), up(
        mesh, torch.cat([ang.sin()] * 2, -1).reshape(1, 1, 32, 64).bfloat16(), BF, TILE
    )
    rows_t = torch.arange(32) * 512 + 37  # pool row of lane l (plain and K-split use the same row index)
    rows = up(mesh, u32t(rows_t).reshape(1, 1, 1, 32), U32, RM)
    n = 32 * 512 + 64

    def plain():
        pool = up(mesh, torch.zeros(1, 1, n, 512).bfloat16(), BF, RM)
        sq = up(mesh, torch.zeros(1, 32, 32, 512).bfloat16(), BF, RM)
        stage = qsa_q4.kv_row_stage(y, rows, pool, lanes=range(lanes), v_first=O_V)
        qsa_q4.main_tail_live(
            y, y, y, gq, gk, cos, sin, sq, live=(0, lanes), kv_stage=stage, qg_first=O_QG, k_first=O_K, v_first=O_V
        )
        return down(pool).float().reshape(n, 512), down(sq).float().reshape(32, 32, 512)

    def split():
        pool = up(mesh, torch.zeros(1, 1, n, ksp.KV_WIDTH).bfloat16(), BF, RM)
        sq = up(mesh, torch.zeros(1, 32, ks.rows, ksp.KV_WIDTH).bfloat16(), BF, RM)
        stage = qsa_q4.kv_row_stage(y, rows, pool, lanes=range(lanes), v_first=O_V, ks=True)
        qsa_q4.main_tail_live(
            y,
            y,
            y,
            gq,
            gk,
            cos,
            sin,
            sq,
            live=(0, lanes),
            kv_stage=stage,
            qg_first=O_QG,
            k_first=O_K,
            v_first=O_V,
            ks=ks,
        )
        return down(pool).float().reshape(n, ksp.KV_WIDTH), down(sq).float().reshape(32, ks.rows, ksp.KV_WIDTH)

    pp, pq = plain()
    sp, sq = split()
    live = rows_t[:lanes]
    pool_eq = torch.equal(ksp.strip_ones(sp)[live], pp[live])
    ones_ok = bool((sp[live, ksp.HD : ksp.K_COL] == 1.0).all())
    rest_zero = bool((sp.abs().sum(1)[torch.tensor([i for i in range(n) if i not in set(live.tolist())])] == 0).all())
    q_eq, zero_ok = True, True
    for lane in range(lanes):
        want = pq[:8, lane, 256:]  # [8 heads, 256]
        got = sq[:8, lane * k : (lane + 1) * k, ksp.K_COL :]  # [8, k, 256]
        q_eq &= bool(torch.equal(got, want[:, None, :].expand_as(got)))
    zero_ok &= bool((sq[:, :, : ksp.K_COL] == 0).all()) and bool((sq[8:] == 0).all())
    store(f"R3_l{lanes}_k{k}", pool=sp[live], sq=sq)
    return summary("R3", pool_eq and ones_ok and rest_zero and q_eq and zero_ok, kernel="kv_row_writer_ks+main_tail_live_ks", lanes=lanes, k=k, rows=ks.rows,
                   pool_row_eq_plain=int(pool_eq), ones_cols=int(ones_ok), other_rows_untouched=int(rest_zero), q_rows_eq_plain=int(q_eq), zeros_ok=int(zero_ok))  # fmt: skip


# ------------------------------------------------------------------------------------------------------------------------------------ R4
def r4(mesh, lanes, k, row0):
    g = torch.Generator().manual_seed(4)
    ks = ksp.KSplit(k, lanes)
    n = torch.randn(1, 32, ks.rows, ksp.HD, generator=g) * 1e-3  # numerators carry exp(-X)-scale magnitudes
    d = torch.rand(1, 32, ks.rows, 1, generator=g) * 0.05 + 1e-6  # denominators: positive, all 32 columns equal
    att = torch.cat([n, d.expand(1, 32, ks.rows, ksp.ONES)], -1).bfloat16()
    qg = torch.randn(1, 1, 32, Y_WIDTH, generator=g).bfloat16()
    tiles = [*ksp.group_matrices(row0, ks), ksp.dead_tile(row0, ks)]
    consts = torch.cat(tiles, 0).reshape(1, 1, -1, 32).bfloat16()
    out = qsa_q4.post_attention_ks(
        up(mesh, att, BF, RM), up(mesh, qg, BF, TILE), up(mesh, consts, BF, TILE), ks=ks, qg_first=O_QG
    )
    got = down(out).float().reshape(32, 2048)
    want = torch.zeros(32, 2048)
    for h in range(8):
        gate = qg[0, 0, :, (O_QG + 16 * h + 8) * 32 : (O_QG + 16 * h + 16) * 32].float()
        merged = ksp.merge_matmul_ref(att[0, h].float(), row0, ks)  # [32, 256], rows row0 + lane
        want[:, h * 256 : (h + 1) * 256] = merged * torch.sigmoid(gate)
    lane_rows = torch.arange(row0, row0 + lanes)
    off = torch.tensor([r for r in range(32) if r not in set(lane_rows.tolist())])
    p = pcc(got[lane_rows], want[lane_rows])
    err = float((got[lane_rows] - want[lane_rows]).abs().max() / want[lane_rows].abs().max())
    zeros = bool((got[off] == 0).all())
    fin = bool(torch.isfinite(got).all())
    store(f"R4_l{lanes}_k{k}_r{row0}", out=got)
    return summary("R4", p > 0.9999 and zeros and fin, kernel="post_attention_ks", lanes=lanes, k=k, row0=row0, rows=ks.rows, pcc=round(p, 6),
                   max_rel_err=round(err, 5), off_lane_rows_zero=int(zeros), finite=int(fin))  # fmt: skip


# ------------------------------------------------------------------------------------------------------------------------------------
# Deliberately broken kernels (D-92 item 2): one mutation of a *_ks kernel, run through R4, to show which class of CB / dataflow bug the sim DETECTS.  The mutated copy
# is written next to the original (the relative includes resolve), used through ``qsa_q4.POST_KS_*`` and removed afterwards; the committed kernels are never touched.
#   dropped_push   compute: the per-tile ``cb_sum.push_back(1)`` is dropped            -> the denominator step waits for credits that never come   (expect: HANG = sim timeout)
#   wrong_pages    compute: ``cb_att.wait_front(RT * (T + 1))`` waits one page more    -> waits for a page the reader never pushes                  (expect: HANG)
#   reader_short   reader: ``cb_row.push_back(T + 1)`` pushes one page less            -> the compute tilize waits for a page that is not there      (expect: HANG)
#   dropped_pop    compute: the final ``cb_att.pop_front`` is dropped                  -> a leaked credit at the END of a single-shot kernel: nothing waits for it (expect: NOT detected; honest negative)
#   wrong_tile     compute: the denominator is read from tile T - 1 instead of T       -> wrong numbers                                              (expect: R4 PCC fails)
#   none           control: the same copy, unmutated                                   -> R4 passes (proves the path override itself works)
BROKEN = {
    "none": ("compute", None, None),
    "dropped_push": ("compute", "        CircularBuffer(cb_sum).push_back(1);\n", ""),
    "wrong_pages": ("compute", "CircularBuffer(cb_att).wait_front(RT * (T + 1));", "CircularBuffer(cb_att).wait_front(RT * (T + 1) + 1);"),
    "reader_short": ("reader", "CircularBuffer(cb_row).push_back(T + 1);", "CircularBuffer(cb_row).push_back(T);"),
    "dropped_pop": ("compute", "CircularBuffer(cb_att).pop_front(RT * (T + 1));", ""),
    "wrong_tile": ("compute", "copy_tile(cb_sum, T, 0);", "copy_tile(cb_sum, T - 1, 0);"),
}  # fmt: skip


def with_broken(name, run):
    """Run ``run()`` with the ``name`` mutation of post_attention_ks active (the mutated kernel file is removed afterwards)."""
    which, old, new = BROKEN[name]
    src_attr = "POST_KS_COMPUTE" if which == "compute" else "POST_KS_READER"
    src = REPO / getattr(qsa_q4, src_attr)
    text = src.read_text()
    if old is not None:
        assert (
            text.count(old) >= 1
        ), f"mutation anchor of {name} not found in {src.name}: the kernel changed, update BROKEN"
        text = text.replace(old, new, 1)
    tmp = src.with_name(f"_sim_broken_{src.name}")
    tmp.write_text(text)
    saved = getattr(qsa_q4, src_attr)
    setattr(qsa_q4, src_attr, str(tmp.relative_to(REPO)))
    print(f"BROKEN variant={name} kernel={src.name} mutation={old!r} -> {new!r}", flush=True)
    try:
        return run()
    finally:
        setattr(qsa_q4, src_attr, saved)
        tmp.unlink()


CASES = {
    "R1": [
        (r1, dict(lanes=l, k=k, row0=r))
        for l, k, r in [(4, 8, 0), (2, 16, 0), (8, 8, 0), (4, 2, 0), (4, 8, 4), (1, 32, 0)]
    ],
    "R2": [
        (r2, dict(users=u, query=q, pos=p))
        for u, q, p in [(2, True, 103), (2, True, 100), (2, True, 101), (3, True, 103)]
    ],
    "R3": [(r3, dict(lanes=l, k=k)) for l, k in [(4, 8), (2, 16), (8, 8)]],
    "R4": [(r4, dict(lanes=l, k=k, row0=r)) for l, k, r in [(4, 8, 0), (2, 16, 0), (8, 8, 0), (4, 2, 0), (4, 8, 16)]],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="R1,R2,R3,R4")
    ap.add_argument("--only", type=int, default=None, help="run only case i of each rung")
    ap.add_argument(
        "--broken",
        default=None,
        choices=sorted(BROKEN),
        help="D-92: run R4 case 0 (lanes 4, K 8) with one deliberately broken post_attention_ks kernel variant",
    )
    ap.add_argument("--save-dir", default=None, help="sim run: save every case's kernel outputs (.pt)")
    ap.add_argument(
        "--compare-dir",
        default=None,
        help="silicon run: bit-compare every case with the saved sim outputs (SIMCMP lines)",
    )
    a = ap.parse_args()
    global SAVE, COMPARE
    SAVE, COMPARE = a.save_dir, a.compare_dir
    if SAVE:
        Path(SAVE).mkdir(parents=True, exist_ok=True)
    if (
        a.broken
    ):  # a hung kernel leaves the host thread inside a native wait: the Python SIGTERM handler would never run and the sim.sh timeout could not stop it
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    ok = True
    try:
        if a.broken:
            fn, kw = CASES["R4"][0]
            try:
                ok = with_broken(a.broken, lambda: fn(mesh, **kw))
            except Exception as e:  # noqa: BLE001
                ok = False
                summary("R4", False, broken=a.broken, error=repr(e)[:400])
            summary("BROKEN", True, variant=a.broken, r4_passed=int(bool(ok)))
            return 0
        for rung in a.rungs.split(","):
            for i, (fn, kw) in enumerate(CASES[rung]):
                if a.only is not None and i != a.only:
                    continue
                try:
                    ok &= fn(mesh, **kw)
                except Exception as e:  # noqa: BLE001 (a sim UB error is a finding: print it verbatim)
                    ok = False
                    summary(rung, False, case=kw, error=repr(e)[:400])
    finally:
        ttnn.close_mesh_device(mesh)
    print(f"SUMMARY sim={SIM} done ok={int(ok)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
