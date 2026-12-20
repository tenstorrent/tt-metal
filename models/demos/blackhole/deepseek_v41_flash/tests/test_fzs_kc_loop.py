# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""fz_sdpa stress loop (rpfhang pattern, whole mesh): the new hand-overs of DSV41_FZ_SDPA_KC (index layer -> DRAM page -> reader layer)
and DSV41_FZ_SDPA_KCH (helper core: DRAM gather -> L1 write into core 0 -> semaphore) replayed millions of times on every chip.

One trace holds FZL_N groups; group i uses id set i % 2 and position set i % 2 (two different index patterns alternate, so a stale K_RM
slab or a stale page from the previous group gives a WRONG output, not the same one). A group is [index layer (role w), FZL_NR reader
layers (role r, helpers), one window layer (role n, helpers)], through the QKS path where it fits, else the two stock programs. The trace
is replayed FZL_REPS times (non-blocking), every FZL_SYNC replays synchronised and the SDPA outputs of every call of the trace compared
(torch.equal on byte views, every chip) with the outputs of the same calls run eagerly with both flags OFF before the capture.
(The reference is the second flags-off pass: the first pass starts from the initial pool, every later pass from the state a whole pass
leaves.) A hang shows as the dispatch timeout (TT_METAL_OPERATION_TIMEOUT_SECONDS).

Env: FZL_OUT (json dir), FZL_T (8), FZL_N (4), FZL_NR (3), FZL_REPS (20000), FZL_SYNC (25), FZL_MESH (8,4), FZL_WL1 (1344544),
FZL_POS0 (100000), FZL_RATIO (2). Prints FZL lines and FZL_DONE programs=<per chip> mismatches=<n>.
"""

import json
import os
import time

import torch

import ttnn

OUT = os.environ.get("FZL_OUT", "/tmp")
T = int(os.environ.get("FZL_T", "8"))
NG = int(os.environ.get("FZL_N", "4"))
NR = int(os.environ.get("FZL_NR", "3"))
REPS = int(os.environ.get("FZL_REPS", "20000"))
SYNC = int(os.environ.get("FZL_SYNC", "25"))
MESH = tuple(int(v) for v in os.environ.get("FZL_MESH", "8,4").split(","))
WL1 = int(os.environ.get("FZL_WL1", "1344544"))
POS0 = int(os.environ.get("FZL_POS0", "100000"))
RATIO = int(os.environ.get("FZL_RATIO", "2"))
USE_KC = (
    os.environ.get("FZL_KC", "1") == "1"
)  # (debug arms: the cache, the helpers, or neither = a flags-off determinism check)
USE_KCH = os.environ.get("FZL_KCH", "1") == "1"
NQ = {4: 4, 6: 6, 8: 4, 12: 6, 16: 4, 24: 6}
SRC = {0: 0, 2: 128, 1: 192}
NPAGES, RING = 64, 160


def _log(m):
    print(m, flush=True)


@torch.no_grad()
def test_fzs_kc_loop():
    os.environ["DSV41_FZ_SDPA_KC_ALLOC"] = "1"
    from models.demos.blackhole.deepseek_v41_flash.tt import fz_sdpa_kc as FKC
    from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_qks as KQS
    from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
    from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads

    kw = dict(l1_small_size=16384, trace_region_size=400_000_000)
    if WL1:
        kw["worker_l1_size"] = WL1
    md = ttnn.open_mesh_device(ttnn.MeshShape(*MESH), **kw)
    res = {
        "T": T,
        "N": NG,
        "NR": NR,
        "REPS": REPS,
        "mesh": MESH,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("DSV41_", "FZL_"))},
    }
    nbad = 0
    try:
        grid = md.compute_with_storage_grid_size()
        rep = ttnn.ReplicateTensorToMesh(md)
        up = lambda t, dt, lay: ttnn.from_torch(
            t, device=md, dtype=dt, layout=lay, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )
        ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        split = int(os.environ.get("DSV41_SPARSE_SPLIT", "5"))
        g = torch.Generator().manual_seed(29)
        sink = up(torch.randn(1, 1, 1, 32, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        scale = 512**-0.5
        nq = NQ[T]
        U = T // nq
        maxp = -(-(POS0 + 4096) // P.PAGE_TOKENS)
        n_rings = 2 + NR
        pool = up(
            (torch.randn(1, 1, NPAGES * P.PAGE_ROWS + n_rings * U * RING, 512, generator=g) * 0.5)
            .to(torch.float8_e4m3fn)
            .float(),
            ttnn.fp8_e4m3,
            ttnn.ROW_MAJOR_LAYOUT,
        )
        buf = FKC.alloc(md)
        pt = up(torch.randint(0, NPAGES, (U, maxp), generator=g, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        mk = lambda shp: up(torch.randn(*shp, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        kvn, q, lat = mk((1, 1, T, 512)), mk((1, 1, T, 4096)), mk((1, 1, T, 512))
        chh, shh = torch.ones(1, T, 1, 512), torch.zeros(1, T, 1, 512)
        ang = torch.rand(T, 64, generator=g) * 6.28
        chh[0, :, 0, 448:], shh[0, :, 0, 448:] = torch.cos(ang), torch.sin(ang)
        ch = up(chh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        sh = up(shh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        sets = []
        for v in range(2):
            pos_h = [POS0 + 37 * u + j + 977 * v for u in range(U) for j in range(nq)]
            if v == 1:
                pos_h = [-1 if (i % nq) == nq - 1 else p for i, p in enumerate(pos_h)]  # (one inactive row per user)
            rows = []
            rnd = torch.Generator().manual_seed(1000 + v)
            for p in pos_h:
                n_e = (max(p, 0) + 1) // RATIO
                pick = torch.randperm(max(n_e, 1), generator=rnd)[:512].sort().values.tolist() if n_e > 512 else []
                rows.append(pick + [0] * (512 - len(pick)))
            pos = up(torch.tensor(pos_h, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            ids = up(torch.tensor(rows, dtype=torch.int32).reshape(T, 1, 1, 512), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            sets.append((pos, ids))

        def kvs(ring, ratio, topk):
            return dict(
                ring_base=NPAGES * P.PAGE_ROWS + ring * U * RING,
                layer_key=5 + ring,
                ratio=ratio,
                src_off=SRC[ratio],
                topk_out=topk,
                ring_rows=RING,
                nq=nq,
            )

        def call(role, ring, ratio, latx, pos, ids, on):
            topk = P.WINDOW + (512 if ratio else 0)
            kc = None
            if on and USE_KC and role in ("w", "r"):
                kc = dict(role=role, buf=buf, helpers=USE_KCH and role == "r")
            elif on and USE_KCH and role in ("r", "n"):
                kc = dict(role="n", buf=None, helpers=True)
            d = QKF.Deferred(kvn, q, ch, sh, T)
            if (
                KQS.kind_ok(T, latx is not None)
                and KQS.choose_layout(int(grid.x), int(grid.y), T, T, split, topk)[0] is not None
            ):
                r = KQS.attend(
                    d,
                    pool,
                    latx,
                    pos,
                    pt,
                    ids if ratio else None,
                    kvs(ring, ratio, topk),
                    scale=scale,
                    split=split,
                    ckc=ckc,
                    sink=sink,
                    post=None,
                    kc=kc,
                )
                if r is not None:
                    return r[2]
            f = (
                QKF.qkh_kv_step(d, pool, latx, pos, pt, ids if ratio else None, **kvs(ring, ratio, topk))
                if QKF.enabled()
                else None
            )
            if f is None:
                qr = qk_heads(kvn, q, ch, sh, T)
                idx = P.paged_kv_step(pool, qr, latx, pos, pt, ids if ratio else None, **kvs(ring, ratio, topk))
            else:
                qr, idx = f
            q32 = ttnn.reshape(qr, (1, T, 32, 512), (1, T, 32, 512))
            return S2.sparse_sdpa_v2(q32, pool, idx, 512, scale, 128, split, ckc, sink, W=4, kc=kc)

        seq = []
        for i in range(NG):
            pos, ids = sets[i % 2]
            seq.append(("w", 0, RATIO, lat, pos, ids))
            seq += [("r", 1 + j, RATIO, None, pos, ids) for j in range(NR)]
            seq.append(("n", 1 + NR, 0, None, pos, ids))

        def bits(t):
            # the SDPA output [1, 32, T, 512]: only head rows 0..8 are written (out_rows 9), the rest is whatever the allocation held
            return [ttnn.to_torch(x)[:, :9].contiguous().view(torch.uint8).clone() for x in ttnn.get_device_tensors(t)]

        # the sequence writes ring / latent rows that its later calls overwrite (two position sets on the same rings), so a call sees the
        # state the whole previous pass left: one warm pass first, the reference is the second (every pass after the first starts from the
        # same state)
        for role, ring, ratio, latx, pos, ids in seq:
            call(role, ring, ratio, latx, pos, ids, False)
        ttnn.synchronize_device(md)
        ref = []
        for role, ring, ratio, latx, pos, ids in seq:
            ref.append(bits(call(role, ring, ratio, latx, pos, ids, False)))
        ttnn.synchronize_device(md)
        # (a second pass, flags ON, eager: the first check of the same calls)
        outs = [call(role, ring, ratio, latx, pos, ids, True) for role, ring, ratio, latx, pos, ids in seq]
        ttnn.synchronize_device(md)
        eager_bad = sum(not all(torch.equal(a, b) for a, b in zip(r, bits(o))) for r, o in zip(ref, outs))
        _log(f"FZL eager on vs off: calls {len(seq)} mismatching {eager_bad}")
        nbad += eager_bad
        tid = ttnn.begin_trace_capture(md, cq_id=0)
        outs = [call(role, ring, ratio, latx, pos, ids, True) for role, ring, ratio, latx, pos, ids in seq]
        ttnn.end_trace_capture(md, tid, cq_id=0)
        ttnn.synchronize_device(md)
        t0 = time.time()
        done = checks = 0
        while done < REPS:
            for _ in range(min(SYNC, REPS - done)):
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                done += 1
            ttnn.synchronize_device(md)
            checks += 1
            bad = [
                i for i, (r, o) in enumerate(zip(ref, outs)) if not all(torch.equal(a, b) for a, b in zip(r, bits(o)))
            ]
            if bad:
                nbad += len(bad)
                _log(f"FZL MISMATCH replay {done}: calls {bad}")
            if checks % 200 == 0:
                _log(f"FZL progress replays {done} in {time.time() - t0:.0f} s, mismatching calls so far {nbad}")
        ttnn.release_trace(md, tid)
        n_prog = sum(1 if KQS.kind_ok(T, r[3] is not None) else 2 for r in seq)  # (QKS: one program per call)
        res.update(replays=done, programs_per_chip=done * n_prog, seconds=time.time() - t0, mismatches=nbad)
        _log(
            f"FZL_DONE replays={done} programs_per_chip~{done * n_prog} chips={MESH[0] * MESH[1]} mismatches={nbad} s={time.time() - t0:.0f}"
        )
    finally:
        json.dump(res, open(os.path.join(OUT, "fzs_kc_loop.json"), "w"), indent=1, default=str)
        ttnn.close_mesh_device(md)
    assert nbad == 0
