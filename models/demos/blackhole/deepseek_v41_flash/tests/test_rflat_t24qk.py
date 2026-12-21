# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""rf-lat T24QK one-chip test (1x1 mesh): the paged attention front at T rows, stock fallback vs the fused QKPOST path.

  glue  (what attention._qkv_q runs when _qkpost_ok() is false, i.e. T > 16 in the release): slice + rms_norm (q), slice + rms_norm (kv),
        concat [kv | q | kv | kv], nlp_create_qkv_heads_decode, to_memory_config (DRAM), RoPE in place, to_memory_config (L1 sharded, then
        dropped), then paged_ops.paged_kv_step.
  fused (DSV41_RFL_T24QK=1 lets _qkpost_ok() take T <= 32): qk_norm (one program), then qkh_kv_step (qk_heads + KV step as one program,
        DSV41_QKH_KVFUSE) or qk_heads + paged_kv_step when that is not covered.
The wq_b projection between the norms and the heads is the same op in both arms; a fixed q stands for its output.
Bits: qr, kvn, q_rot rows 0..8 of every user, the index row, the whole pool after the step (torch.equal on integer views; outputs
pre-filled with one pattern). Time: median us per call of a trace of RF_N calls.

Env: RF_T (24,16), RF_KINDS (w,c2,o2), RF_POS (mid,short,inact), RF_N (10), RF_REPS (5), RF_OUT (json dir). The catalog env of the served B
is expected in the process env. Prints RFT24 lines and RFT24_DONE.
"""

import json
import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_kfa_qks_one import (
    KIND,
    MAXP,
    NPAGES,
    NQ,
    RING,
    SRC,
    _Prefill,
    bits,
    positions,
    traced_us,
)

Ts = [int(v) for v in os.environ.get("RF_T", "24,16").split(",") if v]
KINDS = os.environ.get("RF_KINDS", "w,c2,o2").split(",")
POSS = os.environ.get("RF_POS", "mid,short,inact").split(",")
N = int(os.environ.get("RF_N", "10"))
REPS = int(os.environ.get("RF_REPS", "5"))
OUT = os.environ.get("RF_OUT", "/tmp")
Q_LORA, HEAD_DIM, NH, PAD_HEADS = 1280, 512, 9, 32


@torch.no_grad()
def test_rflat_t24qk():
    from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF
    from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
    from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads
    from models.demos.blackhole.deepseek_v41_flash.tt.qk_norm import make_gamma, qk_norm

    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384, trace_region_size=200_000_000)
    res = {"Ts": Ts, "env": {k: v for k, v in os.environ.items() if k.startswith("DSV41_")}, "cases": []}
    try:
        up = lambda t, dt, lay: ttnn.from_torch(
            t, device=md, dtype=dt, layout=lay, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        g = torch.Generator().manual_seed(23)
        q_norm_h = torch.rand(Q_LORA, generator=g) + 0.5
        kv_norm_h = torch.rand(HEAD_DIM, generator=g) + 0.5
        q_norm = up(q_norm_h.reshape(1, 1, 1, Q_LORA), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        kv_norm = up(kv_norm_h.reshape(1, 1, 1, HEAD_DIM), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        gamma = up(
            make_gamma(q_norm_h.to(torch.bfloat16), kv_norm_h.to(torch.bfloat16)).reshape(1, 1, 32, -1),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
        )
        eps = 1e-20
        for T in Ts:
            nq = NQ[T]
            U = T // nq
            ucfg = ttnn.create_sharded_memory_config(
                shape=(PAD_HEADS, HEAD_DIM),
                core_grid=ttnn.num_cores_to_corerangeset(T, ttnn.CoreCoord(8, 8), row_wise=True),
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            base_pool = (torch.randn(1, 1, NPAGES * P.PAGE_ROWS + U * RING, 512, generator=g) * 0.5).to(
                torch.float8_e4m3fn
            )
            # disjoint physical pages per user (user u owns pages 2u, 2u + 1): two users never write one pool row, so the arms' different
            # KV-step core splits cannot order colliding writes differently (a random table shared pages: a test artifact, not a served case)
            pt_h = torch.tensor(
                [[(2 * u + (j % 2)) % NPAGES for j in range(MAXP)] for u in range(U)], dtype=torch.int32
            )
            pt = up(pt_h, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            y = up(
                (torch.randn(1, 1, T, Q_LORA + HEAD_DIM, generator=g) * 3).to(torch.bfloat16),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            )
            q = up(torch.randn(1, 1, T, 4096, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            chh, shh = torch.ones(1, T, 1, 512), torch.zeros(1, T, 1, 512)
            ang = torch.rand(T, 64, generator=g) * 6.28
            chh[0, :, 0, 448:], shh[0, :, 0, 448:] = torch.cos(ang), torch.sin(ang)
            ch = up(chh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            sh = up(shh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            for kind in KINDS:
                ratio, has_lat = KIND[kind]
                if (
                    has_lat
                ):  # the paged decode's owner layers pass the latent; this front test covers the window / reader step
                    lat = up(torch.randn(1, 1, T, 512, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
                else:
                    lat = None
                topk = P.WINDOW + (512 if ratio else 0)
                for which in POSS:
                    pos_h = positions(T, nq, which)
                    pos = up(torch.tensor(pos_h, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                    ids = None
                    if ratio:
                        rows = []
                        rnd = torch.Generator().manual_seed(T * 100 + ratio)
                        for p in pos_h:
                            n_e = (max(p, 0) + 1) // ratio
                            pick = (
                                torch.randperm(max(n_e, 1), generator=rnd)[:512].sort().values.tolist()
                                if n_e > 512
                                else []
                            )
                            rows.append(pick + [0] * (512 - len(pick)))
                        ids = up(
                            torch.tensor(rows, dtype=torch.int32).reshape(T, 1, 1, 512),
                            ttnn.uint32,
                            ttnn.ROW_MAJOR_LAYOUT,
                        )
                    kvs = dict(
                        ring_base=NPAGES * P.PAGE_ROWS,
                        layer_key=5,
                        ratio=ratio,
                        src_off=SRC[ratio],
                        topk_out=topk,
                        ring_rows=RING,
                        nq=nq,
                    )

                    def glue(pool):
                        qr = ttnn.rms_norm(ttnn.slice(y, [0, 0, 0, 0], [1, 1, T, Q_LORA]), weight=q_norm, epsilon=eps)
                        kvn = ttnn.rms_norm(
                            ttnn.slice(y, [0, 0, 0, Q_LORA], [1, 1, T, Q_LORA + HEAD_DIM]), weight=kv_norm, epsilon=eps
                        )
                        cat = ttnn.concat([kvn, q, kvn, kvn], dim=3)
                        qh, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
                            cat, num_heads=NH, num_kv_heads=1, memory_config=ucfg
                        )
                        ttnn.deallocate(v)
                        q_d = ttnn.to_memory_config(qh, ttnn.DRAM_MEMORY_CONFIG)
                        ttnn.deallocate(qh)
                        AF.rope_inplace(q_d, ch, sh, T)
                        kv_l1 = ttnn.to_memory_config(q_d, ucfg)
                        ttnn.deallocate(kv_l1)
                        ttnn.deallocate(k)
                        idx = P.paged_kv_step(pool, q_d, lat, pos, pt, ids, **kvs)
                        return qr, kvn, q_d, idx

                    def fused(pool):
                        qr, kvn = qk_norm(y, gamma, T, eps)
                        d = QKF.Deferred(kvn, q, ch, sh, T)
                        f = QKF.qkh_kv_step(d, pool, lat, pos, pt, ids, **kvs) if QKF.enabled() else None
                        if f is None:
                            qr_ = qk_heads(kvn, q, ch, sh, T)
                            idx = P.paged_kv_step(pool, qr_, lat, pos, pt, ids, **kvs)
                        else:
                            qr_, idx = f
                        return qr, kvn, qr_, idx

                    tag = f"T={T} kind={kind} pos={which}"
                    case = {"T": T, "kind": kind, "pos": which}
                    outs = {}
                    for arm, fn in (("glue", glue), ("fused", fused)):
                        pool = up(base_pool.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                        with _Prefill():
                            qr, kvn, qrot, idx = fn(pool)
                        ttnn.synchronize_device(md)
                        qb = (
                            ttnn.to_torch(qrot, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0))
                            .reshape(T, -1, 512)[:, :NH]
                            .contiguous()
                            .view(torch.int16)
                        )
                        outs[arm] = [bits(md, qr), bits(md, kvn), qb, bits(md, idx), bits(md, pool)]
                        case[f"{arm}_qrot_shape"] = list(qrot.shape)
                    bad = [
                        n
                        for n, a, b in zip(("qr", "kvn", "q_rot", "idx", "pool"), outs["glue"], outs["fused"])
                        if not torch.equal(a, b)
                    ]
                    case["bits"] = "IDENTICAL" if not bad else f"DIFF {bad}"
                    if which == POSS[0]:
                        pool = up(base_pool.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                        case["glue_us"] = traced_us(md, lambda: glue(pool), n=N, reps=REPS)
                        case["fused_us"] = traced_us(md, lambda: fused(pool), n=N, reps=REPS)
                    res["cases"].append(case)
                    print(
                        f"RFT24 {tag} bits={case['bits']} glue_us={case.get('glue_us')} fused_us={case.get('fused_us')} "
                        f"shapes={case['glue_qrot_shape']}/{case['fused_qrot_shape']}",
                        flush=True,
                    )
        print("RFT24_DONE", flush=True)
    finally:
        json.dump(res, open(os.path.join(OUT, "rft24.json"), "w"), indent=1, default=str)
        ttnn.close_mesh_device(md)
