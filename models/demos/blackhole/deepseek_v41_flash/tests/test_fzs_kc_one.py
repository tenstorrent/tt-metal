# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""fz_sdpa one-chip test (1x1 mesh) of DSV41_FZ_SDPA_KC (tt/fz_sdpa_kc.py): an index-source layer (role w) followed by layers that take
its top-k ids (role r), with and without the key-tile cache, through both decode attention paths:
  stock  qkh_kvstep.qkh_kv_step (or qk_heads + paged_kv_step) then sdpa2.sparse_sdpa_v2 (two programs);
  qks    kf_attn_qks.attend (one program, DSV41_KF_ATTN_QKS) where its layout fits.
Layer pairs: o2 -> c2 (ratio 2: the owner writes latents, the reader does not), o1 -> c1 (ratio 1). Each reader runs on its own ring
(layer_key), as the model's layers do. Position sets: mid (8k positions, 640 keys per row, 5 chunks), short (no top-k selection), inact.
Bits: q_rot, index rows, the pool and the SDPA output of every call, flag off vs on, torch.equal on byte views.
Hit proof: after the writer, the cached tiles of every page are overwritten with a pattern (the stored entries kept): the reader's output
must then DIFFER from the stock one in every row with a chunk >= 1 (it took the tiles), and a reader whose entries differ (another id
set) must stay equal (it gathered).
Time: one trace of [writer, reader x KFZ_NR] per arm, median us per call (KFZ_N repeats of the group, KFZ_REPS replays).

Env: KFA_OUT (json dir), KFA_T (4,6,8,12,16,24), KFZ_PATHS (stock,qks), KFZ_PAIRS (o2c2,o1c1), KFZ_POS (mid,short,inact), KFZ_NR (5),
KFZ_N (4), KFZ_REPS (7). The catalog env of the served B is expected in the process env. Prints FZS_KC lines and FZS_KC_DONE.
"""

import json
import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_kfa_qks_one import _Prefill, bits, traced_us

OUT = os.environ.get("KFA_OUT", "/tmp")
Ts = [int(v) for v in os.environ.get("KFA_T", "4,6,8,12,16,24").split(",") if v]
PATHS = os.environ.get("KFZ_PATHS", "stock,qks").split(",")
PAIRS = os.environ.get("KFZ_PAIRS", "o2c2,o1c1").split(",")
POSS = os.environ.get("KFZ_POS", "mid,short,inact").split(",")
NR = int(os.environ.get("KFZ_NR", "5"))
KCH = os.environ.get("KFZ_KCH", "0") == "1"  # readers with the chunk-0 helpers, plus a window layer (role n)
N = int(os.environ.get("KFZ_N", "4"))
REPS = int(os.environ.get("KFZ_REPS", "7"))
NQ = {4: 4, 6: 6, 8: 4, 12: 6, 16: 4, 24: 6}
SRC = {2: 128, 1: 192}
NPAGES = int(
    os.environ.get("KFZ_NPAGES", "8")
)  # pool pages the page table points into (8: a small pool; long context: more)
RING, MAXP = 160, -(-1048832 // 128)
POS0 = int(os.environ.get("KFZ_POS0", "8000"))  # position of the first 'mid' row


def positions(T, nq, which):
    U = T // nq
    if which == "short":  # windows shorter than 128, few compressed entries (no indexer selection)
        return [3 + 5 * u + j for u in range(U) for j in range(nq)]
    p = [POS0 + 37 * u + j for u in range(U) for j in range(nq)]
    if which == "inact":  # the last row of every user inactive (pos -1)
        p = [-1 if (i % nq) == nq - 1 else v for i, v in enumerate(p)]
    return p


def _log(m):
    print(m, flush=True)


IDS = os.environ.get(
    "KFZ_IDS", "rand"
)  # rand | tie8: every 8th entry (what an all-tie selection over zero index keys returns)


def _ids(md, pos_h, ratio, seed):
    rows = []
    rnd = torch.Generator().manual_seed(seed)
    for p in pos_h:
        n_e = (max(p, 0) + 1) // ratio
        if IDS == "tie8" and n_e > 8 * 512:
            pick = list(range(n_e - 8 * 512 + 7, n_e, 8))[:512]
        else:
            pick = torch.randperm(max(n_e, 1), generator=rnd)[:512].sort().values.tolist() if n_e > 512 else []
        rows.append(pick + [0] * (512 - len(pick)))
    return ttnn.from_torch(
        torch.tensor(rows, dtype=torch.int32).reshape(len(pos_h), 1, 1, 512),
        device=md,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


@torch.no_grad()
def test_fzs_kc_one():
    os.environ["DSV41_FZ_SDPA_KC_ALLOC"] = "1"
    from models.demos.blackhole.deepseek_v41_flash.tt import attn_fused as AF
    from models.demos.blackhole.deepseek_v41_flash.tt import fz_sdpa_kc as FKC
    from models.demos.blackhole.deepseek_v41_flash.tt import kf_attn_qks as KQS
    from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
    from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF
    from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads

    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384, trace_region_size=400_000_000)
    res = {"Ts": Ts, "env": {k: v for k, v in os.environ.items() if k.startswith("DSV41_")}, "cases": []}
    nbad = 0
    try:
        up = lambda t, dt, lay: ttnn.from_torch(
            t, device=md, dtype=dt, layout=lay, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        zbuf = lambda: up(
            torch.zeros(1, 1, FKC.MAX_PAGES, FKC.PAGE, dtype=torch.uint8), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT
        )
        ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        split = int(os.environ.get("DSV41_SPARSE_SPLIT", "5"))
        g = torch.Generator().manual_seed(23)
        sink = up(torch.randn(1, 1, 1, 32, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        scale = 512**-0.5
        grid = md.compute_with_storage_grid_size()
        for T in Ts:
            nq = NQ[T]
            U = T // nq
            base_pool = (torch.randn(1, 1, NPAGES * P.PAGE_ROWS + (NR + 4) * U * RING, 512, generator=g) * 0.5).to(
                torch.float8_e4m3fn
            )
            pt = up(
                torch.randint(0, NPAGES, (U, MAXP), generator=g, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
            )
            mk = lambda shp: up(torch.randn(*shp, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            kvn, q, lat = mk((1, 1, T, 512)), mk((1, 1, T, 4096)), mk((1, 1, T, 512))
            chh, shh = torch.ones(1, T, 1, 512), torch.zeros(1, T, 1, 512)
            ang = torch.rand(T, 64, generator=g) * 6.28
            chh[0, :, 0, 448:], shh[0, :, 0, 448:] = torch.cos(ang), torch.sin(ang)
            ch = up(chh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            sh = up(shh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            nsh = up((-shh).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            post = None
            if AF.flag("DSV41_ATTN_POSTFUSE") and S2.post_ok(T, ckc):
                skin = T <= 16 and os.environ.get("DSV41_SKINNY_WOAB") == "1"
                post = dict(
                    c=ch, s=nsh, nh=9, compact=bool(skin and os.environ.get("DSV41_SKINNY_COMPACT", "1") == "1")
                )
            for pair in PAIRS:
                ratio = int(pair[1])
                topk = P.WINDOW + 512
                for which in POSS:
                    pos_h = positions(T, nq, which)
                    pos = up(torch.tensor(pos_h, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                    ids = _ids(md, pos_h, ratio, T * 100 + ratio)
                    ids_other = _ids(md, pos_h, ratio, T * 100 + ratio + 7)

                    def kvs(key, win=False):
                        return dict(
                            ring_base=NPAGES * P.PAGE_ROWS + (key - 5) * U * RING,  # (every layer its own ring)
                            layer_key=key,
                            ratio=0 if win else ratio,
                            src_off=0 if win else SRC[ratio],
                            topk_out=P.WINDOW if win else topk,
                            ring_rows=RING,
                            nq=nq,
                        )

                    def call(path, pool, role, key, idsx, latx, b=None):
                        # role n: a window layer (ratio 0) whose chunk-0 slabs the helper cores gather (KCH)
                        win = role == "n" or (role is None and idsx is None and latx is None and key >= 6 + NR)
                        if role == "n":
                            kc = dict(role="n", buf=None, helpers=True)
                        else:
                            kc = dict(role=role, buf=b, helpers=KCH and role == "r") if role else None
                        kvs_ = kvs(key, win)
                        d = QKF.Deferred(kvn, q, ch, sh, T)
                        if path == "qks":
                            r = KQS.attend(
                                d,
                                pool,
                                latx,
                                pos,
                                pt,
                                idsx,
                                kvs_,
                                scale=scale,
                                split=split,
                                ckc=ckc,
                                sink=sink,
                                post=post,
                                kc=kc,
                            )
                            return r
                        f = QKF.qkh_kv_step(d, pool, latx, pos, pt, idsx, **kvs_) if QKF.enabled() else None
                        if f is None:
                            qr = qk_heads(kvn, q, ch, sh, T)
                            idx = P.paged_kv_step(pool, qr, latx, pos, pt, idsx, **kvs_)
                        else:
                            qr, idx = f
                        q32 = ttnn.reshape(qr, (1, T, 32, 512), (1, T, 32, 512))
                        o = S2.sparse_sdpa_v2(q32, pool, idx, 512, scale, 128, split, ckc, sink, W=4, post=post, kc=kc)
                        return qr, idx, o

                    for path in PATHS:
                        if path == "qks":
                            lay, why = KQS.choose_layout(int(grid.x), int(grid.y), T, T, split, topk)
                            if lay is None:
                                _log(f"FZS_KC T={T} pair={pair} pos={which} path=qks NOT COVERED ({why})")
                                continue
                        tag = f"T={T} pair={pair} pos={which} path={path}"
                        seq = [("w", 5, ids, lat)] + [("r", 6 + i, ids, None) for i in range(NR)]
                        if KCH:
                            seq.append(("n", 6 + NR, None, None))
                        outs = {}
                        for arm in ("off", "on"):
                            pool = up(base_pool.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                            buf = zbuf()
                            o_arm = []
                            for role, key, idsx, latx in seq:
                                with _Prefill():
                                    r = call(path, pool, role if arm == "on" else None, key, idsx, latx, buf)
                                ttnn.synchronize_device(md)
                                if r is None:
                                    break
                                o_arm.append([bits(md, t) for t in r])
                            if len(o_arm) < len(seq):
                                break
                            o_arm.append([bits(md, pool)])
                            outs[arm] = o_arm
                        case = {"T": T, "pair": pair, "pos": which, "path": path}
                        if len(outs) < 2:
                            case["bits"] = "NOT COVERED"
                        else:
                            bad = []
                            for i, (a, b) in enumerate(zip(outs["off"], outs["on"])):
                                for j, (x, y) in enumerate(zip(a, b)):
                                    if not torch.equal(x, y):
                                        bad.append(f"call{i}.out{j}")
                            case["bits"] = "IDENTICAL" if not bad else f"DIFF {bad[:8]}"
                            nbad += bool(bad)
                            # stored entries: page t * 4 + c - 1 holds the writer's index-row entries 128 c .. 128 c + 127
                            hb = ttnn.to_torch(buf, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).reshape(
                                -1, FKC.PAGE
                            )
                            idxw = outs["on"][0][1].view(torch.int32).reshape(T, -1)[:, :640]
                            n_pg = n_ok = 0
                            for t in range(T):
                                for c in range(1, 5):
                                    st_ = hb[t * 4 + c - 1, FKC.TILE_BYTES :].contiguous().view(torch.int32)
                                    ref = idxw[t, 128 * c : 128 * c + 128]
                                    if int((ref != -1).sum()) > 0:
                                        n_pg += 1
                                        n_ok += int(torch.equal(st_, ref))
                            case["pages_written"] = f"{n_ok}/{n_pg}"
                            # hit proof: poison the tiles (entries kept); a reader with the same ids must change, with other ids not
                            if which == "mid":
                                pool = up(base_pool.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                                bw = zbuf()
                                with _Prefill():
                                    call(path, pool, "w", 5, ids, lat, bw)
                                ttnn.synchronize_device(md)
                                hp = ttnn.to_torch(bw, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).reshape(
                                    -1, FKC.PAGE
                                )
                                hp[:, : FKC.TILE_BYTES] = 0x7F
                                bp = up(hp.reshape(1, 1, FKC.MAX_PAGES, FKC.PAGE), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT)
                                with _Prefill():
                                    rs = call(path, pool, "r", 6, ids, None, bp)
                                    ro = call(path, pool, "r", 7, ids_other, None, bp)
                                ttnn.synchronize_device(md)
                                with _Prefill():
                                    rs0 = call(path, pool, None, 6, ids, None)
                                    ro0 = call(path, pool, None, 7, ids_other, None)
                                ttnn.synchronize_device(md)
                                same_changed = not torch.equal(bits(md, rs[2]), bits(md, rs0[2]))
                                other_equal = torch.equal(bits(md, ro[2]), bits(md, ro0[2]))
                                case[
                                    "hit_proof"
                                ] = f"poisoned_same_ids_changed={same_changed} other_ids_equal={other_equal}"
                                nbad += (not same_changed) + (not other_equal)
                            # time: [writer, NR readers] per group, off vs on
                            if which == POSS[0]:
                                pool = up(base_pool.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                                bt = zbuf()
                                for arm in ("off", "on"):

                                    def grp():
                                        for role, key, idsx, latx in seq:
                                            call(path, pool, role if arm == "on" else None, key, idsx, latx, bt)

                                    case[f"{arm}_us_per_call"] = traced_us(md, grp, n=N, reps=REPS)[0] / len(seq)
                        res["cases"].append(case)
                        _log(
                            f"FZS_KC {tag} bits={case['bits']} pages={case.get('pages_written')} {case.get('hit_proof', '')} "
                            f"off_us={case.get('off_us_per_call')} on_us={case.get('on_us_per_call')}"
                        )
        _log(f"FZS_KC_DONE bad={nbad}")
    finally:
        json.dump(res, open(os.path.join(OUT, "fzs_kc.json"), "w"), indent=1, default=str)
        ttnn.close_mesh_device(md)
    assert nbad == 0
