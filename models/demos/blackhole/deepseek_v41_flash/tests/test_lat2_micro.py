# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lat2 latency micro-profile on the 4x8 mesh (run with the device profiler on): the fused tail all-reduce + mHC post (fuse_tail_ar call_post)
and the decode sparse SDPA (sdpa2, the served call: key split 5, k_chunk 128, W 4), eager calls, each followed by a sync, so every program's
kernel zones (C_* / R_* / W_* / ER_* / EW_* / L_* and S2_*) read as one isolated call.

LAT2_JOBS (ft,s2; qk = DSV41_QKH_KVFUSE exactness + indicative timing, see _qk_job), LAT2_S2 ('T:keys' list, default 4:128,8:128,8:640,12:640,24:640), LAT2_REPS (3 measured after 3 warm).
LAT2_FT_MODE: trace (default) = one eager warm call, then a trace of LAT2_NB (4) back-to-back calls replayed twice: from the second call of a
replay on, every chip starts the call right after its previous one (no host dispatch skew between the chips), as in the decode round;
eager = 3 warm + LAT2_REPS measured eager calls, each followed by a sync. LAT2_FT_PLAN: '<variant>:<T list>;...' (default base at T 4-24);
variants base, erf (DSV41_FT_ER_FAST), red / redb (DSV41_FT_RED_FAST=1 / 2), pipe (DSV41_FT_COMM_PIPE), ewc (DSV41_FT_EW_CH1), all (erf + redb + pipe + ewc),
set at build time (the lat2 model
overlay has them; the image has none); every variant's mHC post output is checked bit for bit against base on every chip (LAT2_EXACT lines).
Every config prints 'LAT2_CFG <kind> <tag> ppc <programs per call> calls <calls per device> use <call indices>' for the zone digest
(decode_opt/opt2/lat2/drivers/zones.py), which puts every device's programs of a kind in launch order and cuts them by these lines.
"""

import hashlib
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fuse_tail_ar as FT
from models.demos.blackhole.deepseek_v41_flash.tests import test_sdpa2_bench as SB

JOBS = os.environ.get("LAT2_JOBS", "s2,ft").split(
    ","
)  # sdpa2 first: a fused-tail variant that hangs then costs only the fused tail
REPS = int(os.environ.get("LAT2_REPS", "3"))


@pytest.fixture(scope="module")
def mesh_device():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    md = ttnn.open_mesh_device(ttnn.MeshShape(4, 8), l1_small_size=16384, trace_region_size=100000000)
    yield md
    ttnn.close_mesh_device(md)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


NB = int(os.environ.get("LAT2_NB", "4"))


def _calls(md, f, tag, ppc=1):
    for _ in range(3):
        f()
    ttnn.synchronize_device(md)
    for _ in range(REPS):
        f()
        ttnn.synchronize_device(md)
    ttnn.ReadDeviceProfiler(md)
    print(f"LAT2_CFG {tag} ppc {ppc} calls {3 + REPS} use {','.join(str(3 + i) for i in range(REPS))}", flush=True)


def _traced(md, f, tag, ppc=1):
    f()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    try:
        for _ in range(NB):
            f()
    finally:
        ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.synchronize_device(md)
    ttnn.ReadDeviceProfiler(md)
    for _ in range(2):
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ttnn.ReadDeviceProfiler(md)  # after every replay, as roofprof's round profile
    ttnn.release_trace(md, tid)
    use = [1 + r * NB + i for r in range(2) for i in range(1, NB)]
    print(f"LAT2_CFG {tag} ppc {ppc} calls {1 + 2 * NB} use {','.join(map(str, use))}", flush=True)


@pytest.mark.timeout(3000)
@torch.no_grad()
def test_lat2_micro(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tt import mhc_stream_pool
    from models.demos.blackhole.deepseek_v41_flash.tt.fuse_tail_ar import FuseTailAR

    md = mesh_device
    ttnn.ReadDeviceProfiler(md)
    if "s2" in JOBS:
        from models.demos.blackhole.deepseek_v41_flash.tt import sdpa2 as S2

        g = torch.Generator().manual_seed(11)
        kv_t = (torch.randn(1, 1, SB.R_POOL, SB.D, generator=g) * 0.5).to(torch.float8_e4m3fn)
        up = lambda t, dt, lay: ttnn.from_torch(
            t,
            device=md,
            dtype=dt,
            layout=lay,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        kv = up(kv_t.float(), ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
        sink = up(torch.randn(1, 1, 1, SB.H, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        for spec in os.environ.get("LAT2_S2", "4:128,8:128,8:640,12:640,24:640").split(","):
            S, keys = (int(v) for v in spec.split(":"))
            nq = {4: 4, 6: 6, 8: 4, 12: 6, 16: 4, 24: 6}[S]  # rows per user = k + 1
            idx_t = SB.make_idx(S, nq, g, "full")
            if keys < SB.TOPK:
                idx_t[..., SB.WIN :] = -1  # window-only rows (layers 0 / 1)
            qq = torch.zeros(S, SB.H, SB.D)
            qq[:, :9] = torch.randn(S, 9, SB.D, generator=g) * 2
            q = up(qq.to(torch.bfloat16).reshape(1, S, SB.H, SB.D), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            idx = up(idx_t.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            f = lambda: S2.sparse_sdpa_v2(q, kv, idx, 512, 512**-0.5, 128, 5, ckc, sink, W=4)
            _calls(md, f, f"s2 T={S} keys={keys}")
    if "ft" in JOBS:
        host, part = FT.make_part(md, 3)
        ar = FuseTailAR(md, links=2)
        run = _traced if os.environ.get("LAT2_FT_MODE", "trace") == "trace" else _calls
        flags = ("DSV41_FT_ER_FAST", "DSV41_FT_RED_FAST", "DSV41_FT_COMM_PIPE", "DSV41_FT_EW_CH1")
        sets = {
            "base": {},
            "erf": {"DSV41_FT_ER_FAST": "1"},
            "red": {"DSV41_FT_RED_FAST": "1"},
            "redb": {"DSV41_FT_RED_FAST": "2"},
            "pipe": {"DSV41_FT_COMM_PIPE": "1"},
            "ewc": {"DSV41_FT_EW_CH1": "1"},
            "all": {
                "DSV41_FT_ER_FAST": "1",
                "DSV41_FT_RED_FAST": "2",
                "DSV41_FT_COMM_PIPE": "1",
                "DSV41_FT_EW_CH1": "1",
            },
        }
        ref = {}
        for item in os.environ.get("LAT2_FT_PLAN", "base:4,6,8,12,16,24").split(";"):
            var, ts = item.split(":")
            for k in flags:
                os.environ[k] = sets[var].get(k, "0")
            for T in [int(v) for v in ts.split(",")]:
                torch.manual_seed(11)
                xt, pt, ct = (
                    FT._up(md, torch.randn(T, 1, 4, FT.D)),
                    FT._up(md, torch.rand(T, 1, 4, 1) * 2),
                    FT._up(md, torch.rand(T, 1, 4, 4)),
                )
                buf = mhc_stream_pool.get(md, T, FT.D, "ft", "attn")
                run(md, lambda: ar.call_post(part, xt, ct, pt, buf), f"ft {var} T={T}", 1 if T <= 16 else 2)
                # the mHC post output of every chip, bit for bit against the base variant at the same T (same inputs)
                sig = [
                    hashlib.sha1(ttnn.to_torch(t).float().contiguous().view(torch.int32).numpy().tobytes()).hexdigest()[
                        :16
                    ]
                    for t in ttnn.get_device_tensors(buf)
                ]
                if var == "base":
                    ref[T] = sig
                    print(f"LAT2_EXACT ft base T={T} reference {sig[0]}", flush=True)
                elif T in ref:
                    nd = sum(a != b for a, b in zip(sig, ref[T]))
                    print(
                        f"LAT2_EXACT ft {var} T={T} {'IDENTICAL' if nd == 0 else 'DIFF on %d of %d chips' % (nd, len(sig))}",
                        flush=True,
                    )
        for k in flags:
            os.environ[k] = "0"
    if "qk" in JOBS:
        _qk_job(md)
    print("LAT2_MICRO_DONE", flush=True)


def _qk_job(md):
    """DSV41_QKH_KVFUSE (tt/qkh_kvstep.py): qk_heads + paged KV step as one program vs the stock pair, served split env, every T,
    a window layer (ratio 0) and a plain compressed layer (ratio 2, shared selection, no latent). Bit for bit on every chip (q_rot,
    index rows, the pool after the step): LAT2_EXACT qk lines. Timing (device profiler on, so indicative only): a trace of LAT2_QK_K
    calls replayed LAT2_QK_R times, host wall per call (LAT2_QK lines)."""
    import random
    import time

    from models.demos.blackhole.deepseek_v41_flash.tt import paged_ops as P
    from models.demos.blackhole.deepseek_v41_flash.tt import qkh_kvstep as QKF
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads

    K, R = int(os.environ.get("LAT2_QK_K", "8")), int(os.environ.get("LAT2_QK_R", "5"))
    rep = ttnn.ReplicateTensorToMesh(md)
    up = lambda t, dt, lay: ttnn.from_torch(
        t, device=md, dtype=dt, layout=lay, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
    )
    # per chip: the mesh-composed read (an fp8 tensor has no single-device to_torch), split along the concat dim
    sig = lambda t: [
        hashlib.sha1(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
        for x in ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).chunk(md.get_num_devices(), dim=0)
    ]
    g = torch.Generator().manual_seed(13)
    rnd = random.Random(13)
    maxp, npages, ring = -(-1048832 // P.PAGE_TOKENS), 8, 160  # (small pool: the pool is hashed on 32 chips per arm)
    for T, nq in ((4, 4), (6, 6), (8, 4), (12, 6), (16, 4), (24, 6)):
        U = T // nq
        base_pool = (
            (torch.randn(1, 1, npages * P.PAGE_ROWS + U * ring, 512, generator=g) * 0.5).to(torch.float8_e4m3fn).float()
        )
        pt = up(torch.randint(0, npages, (U, maxp), generator=g, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        kvn = up(torch.randn(1, 1, T, 512, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        q = up(torch.randn(1, 1, T, 4096, generator=g).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        chh, shh = torch.ones(1, T, 1, 512), torch.zeros(1, T, 1, 512)
        ang = torch.rand(T, 64, generator=g) * 6.28
        chh[0, :, 0, 448:], shh[0, :, 0, 448:] = torch.cos(ang), torch.sin(ang)
        ch, sh = up(chh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT), up(
            shh.to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT
        )
        pos_h = torch.tensor([8000 + 37 * u + j for u in range(U) for j in range(nq)], dtype=torch.int32)
        pos = up(pos_h, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        rows = []
        for p in pos_h.tolist():
            rows.append(sorted(rnd.sample(range((p + 1) // 2), 512)))
        ids = up(
            torch.tensor(rows, dtype=torch.int64).to(torch.int32).reshape(T, 1, 1, 512),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
        )
        for ratio, topk in ((0, 128), (2, 640)):
            kw = dict(
                ring_base=npages * P.PAGE_ROWS,
                layer_key=5,
                ratio=ratio,
                src_off=P.SRC_OFF[14],
                topk_out=topk,
                ring_rows=ring,
                nq=nq,
            )
            idsr = ids if ratio else None
            res, us = {}, {}
            for arm in ("stock", "fused"):
                pool = up(base_pool, ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT)
                if arm == "stock":
                    f = lambda: (lambda qr: (qr, P.paged_kv_step(pool, qr, None, pos, pt, idsr, **kw)))(
                        qk_heads(kvn, q, ch, sh, T)
                    )
                else:
                    f = lambda: QKF.qkh_kv_step(QKF.Deferred(kvn, q, ch, sh, T), pool, None, pos, pt, idsr, **kw)
                out = f()
                ttnn.synchronize_device(md)
                if out is None:
                    print(f"LAT2_EXACT qk T={T} ratio={ratio} fused NOT COVERED", flush=True)
                    break
                res[arm] = (sig(out[0]), sig(out[1]), sig(pool))
                if (
                    os.environ.get("LAT2_QK_TRACE", "1") != "1"
                ):  # (exactness only: the ttsim smoke of this job, slow dispatch)
                    us[arm] = float("nan")
                    continue
                ttnn.ReadDeviceProfiler(md)
                tid = ttnn.begin_trace_capture(md, cq_id=0)
                try:
                    for _ in range(K):
                        f()
                finally:
                    ttnn.end_trace_capture(md, tid, cq_id=0)
                ttnn.synchronize_device(md)
                ttnn.ReadDeviceProfiler(md)
                walls = []
                for _ in range(R):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(md)
                    walls.append((time.perf_counter() - t0) / K * 1e6)
                    ttnn.ReadDeviceProfiler(md)
                ttnn.release_trace(md, tid)
                us[arm] = sorted(walls)[len(walls) // 2]
            if len(res) == 2:
                nd = [sum(a != b for a, b in zip(x, y)) for x, y in zip(res["stock"], res["fused"])]
                ok = not any(nd)
                print(
                    f"LAT2_EXACT qk T={T} ratio={ratio} {'IDENTICAL' if ok else 'DIFF q_rot/idx/pool on %d/%d/%d of %d chips' % (*nd, len(res['stock'][0]))}",
                    flush=True,
                )
                print(
                    f"LAT2_QK T={T} ratio={ratio} stock {us['stock']:.2f} fused {us['fused']:.2f} us/call (median of {R} replays of {K}, profiler on)",
                    flush=True,
                )
