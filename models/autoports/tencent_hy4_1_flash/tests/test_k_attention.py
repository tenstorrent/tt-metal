"""The K cores' block alone, on all four chips, against o computed in fp64 from the golden stages.
python test_k_attention.py [users: 1 | 16] [layer] [rot_lo: 1 | 0]

Every round is one layer step at another position with its own ring in DRAM; what is not a valid entry of the ring is
filled with large garbage. W cores are played by k_standin.cpp. Checks o per head, the ring after the run (the new token
written, nothing else touched) and that inactive rows change nothing. Times are the chip's wall clock."""
import faulthandler
import functools
import os
import sys
import threading

import numpy as np
import torch
import ttnn

from models.autoports.tencent_hy4_1_flash.ref import goldens
from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh, noc
from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores

print = functools.partial(print, flush=True)


def stalled():  # shows where, and exits so that djob.sh resets the boards (it does for codes >= 124)
    faulthandler.dump_traceback()
    os._exit(125)


_t = threading.Timer(45, stalled)
_t.daemon = True
_t.start()
HERE = os.path.dirname(os.path.abspath(__file__))
KD = os.path.join(os.path.dirname(HERE), "tt/kernels/")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
LAYER = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ROT_LO = int(sys.argv[3]) if len(sys.argv) > 3 else 1
FID = sys.argv[4] if len(sys.argv) > 4 else "HiFi3"
KC = [(x, y) for y in range(3, 7) for x in range(2, 6)]  # 4 x 4 between the west and the east W cores
WC = [(c, n) for bank in w_cores(2, 2) for c, n in bank]  # W core w: head w // 2, part w % 2
UNIT, SLOT, NQ = 40960, 1040, 20
OFF_P = 256 + NQ * SLOT
OFF_D = OFF_P + 16 * SLOT + 16 * 1024 + 2048 + 16 * 1024
KBYTES = OFF_D + (16 * 2048 + UNIT if B == 1 else 16 * UNIT)
PERIOD, LEAD = (54000, 5400) if B == 1 else (162000, 5400)
MHZ = 1350
NS = 4 if B == 1 else 16  # ring slots per round
if B == 1:
    ROUNDS = [[("reason", p)] for p in (5, 300, 511, 900, 1023, 1024, 1500, 2026, 1055, 1056, 1071, 1073)] + [[("agentic", p)] for p in (400, 1633)]
else:
    a = [("reason", p) for p in (0, 31, 32, 510, 511, 512, 1023, 1024, 1040, 1535, 2026)] + [("agentic", p) for p in (700, 1100, 1633)]
    b = a[:5] + [None] + a[5:] + [None]
    ROUNDS = [b, b[::-1], [a[-1]] * 16]


def bf16(x):
    """round to nearest even, as uint16"""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def hi_lo(x):
    h = bf16(x)
    return np.concatenate([h, bf16(x - f32(h))], -1)


def tiles(x, r):
    """[.., r, 32 n] -> [.., n, r * 32] in tile order (faces of 16 x 16)"""
    n = x.shape[-1] // 32
    fr = max(r // 16, 1)
    x = x.reshape(*x.shape[:-2], fr, r // fr, n, 2, 16)
    k = x.ndim - 5
    return x.transpose(*range(k), k + 2, k, k + 3, k + 1, k + 4).reshape(*x.shape[:k], n, r * 32)


def l1(m, cores, a):
    """uint32 [chips, cores, words]"""
    a = torch.from_numpy(np.ascontiguousarray(a).view(np.int32))[:, None]
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [1, a.shape[-1]], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(a, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))


def back(t):
    return np.stack([ttnn.to_torch(x).numpy().astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(t)])


def load():
    out = {}
    from safetensors import safe_open
    import glob, json

    snap = glob.glob(os.environ.get("HF_HOME", "/home/ttuser/bringup-hy41-opus56/hf") + "/hub/models--tencent--Hy4.1-flash/snapshots/*")[0]
    ix = json.load(open(snap + "/model.safetensors.index.json"))["weight_map"]

    def w(n):
        n = f"model.layers.{LAYER}.self_attn." + n
        return safe_open(f"{snap}/{ix[n]}", "pt").get_tensor(n).float().numpy()

    kv, sink = w("kv_b_proj.weight").reshape(64, 448, 512), w("learnable_sink_param").reshape(64)
    for t in ("reason", "agentic"):
        g = goldens.Golden(t)
        out[t] = [g.stage(LAYER, n).numpy() for n in ("latent", "k_rot")] + [g._open(f"stage_{LAYER:02d}").get_slice(n) for n in ("q", "attn_heads")]
    return kv, sink, out


def main():
    torch.set_num_threads(8)
    kvw, sink, G = load()
    heads = {}  # golden outputs of the heads, V . o
    R = len(ROUNDS)
    rng = np.random.default_rng(0)
    slots = [list(rng.permutation(NS)[:B]) for _ in range(R)]  # a row's ring slot
    ring = np.empty((R * NS, 1024, 640), np.uint16)
    ring[:] = bf16(rng.standard_normal((1024, 640)) * 30)
    qin = np.zeros((4, 32, R, 12, B, 32), np.uint16)
    tok = np.zeros((R, B, 640), np.uint16)
    want = np.zeros((R, B, 64, 512))
    table = np.zeros((R, 4 + 2 * B), np.int32)
    maxs = 0
    for r, users in enumerate(ROUNDS):
        for u, e in enumerate(users):
            table[r, 4 + 2 * u : 6 + 2 * u] = slots[r][u], (-1 if e is None else e[1])
            if e is None:
                continue
            lat, kr, qs, hs = G[e[0]]
            p = e[1]
            heads[r, u] = hs[p].numpy()
            rows = np.concatenate([bf16(lat[max(0, p - 1023) : p + 1]), hi_lo(kr[max(0, p - 1023) : p + 1])], 1)
            ring[r * NS + slots[r][u], np.arange(max(0, p - 1023), p) % 1024] = rows[:-1]
            tok[r, u] = rows[-1]
            q = qs[p].numpy()  # [64, 256]
            qv = np.einsum("hd,hdl->hl", q[:, :192], kvw[:, :192])
            a = max(0, p - 511)
            S = (qv.astype(np.float64) @ lat[a : p + 1].T.astype(np.float64) + q[:, 192:].astype(np.float64) @ kr[a : p + 1].T) / 16
            maxs = max(maxs, np.abs(S).max())
            E = np.exp(S)
            want[r, u] = E @ lat[a : p + 1] / (np.exp(sink.astype(np.float64))[:, None] + E.sum(1, keepdims=True))
            full = np.concatenate([bf16(qv), hi_lo(q[:, 192:])], 1)  # [64, 640]
            for c in range(4):
                for w in range(32):
                    row = full[c * 16 + w // 2]
                    v = np.concatenate([row[(w % 2) * 256 :][:256], row[512:]])
                    qin[c, w, r, :, u] = v.reshape(12, 32)
    print(f"RES largest |S| {maxs:.1f}; rounds {R}, users {B}, layer {LAYER}, rot_lo {ROT_LO}, {FID}")
    vo = lambda o: np.einsum("hvl,hl->hv", kvw[:, 192:].astype(np.float64), o)
    relerr = lambda a, b: np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    ref = max(relerr(vo(want[k]), heads[k]).max() for k in heads)
    print(f"RES expected values of this test against the golden attn_heads: max error per head {ref:.1e}; sink logits {sink.min():.2f} to {sink.max():.2f}")
    T32 = tiles(ring.reshape(R * NS, 32, 32, 640), 32).reshape(R * NS * 32, -1).view(np.int32)  # pages of UNIT bytes
    qt = qin.reshape(4, 32, R * 12, B, 32)
    qt = (qt if B == 1 else tiles(qt, B)).reshape(4, 32, -1)
    with mesh() as m:
        dram = ttnn.from_torch(torch.from_numpy(T32)[None, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(m))  # fmt: skip
        wl = [c for c, _ in WC]
        kblk = l1(m, KC, np.zeros((4, 16, (KBYTES + 64) // 4), np.uint32))
        kb = (kblk.buffer_address() + 63) // 64 * 64
        tk = np.zeros((4, 16, R, 1280 // 4), np.uint32)  # token rows: bucket 1 on every K core, bucket 16 on the user's
        for c in range(16):
            tk[:, c] = tok[:, 0 if B == 1 else c].copy().view(np.uint32)
        kv = l1(m, KC, tk.reshape(4, 16, -1))
        obytes = 16 * B * 64
        o0 = np.full((4, 32, (16 + R * obytes) // 4), 0xFFFFFFFF if B == 1 else 0, np.uint32)
        o0[..., :4] = 0
        wo = l1(m, wl, o0)
        wq = l1(m, wl, qt.copy().view(np.uint32))
        for r in range(R):
            table[r, 0] = r * NS * 32
            table[r, 1] = kv.buffer_address() + r * 1280
            table[r, 2] = wo.buffer_address() + 16 + r * obytes
        sk = hi_lo(np.exp(sink).reshape(4, 16)).copy().view(np.uint32)  # per chip, behind the table
        full = np.concatenate([np.broadcast_to(table.reshape(1, 1, -1), (4, 16, table.size)).copy().view(np.uint32), np.repeat(sk[:, None], 16, 1)], 2)
        tab = l1(m, KC, full)
        table[:, 3] = tab.buffer_address() + table.size * 4
        full[:, :, : table.size] = table.reshape(-1).view(np.uint32)
        ttnn.deallocate(tab)
        t2 = l1(m, KC, full)
        assert t2.buffer_address() == table[0, 3] - table.size * 4
        tab = t2
        kres, wres = l1(m, KC, np.zeros((4, 16, R * 16 + 16), np.uint32)), l1(m, wl, np.zeros((4, 32, R * 4 + 16), np.uint32))
        xy = lambda c: noc(m, c)[0] | noc(m, c)[1] << 16
        for h in range(16):  # bucket 16: one W core of a head passes o on to the other
            (ax, ay), (bx, by) = wl[2 * h], wl[2 * h + 1]
            assert abs(ax - bx) + abs(ay - by) == 1, "the two W cores of a head are not neighbours"
        coords = [xy(c) for c in KC] + [xy(c) for c in wl]
        tl = ttnn.Tile
        kset, wset = crs(KC), crs(wl)
        IN0, IN1, OUT, SA, SB = 0, 1, 2, 3, 4
        cb = lambda i, t: ttnn.CBDescriptor(total_size=tl(t).get_tile_size(ttnn.bfloat16) * 2, core_ranges=kset, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=tl(t).get_tile_size(ttnn.bfloat16), tile=ttnn.TileDescriptor(tl(t)))])  # fmt: skip
        sig = lambda i: ttnn.CBDescriptor(total_size=16 * 64, core_ranges=kset, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])
        cbs = [cb(IN0, (16, 32)), cb(IN1, (32, 32)), cb(OUT, (16, 32)), sig(SA), sig(SB)]
        ct = [B, ROT_LO, R, IN0, IN1, OUT, SA, SB]
        idx = lambda cores: [(ttnn.CoreCoord(*c), [i]) for i, c in cores]
        P, N, FP = ttnn.DataMovementProcessor, ttnn.NOC, ttnn.KernelDescriptor.SourceType.FILE_PATH
        ks = []
        ka = [kb, tab.buffer_address(), dram.buffer_address(), wo.buffer_address(), kres.buffer_address()] + coords
        dm = lambda n: ttnn.DataMovementConfigDescriptor(processor=P.RISCV_0 if n else P.RISCV_1, noc=N.NOC_1 if n else N.NOC_0)
        for f, cfg in (("k_a.cpp", dm(0)), ("k_b.cpp", dm(1)), ("k_compute.cpp", ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, FID), math_approx_mode=False, fp32_dest_acc_en=True))):
            ks.append(ttnn.KernelDescriptor(kernel_source=KD + f, source_type=FP, core_ranges=kset, compile_time_args=ct, runtime_args=idx(list(enumerate(KC))), common_runtime_args=ka, config=cfg))
        wa = [kb, wq.buffer_address(), 0, wo.buffer_address(), wres.buffer_address()] + coords
        for n in (0, 1):  # the weight reader uses the core's own NoC, activations go over the other one
            mine = [(i, c) for i, (c, k) in enumerate(WC) if k != n]
            ks.append(ttnn.KernelDescriptor(kernel_source=HERE + "/k_standin.cpp", source_type=FP, core_ranges=crs([c for _, c in mine]),
                compile_time_args=ct + [PERIOD, LEAD], runtime_args=idx(mine), common_runtime_args=wa, config=dm(n)))  # fmt: skip
        print('RES inputs on the device')
        ttnn.generic_op([dram, kblk, kv, wo, wq, tab, kres, wres], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        print('RES program launched')
        ttnn.synchronize_device(m)
        print('RES program done')
        got, kr, wr = back(wo).reshape(4, 32, -1), back(kres).reshape(4, 16, -1)[..., : R * 16].reshape(4, 16, R, 16), back(wres).reshape(4, 32, -1)
        bad = back(kblk).reshape(4, 16, -1)[..., (kb - kblk.buffer_address() + 96) // 4]
        after = back(dram).reshape(4, R * NS * 32, -1)
    assert (wr[..., 0] == np.arange(32)).all(), "shard order is not the core order"
    fail = []
    # the rings
    exp = ring.copy()
    for r, users in enumerate(ROUNDS):
        for u, e in enumerate(users):
            if e:
                exp[r * NS + slots[r][u], e[1] % 1024] = tok[r, u]
    exp = tiles(exp.reshape(R * NS, 32, 32, 640), 32).reshape(R * NS * 32, -1).view(np.uint32)
    n = int((after != exp).sum())
    print(f"RES ring words that differ from the expected state after the run: {n} of {after.size}")
    fail += ["ring"] * (n > 0)
    # o
    raw = got[..., 4:].copy().view(np.uint16).reshape(4, 32, R, 16, B * 32)
    if B == 16:
        raw = raw.reshape(4, 32, R, 16, 2, 16, 16).transpose(0, 1, 2, 5, 3, 4, 6)  # users before tile columns
    o = f32(raw.reshape(4, 32, R, B, 512))
    same = (raw.reshape(4, 32, R, B, 512)[:, 0::2] == raw.reshape(4, 32, R, B, 512)[:, 1::2]).all()
    print("RES both W cores of a head hold the same o:", bool(same), "| non-finite partial sums:", int(bad.sum()), "| non-finite o:", int((~np.isfinite(o)).sum()))
    fail += ["halves"] * (not same) + ["non-finite"] * bool(bad.sum() or (~np.isfinite(o)).any())
    # a user's o must not depend on the bucket: the runs leave their bits for each other
    d = "/home/ttuser/bringup-hy41-opus56/work/goldens_k"
    os.makedirs(d, exist_ok=True)
    mine = {f"{e[0]}_{e[1]}": raw.reshape(4, 32, R, B, 512)[:, 0::2, r, u].reshape(64, 512) for r, users in enumerate(ROUNDS) for u, e in enumerate(users) if e}
    np.savez(f"{d}/o_{B}_{LAYER}_{ROT_LO}_{FID}.npz", **mine)
    f = f"{d}/o_{17 - B}_{LAYER}_{ROT_LO}_{FID}.npz"
    if os.path.exists(f):
        z = np.load(f)
        c = {k: int((z[k] != v).sum()) for k, v in mine.items() if k in z.files}
        print("RES values that differ from the last run of the other bucket:", c)
    allr, allh = [], []
    for r, users in enumerate(ROUNDS):
        for u, e in enumerate(users):
            g = o[:, 0::2, r, u].reshape(64, 512)
            if e is None:
                fail += ["inactive row written"] * bool(np.abs(g).max())
                continue
            rel = np.linalg.norm(g - want[r, u], axis=1) / np.linalg.norm(want[r, u], axis=1)
            gain = (g * want[r, u]).sum(1) / (want[r, u] ** 2).sum(1) - 1
            allr.append(rel)
            allh.append(np.linalg.norm(vo(g) - heads[r, u], axis=1) / np.linalg.norm(heads[r, u], axis=1))
            if B == 1 or r == 0:
                print(f"RES {e[0]:8s} pos {e[1]:5d}: error per head median {np.median(rel):.1e} max {rel.max():.1e}, mean gain {gain.mean():+.1e}")
    allr, allh = np.concatenate(allr), np.concatenate(allh)
    print(f"RES GOLDEN attn_heads (V . o, host V): relative error per head median {np.median(allh):.1e} p90 {np.quantile(allh, .9):.1e} p99 {np.quantile(allh, .99):.1e} max {allh.max():.1e}")
    fail += ["reference"] * bool(ref > 1e-4) + ["golden heads"] * bool(allh.max() > (5e-3 if ROT_LO else 5e-2))
    print(f"RES SUMMARY users {B} layer {LAYER} rot_lo {ROT_LO}: relative error per head median {np.median(allr):.1e} p90 {np.quantile(allr, .9):.1e} p99 {np.quantile(allr, .99):.1e} max {allr.max():.1e} over {allr.size}")
    fail += ["error"] * bool(allr.max() > (5e-3 if ROT_LO else 5e-2))
    # times, us after the first W core started to send qv
    w = wr[..., 16 : 16 + 4 * R].reshape(4, 32, R, 4).astype(np.int64)
    t0 = w[..., 0].min(1)
    late = (w[..., 0].max(1) - t0).max()
    us = lambda x: np.round(x / MHZ, 2)
    done = us(w[..., 2].max(1) - t0)
    print("RES o on all W cores after [us], chips x rounds:", done.tolist())
    print(f"RES TIME users {B} {FID}: median {np.median(done):.2f} us, max {done.max():.2f}; spread of the starts {us(late)} us")
    k = kr.astype(np.int64)
    act = np.array([[e is not None for e in users] for users in ROUNDS])
    sel = (lambda x: x) if B == 1 else (lambda x: np.where(act.T[None], x, np.nan))
    for name, i in dict(window_read=0, window_ready=1, q_gathered=4, q_sent=5, S_first_qv=10, S_issued=11, P_packed=6, sums_sent=2, P_sent=7, o_issued=12, sums_here=13, o_packed=8, o_sent_a=3, o_sent_b=9).items():
        v = sel((k[..., i] - t0[:, None]) / MHZ) if k[..., i].any() else None
        if v is not None:
            print(f"RES   {name:13s} first {np.nanmedian(np.nanmin(v, 1)):7.2f}  median {np.nanmedian(v):7.2f}  last {np.nanmedian(np.nanmax(v, 1)):7.2f}")
    print(f"RES   qv sent by the W cores: last {np.median(us(w[..., 1].max(1) - t0)):.2f}")
    print("RES", "FAIL " + str(sorted(set(fail))) if fail else "PASS")
    sys.exit(bool(fail))


if __name__ == "__main__":
    main()
