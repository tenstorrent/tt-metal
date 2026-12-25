"""Routed experts on the W cores: DRAM -> ring -> gate|up, activation, down in place, on all chips, with real tokens.

  python tests/test_experts.py ref 2          host: the same math on the dequantised weights, cached under work/
  python tests/test_experts.py run 2 1 [slot] [text] [fly]     device: 8 rounds of 1 user (or 2 rounds of 16 users)
  STAGES=1: compute alone, each expert starts when it is in L1. PHASE=1: plain HiFi2 phases.
Errors: against that reference (what the kernels add) and against the golden moe_sum (bfp4 included)."""
import os, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.tests.test_image import decode
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

KD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt/kernels/")
WORK = "/home/ttuser/bringup-hy41-opus56/work/xref"
SLOTS, APRON, BURST, EXPERT = 24, 4352, 16384, 124416
ROUNDS = {1: 8, 16: 2}
STAGES = int(os.environ.get("STAGES", 0))


def inputs(layer, b, text):
    """tokens [rounds, b] spread over the text, and their latents, ids, weights, golden sums"""
    g = Golden(text)
    t = np.random.default_rng(b).permutation(len(g.tokens))[: ROUNDS[b] * b].reshape(ROUNDS[b], b)
    return t, *[g.stage(layer, n).numpy()[t] for n in ("moe_in", "top_ids", "top_w", "moe_sum")]


def assign(ids):
    """[b, 16] -> the experts of each reader: k-th distinct in order of first appearance to reader k % 4"""
    u = list(dict.fromkeys(ids.reshape(-1).tolist()))
    return [u[r::4] for r in range(4)]


def ref(layer, b, text):
    p = f"{WORK}/{layer}_{b}_{text}.npy"
    if os.path.exists(p):
        return np.load(p)
    img, off = I.load(layer)
    _, x, ids, w, _ = inputs(layer, b, text)
    x, w = x.astype(np.float64), w.astype(np.float64)

    def one(cb):
        c, k = cb
        bank, out = img[c, :, k].reshape(-1), np.zeros(x.shape)
        for e in np.unique(ids):
            r, u, j = np.nonzero(ids == e)
            raw = np.array(bank[off["expert_base"] + e * EXPERT :][:EXPERT])
            gu = decode(raw[: 144 * 576].reshape(144, 576), "bfp4", 32)[0].reshape(48, 3, 32, 32).transpose(0, 2, 1, 3).reshape(1536, 3, 2, 16)
            dn = decode(raw[144 * 576 :].reshape(144, 288), "bfp4", 16)[0].reshape(12, 3, 4, 16, 32).transpose(1, 3, 0, 2, 4).reshape(48, 1536)
            h = (x[r, u] @ gu.reshape(1536, 96)).reshape(-1, 3, 2, 16)
            gate, up = np.minimum(h[:, :, 0].reshape(-1, 48), 10), np.clip(h[:, :, 1].reshape(-1, 48), -10, 10)
            out[r, u] += (gate / (1 + np.exp(-gate)) * up * w[r, u, j][:, None]) @ dn
        return out

    with ThreadPoolExecutor(6) as ex:
        s = list(ex.map(one, [(c, k) for c in range(4) for k in range(8)]))
    s = np.stack(s).reshape(4, 8, *x.shape)
    os.makedirs(WORK, exist_ok=True)
    np.save(p, s)
    return s


def bf16(x):
    """round to nearest even"""
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def faces(x):
    """[..., b, 32 n] -> tiles of b rows, two faces each, flat"""
    b, n = x.shape[-2], x.shape[-1] // 32
    return np.moveaxis(x.reshape(*x.shape[:-1], n, 2, 16), -4, -2).reshape(*x.shape[:-2], -1)


def run(layer, b, slot, text, fly):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh, noc
    from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores

    img, off = I.load(layer)
    tok, x, ids, w, gold = inputs(layer, b, text)
    want = ref(layer, b, text)
    nr = ROUNDS[b]
    W = w_cores()
    wl = [c for bank in W for c, _ in bank]
    cores = crs(wl)
    xt = faces(bf16(x)).reshape(nr, -1)
    idw = np.concatenate([ids.astype(np.uint16).reshape(nr, -1), w.astype(np.float32).reshape(nr, -1).view(np.uint16)], 1)
    x_step, in_step, out_step, meta_step = xt.shape[1] * 2, (idw.shape[1] * 2 + 63) // 64 * 64, 48 * b * 128, 16 + 64 * b * 4 + 48
    idw = np.pad(idw, ((0, 0), (0, in_step // 2 - idw.shape[1])))
    with mesh() as m:
        t0 = time.time()
        T, D = torch.from_numpy, ttnn.DRAM_MEMORY_CONFIG
        wt = ttnn.from_torch(T(np.array(img).reshape(4, 1, -1, BURST).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=D, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
        print(f"RES upload {time.time() - t0:.1f} s", flush=True)

        def l1(a):  # u32 [words], the same on all cores of all chips
            a = np.broadcast_to(a.reshape(1, 1, 1, -1), (1, 1, 32, a.size))
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(cores, [1, a.shape[-1]], ttnn.ShardOrientation.ROW_MAJOR))
            return ttnn.from_torch(T(np.array(a).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))

        z = lambda n: np.zeros(n // 4, np.uint32)
        tx, ti, to = l1(np.ascontiguousarray(xt).view(np.uint32)), l1(np.ascontiguousarray(idw).view(np.uint32)), l1(z(nr * out_step))
        tr, tm, tf, ts = l1(z(SLOTS * BURST + APRON)), l1(z(nr * meta_step)), l1(z(128)), l1(z(nr * 128))
        bufs = [wt, tx, ti, to, tr, tm, tf, ts]
        A = lambda t: t.buffer_address()

        def cb(i, dt, tile, pages=2):
            s = ttnn.Tile(tile).get_tile_size(dt)
            return ttnn.CBDescriptor(total_size=s * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=s, tile=ttnn.TileDescriptor(ttnn.Tile(tile)))])

        cbs = [cb(2, ttnn.bfloat4_b, (32, 32)), cb(4, ttnn.bfloat16, (b, 32)), cb(6, ttnn.float32, (b, 32)), cb(9, ttnn.bfloat4_b, (32, 16)), cb(10, ttnn.float32, (32, 32), 1),
               ttnn.CBDescriptor(total_size=16 * SLOTS, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=8, data_format=ttnn.uint32, page_size=16)])]  # fmt: skip
        P, N, K = ttnn.DataMovementProcessor, ttnn.NOC, ttnn.KernelDescriptor
        ks, xy = [], [noc(m, c) for c in wl]
        F = K.SourceType.FILE_PATH
        for n in (0, 1):
            mine = [k for k in range(32) if W[k // 4][k % 4][1] == n]
            ra, rf = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for k in mine:
                cx, cy = wl[k]
                ra[cx][cy] = [k // 4, k % 4, A(tr), A(tf), A(ts), nr, slot, A(ti), in_step, A(tm), meta_step] + [A(wt) + off["expert_base"]] * nr
                rf[cx][cy] = [A(tf), nr, k, A(ts), *xy[0]]
            cfg = lambda risc, no: ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[N.NOC_0, N.NOC_1][no])
            at = crs([wl[k] for k in mine])
            ks.append(K(kernel_source=KD + "x_reader.cpp", source_type=F, core_ranges=at, compile_time_args=[8, SLOTS, APRON, fly, b], runtime_args=ra, config=cfg(1 - n, n)))
            ks.append(K(kernel_source=KD + "x_feed.cpp", source_type=F, core_ranges=at, compile_time_args=[], runtime_args=rf, common_runtime_args=[32] + [v for p in xy for v in p], config=cfg(n, 1 - n)))
        ks.append(K(kernel_source=KD + "x_compute.cpp", source_type=F, core_ranges=cores, compile_time_args=[8, SLOTS, b, STAGES], defines=[("X_PHASE", os.environ.get("PHASE", "2"))], runtime_args=ttnn.RuntimeArgs(),
                    common_runtime_args=[A(tr), nr, A(tx), x_step, A(to), out_step, A(tm), meta_step, A(tf), A(ts), slot],
                    config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True)))  # fmt: skip
        ttnn.generic_op(bufs, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        ttnn.synchronize_device(m)
        back = lambda t: np.stack([ttnn.to_torch(s).numpy().reshape(32, -1) for s in ttnn.get_device_tensors(t)])
        got = back(to).view(np.float32).reshape(4, 32, nr, 48, 2, b, 16)
        res = (back(ts).astype(np.int64) & 0xFFFFFFFF).reshape(4, 32, nr, 32)
    got = got.transpose(0, 1, 2, 5, 3, 4, 6).reshape(4, 32, nr, b, 1536).astype(np.float64)
    print(f"RES crc of all partial sums {zlib.crc32(np.ascontiguousarray(got)):08x}")
    if STAGES:  # the last expert of every round and core
        s = np.stack([res[..., 10] - res[..., 9], res[..., 11] - res[..., 10], res[..., 7] - res[..., 11], res[..., 7] - res[..., 9]], -1)
        print(f"RES STAGES users {b}, cycles per expert, median and max over cores: gate|up {np.median(s[..., 0]):.0f} {s[..., 0].max()}, activation and pack {np.median(s[..., 1]):.0f} {s[..., 1].max()},"
              f" down {np.median(s[..., 2]):.0f} {s[..., 2].max()}, all {np.median(s[..., 3]):.0f} {s[..., 3].max()}; reads at a 32nd of 512 GB/s {EXPERT * 32 / 512 * 1.35:.0f}")  # fmt: skip
    fails = report(got, res, want, gold, ids, layer, b, slot)
    print("RES", "FAIL" if fails else "PASS", fails)
    sys.exit(bool(fails))


def report(got, res, want, gold, ids, layer, b, slot):
    nr, fails = got.shape[2], []
    if not np.isfinite(got).all():
        fails.append("not finite")
    rel = lambda a, r: np.linalg.norm(a - r, axis=-1) / np.linalg.norm(r, axis=-1)
    bank = rel(got.reshape(4, 8, 4, nr, b, 1536).sum(2), want)
    total = got.sum((0, 1))
    e_k, e_g, e_q = rel(total, want.sum((0, 1))), rel(total, gold), rel(want.sum((0, 1)), gold)
    print(f"RES kernels against the same math on the dequantised weights: mean {e_k.mean():.2e} max {e_k.max():.2e}; per bank max {bank.max():.2e}")
    print(f"RES against moe_sum: device mean {e_g.mean():.3e} max {e_g.max():.3e}; the dequantised weights alone mean {e_q.mean():.3e} max {e_q.max():.3e}")
    if not e_k.max() < 5e-3:
        fails.append("kernel error")
    us = lambda v: v / 1350
    go = res[..., 6:7]
    t = us(res[..., [0, 1, 3, 2, 7]] - go)  # ids seen, first burst, table built, last burst, partial sums done
    for r in range(nr):
        u = assign(ids[r])
        for k in range(32):
            if (res[:, k, r, 4] != len(u[k % 4])).any() or (res[:, k, r, 5] != sum(map(len, u))).any():
                fails.append(f"assignment round {r} core {k}")
        n = [len(q) for q in u]
        floor = sum(n) * EXPERT * 8 / 512e3
        end = t[:, :, r, 4].max(1)
        print(f"RES round {r}: union {sum(n)}, per reader {n}; floor {floor:.1f} us, done {np.round(end, 1).tolist()} = {end.max() / floor:.3f}x"
              f" | mean/max over cores: first burst {t[:, :, r, 1].mean():.2f}/{t[:, :, r, 1].max():.2f}, table {t[:, :, r, 2].mean():.2f}/{t[:, :, r, 2].max():.2f},"
              f" last burst {t[:, :, r, 3].mean():.2f}/{t[:, :, r, 3].max():.2f}, last burst to done {(t[:, :, r, 4] - t[:, :, r, 3]).mean():.2f}/{(t[:, :, r, 4] - t[:, :, r, 3]).max():.2f},"
              f" compute waits for data {us(res[:, :, r, 8]).mean():.2f}")  # fmt: skip
        by = t[:, :, r, 4].reshape(4, 8, 4)
        if r == 0:
            print("RES   done by reader, mean over chips and banks:", np.round(by.mean((0, 1)), 2).tolist(), "by bank:", np.round(by.mean((0, 2)), 2).tolist())
    f = np.array([sum(map(len, assign(ids[r]))) for r in range(nr)]) * EXPERT * 8 / 512e3
    ends = t[..., 4].max(1)
    print(f"RES SUMMARY layer {layer} users {b} slot {slot}: done {ends.max(0).mean():.1f} us mean, {ends.max():.1f} max; ratio to floor mean {(ends.max(0) / f).mean():.3f} max {(ends.max(0) / f).max():.3f}; kernel error max {e_k.max():.1e}, moe_sum error max {e_g.max():.1e}")
    return fails


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "ref":
        for b in (1, 16):
            t0 = time.time()
            s = ref(int(a[1]), b, a[2] if len(a) > 2 else "reason")
            print(b, s.shape, f"{time.time() - t0:.0f} s")
    else:
        run(int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 0, a[4] if len(a) > 4 else "reason", int(a[5]) if len(a) > 5 else 3)
