"""Prefill, experts stage: T real tokens with their real routes through one layer's experts, on all chips.

  python tests/test_p_experts.py ref 2 2048 mixed4k          host: the same math on the dequantised weights, cached under work/
  python tests/test_p_experts.py run 2 2048 mixed4k [cap] [slots]      device (through tools/djob.sh)
  python tests/test_p_experts.py many 2 mixed4k T:cap:slots:in:out,... [times]   the same for several, on one opening of the boards;
                                                    in, out: blocks of 32 rows that the row-major buffers of a worker hold (1, 1)
Errors per token: against that reference (what the kernels add) and against the golden moe_sum (bfp4 included)."""
import contextlib, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.tests.test_image import decode
from models.autoports.tencent_hy4_1_flash.tt.prefill.place import send_nocs
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

KD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt/kernels/")
WORK = "/home/ttuser/bringup-hy41-opus56/work/xref"
EXPERT, NI, NR, NHOME, SLOTS = 124416, 32, 32, 110, 3
PLACE = os.environ.get("PLACE", "model")  # NoC the readers forward on: model (tt/prefill/place.py), 0 (all on NoC 0)
COMPUTE = os.environ.get("COMPUTE", "p_x_c2.cpp")
IDS, WTS, COORD, C_ONE, XH = 0xC000, 0xE000, 0x7400, 0x60, 0x12000


def inputs(layer, T, text):
    g = Golden(text)
    return [g.stage(layer, n)[:T].float().numpy() if n != "top_ids" else g.stage(layer, n)[:T].numpy() for n in ("moe_in", "top_ids", "top_w", "moe_sum")]


def ref(layer, T, text):
    """[chip, token, 1536]"""
    p = f"{WORK}/p_{layer}_{T}_{text}.npy"
    if os.path.exists(p):
        return np.load(p)
    img, off = I.load(layer)
    x, ids, w, _ = inputs(layer, T, text)
    use = [np.nonzero(ids == e) for e in range(512)]

    def one(cb):
        c, k = cb
        bank, out = img[c, :, k].reshape(-1), np.zeros((T, 1536), np.float32)
        for e, (t, j) in enumerate(use):
            if len(t) == 0:
                continue
            raw = np.array(bank[off["expert_base"] + e * EXPERT :][:EXPERT])
            gu = decode(raw[: 144 * 576].reshape(144, 576), "bfp4", 32)[0].reshape(48, 3, 32, 32).transpose(0, 2, 1, 3).reshape(1536, 96).astype(np.float32)
            dn = decode(raw[144 * 576 :].reshape(144, 288), "bfp4", 16)[0].reshape(12, 3, 4, 16, 32).transpose(1, 3, 0, 2, 4).reshape(48, 1536).astype(np.float32)
            h = (x[t] @ gu).reshape(-1, 3, 2, 16)
            gate, up = np.minimum(h[:, :, 0].reshape(-1, 48), 10), np.clip(h[:, :, 1].reshape(-1, 48), -10, 10)
            out[t] += (gate / (1 + np.exp(-gate)) * up * w[t, j][:, None]) @ dn
        return out

    with ThreadPoolExecutor(6) as ex:
        s = np.stack(list(ex.map(one, [(c, k) for c in range(4) for k in range(8)]))).reshape(4, 8, T, 1536).sum(1)
    os.makedirs(WORK, exist_ok=True)
    np.save(p, s)
    return s


def bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def run(layer, T, text, cap, SLOTS, rows_in=1, rows_out=1, m=None):
    rounds = 1
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh, noc
    from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores

    img, off = I.load(layer)
    x, ids, w, gold = inputs(layer, T, text)
    want = ref(layer, T, text)
    W = w_cores()
    readers = [c for bank in W for c, _ in bank]
    home = [(i, j) for j in range(10) for i in range(11)]
    workers = [c for c in home if c not in readers]
    send = send_nocs(readers, workers) if PLACE == "model" else [0] * 32
    nw, per = len(workers), -(-T // NHOME)
    PACC = XH + per * 3072
    PINB = PACC + (T // NR) * 6144
    size = PINB + 32 * 3072 + 512
    PRING = PACC  # workers: their weight slots, where the readers have sums and inbox
    size = max(size, PRING + SLOTS * EXPERT)
    with contextlib.nullcontext(m) if m else mesh() as m:
        TT, xy = torch.from_numpy, {c: noc(m, c) for c in home}
        wt = ttnn.from_torch(TT(np.array(img).reshape(4, 1, -1, 16384).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
        l1 = np.zeros((NHOME, size), np.uint8)
        put = lambda i, at, a: l1[i].__setitem__(slice(at, at + a.nbytes), np.ascontiguousarray(a).reshape(-1).view(np.uint8))
        co = np.array([xy[c][0] | xy[c][1] << 8 for c in home + readers + workers], np.uint32)
        xb = bf16(x)
        n = T // NI
        for i, c in enumerate(home):
            put(i, COORD, co)
            put(i, C_ONE, np.array([1], np.uint32))
            put(i, XH, xb[i::NHOME]) if i < T else None
            if c in workers and workers.index(c) < NI:
                k = workers.index(c)
                put(i, IDS, ids[k * n : (k + 1) * n].astype(np.uint16))
                put(i, WTS, w[k * n : (k + 1) * n].astype(np.float32))
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(home), [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR))
        cw, cr = crs(workers), crs(readers)

        def cb(cores, bufs, pages):  # bufs [(index, format, tile)], pages of the first
            f = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=ttnn.Tile(t).get_tile_size(d), tile=ttnn.TileDescriptor(ttnn.Tile(t))) for i, d, t in bufs]
            return ttnn.CBDescriptor(total_size=f[0].page_size * pages, core_ranges=cores, format_descriptors=f)

        H, F, B4 = ttnn.bfloat16, (32, 32), ttnn.bfloat4_b
        cbs = [cb(cw, [(0, H, F)], 48 * rows_in), cb(cw, [(1, H, F)], cap // 32 * 48), cb(cw, [(5, H, F)], cap // 32 * 48), cb(cw, [(7, H, F)], 48 * rows_out),
               cb(cw, [(2, B4, F)], 1), cb(cw, [(9, B4, (32, 16))], 2), cb(cw, [(10, H, F)], 4), cb(cr, [(1, H, (16, 32))], 1), cb(cr, [(2, ttnn.float32, (16, 32))], 1),
               ttnn.CBDescriptor(total_size=16 * 16384, core_ranges=cr, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=16384)])]  # fmt: skip
        defs = [(k, str(v)) for k, v in dict(PT=T, PCAP=cap, PNI=NI, PW=nw, PSLOTS=SLOTS, PXH=XH, PACC=PACC, PINB=PINB, PRING=PRING).items()]
        P, N, K = ttnn.DataMovementProcessor, ttnn.NOC, ttnn.KernelDescriptor
        cfg = lambda risc, no: ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[N.NOC_0, N.NOC_1][no])
        comp = lambda: ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True)

        def program(base):
            ks = []

            def kern(src, cores, config, rt, common):
                ra = ttnn.RuntimeArgs()
                for (a, b), v in rt.items():
                    ra[a][b] = v
                ks.append(K(kernel_source=KD + src, source_type=K.SourceType.FILE_PATH, core_ranges=cores, compile_time_args=[], defines=defs, runtime_args=ra, common_runtime_args=common, config=config))

            kern("p_x_work.cpp", cw, cfg(1, 0), {c: [i] for i, c in enumerate(workers)}, [base, *xy[home[0]], *xy[home[-1]]])
            kern("p_x_out.cpp", cw, cfg(0, 1), {}, [base])
            kern(COMPUTE, cw, comp(), {}, [base])
            reads = [W[k // 4][k % 4][1] for k in range(32)]
            for no in (0, 1):
                for same in (True, False):
                    mine = [k for k in range(32) if reads[k] == no and (send[k] == no) == same]
                    if not mine:
                        continue
                    at, ra = crs([readers[k] for k in mine]), {readers[k]: [k // 4, k % 4] for k in mine}
                    common = [base, wt.buffer_address() + off["expert_base"]]
                    if same:
                        kern("p_x_serve.cpp", at, cfg(1 - no, no), ra, common)
                    else:
                        kern("p_x_read.cpp", at, cfg(1 - no, no), ra, common)
                        kern("p_x_send.cpp", at, cfg(no, 1 - no), {}, [base])
            kern("p_x_add.cpp", cr, comp(), {c: [len(range(k, T, NR)) * 16] for k, c in enumerate(readers)}, [base])
            return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

        crcs, fails = set(), []
        for rd in range(rounds):
            t = ttnn.from_torch(TT(l1.view(np.int32).copy()), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
            ttnn.generic_op([wt, t], program(t.buffer_address()))
            ttnn.synchronize_device(m)
            out = np.stack([ttnn.to_torch(s).numpy().reshape(NHOME, -1).view(np.uint8) for s in ttnn.get_device_tensors(t)])
            ttnn.deallocate(t)
            print(f"RES slots {SLOTS}, L1 block {size // 1024} KB")
            fails += report(out, want, gold, T, home, readers, workers, PACC, cap, layer, text)
        ttnn.deallocate(wt)
        m.clear_program_cache()  # the next case may differ in buffers only
    return fails


def w_noc():
    from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores

    return [[n for _, n in bank] for bank in w_cores()]


def report(out, want, gold, T, home, readers, workers, PACC, cap, layer, text):
    fails = []
    got = np.zeros((4, T, 1536), np.float32)
    for k, c in enumerate(readers):
        a = out[:, home.index(c), PACC : PACC + len(range(k, T, NR)) * 6144]
        got[:, k::NR] = np.ascontiguousarray(a).view(np.float32).reshape(4, -1, 1536)
    rel = lambda a, r: np.linalg.norm(a - r, axis=-1) / np.linalg.norm(r, axis=-1)
    if not np.isfinite(got).all():
        fails.append("not finite")
    chip, total, wsum = rel(got, want), got.astype(np.float64).sum(0), want.astype(np.float64).sum(0)
    e_k, e_g, e_q = rel(total, wsum), rel(total, gold), rel(wsum, gold)
    print(f"RES kernels against the same math on the dequantised weights: mean {e_k.mean():.2e} max {e_k.max():.2e}; per chip max {chip.max(1).round(5).tolist()}; tokens over 1e-2: {(e_k > 1e-2).sum()}")
    print(f"RES against moe_sum: device mean {e_g.mean():.3e} max {e_g.max():.3e}; the dequantised weights alone mean {e_q.mean():.3e} max {e_q.max():.3e}")
    if not e_k.max() < 1e-2:
        fails.append("kernel error")
    st = np.ascontiguousarray(out[:, :, 0x100:0x200]).view(np.uint32).reshape(4, NHOME, 64).astype(np.int64)
    sw, sr = st[:, [home.index(c) for c in workers]], st[:, [home.index(c) for c in readers]]
    us = lambda v: v / 1350
    t0 = sw[:, :, 0].min(1)[:, None]
    f = lambda v: f"{v.mean():.0f}/{v.max():.0f}"
    end = np.maximum(us(sr[:, :, 18] - t0).max(1), us(sw[:, :, 8] - t0).max(1))
    print(f"RES us, mean/max over cores and chips: ids sorted {f(us(sw[:, :, 1] - t0))}, task list {f(us(sw[:, :, 2] - t0))}, first slice {f(us(sw[:, :, 10] - t0))}, last slice used {f(us(sw[:, :, 12] - t0))},"
          f" readers done {f(us(sr[:, :, 16] - t0))}, adders done {f(us(sr[:, :, 18] - t0))}, adders idle {f(us(sr[:, :, 19]))}")  # fmt: skip
    print(f"RES   tasks {sw[0, 0, 6]}, per worker {sw[:, :, 4].min()}-{sw[:, :, 4].max()}, compute waits for weights {f(us(sw[:, :, 11]))}, gather {f(us(sw[:, :, 5]))}, send {f(us(sw[:, :, 9]))}; slices per reader {sr[:, :, 17].min()}-{sr[:, :, 17].max()}")
    print("RES   compute, us: " + ", ".join(f"{a} {f(us(sw[:, :, 28 + i]))}" for i, a in enumerate(("no inputs", "tilize", "slices", "output")))
          + f"; {sw[0, :, 32].sum()} units of 32 rows, {us(sw[:, :, 30].sum() / sw[:, :, 32].sum()) / 8:.2f} us per slice and unit")  # fmt: skip
    names = ("no request", "ring full", "DRAM only", "sending")
    n1 = np.array([n for bank in w_noc() for n in bank])
    for no in (0, 1):
        q = sr[:, n1 == no]
        print(f"RES   readers on NoC {no}, us: " + ", ".join(f"{a} {f(us(q[:, :, i]))}" for a, i in zip(names, (20, 21, 22, 24))) + f"; list to end {f(us(q[:, :, 16] - q[:, :, 23]))}")
    print("RES   sending per reader, us (mean of chips): " + " ".join(f"{c[0]},{c[1]}/n{n1[k]}:{us(sr[:, k, 24]).mean():.0f}" for k, c in enumerate(readers)))
    reads = sw[0, 0, 6] * 8 * EXPERT
    print(f"RES SUMMARY layer {layer} {text} T {T} cap {cap}: {end.max():.0f} us (chips {end.round().astype(int).tolist()}), {reads / end.max() / 1e3:.0f} GB/s read; error max {e_k.max():.1e}", flush=True)
    return fails


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "many":
        from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

        fails = []
        with mesh() as m:
            for i in range(int(a[4]) if len(a) > 4 else 1):
                for c in a[3].split(","):
                    T, cap, slots, r, w = (int(v) for v in c.split(":"))
                    print(f"RES --- {T} tokens, cap {cap}, {slots} slots, blocks in {r}, out {w}", flush=True)
                    fails += [(c, i, f) for f in run(int(a[1]), T, a[2], cap, slots, r, w, m)]
        print("RES", "FAIL" if fails else "PASS", fails)
        sys.exit(bool(fails))
    layer, T, text = int(a[1]), int(a[2]), a[3]
    if a[0] == "ref":
        t0 = time.time()
        s = ref(layer, T, text)
        e = np.linalg.norm(s.sum(0) - inputs(layer, T, text)[3], axis=-1) / np.linalg.norm(s.sum(0), axis=-1)
        print(s.shape, f"{time.time() - t0:.0f} s, against moe_sum mean {e.mean():.3f}")
    else:
        fails = run(layer, T, text, int(a[4]) if len(a) > 4 else 96, int(a[5]) if len(a) > 5 else SLOTS)
        print("RES", "FAIL" if fails else "PASS", fails)
        sys.exit(bool(fails))
