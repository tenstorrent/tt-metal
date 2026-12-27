"""Prefill, experts stage: T real tokens with their real routes through one layer's experts, on all chips.

  python tests/test_p_experts.py ref 2 2048 mixed4k          host: the same math on the dequantised weights, cached under work/
  python tests/test_p_experts.py run 2 2048 mixed4k [cap] [slots]      device (through tools/djob.sh)
  python tests/test_p_experts.py many 2 mixed4k T:cap:slots:in:out,... [times]   the same for several, on one opening of the boards;
                                                    in, out: blocks of 32 rows that the row-major buffers of a worker hold (1, 1);
                                                    with :arena the circular buffers lie in the block, as in the chain,
                                                    with :second the tokens are those from 2048 on, with :MIX=79 the task list
                                                    has large and small tasks in turns (frame.py MIX)
  python tests/test_p_experts.py scaled 8,1 2048 mixed4k [1,2,4] [6] [cap] [slots]   device: the routing weights times each factor, two
                                                    runs of each, for each X_BIG of p_x_add.cpp. The adders are exact, so free of order,
                                                    below 8 (6) and 16 (12): are the bits of both runs the same, and are the values
                                                    right? Layer 8 has the largest contributions, layer 1 the smallest. Fails too if none
                                                    in layer 8 reached 2 (counted by the host's math)
  python tests/test_p_experts.py double 2,8 mixed4k [6]     device: two chunks of 2048 against one of 4096, buffers in the block, as served
                                                    and with MIX=79 (p_x_work.cpp), so many rounds in turns; for the first layer also 512
                                                    tokens in both orders. Differences round by round, mean and standard error
Errors per token: against that reference (what the kernels add) and against the golden moe_sum (bfp4 included)."""
import contextlib, os, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.tests.test_image import decode
from models.autoports.tencent_hy4_1_flash.tt.prefill.place import send_nocs
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

KD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt/kernels/")
WORK = "/home/ttuser/bringup-hy41-opus56/work/xref"
EXPERT, NI, NR, NHOME, SLOTS = 124416, 32, 32, 110, 3
BITS, TOOK = {}, []  # case -> checksum of its first run; us of every run, the slowest chip
PLACE = os.environ.get("PLACE", "model")  # NoC the readers forward on: model (tt/prefill/place.py), 0 (all on NoC 0)
COMPUTE = os.environ.get("COMPUTE", "p_x_c2.cpp")
IDS, WTS, COORD, C_ONE, XH = 0xC000, 0xE000, 0x7400, 0x60, 0x12000


def which():
    """stored results belong to one set of experts' weights: none in the name are the plain ones"""
    return "_" + I.RECIPE if I.RECIPE else ""


def expert(img, off, c, k, e):
    """bytes of an expert's part in bank k of chip c; reads only its pages"""
    o = off["expert_base"] + e * EXPERT
    return np.array(img[c, o // 16384 : (o + EXPERT - 1) // 16384 + 1, k]).reshape(-1)[o % 16384 :][:EXPERT]


def inputs(layer, T, text):
    """text@n: from position n on"""
    if "@" in text:
        text, at = text.split("@")
        return [v[int(at) :] for v in inputs(layer, int(at) + T, text)]
    p = f"{WORK}/in_{layer}_{text}.npz"  # layers without stored stages: computed once from the reference's residual (layer 8 has the largest sums)
    if os.path.exists(p):
        z = np.load(p)
        return [z[n][:T] for n in ("moe_in", "top_ids", "top_w", "moe_sum")]
    g = Golden(text)
    return [g.stage(layer, n)[:T].float().numpy() if n != "top_ids" else g.stage(layer, n)[:T].numpy() for n in ("moe_in", "top_ids", "top_w", "moe_sum")]


def ref(layer, T, text):
    """[chip, token, 1536]"""
    p = f"{WORK}/p_{layer}_{T}_{text}{which()}.npy"
    if os.path.exists(p):
        return np.load(p)
    if T == 4096:  # its two halves
        return np.concatenate([ref(layer, 2048, text), ref(layer, 2048, text + "@2048")], 1)
    img, off = I.load(layer)
    x, ids, w, _ = inputs(layer, T, text)
    use = [np.nonzero(ids == e) for e in range(512)]

    def one(cb):
        c, k = cb
        out = np.zeros((T, 1536), np.float32)
        for e, (t, j) in enumerate(use):
            if len(t) == 0:
                continue
            raw = expert(img, off, c, k, e)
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


def contributions(layer, T, text):
    """[chip, token, expert's place in the route]: largest |value| of what one expert adds to one token on one chip; and [chip, token]: the
    largest sum of these over the experts, a bound of every partial sum"""
    p = f"{WORK}/c_{layer}_{T}_{text}{which()}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return z["one"], z["bound"]
    img, off = I.load(layer)
    x, ids, w, _ = inputs(layer, T, text)

    def chip(c):
        one, total = np.zeros((T, ids.shape[1]), np.float32), np.zeros((T, 1536), np.float32)
        for e in np.unique(ids):
            t, j = np.nonzero(ids == e)
            y = np.zeros((len(t), 1536), np.float32)
            for k in range(8):
                raw = expert(img, off, c, k, e)
                gu = decode(raw[: 144 * 576].reshape(144, 576), "bfp4", 32)[0].reshape(48, 3, 32, 32).transpose(0, 2, 1, 3).reshape(1536, 96).astype(np.float32)
                dn = decode(raw[144 * 576 :].reshape(144, 288), "bfp4", 16)[0].reshape(12, 3, 4, 16, 32).transpose(1, 3, 0, 2, 4).reshape(48, 1536).astype(np.float32)
                h = (x[t] @ gu).reshape(-1, 3, 2, 16)
                gate, up = np.minimum(h[:, :, 0].reshape(-1, 48), 10), np.clip(h[:, :, 1].reshape(-1, 48), -10, 10)
                y += (gate / (1 + np.exp(-gate)) * up * w[t, j][:, None]) @ dn
            one[t, j] = np.abs(y).max(1)
            total[t] += np.abs(y)
        return one, total.max(1)

    with ThreadPoolExecutor(4) as ex:
        one, bound = (np.stack(v) for v in zip(*ex.map(chip, range(4))))
    np.savez(p, one=one, bound=bound)
    return one, bound


def bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def run(layer, T, text, cap, SLOTS, rows_in=1, rows_out=1, m=None, scales=(1,), keep=None, big=None, arena=False, extra=(), wt=None):
    """scales: a run for each, with the routing weights times that; keep: list that gets every run's sums; big: X_BIG of p_x_add.cpp;
    extra: more defines of the kernels, "MIX=79"; wt: the layer's weights, if they are on the boards already
    arena: the circular buffers lie in the block, where frame.py Mlp has them (4096 tokens fit only so)"""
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
    if arena:
        capt, c0 = cap // 32 * 48 * 2048, -(-(PRING + SLOTS * EXPERT) // 64) * 64
        rring = -(-(PINB + 32 * 3072 + 512) // 64) * 64
        places = {0: c0, 1: c0 + 96 * 1024, 5: c0 + 96 * 1024 + capt, 7: c0 + 96 * 1024 + 2 * capt, 10: c0 + 192 * 1024 + 2 * capt}
        assert rows_in == rows_out == 1
        size = -(-max(places[10] + 4 * 2048, rring + 16 * 16384) // 4096) * 4096
    with contextlib.nullcontext(m) if m else mesh() as m:
        TT, xy = torch.from_numpy, {c: noc(m, c) for c in home}
        own = wt is None
        wt = wt if wt is not None else ttnn.from_torch(TT(np.array(img).reshape(4, 1, -1, 16384).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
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
        def placed(l1):
            """the same buffers inside the block"""
            out = []
            for i, d in enumerate(cbs):  # the first seven are the workers'
                f = d.format_descriptors[0]
                at = places.get(f.buffer_index) if i < 7 else rring if f.buffer_index == 0 else None  # others: only the format is used
                x = ttnn.cb_descriptor_from_sharded_tensor(f.buffer_index, l1, address_offset=at or 0, total_size=d.total_size, core_ranges=d.core_ranges)
                x.format_descriptors = d.format_descriptors
                out.append(x)
            return out

        defs = [(k, str(v)) for k, v in dict(PT=T, PCAP=cap, PNI=NI, PW=nw, PSLOTS=SLOTS, PXH=XH, PACC=PACC, PINB=PINB, PRING=PRING).items()]
        defs += [tuple(d.split("=")) for d in extra]
        if big and "PX_BIG" not in open(KD + "p_x_add.cpp").read():
            assert big == 6, "this kernel has one constant, 6"
        elif big:
            defs.append(("PX_BIG", f"{big:.1f}f"))
        P, N, K = ttnn.DataMovementProcessor, ttnn.NOC, ttnn.KernelDescriptor
        cfg = lambda risc, no: ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[N.NOC_0, N.NOC_1][no])
        comp = lambda: ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True)

        def program(base, cbs):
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
        for scale in scales:
            for i, c in enumerate(workers[:NI]):
                put(home.index(c), WTS, (w[i * n : (i + 1) * n] * scale).astype(np.float32))
            t = ttnn.from_torch(TT(l1.view(np.int32).copy()), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
            ttnn.generic_op([wt, t], program(t.buffer_address(), placed(t) if arena else cbs))
            ttnn.synchronize_device(m)
            out = np.stack([ttnn.to_torch(s).numpy().reshape(NHOME, -1).view(np.uint8) for s in ttnn.get_device_tensors(t)])
            ttnn.deallocate(t)
            print(f"RES slots {SLOTS}, L1 block {size // 1024} KB")
            if keep is not None:
                keep.append(np.stack([out[:, home.index(c), PACC : PACC + (T // NR) * 6144] for c in readers], 1))
            fails += report(out, want * scale, gold * scale, T, home, readers, workers, PACC, cap, layer, text, (T, cap, SLOTS, arena, scale, big, *extra))
        if own:
            ttnn.deallocate(wt)
        m.clear_program_cache()  # the next case may differ in buffers only
    return fails


def w_noc():
    from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores

    return [[n for _, n in bank] for bank in w_cores()]


def report(out, want, gold, T, home, readers, workers, PACC, cap, layer, text, case=()):
    fails = []
    got = np.zeros((4, T, 1536), np.float32)
    for k, c in enumerate(readers):
        a = out[:, home.index(c), PACC : PACC + len(range(k, T, NR)) * 6144]
        got[:, k::NR] = np.ascontiguousarray(a).view(np.float32).reshape(4, -1, 1536)
    key, crc = (layer, text, *case), zlib.crc32(got.tobytes())  # the sums of all chips and tokens: the same bits in every run
    print(f"RES bits {crc:08x}, {'first run' if key not in BITS else 'as before' if BITS[key] == crc else 'DIFFERENT from the run before'}")
    if BITS.setdefault(key, crc) != crc:
        fails.append("other bits than the first run")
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
    # the task list as it lies in L1: the sizes in the order that the kernel promises, on every core
    li = np.ascontiguousarray(out[:, :, 0x200:0x1E00]).view(np.uint32).reshape(4, NHOME, -1)
    n = int(li[0, 0, 0])
    v = li[0, 0, 4 : 4 + n].astype(np.int64)
    big, mix = np.sort((v >> 18 & 0x1FF) - (v >> 9 & 0x1FF))[::-1], next((int(str(d)[4:]) for d in case if str(d).startswith("MIX=")), 0)
    k = max(n - (mix - 1), 0) if mix else 0  # so many in turns: largest, smallest, second largest, ..
    turns = np.empty(n, np.int64)
    turns[:k:2], turns[1:k:2], turns[k:] = big[: (k + 1) // 2], big[(k + 1) // 2 : k][::-1], big[k:]
    right = ((v >> 18 & 0x1FF) - (v >> 9 & 0x1FF) == turns).all() and (li[:, :, : 4 + n][:, :, np.r_[0, 4 : 4 + n]] == li[0, 0, np.r_[0, 4 : 4 + n]]).all()
    print(f"RES task list: {n} tasks, {k} of them in turns, sizes begin {turns[:6].tolist()}, end {turns[-3:].tolist()}: {'right' if right else 'WRONG'} on all cores")
    if not right or bool(mix) != bool(k) and n >= mix:
        fails.append("task list")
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
    TOOK.append(float(end.max()))
    print(f"RES SUMMARY layer {layer} {text} T {T} cap {cap}, experts {I.RECIPE or 'plain'}: {end.max():.0f} us (chips {end.round().astype(int).tolist()}), {reads / end.max() / 1e3:.0f} GB/s read; error max {e_k.max():.1e}", flush=True)
    return fails


def double(layers, text, rounds):
    """one chunk of 4096 against its halves, both orders of the task list"""
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

    # MIX - 1 smallest tasks at the end: one for each of the 78 workers, whatever the number of tokens
    orders, fails, means = {"as served": (), "MIX=79": ("MIX=79",)}, [], {}
    stat = lambda v: f"{np.mean(v):.0f} +- {np.std(v, ddof=1) / len(v) ** 0.5:.0f} us (rounds {[round(x) for x in v]})"
    for layer in layers:
        ref(layer, 4096, text)  # before the boards are opened
    with mesh() as m:
        for layer in layers:
            img, _ = I.load(layer)
            wt = ttnn.from_torch(torch.from_numpy(np.array(img).reshape(4, 1, -1, 16384).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
            forms = [(T, t, cap, o) for T, t, cap in [(2048, text, 96), (2048, text + "@2048", 96), (4096, text, 96)] + [(512, text, 64)] * (layer == layers[0]) for o in orders]
            us = {f: [] for f in forms}
            for i in range(rounds):
                for f in forms if i % 2 == 0 else forms[::-1]:
                    T, t, cap, o = f
                    print(f"RES --- round {i}, {T} tokens of {t}, cap {cap}, {o}", flush=True)
                    fails += [(layer, i, f, x) for x in run(layer, T, t, cap, SLOTS, m=m, arena=True, extra=orders[o], wt=wt)]
                    us[f].append(TOOK[-1])
            ttnn.deallocate(wt)
            us = {f: np.array(v) for f, v in us.items()}
            for f, v in us.items():
                print(f"RES TIME layer {layer}, {f[0]} of {f[1]}, {f[3]}: {stat(v)}")
            for o in orders:
                v = us[2048, text, 96, o] + us[2048, text + "@2048", 96, o] - us[4096, text, 96, o]
                means.setdefault(o, []).append(v.mean())
                print(f"RES SAVED layer {layer}, by the double chunk, {o}: {stat(v)}")
            for T, t, cap in [(2048, text, 96), (2048, text + "@2048", 96), (4096, text, 96)] + [(512, text, 64)] * (layer == layers[0]):
                print(f"RES SAVED layer {layer}, by MIX=79, {T} of {t}: {stat(us[T, t, cap, 'as served'] - us[T, t, cap, 'MIX=79'])}", flush=True)
    for o, v in means.items():
        print(f"RES SAVED by the double chunk, {o}, mean of layers {layers}: {np.mean(v):.0f} us")
    print("RES", "FAIL" if fails else "PASS", fails)
    sys.exit(bool(fails))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "double":
        double([int(v) for v in a[1].split(",")], a[2], int(a[3]) if len(a) > 3 else 6)
    if a[0] == "many":
        from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

        fails = []
        with mesh() as m:
            for i in range(int(a[4]) if len(a) > 4 else 1):
                for c in a[3].split(","):
                    v, text = c.split(":"), a[2]
                    (T, cap, slots, r, w), arena = (int(x) for x in v[:5]), "arena" in v[5:]
                    text += "@2048" * ("second" in v[5:])
                    print(f"RES --- {T} tokens, cap {cap}, {slots} slots, blocks in {r}, out {w}{', buffers in the block' * arena}", flush=True)
                    fails += [(c, i, f) for f in run(int(a[1]), T, text, cap, slots, r, w, m, arena=arena, extra=tuple(d for d in v[5:] if "=" in d))]
        print("RES", "FAIL" if fails else "PASS", fails)
        sys.exit(bool(fails))
    layer, T, text = int(a[1].split(",")[0]), int(a[2]), a[3]
    if a[0] == "scaled":
        from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

        factors, bigs, fails = [float(v) for v in (a[4] if len(a) > 4 else "1,2,4").split(",")], [float(v) for v in (a[5] if len(a) > 5 else "6").split(",")], []
        cap, slots = int(a[6]) if len(a) > 6 else 96, int(a[7]) if len(a) > 7 else SLOTS
        with mesh() as m:
            for layer in [int(v) for v in a[1].split(",")]:
                (one, bound), most = contributions(layer, T, text), 0
                for big in bigs:
                    sums = []
                    fails += [(layer, big, f) for f in run(layer, T, text, cap, slots, m=m, scales=[v for v in factors for _ in range(2)], keep=sums, big=big)]
                    for i, v in enumerate(factors):
                        x, y = (np.ascontiguousarray(sums[2 * i + j]).view(np.uint32) for j in (0, 1))
                        differ, n, high = int((x != y).sum()), int((one * v >= 2).sum()), np.abs(x.view(np.float32)).max()
                        print(f"RES layer {layer}, X_BIG {big:g}, weights x {v:g}: values that differ between two runs {differ} of {x.size}; contributions of 2 and more {n} of {one.size}, the largest {one.max() * v:.3g}; largest sum on a chip {high:.3g}, bound of the partial sums {bound.max() * v:.3g}", flush=True)
                        # sums below twice the power of two under X_BIG are exact; beyond that this only reports whether they repeat
                        if differ and bound.max() * v < 2 * 2 ** np.floor(np.log2(big)):
                            fails.append((layer, big, v, "bits differ"))
                most = max(most, one.max() * max(factors))
                if layer == 8 and most < 2:
                    fails.append("no contribution reached 2")
        print("RES", "FAIL" if fails else "PASS", fails)
        sys.exit(bool(fails))
    if a[0] == "ref":
        t0 = time.time()
        s = ref(layer, T, text)
        e = np.linalg.norm(s.sum(0) - inputs(layer, T, text)[3], axis=-1) / np.linalg.norm(s.sum(0), axis=-1)
        print(s.shape, f"{time.time() - t0:.0f} s, against moe_sum mean {e.mean():.3f}")
    else:
        fails = run(layer, T, text, int(a[4]) if len(a) > 4 else 96, int(a[5]) if len(a) > 5 else SLOTS)
        print("RES", "FAIL" if fails else "PASS", fails)
        sys.exit(bool(fails))
