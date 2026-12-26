"""Prefill, 2D matmul on the weights of the decode image: T real tokens, all chips, against the same product on the dequantised
weights and against the golden.   python -m ...tests.test_p_mm layer T text set [fidelity]      set: attn, mlp (tools/djob.sh)"""
import sys, time
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.tests.dequant import matrix
from models.autoports.tencent_hy4_1_flash.tests.test_p_experts import KD, bf16
from models.autoports.tencent_hy4_1_flash.tt.prefill.plan import COLS, ROWS, plan
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L

TAB, LIST, XYS, HOME = 0x800, 0x200, 0x700, 0x4000
KB = 6
# set -> golden input, {segment: (golden output, HF outputs per chip, HF outputs)}
SETS = {"attn": ("attn_in", {"gate": ("attn_gate", 4096, 16384), "q_a": ("q_a", None, 1024), "kv_a": (None, None, 576)}),
        "mlp": ("moe_norm_in", {"router": ("router_logits", 128, 512), "pre": ("moe_in", 384, 1536), "shared_gu": (None, 768, 3072)})}  # fmt: skip


def tiles(x):
    """[rows, cols] -> [tile rows, tile cols, 1024] in face order"""
    r, c = x.shape[0] // 32, x.shape[1] // 32
    return x.reshape(r, 2, 16, c, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(r, c, 1024)


def untile(t):
    r, c = t.shape[:2]
    return t.reshape(r, c, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(r * 32, c * 32)


def main(layer, T, text, which, fid):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh, noc

    img, off = I.load(layer)
    g = Golden(text)
    src, segs = SETS[which]
    h = (g.stage(layer, src) if src != "moe_norm_in" else moe_norm_in(g, layer))[:T].float().numpy()
    P, steps = plan(layer, list(segs), KB, off)
    nc, cols = max(len(c) for c, _, _ in P), max(len(c) for _, c, _ in P)
    in1 = max(b for _, _, b in P)
    R = T // 32
    per = -(-R // COLS)
    rows = [max(0, min(per, R - x * per)) for x in range(COLS)]
    OUT = HOME + -(-steps // ROWS) * per * KB * 2048
    size = OUT + per * cols * 4096
    home = [(x, y) for y in range(ROWS) for x in range(COLS)]
    ht = bf16(tiles(h))
    with mesh() as m:
        TT, xy = torch.from_numpy, {c: noc(m, c) for c in home}
        wt = ttnn.from_torch(TT(np.array(img).reshape(4, 1, -1, 16384).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
        l1 = np.zeros((110, size), np.uint8)

        def put(i, at, a):
            a = np.ascontiguousarray(a)
            l1[i, at : at + a.nbytes] = a.reshape(-1).view(np.uint8)

        for i, (x, y) in enumerate(home):
            ch = P[y][0]
            put(i, LIST, np.array([[c.ofs, c.ct, c.kn, c.kofs, c.col, c.fmt == "bf16", c.first, c.cofs | c.stride << 8] for c in ch], np.uint32))
            reads = [(s, b | a // 64 << 3, c.bytes, c.ofs) for s in range(steps) for j, c in enumerate(ch) for b, a in [c.addr[s]] if (j + s * len(ch)) % COLS == x]
            put(i, TAB, np.array([(len(reads), 0, 0, 0)] + reads, np.uint32))
            put(i, XYS, np.array([xy[x, j][1] for j in range(ROWS)], np.uint32))
            blk = [ht[x * per : x * per + rows[x], s * KB : s * KB + KB] for s in range(steps) if s % ROWS == y]
            if blk and rows[x]:
                put(i, HOME, np.stack(blk))
        assert TAB + 16 * (1 + max(sum((j + s * len(P[y][0])) % COLS == x for s in range(steps) for j in range(len(P[y][0]))) for x, y in home)) <= HOME
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(home), [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR))
        t = ttnn.from_torch(TT(l1.view(np.int32).copy()), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
        full = crs(home)

        def cb(i, d, page, pages):
            return ttnn.CBDescriptor(total_size=page * pages, core_ranges=full, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=page, tile=ttnn.TileDescriptor(ttnn.Tile((32, 32))))])

        cbs = [cb(0, ttnn.bfloat16, per * KB * 2048, 2), cb(1, ttnn.uint32, in1, 2), cb(2, ttnn.bfloat8_b, 1088, 1), cb(3, ttnn.bfloat16, 2048, 1), cb(4, ttnn.bfloat16, 2048, 1), cb(5, ttnn.float32, 4096, 1)]
        defs = [(k, str(v)) for k, v in dict(M_STEPS=steps, M_KB=KB, M_NC=nc, M_ROWS=per, M_COLS=cols, M_HOME=HOME, M_OUT=OUT).items()]
        B, N, Pr, K = t.buffer_address(), ttnn.NOC, ttnn.DataMovementProcessor, ttnn.KernelDescriptor
        ks = []

        def kern(src, config, rt, common, cores=full):
            ra = ttnn.RuntimeArgs()
            for (a, b), v in rt.items():
                ra[a][b] = v
            ks.append(K(kernel_source=KD + src, source_type=K.SourceType.FILE_PATH, core_ranges=cores, compile_time_args=[], defines=defs, runtime_args=ra, common_runtime_args=common, config=config))

        kern("p_m_w.cpp", ttnn.DataMovementConfigDescriptor(processor=Pr.RISCV_1, noc=N.NOC_0), {(x, y): [len(P[y][0]), xy[0, y][0], xy[0, y][1], xy[10, y][0]] for x, y in home}, [B, wt.buffer_address()])
        kern("p_m_h.cpp", ttnn.DataMovementConfigDescriptor(processor=Pr.RISCV_0, noc=N.NOC_1), {(x, y): [y, rows[x], xy[x, 0][0], xy[x, 9][1], xy[x, 0][1]] for x, y in home}, [B])  # NoC 1 counts down
        kern("p_m_c.cpp", ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False, fp32_dest_acc_en=True), {(x, y): [len(P[y][0]), rows[x]] for x, y in home}, [B])
        for _ in range(1):
            ttnn.generic_op([wt, t], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        ttnn.synchronize_device(m)
        out = np.stack([ttnn.to_torch(s).numpy().reshape(110, -1).view(np.uint8) for s in ttnn.get_device_tensors(t)])
    fails = []
    for seg, (gold, pc, n) in segs.items():
        got = np.zeros((4, T, n if pc is None else pc), np.float32)
        for x, y in home:
            if not rows[x]:
                continue
            o = np.ascontiguousarray(out[:, home.index((x, y)), OUT:]).view(np.float32)[:, : per * cols * 1024].reshape(4, per, cols, 1024)[:, : rows[x]]
            for j, (s, hf) in enumerate(P[y][1]):
                if s == seg:
                    for c in range(4):
                        u, tr = untile(o[c, :, j : j + 1]), slice(x * per * 32, (x * per + rows[x]) * 32)
                        if seg == "shared_gu":  # 16 gate, 16 up columns; here [gate | up] of the chip's 384
                            got[c, tr, hf : hf + 16], got[c, tr, 384 + hf : 384 + hf + 16] = u[:, :16], u[:, 16:]
                        else:
                            got[c, tr, hf : hf + 32] = u
        full_out = got[0] if pc is None else np.concatenate(list(got), 1)
        if seg == "shared_gu":
            full_out = np.concatenate([got[:, :, :384].transpose(1, 0, 2).reshape(T, -1), got[:, :, 384:].transpose(1, 0, 2).reshape(T, -1)], 1)
        same = pc is not None or (got == got[:1]).all()
        W = matrix(layer, seg, (n, 3072))
        want = h @ W.T
        rel = lambda a, r: np.linalg.norm(a - r, axis=-1) / np.linalg.norm(r, axis=-1)
        e = rel(full_out, want)
        s = f"RES {seg}: against the dequantised weights mean {e.mean():.2e} max {e.max():.2e}; chips equal {same}"
        if gold:
            gd = g.stage(layer, gold)[:T].float().numpy().reshape(T, -1)
            f = (lambda v: 1 / (1 + np.exp(-v))) if seg == "gate" else (lambda v: v)  # this golden is behind the sigmoid
            if gd.shape == want.shape:
                s += f"; against the golden {rel(f(full_out), gd).mean():.2e}, weights alone {rel(f(want), gd).mean():.2e}"
        print(s)
        if not (np.isfinite(full_out).all() and e.max() < 2e-2 and same):
            fails.append(seg)
    st = np.ascontiguousarray(out[:, :, 0x100:0x120]).view(np.uint32).reshape(4, 110, 8).astype(np.int64)
    t0 = st[:, :, 0].min(1)[:, None]
    tm = sum(c.ct * c.kn for ch, _, _ in P for c in ch) * steps * R
    ph = {"HiFi4": 4, "HiFi3": 3, "HiFi2": 2, "LoFi": 1}[fid]
    end = (st[:, :, 4] - t0).max(1) / 1350
    floor = tm * 16 * ph / 110 / 1350
    print(f"RES SUMMARY {which} layer {layer} T {T} {fid}: {end.max():.0f} us, FPU floor {floor:.0f} us, {floor / end.max():.2f} of it; {nc} chunks per step, {cols} columns; first step {(st[:, :, 2] - t0).mean() / 1350:.1f} us;"
          f" compute waits {st[:, :, 3].mean() / 1350:.0f}/{st[:, :, 3].max() / 1350:.0f}", flush=True)  # fmt: skip
    print("RES", "FAIL" if fails else "PASS", fails)
    sys.exit(bool(fails))


def moe_norm_in(g, layer):
    return g.stage(layer, "ffn_in")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), a[2], a[3], a[4] if len(a) > 4 else "HiFi4")
