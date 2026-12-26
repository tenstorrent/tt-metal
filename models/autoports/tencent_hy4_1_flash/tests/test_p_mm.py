"""Prefill, 2D matmul on the weights of the decode image: T real tokens, all chips, against the same product on the dequantised
weights and against the golden (tools/djob.sh).
  python -m ...tests.test_p_mm layer text set:T[:s],... [times]     set: attn, mlp, o_proj, post, down; s: all weights at once (M_STAGE), as
                                                       the chain does for o_proj and mlp
o_proj, post and down have no golden input in this form: normally distributed numbers instead, each chip's part checked alone.
Every case runs twice: all L1 that a matmul does not get filled for it holds other values, and so do the last 37 tokens, as in a chunk that
is only partly full. The other tokens' outputs must have the same bits."""
import functools, sys, time
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.tests.dequant import matrix
from models.autoports.tencent_hy4_1_flash.tests.test_p_experts import KD, bf16
from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F
from models.autoports.tencent_hy4_1_flash.tt.prefill.plan import COLS, ROWS, plan
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L

TAB, LIST, XYS, HOME = 0x800, 0x200, 0x700, 0x4000
# set -> golden input, {segment: (golden output, HF outputs per chip, HF outputs)}
SETS = {"attn": ("attn_in", {"gate": ("attn_gate", 4096, 16384), "q_a": ("q_a", None, 1024), "kv_a": (None, None, 576)}),
        "mlp": ("moe_norm_in", {"router": ("router_logits", 128, 512), "pre": ("moe_in", 384, 1536), "shared_gu": (None, 768, 3072)}),
        "o_proj": (None, {"o_proj": (None, 3072, 3072)}), "post": (None, {"post": (None, 3072, 3072)}), "down": (None, {"down": (None, 3072, 3072)})}  # fmt: skip

KEEP = {}  # layer -> its weights on the boards
matrix = functools.lru_cache(None)(matrix)


def tiles(x):
    """[rows, cols] -> [tile rows, tile cols, 1024] in face order"""
    r, c = x.shape[0] // 32, x.shape[1] // 32
    return x.reshape(r, 2, 16, c, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(r, c, 1024)


def untile(t):
    r, c = t.shape[:2]
    return t.reshape(r, c, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(r * 32, c * 32)


def main(m, layer, T, text, which, stage=False, fid="HiFi3"):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, noc

    img, off = I.load(layer)
    g = Golden(text)
    src, segs = SETS[which]
    KB, parts = (8 if which == "o_proj" else 6), src is None  # parts: a chip has its own share of the inputs
    h = None if parts else (g.stage(layer, src) if src != "moe_norm_in" else moe_norm_in(g, layer))[:T].float().numpy()
    P, steps = plan(layer, ["post"] if which == "down" else list(segs), KB, off)
    if which == "down":
        P, steps = F.down_plan(P, KB)
        P = [(ch, [(which, o) for _, o in cs], b) for ch, cs, b in P]
    if parts:
        h = np.random.default_rng(1).normal(size=(T, steps * KB * 32)).astype(np.float32)
    nc, cols = max(len(c) for c, _, _ in P), max(len(c) for _, c, _ in P)
    in1 = max(b for _, _, b in P)
    R = T // 32
    per = -(-R // COLS)
    rows = [max(0, min(per, R - x * per)) for x in range(COLS)]
    OUT = HOME + -(-steps // ROWS) * per * KB * 2048
    CB0 = OUT + per * cols * 4096
    CB1 = CB0 + 2 * per * KB * 2048
    size = CB1 + 2 * in1
    home = [(x, y) for y in range(ROWS) for x in range(COLS)]
    other = h.copy()
    other[T - 37 :] = np.random.default_rng(2).normal(size=(37, h.shape[1])) * np.abs(h).mean()
    TT, xy = torch.from_numpy, {c: noc(m, c) for c in home}
    key = layer, which == "down"
    wt = KEEP.get(key) or (F.dram(m, F.shared_down(layer), F.PAGE) if key[1] else ttnn.from_torch(TT(np.array(img).reshape(4, 1, -1, 16384).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0)))
    KEEP[key] = wt
    mm = F.Matmul(R, P, steps, KB, 0, HOME, OUT, CB0, xy)  # the chain's: where a core starts to ask, and its share of the weights
    assert mm.most <= 15 or not stage
    STAGE = -(-size // 64) * 64
    size = STAGE + (mm.share if stage else 0)
    l1 = np.zeros((110, size), np.uint8)

    def put(i, at, a):
        a = np.ascontiguousarray(a)
        l1[i, at : at + a.nbytes] = a.reshape(-1).view(np.uint8)

    for i, (x, y) in enumerate(home):
        ch = P[y][0]
        put(i, LIST, np.array([[c.ofs, c.ct, c.kn, c.kofs, c.col, c.fmt == "bf16", c.first, c.cofs | c.stride << 8] for c in ch], np.uint32))
        reads = [(s, b | a // 64 << 3, c.bytes, c.ofs) for s in range(steps) for j, c in enumerate(ch) for b, a in [c.addr[s]] if (j + s * len(ch)) % COLS == x]
        assert TAB + 16 + 16 * len(reads) <= HOME
        begin = int(mm.image[i, TAB + 4 : TAB + 8].view(np.uint32)[0]) if stage else 0
        put(i, TAB, np.array([(len(reads), begin, 0, 0)] + reads, np.uint32))
        put(i, XYS, np.array([xy[x, j][1] for j in range(ROWS)], np.uint32))
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(home), [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR))
    full = crs(home)
    N, Pr, K = ttnn.NOC, ttnn.DataMovementProcessor, ttnn.KernelDescriptor
    defs = [(k, str(v)) for k, v in dict(M_STEPS=steps, M_KB=KB, M_NC=nc, M_ROWS=per, M_COLS=cols, M_HOME=HOME, M_OUT=OUT, **(dict(M_STAGE=STAGE) if stage else {})).items()]
    outs = []
    for hh, junk in ((h, 0), (other, 0x4B4B4B4B)):
        l1[:, HOME:] = np.array([junk], np.uint32).view(np.uint8)[0]
        ht = bf16(tiles(hh))
        for i, (x, y) in enumerate(home):
            blk = [ht[x * per : x * per + rows[x], s * KB : s * KB + KB] for s in range(steps) if s % ROWS == y]
            if blk and rows[x]:
                put(i, HOME, np.stack(blk))
        t = ttnn.from_torch(TT(l1.view(np.int32).copy()), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
        B, ks = t.buffer_address(), []

        def cb(i, at, d, page, pages):  # at None: only its format is used
            c = ttnn.cb_descriptor_from_sharded_tensor(i, t, address_offset=at or 0, total_size=page * pages, core_ranges=full)
            c.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=page, tile=ttnn.TileDescriptor(ttnn.Tile((32, 32))))]
            return c

        def kern(src, config, rt, common):
            ra = ttnn.RuntimeArgs()
            for (a, b), v in rt.items():
                ra[a][b] = v
            ks.append(K(kernel_source=KD + src, source_type=K.SourceType.FILE_PATH, core_ranges=full, compile_time_args=[], defines=defs, runtime_args=ra, common_runtime_args=common, config=config))

        cbs = [cb(0, CB0, ttnn.bfloat16, per * KB * 2048, 2), cb(1, CB1, ttnn.uint32, in1, 2), cb(2, None, ttnn.bfloat8_b, 1088, 1), cb(3, None, ttnn.bfloat16, 2048, 1), cb(4, None, ttnn.bfloat16, 2048, 1), cb(5, None, ttnn.float32, 4096, 1)]
        kern("p_m_w.cpp", ttnn.DataMovementConfigDescriptor(processor=Pr.RISCV_1, noc=N.NOC_0), {(x, y): [len(P[y][0]), xy[0, y][1], x, *(xy[q, y][0] for q in range(11))] for x, y in home}, [B, wt.buffer_address()])
        kern("p_m_h.cpp", ttnn.DataMovementConfigDescriptor(processor=Pr.RISCV_0, noc=N.NOC_1), {(x, y): [y, rows[x], xy[x, 0][0], xy[x, 9][1], xy[x, 0][1]] for x, y in home}, [B])  # NoC 1 counts down
        kern("p_m_c.cpp", ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False, fp32_dest_acc_en=True), {(x, y): [len(P[y][0]), rows[x]] for x, y in home}, [B])
        ttnn.generic_op([wt, t], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        ttnn.synchronize_device(m)
        outs.append(np.stack([ttnn.to_torch(s).numpy().reshape(110, -1).view(np.uint8) for s in ttnn.get_device_tensors(t)]))
        ttnn.deallocate(t)
    fails = []
    for seg, (gold, pc, n) in segs.items():
        both = []
        for out in outs:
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
            both.append(got)
        got, wrong = both[0], int((both[0][:, : T - 37].view(np.uint32) != both[1][:, : T - 37].view(np.uint32)).sum())
        full_out = got[0] if pc is None else np.concatenate(list(got), 1)
        if seg == "shared_gu":
            full_out = np.concatenate([got[:, :, :384].transpose(1, 0, 2).reshape(T, -1), got[:, :, 384:].transpose(1, 0, 2).reshape(T, -1)], 1)
        same = pc is not None or (got == got[:1]).all()
        if parts:
            W, ins = down(layer) if seg == "down" else matrix(layer, seg, (n, 4 * steps * KB * 32)), lambda c: np.arange(384) + 384 * c if seg == "down" else np.unique(np.concatenate([q.ins for b in range(L.BANKS) for rd in range(L.READERS) for q in L.static(layer, c, b, rd) if q.name == seg]))
            assert all((ins(c) == ins(0) + c * steps * KB * 32).all() for c in range(4))
            full_out, want, same = got.reshape(4 * T, n), np.concatenate([h @ W[:, ins(c)].T for c in range(4)]), True
        else:
            want = h @ matrix(layer, seg, (n, 3072)).T
        rel = lambda a, r: np.linalg.norm(a - r, axis=-1) / np.linalg.norm(r, axis=-1)
        e = rel(full_out, want)
        s = f"RES {seg}: against the dequantised weights mean {e.mean():.2e} max {e.max():.2e}; chips equal {same}; other bits on the second run {wrong}"
        if gold:
            gd = g.stage(layer, gold)[:T].float().numpy().reshape(T, -1)
            f = (lambda v: 1 / (1 + np.exp(-v))) if seg == "gate" else (lambda v: v)  # this golden is behind the sigmoid
            if gd.shape == want.shape:
                s += f"; against the golden {rel(f(full_out), gd).mean():.2e}, weights alone {rel(f(want), gd).mean():.2e}"
        print(s)
        if not (np.isfinite(full_out).all() and e.max() < 2e-2 and same and wrong == 0):
            fails.append(seg)
    st = np.ascontiguousarray(outs[0][:, :, 0x100:0x120]).view(np.uint32).reshape(4, 110, 8).astype(np.int64)
    t0 = st[:, :, 0].min(1)[:, None]
    ph = {"HiFi4": 4, "HiFi3": 3, "HiFi2": 2, "LoFi": 1}[fid]
    end = (st[:, :, 4] - t0).max(1) / 1350
    most, on = max(sum(c.ct * c.kn for c in ch) for ch, _, _ in P) * steps * per * 16 * ph / 1350, [i for i, (x, _) in enumerate(home) if rows[x]]
    w = st[:, on, 3] / 1350
    print(f"RES SUMMARY {which}{' all weights at once' if stage else ''} layer {layer} T {T}: {end.max():.0f} us (chips {end.round().astype(int).tolist()}), FPU alone {most:.0f} on the slowest core; L1 {size // 1024} KB;"
          f" first step {(st[:, on, 2] - t0).mean() / 1350:.1f}; cores with tokens wait {w.mean():.0f}/{w.max():.0f}, work {(end[:, None] - w).mean():.0f}", flush=True)  # fmt: skip
    return fails


@functools.lru_cache(None)
def down(layer):
    """[3072, 1536]: shared_down as bfp8 holds it (F.down_pages), the chips' intermediates one after the other"""
    from models.autoports.tencent_hy4_1_flash.tests.test_image import decode

    pages = F.shared_down(layer).reshape(4, -1, F.PAGE)
    out = np.zeros((3072, 1536), np.float32)
    for c in range(4):
        for k in range(12):
            for v in range(96):
                q = pages[c, k // 3 * 24 + v // 4].view(np.uint8)[(k % 3 * 4 + v % 4) * 1088 :][:1088]
                out[v * 32 : v * 32 + 32, 384 * c + k * 32 : 384 * c + k * 32 + 32] = decode(np.array(q).reshape(1, -1), "bfp8", 32)[0].reshape(32, 32).T
    return out


def moe_norm_in(g, layer):
    return g.stage(layer, "ffn_in")


if __name__ == "__main__":
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

    a, fails = sys.argv[1:], []
    with mesh() as m:
        for i in range(int(a[3]) if len(a) > 3 else 1):
            for c in a[2].split(","):
                which, T, *stage = c.split(":")
                bad = main(m, int(a[0]), int(T), a[1], which, bool(stage))
                fails += [(c, i, f) for f in bad]
        KEEP.clear()  # the boards' tensors go before the mesh closes
    print("RES", "FAIL" if fails else "PASS", fails)
    sys.exit(bool(fails))
