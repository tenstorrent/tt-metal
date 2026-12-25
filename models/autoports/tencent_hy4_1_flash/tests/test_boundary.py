"""Layer boundary: partial sums of the attention output on 32 W cores of 4 chips -> updated streams and the MoE input on every
core, against the fp32 goldens. python test_boundary.py [layer] [token]"""
import os, sys
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh, noc
from models.autoports.tencent_hy4_1_flash.tools.probes.d_fabric import connect
from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores

KD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt/kernels/")
GRID = [(x, y) for y in range(10) for x in range(11)]
WN = {c: n for bank in w_cores() for c, n in bank}
WC, LANE = list(WN), [(5, 0), (6, 0)]
assert not set(LANE) & set(WC)
FREE = [c for c in GRID if c not in WC and c not in LANE]
ROOT = min(FREE, key=lambda c: abs(c[0] - 5) + abs(c[1] - 4.6))
OWN = [c for c in FREE if c != ROOT][:48]
SIZE, OUT, V, N, F, K, XALL, T, O, RES = 0x19000, 0x16000, 0x3000, 0x5000, 0x7000, 0xC000, 0x14000, 0x10000, 0xB000, 256


def tile(rows):
    """[32, 32] -> face order"""
    return np.ascontiguousarray(rows.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3)).reshape(-1)


def word_of(p):
    return p // 32 * 1024 + p % 32 // 8 * 256 + p % 8 // 2 * 64 + p % 2


def main(l, tok):
    toks = [tok] * 4  # the four chips hold the same user
    g, ck = Golden("reason"), Checkpoint()
    w = lambda n: ck.raw(f"model.layers.{l}." + n).float().numpy()
    s, o = g.resid_in(l)[toks].numpy(), g.stage(l, "o_proj")[toks].numpy()
    if l in (1, 11, 21, 31):
        s = s + g.stage(l, "engram_add")[toks].numpy()
    post = g.stage(l, "attn_hc_post_w")[toks].numpy()
    hc = "hc_mlp_layer.hc_pre.hc_"
    fn, base, scale = w(hc + "fn").reshape(32, 3072), w(hc + "base"), w(hc + "scale")
    fn = (np.ascontiguousarray(fn).view(np.uint32) + np.uint32(0x1000)).view(np.float32)  # rounds where the unpacker truncates
    n1, n2 = w("self_attn.post_proj_norm.weight"), w("post_attention_layernorm.weight")
    rng = np.random.default_rng(0)
    mem = np.zeros((4, 110, SIZE // 4), np.float32)
    at = lambda c, core, off: mem[c, GRID.index(core)][off // 4 :]
    # 128 partial sums that add up to the output: random splits, as large as the output
    parts = rng.standard_normal((4, 32, 3072)).astype(np.float32) * np.abs(o[0]).mean() / 4
    parts -= (parts.sum((0, 1)) - o[0]) / 128
    for c in range(4):
        for i, core in enumerate(WC):
            at(c, core, OUT)[:3072] = parts[c, i]
        for k, core in enumerate(OWN):
            for j in range(2):
                h = slice(64 * k + 32 * j, 64 * k + 32 * j + 32)
                for off, rows in ((V, s[c][:, h]), (N, np.concatenate([np.repeat(n1[None, h], 4, 0), np.repeat(n2[None, h], 4, 0)])), (F, fn[:, h])):
                    t = np.zeros((32, 32), np.float32)
                    t[: len(rows)] = rows
                    at(c, core, off + j * 4096)[:1024] = tile(t)
        r = at(c, ROOT, T)
        for i, v in enumerate([*post[c], *base, *scale]):
            r[word_of(96 + i)] = v
    with mesh("FABRIC_1D_RING") as m:
        cores = crs(GRID)
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(full, [1, SIZE // 4], ttnn.ShardOrientation.ROW_MAJOR))
        up = lambda: ttnn.from_torch(torch.from_numpy(mem.view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
        t = up()
        B = t.buffer_address()
        rx, ry = noc(m, ROOT)
        (x0, y0), (x1, y1) = noc(m, (0, 0)), noc(m, (10, 9))
        TT = ttnn.Tile
        cb = lambda i, dt, sh: ttnn.CBDescriptor(total_size=TT(sh).get_tile_size(dt), core_ranges=full, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=TT(sh).get_tile_size(dt), tile=ttnn.TileDescriptor(TT(sh)))])
        f32 = ttnn.float32
        cbs = [cb(0, f32, (32, 32)), cb(1, f32, (32, 32)), cb(2, f32, (16, 32)), cb(3, f32, (16, 32)), cb(4, f32, (32, 32)), cb(5, ttnn.bfloat16, (1, 32)), cb(6, ttnn.bfloat16, (16, 16))]
        cbs += [ttnn.CBDescriptor(total_size=32, core_ranges=full, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)]) for i in (8, 9, 10, 11)]
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        def cc():
            c = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True)
            c.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            return c
        FP = ttnn.KernelDescriptor.SourceType.FILE_PATH
        D, NO = ttnn.DataMovementProcessor, (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
        xy = lambda c: (lambda v: v[0] | v[1] << 8)(noc(m, c))
        def prog(chip, gen, iters):
            ks, common = [], [B, rx, ry, gen, iters, chip]
            def dm(src, cs, args, noc_id, proc, defs=()):
                ra = ttnn.RuntimeArgs()
                for k, (x, y) in enumerate(cs):
                    ra[x][y] = args(k)
                ks.append(ttnn.KernelDescriptor(kernel_source=KD + src, source_type=FP, core_ranges=crs(cs), compile_time_args=[], defines=list(defs), runtime_args=ra, common_runtime_args=common,
                    config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=NO[noc_id])))
            dm("bnd_lane.cpp", LANE, lambda k: [int(k == 0)], 1, D.RISCV_0, [("SEND", "1")])
            dm("bnd_lane.cpp", LANE, lambda k: [xy(c) for c in OWN[24 * k : 24 * k + 24]], 0, D.RISCV_1, [("SEND", "0")])
            for n in (0, 1):  # the reader's NoC is busy with DRAM: the sums leave on the other one
                cs = [c for c in WC if WN[c] == 1 - n]
                dm("bnd_w.cpp", cs, lambda k: [WC.index(cs[k])] + [xy(c) for c in OWN], n, D.RISCV_1 if n == 0 else D.RISCV_0)
            for root, cs in ((1, [ROOT]), (0, OWN)):
                ra = ttnn.RuntimeArgs()
                for k, (x, y) in enumerate(cs):
                    ra[x][y] = [x0, y0, x1, y1, 110] if root else [k, *noc(m, LANE[k // 24])]
                ks.append(ttnn.KernelDescriptor(kernel_source=KD + "bnd_dm.cpp", source_type=FP, core_ranges=crs(cs), compile_time_args=[], defines=[("ROOT", str(root))], runtime_args=ra, common_runtime_args=common,
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)))
                ks.append(ttnn.KernelDescriptor(kernel_source=KD + ("bnd_root_c.cpp" if root else "bnd_owner_c.cpp"), source_type=FP, core_ranges=crs(cs), compile_time_args=[], runtime_args=ttnn.RuntimeArgs(), common_runtime_args=common, config=cc()))
            p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
            for h, c in enumerate(LANE):
                connect(m, p, c, chip, h, 0)
            return p
        def go(gen, iters):
            d = ttnn.MeshProgramDescriptor()
            for c in range(4):
                k = ttnn.MeshCoordinate(0, c)
                d[ttnn.MeshCoordinateRange(k, k)] = prog(c, gen, iters)
            ttnn.generic_op([t, t], d)
        rd = lambda: np.stack([ttnn.to_torch(x).numpy().reshape(110, -1).astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(t)])
        go(1, 1)
        got = rd()
        go(2, 20)  # timing only: a chain of 20, stamps of the last; the streams have moved on
        tm = rd()
    assert (got[:, :, XALL // 4 : XALL // 4 + 1536] == got[:1, :1, XALL // 4 : XALL // 4 + 1536]).all(), "the chips' replicas differ"
    ok = True
    def rep(name, a, b, lim):
        nonlocal ok
        e = np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)
        good = bool(np.isfinite(a).all() and (e < lim).all())
        ok &= good
        print(f"RES {name:28s} rel err per token {[f'{v:.1e}' for v in e]} limit {lim:.0e} {'ok' if good else 'BAD'}")
    gf = got.view(np.float32)
    O_ = gf[:, GRID.index(ROOT)][:, O // 4 : O // 4 + 1024]
    pl = lambda p, n: np.stack([O_[:, word_of(p - 96 + i)] for i in range(n)], -1)
    pre, G2 = g.stage(l, "ffn_hc_pre_w")[toks].numpy(), g.stage(l, "ffn_hc_out")[toks].numpy()
    rep("u = post / rms(o)", pl(112, 4), post / np.sqrt((o**2).mean(-1, keepdims=True) + 1e-5), 2e-3)
    rep("k = pre / rms(collapsed)", pl(116, 4), pre / np.sqrt((G2**2).mean(-1, keepdims=True) + 1e-5), 2e-3)
    rep("next post weights", pl(120, 4), g.stage(l, "ffn_hc_post_w")[toks].numpy(), 2e-3)
    vt = np.zeros((4, 4, 3072), np.float32)
    for k, core in enumerate(OWN):
        for j in range(2):
            b = gf[:, GRID.index(core), (V + j * 4096) // 4 :][:, :1024].reshape(4, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(4, 32, 32)
            vt[:, :, 64 * k + 32 * j : 64 * k + 32 * j + 32] = b[:, :4]
    rep("streams after attention", vt.reshape(4, -1), g.stage(l, "resid_mid")[toks].numpy().reshape(4, -1), 2e-3)
    x = got[:, :, XALL // 4 : XALL // 4 + 1536]
    assert (x == x[:, :1]).all(), "the broadcast input differs between cores"
    x16 = np.ascontiguousarray(x[:, 0]).view(np.uint16).astype(np.uint32) << 16
    rep("next input (bf16, all cores)", x16.view(np.float32), g.stage(l, "ffn_in")[toks].numpy(), 5e-3)
    st = lambda cs: tm[:, [GRID.index(c) for c in cs], RES // 4 :][:, :, :8].astype(np.int64)
    r, ow, wc, la = st([ROOT])[:, 0], st(OWN), st(WC), st(LANE)
    z = wc[..., 0].max(1)
    peers = lambda c: [2 + q for q in range(4) if q != c]
    print("RES time from the last W core's start, us per chip (last of 20 chained)")
    for n, v in (("W: sums sent", wc[..., 1].max(1)), ("owners: all sums here", ow[..., 0].max(1)), ("owners: chip sum sent", ow[..., 4].max(1)), ("lanes: packet complete", la[..., 0].max(1)),
                 ("lanes: last peer here", np.array([la[c][:, peers(c)].max() for c in range(4)])), ("lanes: all handed out", la[..., 6].max(1)), ("owners: peers' sums here", ow[..., 5].max(1)),
                 ("owners: products done", ow[..., 1].max(1)), ("root: all arrived", r[:, 1]), ("root: summed", r[:, 2]), ("root: scalars", r[:, 3]), ("root: sent", r[:, 4]),
                 ("owners: scalars here", ow[..., 2].max(1)), ("owners: input sent", ow[..., 3].max(1)), ("root: input here", r[:, 5]), ("input on all W cores", wc[..., 2].max(1))):
        print(f"RES   {n:24s} {np.round((v - z) / 1350, 2)}")
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2, int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
