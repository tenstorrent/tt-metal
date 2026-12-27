"""The DSA attention block alone (K cores and lanes; tt/kernels/d_map.h), all four chips, one user.

  python tests/test_dsa.py <layer> [text | tokens of context] [positions, comma separated]

W cores are played by d_standin.cpp. A text: its golden stages. A number: a context of that many tokens made of the golden
keys and latents of mixed4k, repeated with noise. Blocks lie at random places of the pool; the tested tokens' rows are
garbage before. Token keys of an unfinished group exist only for the last position, so any other group that a run closes needs all
its four tokens in the list (2047 alone is a run of its own). Checks: the scores, the chosen groups against an exact choice from the device's own scores (equal scores:
lower id), the output per head against fp64 on that choice, attn_heads against the golden, the new rows in DRAM.

  python tests/test_dsa.py <layer> choice [DEFINE,DEFINE/DEFINE...] [sizes]
The last token of contexts of 4,096 to 1,048,576 tokens, each with five kinds of keys: usual; equal (5 different scores); above and below (all scores outside the first window of the search, -16 to 16); gap (exactly
511 groups far above the rest). The defines go to d_b.cpp, builds by /, an empty one is today's, all compared bit for bit with the first; with DSA_COUNT: over all cases every path of the choice must have been taken. Scores beyond 16 may be off by 0.05 / 16 of their size."""
import faulthandler, functools, os, re, sys, threading, zlib
import numpy as np, torch, ttnn
from ttnn._experimental.reload import read_core_l1
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint, apply_rope, load_cfg, rope_tables
from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh, noc
from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores

print = functools.partial(print, flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
KD = os.path.join(os.path.dirname(HERE), "tt/kernels/")


def _map():
    env = {}
    for body in re.findall(r"constexpr uint32_t ([^;(]*);", re.sub(r"//.*", "", open(KD + "d_map.h").read())):
        for part in body.split(","):
            k, v = part.split("=")
            env[k.strip()] = eval(v, {}, env)
    return type("M", (), env)


M = _map()
PATHS_AT = int(re.search(r"PATHS = (0x\w+)", open(KD + "d_b1.hpp").read())[1], 16)
KC = [(x, y) for y in range(6, 10) for x in range(2, 6)] + [(x, y) for y in (7, 8) for x in range(7, 11)]
LC = [(4, 0), (5, 0)]
WC = [(c, n) for bank in w_cores() for c, n in bank]
IN, KEEP = 3584, 4352


def bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


f32 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)


def bfp8(x):
    """[n, 16, 128] keys -> pages [n, 2176] of four [16 x 32] tiles, and the values they hold"""
    # never 0x80: the unpacker reads a negative zero as a huge number
    v = x.reshape(-1, 16, 4, 2, 16).transpose(0, 2, 3, 1, 4)  # page, tile, face, row, 16
    e = np.floor(np.log2(np.maximum(np.abs(v).max(-1), 1e-30))).astype(np.int32)
    m = np.clip(np.rint(np.abs(v) * np.exp2(6.0 - e)[..., None]), 0, 127).astype(np.uint8)
    back = (np.sign(v) * m * np.exp2(e - 6.0)[..., None]).astype(np.float32)
    n = len(v)
    page = np.concatenate([(e + 127).astype(np.uint8).reshape(n, 4, 32), (m | (((v < 0) & (m > 0)).astype(np.uint8) << 7)).reshape(n, 4, 512)], -1)
    return page.reshape(n, -1), back.transpose(0, 3, 1, 2, 4).reshape(n, 16, 128)


def key_constants(ck, layer):
    """what the core of this layer needs for the pooled keys, by name of its place"""
    w = lambda n: ck.raw(f"model.layers.{layer}.self_attn.compressed_indexer.{n}").float().numpy()
    tiles = lambda a: a.reshape(4, 2, 16, 4, 2, 16).transpose(0, 3, 1, 4, 2, 5)  # [128, 128]: block row, block column, face row, face column
    ape = np.zeros((4, 2, 16, 16), np.float32)  # four [16 x 32] tiles, token i in row 4 i
    ape[:, :, ::4] = w("intra_group_ape").reshape(4, 4, 2, 16).transpose(1, 2, 0, 3)
    a = 3 * float(load_cfg().theta_dsa) ** (-np.arange(0, 64, 2) / 64)
    f = lambda x: np.ascontiguousarray(x, np.float32).reshape(-1).view(np.uint32)
    return dict(KM_V=np.ascontiguousarray(bf16(tiles(w("key_value_projection.weight").T))).reshape(-1).view(np.uint32), KM_G=np.ascontiguousarray(bf16(tiles(w("key_gate_projection.weight").T))).reshape(-1).view(np.uint32),
                KN_T=f(w("token_key_norm.weight")), KN_K=f(w("key_norm.weight")), ROPE3=f(np.concatenate([np.cos(a).repeat(2), np.sin(a).repeat(2)])), APE=f(ape))


def l1(m, cores, a):
    a = torch.from_numpy(np.ascontiguousarray(a).view(np.int32))[:, None]
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [1, a.shape[-1]], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(a, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))


def back(t, n):
    return np.stack([ttnn.to_torch(x).numpy().astype(np.int64).astype(np.uint32).reshape(n, -1) for x in ttnn.get_device_tensors(t)])


def order(cores):  # a sharded tensor's shards follow the core range set, not the list
    return cores


def inputs(layer, what, positions):
    ck, c = Checkpoint(), load_cfg()
    p = f"model.layers.{layer}.self_attn."
    w = lambda n: ck.raw(p + n).float()
    g = Golden(what if not what.isdigit() else "mixed4k")
    st = lambda n: g.stage(layer, n).float()
    T0 = len(g.tokens)
    T = int(what) if what.isdigit() else T0
    lat, kr, key = st("latent").numpy(), st("k_rot").numpy(), st("index_group_keys").numpy()
    if T > T0:
        rng = np.random.default_rng(1)
        n = -(-T // T0)
        tile = lambda x, s: np.concatenate([x + (rng.standard_normal(x.shape).astype(np.float32) * s * x.std() if i else 0) for i in range(n)])
        lat, kr, key = tile(lat, 0.1)[:T], tile(kr, 0.05)[:T], tile(key[: T0 // 4], 0.3)[: T // 4]
    pos = np.array(positions)
    src = np.minimum(pos, T0 - 1) if T == T0 else pos % T0  # the token whose activations are used
    h, qr = st("attn_in")[src], st("q_a_norm")[src]
    raw = torch.cat([h @ w(n).T for n in ("kv_a_proj_with_mqa.weight", "compressed_indexer.token_key_projection.weight", "compressed_indexer.head_weight_projection.weight")], 1)
    kv = np.zeros((len(pos), 736), np.float32)
    kv[:, :720] = raw.numpy()
    iq = (qr @ w("compressed_indexer.query_projection.weight").T).numpy()  # [n, 2048] before the rotation
    cs = lambda q: [t.numpy() for t in rope_tables(torch.from_numpy(np.asarray(q)), c.rope, c.theta_dsa)]
    if T > T0:  # the rows the tested tokens will write: the source's latent, and its key rotated for the place where the token stands now, not for the source's
        lat[pos], kr[pos] = st("latent")[src].numpy(), apply_rope(raw[:, 512:576], *[torch.from_numpy(t) for t in cs(pos)]).numpy()
    q = st("q")[torch.from_numpy(src)].numpy()
    # the unfinished groups' token keys: the tokens before the tested ones (one group at a time per slot, so only for the last of them)
    part = None
    if T == T0:
        part = np.zeros((16, 4, 128), np.uint16)
        part[3] = 0x7FC0
        g0 = pos[-1] // 4 * 4
        part[3, : pos[-1] % 4] = bf16(st("index_token_keys")[g0 : pos[-1]].numpy())
        part = np.ascontiguousarray(part).reshape(16, -1).view(np.uint32)
    kvb = w("kv_b_proj.weight").numpy().reshape(32, 448, 512)
    return dict(T=T, part=part, lat=lat, kr=kr, key=key, pos=pos, kv=kv, iq=iq, rope=cs(pos), rope4=cs(pos // 4 * 4), q=q, kvb=kvb, qv=np.einsum("nhd,hdl->nhl", q[..., :192], kvb[:, :192]),
                nw=w("kv_a_layernorm.weight").numpy(), sink=w("learnable_sink_param").numpy(), heads=st("attn_heads")[torch.from_numpy(src)].numpy() if T == T0 else None)


def score(q, hw, k):
    return np.maximum(q @ k.T, 0).T @ hw


def query(G):
    """of the last position, rotated, and the heads' weights"""
    cs, sn = G["rope"][0][-1], G["rope"][1][-1]
    q = G["iq"][-1].reshape(16, 128).astype(np.float64).copy()
    r = q[:, 64:].copy()
    q[:, 64::2], q[:, 65::2] = r[:, 0::2] * cs[0::2] - r[:, 1::2] * sn[0::2], r[:, 1::2] * cs[1::2] + r[:, 0::2] * sn[1::2]
    return q, G["kv"][-1][704:720].astype(np.float64) / np.sqrt(2048)


def keys_of(G, kind):
    """keys with the scores wanted: a score is proportional to its key's length"""
    if kind == "usual":
        return G["key"]
    n, rng = len(G["key"]), np.random.default_rng(2)
    q, hw = query(G)
    k = np.concatenate([G["key"][:1024], -G["key"][:1024]]).astype(np.float64)
    v = score(q, hw, k)
    hi, lo = int(v.argmax()), int(v.argmin())
    assert v[hi] > 1 and v[lo] < -1, (v[hi], v[lo])
    if kind == "equal":
        want = np.array([-3.0, 1.0, 2.0, 5.0, 7.0])[rng.integers(0, 5, n)]
    elif kind == "above":
        want = rng.uniform(30, 50, n)
    elif kind == "below":
        want = rng.uniform(-50, -30, n)
    else:
        want = rng.uniform(-8, -4, n)
        want[rng.permutation(n - 1)[:511]] = rng.uniform(4, 8, 511)  # the last group is the token's own
    return np.where(want[:, None] > 0, k[hi] * (want / v[hi])[:, None], k[lo] * (want / v[lo])[:, None]).astype(np.float32)


PATHS = ("second window", "equal scores", "above", "below", "whole bucket", "candidates", "batch passed over", "batch looked at", "full batch counted", "batch with places without a group", "candidates sent first")


def choice(layer, builds, sizes):
    """builds: lists of defines; the first one is what the others have to equal in every bit"""
    todo = [(n, inputs(layer, str(n), [n - 1])) for n in sizes]  # before the boards are opened
    fail, seen = [], [np.zeros(len(PATHS), np.int64) for _ in builds]
    with mesh("FABRIC_1D_RING") as m:
        for n, G in todo:
            for kind in ("usual", "equal", "above", "below", "gap"):
                g, want = dict(G, key=keys_of(G, kind), kind=kind) | {"own key": G["key"][-1]}, None
                for defs, s in zip(builds, seen):
                    name = f"{n} {kind} {'+'.join(defs) or 'today'}"
                    print(f"RES --- {name}")
                    m.clear_program_cache()  # the next case may differ in buffers only
                    bad, k, bits = case(m, layer, [n - 1], g, defs + ["DSA_COUNT"])
                    s += k
                    want = want or bits
                    bad += ["not the bits of the first build"] * (bits != want)
                    fail += [f"{name}: {b}" for b in bad]
                    print("RES", "FAIL" if bad else "ok", "; ".join(f"{p} {v}" for p, v in zip(PATHS, k)))
    for defs, s in zip(builds, seen):
        name = "+".join(defs) or "today"
        need = [i for i, p in enumerate(PATHS) if (i < 6 or "DSA_FAST" in defs or i == 10) and (i != 10 or "DSA_LISTS" in defs)]
        fail += [f"{name}: path never taken: {PATHS[i]}" for i in need if not s[i]]
        print(f"RES paths over all cases, {name}:", "; ".join(f"{p} {v}" for p, v in zip(PATHS, s)))
    print("RES", f"FAIL {fail}" if fail else "PASS")
    sys.exit(bool(fail))


def main():
    torch.set_num_threads(8)
    if sys.argv[2:3] == ["choice"]:
        return choice(int(sys.argv[1]), [[d for d in b.split(",") if d] for b in (sys.argv[3] if len(sys.argv) > 3 else "").split("/")], [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [4096, 32768, 131072, 1048576])
    layer, what = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "mixed4k"
    size = int(what) if what.isdigit() else len(Golden(what).tokens)
    positions = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    if positions is None:
        positions = [p for p in (0, 1, 2, 3, 5, 2049, 3333, size - 1) if p < size]  # first: chips without any token
        positions = sorted(set(positions))
    G = inputs(layer, what, positions)
    with mesh("FABRIC_1D_RING") as m:
        fail, *_ = case(m, layer, positions, G)
    sys.exit(bool(fail))


def case(m, layer, positions, G, defs=()):
    N, T, pos = len(positions), G["T"], G["pos"]
    assert N <= 8 and list(positions) == sorted(positions) and max(positions) < T
    rng = np.random.default_rng(0)
    nb = -(-T // 256)
    pt = rng.permutation(nb + 7)[:nb]  # block -> place in the pool
    pool, slot = nb + 7, 3
    # rows as the pool holds them; the tested tokens' own rows are garbage
    rows = np.zeros((nb * 256, 576), np.uint16)
    rows[:T] = np.concatenate([bf16(G["lat"]), bf16(G["kr"])], 1)
    good = rows[pos].copy()
    rows[pos] = bf16(rng.standard_normal((N, 576)) * 30)
    key = np.zeros((nb * 64, 128), np.float32)
    key[: len(G["key"])] = G["key"][: nb * 64]
    lay = lambda r: r.reshape(4, 36, 16).transpose(1, 0, 2)
    lat_pages = np.zeros((4, pool * 16, 4608 // 4), np.uint32)
    key_pages = np.zeros((4, pool, 2176 // 4), np.uint32)
    keyq = np.zeros_like(key)
    rg = rows.reshape(nb, 16, 4, 4, 36, 16)  # block, slot, chip, token, piece, 16
    for c in range(4):
        a = rg[:, :, c].transpose(0, 1, 3, 2, 4).reshape(nb * 16, -1)
        lat_pages[c].reshape(pool, 16, -1)[pt] = np.ascontiguousarray(a).view(np.uint32).reshape(nb, 16, -1)
        pg, v = bfp8(key.reshape(nb, 16, 4, 128)[:, :, c])
        key_pages[c][pt] = np.ascontiguousarray(pg).view(np.uint32)
        keyq.reshape(nb, 16, 4, 128)[:, :, c] = v
    # W cores' parts
    wi = np.zeros((4, 32, N, IN), np.uint8)
    part = lambda n, x: (lambda r: (x[None] * r).astype(np.float32))((lambda r: r / r.sum(0))(rng.uniform(0.5, 1.5, (n, 1, x.shape[-1]))))
    qfull = np.concatenate([bf16(G["qv"]), bf16(G["q"][..., 192:])], -1)  # [n, 32, 576]
    kvp = part(32, G["kv"])  # [32, n, 736]
    iqp = part(4, G["iq"])
    for c in range(4):
        for w in range(32):
            b, r = w // 4, w % 4
            x = [kvp[w], iqp[r][:, (c * 8 + b) * 64 :][:, :64], qfull[:, c * 8 + b, r * 128 :][:, :128], qfull[:, c * 8 + b, 512:]]
            wi[c, w] = np.concatenate([np.ascontiguousarray(v).view(np.uint8).reshape(N, -1) for v in x], 1)
    # K cores' memory
    km = np.zeros((24, M.SIZE // 4), np.uint32)
    put = lambda off, a: km.__setitem__((slice(None), slice(off // 4, off // 4 + a.size)), a)
    u32 = lambda a: np.ascontiguousarray(a).reshape(-1).view(np.uint32)
    ptab = np.zeros(4096, np.uint16)
    ptab[:nb] = pt
    put(M.ONES, u32(bf16(np.ones(1024))))
    one = lambda j, off, a: km.__setitem__((j, slice(off // 4, off // 4 + a.size)), a)
    one(M.HOME, M.LATW, u32(G["nw"].astype(np.float32)))
    for off, a in key_constants(Checkpoint(), layer).items():
        one(0, getattr(M, off), a)
    for i in range(N):
        put(M.ITD + i * 1024, u32(np.concatenate([G["rope"][0][i], G["rope"][1][i], G["rope4"][0][i], G["rope4"][1][i]]).astype(np.float32)))
    GAP, LEAD = 20 * 1350, int(3.2 * 1350)
    P, NO, FP = ttnn.DataMovementProcessor, ttnn.NOC, ttnn.KernelDescriptor.SourceType.FILE_PATH
    dram = lambda a: ttnn.from_torch(torch.from_numpy(a.view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
    dl, dk = dram(lat_pages), dram(key_pages)
    dp = dram(np.zeros((4, 16, M.PARTPAGE // 4), np.uint32) if G["part"] is None else np.repeat(G["part"][None], 4, 0))
    tab = np.zeros((4, 16, M.PTPAGE // 2), np.uint16)
    tab[:, slot] = ptab
    dt = dram(tab.view(np.uint32))
    for i in range(N):
        put(M.TABLE + i * 32, np.array([pos[i], slot], np.uint32))
    # shards are placed in the order of the core range set: put every core's data by its place there
    kb = l1(m, KC, np.broadcast_to(km, (4, *km.shape)).copy())
    lb = l1(m, LC, np.zeros((4, 2, M.L_SIZE // 4), np.uint32))
    wl = [c for c, _ in WC]
    wb = l1(m, wl, np.zeros((4, 32, (64 + M.W_SIZE) // 4), np.uint32))
    wd = l1(m, wl, wi.reshape(4, 32, -1).copy().view(np.uint32))
    res = l1(m, wl, np.zeros((4, 32, (1024 + N * KEEP) // 4), np.uint32))
    xy = lambda c: noc(m, c)[0] | noc(m, c)[1] << 8
    box = lambda a, b: xy(a) | xy(b) << 16
    t32 = ttnn.Tile

    def cb(i, dt, shape):
        s = t32(shape).get_tile_size(dt)
        return ttnn.CBDescriptor(total_size=s, core_ranges=crs(KC), format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=s, tile=ttnn.TileDescriptor(t32(shape)))])

    sig = lambda i, n: ttnn.CBDescriptor(total_size=16 * n, core_ranges=crs(KC), format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])
    cbs = [cb(M.C_F32, ttnn.float32, (32, 32)), cb(M.C_Q, ttnn.bfloat16, (16, 32)), cb(M.C_KEY, ttnn.bfloat8_b, (32, 16)), cb(M.C_L, ttnn.bfloat16, (32, 32)),
           cb(M.C_INT, ttnn.uint32, (32, 32)), cb(M.C_S, ttnn.float32, (4, 16)), cb(M.C_O32, ttnn.float32, (32, 32)), cb(M.C_ROW16, ttnn.bfloat16, (4, 16)),
           cb(M.C_INTO, ttnn.uint32, (16, 16)), cb(M.C_P, ttnn.bfloat16, (32, 32)), sig(M.KR, M.RINGP), sig(M.SA, 64), sig(M.SB, 64), sig(M.SC, 4),
           cb(M.C_B16, ttnn.bfloat16, (16, 16)), cb(M.C_H32, ttnn.float32, (16, 32)), cb(M.C_F16, ttnn.float32, (16, 16))]  # fmt: skip
    dm = lambda n, risc: ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[NO.NOC_0, NO.NOC_1][n])
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (M.C_F32, M.C_INT):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True)
    cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
    nid = lambda i: m.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
    prog = ttnn.MeshProgramDescriptor()
    for chip in range(4):
        common = [kb.buffer_address(), lb.buffer_address(), wb.buffer_address() + 64, wb.buffer_address(), N, chip, dl.buffer_address(), dk.buffer_address(), dp.buffer_address(), dt.buffer_address(), 0, 0, box((2, 6), (5, 9)), box((7, 7), (10, 8))] + [xy(c) for c in KC + LC + wl]
        ks = []

        def add(src, cores, args, cfg, ct=(), defs=()):
            ra = ttnn.RuntimeArgs()
            for i, (x, y) in enumerate(cores):
                ra[x][y] = args(i, (x, y))
            ks.append(ttnn.KernelDescriptor(kernel_source=src, source_type=FP, core_ranges=crs(cores), compile_time_args=list(ct), defines=list(defs), runtime_args=ra, common_runtime_args=common, config=cfg))

        add(KD + "d_lane.cpp", LC, lambda i, c: [i], dm(1, 0), defs=[("SEND", "1")])
        add(KD + "d_lane.cpp", LC, lambda i, c: [i], dm(0, 1), defs=[("SEND", "0")])
        add(KD + "d_a.cpp", KC, lambda i, c: [i], dm(0, 1))
        add(KD + "d_b.cpp", KC, lambda i, c: [i], dm(1, 0), defs=[(d, "1") for d in defs])
        add(KD + "d_compute.cpp", KC, lambda i, c: [i], cc)
        for n in (0, 1):
            add(HERE + "/d_standin.cpp", [c for c, k in WC if k != n], lambda i, c: [wl.index(c), wd.buffer_address(), res.buffer_address()], dm(n, 1 - n), ct=[GAP, LEAD])
        p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
        for h, c in enumerate(LC):
            for d in (1, 3):
                p.kernels[0].runtime_args[c[0]][c[1]].extend(ttnn.setup_fabric_connection(m, nid(chip), nid(chip + d), h, p, ttnn.CoreCoord(*c)))
        k = ttnn.MeshCoordinate(0, chip)
        prog[ttnn.MeshCoordinateRange(k, k)] = p

    def stalled():  # where every core is
        rd = lambda chip, c, a, n: np.array(read_core_l1(m, ttnn.CoreCoord(*c), a, n * 4, ttnn.MeshCoordinate(0, chip)), np.uint32)
        try:
            for chip in range(4):
                for j, c in enumerate(KC):
                    h = rd(chip, c, kb.buffer_address(), 0x220 // 4)
                    s = np.stack([rd(chip, c, kb.buffer_address() + M.STAMPS + i * 192, 48) for i in range(N)]).reshape(N, 3, 16) != 0
                    last = ["%d:%s" % (s[:, r].any(1).sum() - 1, "".join(map(str, np.flatnonzero(s[max(0, s[:, r].any(1).sum() - 1), r])))) for r in range(3)]
                    print("RES stall", chip, j, "a b t", *last, "| sum home W qi qi qv qv cut l1 l2 row hist", *h[0:48:4], "hx", *h[48:64:4], "amb", h[64], "ax", *h[68:84:4], "sel", h[84], "cmd", *h[92:95], "done", h[104], h[108], "cut", *h[128:136])
                for c in LC:
                    print("RES stall lane", chip, c, rd(chip, c, lb.buffer_address(), 100)[::4].tolist())
        except Exception as e:
            print("RES dump failed", repr(e)[:300])
        faulthandler.dump_traceback()
        os._exit(125)

    tm = threading.Timer(40, stalled)
    tm.daemon = True
    tm.start()
    ttnn.generic_op([kb, lb, wb, wd, res, dl, dk, dp, dt], prog)
    print("RES launched")
    ttnn.synchronize_device(m)
    tm.cancel()
    kg, rg_, lg = back(kb, 24), back(res, 32), back(lb, 2)
    kafter = [ttnn.to_torch(x).numpy().astype(np.int64).astype(np.uint32).reshape(pool, -1) for x in ttnn.get_device_tensors(dk)]
    after = [ttnn.to_torch(x).numpy().astype(np.int64).astype(np.uint32).reshape(pool * 16, -1) for x in ttnn.get_device_tensors(dl)]
    return check(G, layer, N, pos, T, pt, keyq, kg, rg_, lg, after, lat_pages, good, kafter, key_pages)


def check(G, layer, N, pos, T, pt, keyq, kg, rg, lg, after, lat_pages, good, kafter, key_pages):
    fail = []
    # memory state after the run belongs to the last item: scores, lists
    p, own = int(pos[-1]), int(pos[-1]) // 4
    inv = {int(b): i for i, b in enumerate(pt)}
    word = lambda off, n: kg[:, :, off // 4 : off // 4 + n]
    if own > 511:
        y = np.full(own, 0, np.uint32)
        for c in range(4):
            n = (own + 3 - c) // 4
            for j in range(24):
                nbj = max(0, -(-(-(-n // 16) - j) // 24))
                for i in range(-(-nbj // 4)):
                    s = kg[c, j, (M.SCORES + i * 256) // 4 :][:64]
                    for w in range(64):
                        g = ((j + (i * 4 + 2 * (w & 1) + (w >> 5)) * 24) << 4) + (w & 14) + (w >> 4 & 1)
                        if g < n:
                            y[g * 4 + c] = s[w]
        dev = y.copy().view(np.float32).astype(np.float64) - 96
        cs, sn = G["rope"][0][-1], G["rope"][1][-1]
        q = G["iq"][-1].reshape(16, 128).astype(np.float64).copy()
        r = q[:, 64:].copy()
        q[:, 64::2], q[:, 65::2] = r[:, 0::2] * cs[0::2] - r[:, 1::2] * sn[0::2], r[:, 1::2] * cs[1::2] + r[:, 0::2] * sn[1::2]
        hw = G["kv"][-1][704:720].astype(np.float64) / np.sqrt(2048)
        ref = np.maximum(q @ keyq[:own].astype(np.float64).T, 0).T @ hw
        e = np.abs(dev - ref)
        if os.environ.get("DSA_SAVE"):
            np.savez(os.environ["DSA_SAVE"], dev=dev, ref=ref, kg=kg[0], q=q, hw=hw, keyq=keyq[:own])
        print(f"RES scores of {own} groups: range {ref.min():.2f}..{ref.max():.2f}, error max {e.max():.1e} mean {e.mean():.1e}")
        print("RES   largest errors, group device reference:", ", ".join(f"{g} {dev[g]:.3f} {ref[g]:.3f}" for g in np.argsort(-e)[:4]), "; groups closed by this run:", [int(v) // 4 for v in pos if v % 4 == 3])
        e = e / np.maximum(1, np.abs(ref) / 16) if G.get("kind") else e
        fail += ["scores"] * bool(not e.max() < 0.05)
        want = set(np.lexsort((np.arange(own), -y.astype(np.int64)))[:511].tolist())
    else:
        want = set(range(own))
    got, lists = set(), []
    for c in range(4):
        nt = kg[c, 0, M.HDR2 // 4 :][:2]
        l = kg[c, 0, M.LST // 4 :][: nt[0]]
        ids = [(inv[int(x) >> 4] * 16 + (int(x) & 15)) * 4 + c for x in l]
        lists.append(len(ids))
        got |= set(ids)
        same = all((kg[c, j, M.LST // 4 :][: nt[0]] == l).all() and (kg[c, j, M.HDR2 // 4 :][:2] == nt).all() for j in range(24))
        fail += ["lists differ between cores"] * (not same) + ["double"] * (len(set(ids)) != len(ids))
    okset = got == want | {own}
    if os.environ.get("DSA_PICKS"):  # for picks.py: against prefill's choice
        np.save(f"{os.environ['DSA_PICKS']}/decode_{layer}_{p}.npy", np.array(sorted(got)))
    print(f"RES chosen groups per chip {lists}, exact choice from the device's scores: {okset}" + ("" if okset else f" missing {sorted(want - got)[:5]} extra {sorted(got - want - {own})[:5]}"))
    fail += ["choice"] * (not okset)
    cut = kg[0, 23, M.CUT // 4 :][:8]
    if own > 511:
        print(f"RES cut window {cut[0]:#x}..{cut[1]:#x} shift {cut[2]}, {cut[5]} of {cut[4]} candidates wanted")
    # output of every item; the set of the earlier items is recomputed on the host
    keep = rg[:, :, 1024 // 4 :].reshape(4, 32, N, -1)
    num = f32(keep[..., :1024].copy().view(np.uint16)).reshape(4, 32, N, 4, 512).astype(np.float64)
    den = keep[..., 1024:1088].copy().view(np.float32).reshape(4, 32, N, 4, 16).astype(np.float64)
    fail += ["parts of a bank differ"] * (not all((keep[:, r::4] == keep[:, 0::4]).all() for r in range(4))) + ["divisor row"] * (not (den == den[..., :1]).all())
    num, den = num[:, 0::4].sum(3).transpose(2, 0, 1, 3).reshape(N, 32, 512), den[:, 0::4, :, :, 0].sum(3).transpose(2, 0, 1).reshape(N, 32)
    o = num / (den + np.exp(G["sink"].astype(np.float64)))[..., None]
    for i in range(N):
        q_, o_ = int(pos[i]), int(pos[i]) // 4
        if i == N - 1:
            sel = np.array(sorted(got))
        else:
            cs, sn = G["rope"][0][i], G["rope"][1][i]
            q = G["iq"][i].reshape(16, 128).astype(np.float64).copy()
            r = q[:, 64:].copy()
            q[:, 64::2], q[:, 65::2] = r[:, 0::2] * cs[0::2] - r[:, 1::2] * sn[0::2], r[:, 1::2] * cs[1::2] + r[:, 0::2] * sn[1::2]
            s = np.maximum(q @ keyq[:o_].astype(np.float64).T, 0).T @ G["kv"][i][704:720].astype(np.float64)
            sel = np.r_[np.arange(o_) if o_ <= 511 else np.argsort(-s, kind="stable")[:511], o_]
        tok = (sel[:, None] * 4 + np.arange(4)).reshape(-1)
        tok = tok[tok <= q_]
        L, R = G["lat"][tok].astype(np.float64), G["kr"][tok].astype(np.float64)
        S = (G["qv"][i] @ L.T + G["q"][i][:, 192:].astype(np.float64) @ R.T) / 16
        E = np.exp(S)
        w = E @ L / (E.sum(1) + np.exp(G["sink"]))[:, None]
        rel = np.linalg.norm(o[i] - w, axis=1) / np.linalg.norm(w, axis=1)
        h, parts = int(rel.argmax()), np.linalg.norm(E @ np.abs(L), axis=1) / (E.sum(1) + np.exp(G["sink"]))
        line = f"RES pos {q_:7d}: o per head, error median {np.median(rel):.1e} max {rel.max():.1e} (head {h}: absolute {np.linalg.norm(o[i][h] - w[h]):.1e}, o {np.linalg.norm(w[h]):.2f}, of |parts| {parts[h]:.2f})"
        if G["heads"] is not None:
            v = np.einsum("hl,hvl->hv", o[i], G["kvb"][:, 192:])
            r = np.linalg.norm(v - G["heads"][i]) / np.linalg.norm(G["heads"][i])
            line += f"; attn_heads against the golden {r:.1e}"
        print(line)
        fail += ["o"] * bool(not rel.max() < 3e-2)
    # rows written
    bad = 0
    for i in range(N):
        g = int(pos[i]) // 4
        page = int(pt[pos[i] // 256]) * 16 + (g // 4) % 16
        r = after[g % 4][page].copy().view(np.uint16).reshape(36, 4, 16)[:, pos[i] % 4].reshape(-1)
        d = np.abs(f32(r) - f32(good[i]))
        bad += int((d > 2e-2 * np.abs(f32(good[i])) + 2e-2).sum())
        lat_pages[g % 4][page].view(np.uint16).reshape(36, 4, 16)[:, pos[i] % 4] = r.reshape(36, 16)
    other = sum(int((after[c] != lat_pages[c]).sum()) for c in range(4))
    print(f"RES new rows: {bad} values off, {other} other words of the pool changed")
    fail += ["rows"] * bool(bad or other)
    # the last token's group, if it is complete: its key in DRAM
    if pos[-1] % 4 == 3 and G["part"] is not None and N == 1:
        c = own % 4
        pg = kafter[c][pt[pos[-1] // 256]].copy().view(np.uint8).reshape(4, 544)
        k = own // 4 % 16
        m, ex = pg[:, 32:].reshape(4, 2, 16, 16)[:, :, k], pg[:, :32].reshape(4, 2, 16)[:, :, k]
        v = (np.where(m >> 7, -1.0, 1.0) * (m & 127) * np.exp2(ex.astype(np.float64) - 133)[..., None]).reshape(-1)
        w = G.get("own key", G["key"][own]).astype(np.float64)  # the kernel pools it from the tokens, whatever keys the case has put in DRAM
        e = np.linalg.norm(v - w) / np.linalg.norm(w)
        was = key_pages[c][pt[pos[-1] // 256]].copy().view(np.uint8).reshape(4, 544)
        was[:, 32:].reshape(4, 2, 16, 16)[:, :, k], was[:, :32].reshape(4, 2, 16)[:, :, k] = m, ex
        alone = bool((was == pg).all()) and all(int((kafter[i] != key_pages[i]).any(1).sum()) == (i == c) for i in range(4))
        print(f"RES pooled key of group {own} against the golden: {e:.1e}, bytes 0x80: {(m == 0x80).sum()}, nothing else changed: {alone}")
        fail += ["key"] * bool(not e < 2e-2 or (m == 0x80).any() or not alone)
    # times
    t = rg[:, :, 16 : 16 + 4 * N].reshape(4, 32, N, 4).astype(np.int64)
    t0 = t[..., 0].min(1)
    print("RES o on the W cores after [us], worst chip:", np.round((t[..., 1].max(1) - t0).max(0) / 1350, 2).tolist())
    st = word(M.STAMPS, 48 * N).reshape(4, 24, N, 48).astype(np.int64)
    ls = lg[:, 0:2, M.L_STAMPS // 4 :][:, :, : 4 * N].reshape(4, 2, N, 4).astype(np.int64)
    names = {"a": {1: "keys read", 2: "P sent", 3: "columns sent"}, "b": {1: "sums passed on", 2: "scored", 3: "lists sent", 4: "hub: histograms in", 5: "hub: chips in", 6: "hub: cut", 7: "hub: list 1", 8: "hub: list 2", 9: "P sent", 10: "columns sent"},
             "t": {0: "sums here", 1: "index query here", 2: "scored", 3: "unit ready", 4: "units done", 5: "columns done"}}  # fmt: skip
    for i in sorted({N - 1, max(0, N - 2)}):
        print(f"RES times of pos {pos[i]} [us]: first, median, last over the cores of chip 0")
        for l, k in (("index query sent", 0), ("qv sent", 1), ("sums to W", 2)):
            print(f"RES   lane {l:22s}", np.round((ls[0, :, i, k] - t0[0, i]) / 1350, 2).tolist())
        for b, (who, d) in enumerate(names.items()):
            for k, n in d.items():
                v = st[0, :, i, b * 16 + k]
                v = v[v != 0]
                if len(v):
                    v = (v - t0[0, i]) / 1350
                    print(f"RES   {who} {n:24s} {v.min():7.2f} {np.median(v):7.2f} {v.max():7.2f}")
    print("RES", "FAIL " + str(sorted(set(fail))) if fail else "PASS")
    bits = zlib.crc32(np.ascontiguousarray(keep[..., :1088])), zlib.crc32(np.stack(after)), zlib.crc32(np.stack(kafter)), zlib.crc32(np.array(sorted(got)))
    print("RES checksums: sums and divisors of o %08x, latents in DRAM %08x, keys %08x, chosen groups %08x" % bits)
    return fail, kg[:, :, PATHS_AT // 4 :][:, :, : len(PATHS)].astype(np.int64).sum((0, 1)), bits


if __name__ == "__main__":
    main()
