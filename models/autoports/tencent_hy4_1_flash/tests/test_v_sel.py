"""The selection for 16 users alone (tt/kernels/v_map.h), all four chips.

  python tests/test_v_sel.py <layer> <context tokens> [plain | ties | same | wide | near | clump | keys | slow | miss | copy | list] [repeats]

Context 4096: every user reads the golden text mixed4k at a position of its own. Longer: golden keys repeated with noise, every user
with its blocks in an order of its own. ties: 40 different keys only. same: 2 (a K core
has more equal scores than places for notes). wide: scores 6 times as large (the cut lies outside the first
histogram). near: scores 1/50 (all of them in a few buckets).
keys (context 4096): one item, then the new tokens' keys and the pooled keys of finished groups against the goldens.
slow: a K core that has no batches in item 3 has a compute thread that comes 100 us late to it.
miss, copy, list (context 40960): two rows only, chosen by the host's own count so that a word of L1 that is awaited as the end of a message
holds that value already, from other data. miss: two counts of a histogram (0, 1) equal the number of a core's list at item 1024, the 86th
step after the counters began; its groups would be missing. copy: the same, and what would be taken for the list's length is 65536 or more.
list: a word of a core's list equals the number of a histogram of the next item, whose core comes 100 us late.
Items: all 16 users; the same in other rows; user 0 alone; user 0 between users with other positions (unused rows, short and long
contexts); the first again `repeats` times. Checks: scores against fp64; every list against the exact choice from the device's own
scores (last item) or from fp64 (every item, but for groups within the error of the cut); every user's list the same in all items,
word for word; the same cut on all chips."""
import faulthandler, functools, os, re, sys, threading
import numpy as np, torch, ttnn
from ttnn._experimental.reload import read_core_l1
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint, load_cfg, rope_tables
from models.autoports.tencent_hy4_1_flash.tests.test_dsa import bf16, bfp8, f32, key_constants
from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh, noc
from models.autoports.tencent_hy4_1_flash.tt.decode import program as one
from models.autoports.tencent_hy4_1_flash.tt.decode16 import program as D

print = functools.partial(print, flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
KD = os.path.join(os.path.dirname(HERE), "tt/kernels/")
U, PRIOR, GAP = 16, 511, 20 * 1350


def _map():
    env = {}
    for f in ("d_map.h", "v_map.h"):
        src = re.sub(r"//.*|dsa::", "", open(KD + f).read())
        for body in re.findall(r"constexpr uint32_t ([^;(]*);", src) + re.findall(r"enum Arg : uint32_t \{([^}]*)\}", src)[: f == "v_map.h"]:
            last = -1
            for part in body.split(","):
                k, _, v = part.partition("=")
                last = env[k.strip()] = eval(v, {}, env) if v else last + 1
    return type("M", (), env)


M = _map()


def cores():
    kc, lanes = one.Roles().d, one.Roles().lanes
    user = D.Roles().user
    if set(user) & set(kc):
        free = [c for c in D.GRID if c not in kc and c not in lanes and c not in D.Roles().noc and c != D.Roles().hub]
        user = sorted(free, key=lambda c: abs(c[0] - 5) + abs(c[1] - 4.6))[:U]
    return kc, user, lanes


groups_of = lambda own, chip: (own + 3 - chip) >> 2
batches = lambda pos, chip: 0 if pos < 0 or pos >> 2 <= PRIOR else (groups_of(pos >> 2, chip) + 63) >> 6


def split(pos, chip):
    """[(pass, core, user, first batch, batches)] as v_a.hpp"""
    out, u, p = [], 0, 0
    while u < U:
        v, s = u, 0
        while v < U and s + batches(pos[v], 0) <= M.CAPT:
            s += batches(pos[v], 0)
            v += 1
        n = sum(batches(pos[w], chip) for w in range(u, v))
        for j in range(M.K):
            lo, hi, a = n * j // M.K, n * (j + 1) // M.K, 0
            for w in range(u, v):
                b = batches(pos[w], chip)
                if max(a, lo) < min(a + b, hi):
                    out.append((p, j, w, max(a, lo) - a, min(a + b, hi) - max(a, lo)))
                a += b
        u, p = v, p + 1
    return out


def l1(m, cs, a):
    a = torch.from_numpy(np.ascontiguousarray(a).view(np.int32))[:, None]
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cs), [1, a.shape[-1]], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(a, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))


def back(t, n):
    return np.stack([ttnn.to_torch(x).numpy().astype(np.int64).astype(np.uint32).reshape(n, -1) for x in ttnn.get_device_tensors(t)])


def stages(layer):
    """the layer's golden stages; where none are kept, the reference's from the layer's golden input"""
    g, names = Golden("mixed4k"), ("attn_in", "q_a_norm", "index_group_keys", "index_token_keys")
    if os.path.exists(f"{g.dir}/stage_{layer:02d}.safetensors"):
        return {n: g.stage(layer, n).float() for n in names}
    from models.autoports.tencent_hy4_1_flash.ref import hy_ref

    class Got(Exception):
        pass

    ref, out = hy_ref.HyRef(), {}
    real = ref.index_groups

    def index_groups(l, sq, h, qr, cos, sin, cap):
        real(l, sq, h, qr, cos, sin, out.__setitem__)
        out.update(attn_in=h, q_a_norm=qr)
        raise Got

    ref.index_groups = index_groups
    sq = hy_ref.Seq(g.tokens)
    sq.x = g.resid_in(layer)
    try:
        with torch.no_grad():
            ref.layer(layer, [sq])
    except Got:
        return {n: out[n] for n in names}


class People:
    """who can sit in a row: position, slot (its page table), query, head weights; exact scores of its groups"""

    def __init__(self, layer, T, mode, positions, rng):
        ck, c, g = Checkpoint(), load_cfg(), Golden("mixed4k")
        w = lambda n: ck.raw(f"model.layers.{layer}.self_attn.compressed_indexer.{n}").float()
        st = stages(layer)
        key, T0 = st["index_group_keys"].numpy(), len(g.tokens)
        nb = -(-T // 256)
        self.pool = nb + 9
        if T > T0:
            n = -(-(self.pool * 64) // len(key))
            key = np.concatenate([key + (rng.standard_normal(key.shape).astype(np.float32) * 0.3 * key.std() if i else 0) for i in range(n)])
        if mode == "ties":
            key = key[rng.integers(0, 40, len(key))]
        if mode == "same":
            key = key[rng.integers(0, 2, len(key))]
        if mode == "clump":  # nearly all of the best groups live on chip 0
            key[np.arange(len(key)) % 4 != 0] *= 0.3
        content = np.zeros((self.pool, 64, 128), np.float32)
        place = rng.permutation(self.pool - 1)[:nb] + 1
        if T <= T0:
            content[place] = key[: nb * 64].reshape(nb, 64, 128)
        else:
            content[1:] = key[: (self.pool - 1) * 64].reshape(-1, 64, 128)
        pages, self.keys = bfp8(content.reshape(self.pool, 16, 4, 128).transpose(2, 0, 1, 3).reshape(4 * self.pool, 16, 128))
        self.pages = np.ascontiguousarray(pages).view(np.uint32).reshape(4, self.pool, -1)
        self.keys = self.keys.reshape(4, self.pool, 16, 128).transpose(1, 2, 0, 3).reshape(self.pool, 64, 128)  # as the pages hold them
        self.pos = np.array(positions)
        src = torch.from_numpy(np.minimum(self.pos, T0 - 1) if T <= T0 else self.pos * 7 % (T0 - 8) + 8)
        h, qr = st["attn_in"][src], st["q_a_norm"][src]
        q = (qr @ w("query_projection.weight").T).numpy().reshape(-1, 16, 128)
        cs, sn = [t.numpy() for t in rope_tables(torch.from_numpy(self.pos), c.rope, c.theta_dsa)]
        cs, sn, r = cs[:, None], sn[:, None], q[:, :, 64:].copy()
        q[:, :, 64::2], q[:, :, 65::2] = r[..., 0::2] * cs[..., 0::2] - r[..., 1::2] * sn[..., 0::2], r[..., 1::2] * cs[..., 1::2] + r[..., 0::2] * sn[..., 1::2]
        self.q = bf16(q)
        self.hw = (h @ w("head_weight_projection.weight").T).numpy() / np.sqrt(2048).astype(np.float32) * {"wide": 6, "near": 0.02}.get(mode, 1)
        self.hw = self.hw.astype(np.float32)
        g0 = self.pos // 4 * 4
        tk = st["index_token_keys"].numpy()
        self.tk = np.concatenate([(h @ w("token_key_projection.weight").T).numpy(), cs[:, 0], sn[:, 0]], 1).astype(np.float32)  # with cos and sin of the position
        self.part = np.full((len(self.pos), 4, 128), 0x7FC0, np.uint16)  # the tokens of the group before this one, else garbage
        self.want_t = tk[src.numpy()]
        for i, p in enumerate(self.pos):
            if T <= T0:
                self.part[i, : p % 4] = bf16(tk[g0[i] : p])
        self.want_k = key[np.minimum(self.pos // 4, len(key) - 1)]
        self.pt = np.stack([place if T <= T0 else rng.permutation(self.pool - 1)[:nb] + 1 for _ in self.pos])
        self.ref = []
        for i, p in enumerate(self.pos):
            s = np.maximum(self.keys.reshape(-1, 128) @ f32(self.q[i]).T, 0) @ self.hw[i]
            self.ref.append(s.reshape(self.pool, 64)[self.pt[i]].reshape(-1)[: p >> 2])

    def keep(self, i):
        for n in ("pos", "q", "hw", "tk", "part", "want_t", "want_k", "pt"):
            setattr(self, n, getattr(self, n)[i])
        self.ref = [self.ref[j] for j in i]

    def query(self, i):
        """query tiles [16 heads x 32] and weights as words"""
        t = self.q[i].reshape(16, 4, 2, 16).transpose(1, 2, 0, 3)
        return np.concatenate([np.ascontiguousarray(t).reshape(-1).view(np.uint32), (self.hw[i] / 2).view(np.uint32), self.tk[i].view(np.uint32)])  # half: relu(x) = (x + |x|) / 2


W64 = np.arange(64)
LOCAL = (((W64 & 1) << 1) + (W64 >> 5)) * 16 + (W64 & 14) + (W64 >> 4 & 1)  # word of a batch -> group of the batch


def clash(P, pair, mode):
    """two rows: where their data equal a number that is awaited at the same place. [(word there, its core's position among the row's cores, K core, words before it)]"""
    pos, out = [P.pos[pair[0]], P.pos[pair[1]]] + [-1] * 14, []
    for u, s in enumerate(pair):
        y = P.ref[s]
        b = [np.clip(np.floor((y + d + 8) * 32), 0, M.BINS - 1).astype(int) for d in (0, -0.004, 0.004)]  # the device's scores are not exactly these
        if mode == "list":  # the first cut
            total = np.bincount(b[0], minlength=M.BINS)
            above = np.concatenate([np.cumsum(total[::-1])[::-1], [0]])
            cut = int(np.flatnonzero(above >= PRIOR)[-1])
            if total[cut] > M.CAP or above[cut] == PRIOR or cut in (0, M.BINS - 1):
                continue
        for c in range(4):
            cs = [(j, b0, nb) for _, j, v, b0, nb in split(pos, c) if v == u]
            for r in range(min(len(cs), M.SELN)):
                q = 3 * (r + 1) - (mode == "list")
                if q >= len(cs):
                    break
                j, b0, nb = cs[r if mode == "list" else q]
                if mode == "list":  # this core's list as v_b.hpp writes it: the word at the end of histogram q
                    loc = (b0 + np.arange(nb))[:, None] * 64 + LOCAL
                    loc = loc.reshape(-1)
                    word = np.arange(nb * 64)
                    k = loc * 4 + c < len(y)
                    loc, word = loc[k], word[k]
                    e, x = word << 19 | P.pt[s][loc >> 4].astype(np.int64) * 16 + (loc & 15), [bb[loc * 4 + c] for bb in b]
                    if ((x[0] > cut) != (x[1] > cut)).any() or ((x[0] > cut) != (x[2] > cut)).any() or ((x[0] >= cut) != (x[1] >= cut)).any() or ((x[0] >= cut) != (x[2] >= cut)).any():
                        continue
                    sure, cand = e[x[0] > cut], e[x[0] == cut]
                    n = (len(sure) + 2 * len(cand) + 3) // 4 * 4
                    l = np.zeros(n, np.int64)
                    l[: len(sure)], l[len(sure) + 1 : len(sure) + 2 * len(cand) : 2] = sure, cand
                    at = n - 1 - 4 * r
                    if at >= 0 and l[at] and l[at] % 64 == 0:
                        out.append((int(l[at]), q, cs[q][0], []))
                else:
                    h = [np.bincount(bb[c::4][b0 * 64 : (b0 + nb) * 64], minlength=M.BINS)[8 * r : 8 * r + 8] for bb in b]
                    if (h[0] == h[1]).all() and (h[0] == h[2]).all():
                        w = [int(h[0][2 * i] | h[0][2 * i + 1] << 16) for i in range(4)]
                        if w[3] == (1024 << 6 | r):
                            out.append((w[3], r, j, w[:3]))
    return out


R = 64 + 16 * (2176 + 48)  # results on a user core


def prepare(layer, T, mode="plain", reps=1):
    rng = np.random.default_rng(3)
    full = [T - 1 - 37 * i for i in range(16)] if T > 4096 else [4095, 4091, 4075, 3903, 3777, 3502, 3331, 3111, 2999, 2803, 2600, 2402, 2047, 1535, 7, 3] if mode == "keys" else [4095, 4094, 4001, 3900, 3777, 3500, 3333, 3111, 2999, 2800, 2600, 2400, 2300, 2100, 2049, 2048]
    others = [T // 2 + 3, T // 2 + 700, 2047, 1500, 257, 12, 3, 0]
    if mode in ("miss", "copy", "list"):  # rows of the lengths at which the server stopped
        P = People(layer, T, mode, [27278 + int(v) for v in rng.integers(-3000, 3000, 24)] + [38162 + int(v) for v in rng.integers(-3000, 2700, 24)], rng)
        found = []
        for p in ((a, b) for a in range(24) for b in range(24, 48)):
            for p in (p, p[::-1]):
                x = clash(P, p, mode)
                if mode != "list":
                    x = [v for v in x if v[1] == 0 and (v[3][0] >= 65536) == (mode == "copy")]
                found += [(len(x), p, x)] * bool(x)
        n, p, x = max(found, key=lambda v: v[0])
        P.keep(list(p))
        before, slow = (x[0][0] // 64 - 2, (x[0][2] + 1, 1, x[0][0] // 64)) if mode == "list" else (1023, (0, 0, 0))
        print(f"RES rows at {P.pos.tolist()} (one of {len(found)} of 1152 pairs): item {before + 1} first; word, core of the row, K core, words before it: {[(hex(w), r, j, b) for w, r, j, b in x]}")
        seats = [[0, 1] + [-1] * 14] * 3
        return (P, seats, *tables(P, seats), before, slow)
    P = People(layer, T, mode, full + others, rng)
    none = [-1] * 16
    alone, mixed = list(none), [17, -1, 19, 0, 20, -1, 21, 22, 16, 23, -1, 18, 5, -1, 20, -1]
    alone[7] = 0
    seats = [list(range(16)), [(u + 5) % 16 for u in range(16)], alone, mixed] + [list(range(16))] * reps  # person in every row
    if mode == "keys":
        assert T == 4096
        seats = seats[:1]
    return (P, seats, *tables(P, seats), 0, (1, 2, 3) if mode == "slow" else (0, 0, 0))


def tables(P, seats):
    N = len(seats)
    assert N <= 16
    pos = np.array([[P.pos[s] if s >= 0 else -1 for s in row] for row in seats])
    tab = np.zeros((N, 32), np.uint32)
    tab[:, :16] = pos.astype(np.int64) & 0xFFFFFFFF
    tab[:, 16:] = np.maximum(np.array(seats), 0)
    qs = np.zeros((U, N, 1296), np.uint32)
    for i, row in enumerate(seats):
        for u, s in enumerate(row):
            if s >= 0:
                qs[u, i] = P.query(s)
    pts = np.zeros((4, len(P.pos), M.PTPAGE // 2), np.uint16)
    pts[:, :, : P.pt.shape[1]] = P.pt
    return pos, tab, qs, pts


def main():
    torch.set_num_threads(4)
    a = sys.argv[1:]
    P, seats, pos, tab, qs, pts, before, slow = prepare(int(a[0]), int(a[1]), *a[2:3], *[int(x) for x in a[3:4]])
    N, KC, UC, LC, keys = len(seats), *cores(), "keys" in a
    sub, lay = (9, -(-P.pool // 8) * 8) if keys else (0, P.pool)  # layer number; its pages in the buffers
    layers = lambda x: np.concatenate([np.zeros((4, sub * lay, x.shape[2]), x.dtype), x, np.zeros((4, lay - P.pool, x.shape[2]), x.dtype)], 1)
    part = np.zeros((4, (sub + 2) * 16, M.PARTPAGE // 4), np.uint32)
    part[:, sub * 16 : sub * 16 + len(P.part)] = np.ascontiguousarray(P.part).reshape(len(P.part), -1).view(np.uint32)
    km = np.zeros((M.K, M.VK_SIZE // 4), np.uint32)
    if keys:
        c0 = (sub >> 3) * M.KCS
        for n, v in key_constants(Checkpoint(), int(a[0])).items():
            o = (c0 + {"KM_V": M.KC_V, "KM_G": M.KC_G, "KN_T": M.KC_NT, "KN_K": M.KC_NK, "ROPE3": M.KC_R3, "APE": M.KC_APE}[n]) // 4
            km[M.KEY0 + sub % 8, o : o + v.size] = v
    NP, NO, FP = ttnn.DataMovementProcessor, ttnn.NOC, ttnn.KernelDescriptor.SourceType.FILE_PATH
    with mesh("FABRIC_1D_RING") as m:
        dram = lambda a: ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(a).view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
        dk, dt, dp = dram(layers(P.pages)), dram(pts.view(np.uint32)), dram(part)
        rep = lambda a: np.broadcast_to(a, (4, *a.shape)).copy()
        every = KC + UC + LC
        tb = l1(m, every, rep(np.broadcast_to(tab.reshape(-1), (len(every), tab.size))))
        z = [np.zeros((4, len(c), n // 4), np.uint32) for c, n in ((KC, M.VB_SIZE), (UC, M.VU_SIZE), (LC, M.VL_SIZE))]
        z[1][:, :, 12] = before  # the item before has been kept
        kb, ub, lb = [l1(m, c, x) for c, x in zip((KC, UC, LC), z)]
        qb, rb = l1(m, UC, rep(qs.reshape(U, -1))), l1(m, UC, np.zeros((4, U, R // 4), np.uint32))
        xb = l1(m, KC, rep(km)) if keys else None
        xy = lambda c: noc(m, c)[0] | noc(m, c)[1] << 8
        t32 = ttnn.Tile

        def cb(cs, i, dt, shape):
            s = t32(shape).get_tile_size(dt)
            return ttnn.CBDescriptor(total_size=s, core_ranges=crs(cs), format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=s, tile=ttnn.TileDescriptor(t32(shape)))])

        sig = lambda cs, i, n: ttnn.CBDescriptor(total_size=16 * n, core_ranges=crs(cs), format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])
        cbs = [cb(KC, M.C_F32, ttnn.float32, (32, 32)), cb(KC, M.C_Q, ttnn.bfloat16, (16, 32)), cb(KC, M.C_KEY, ttnn.bfloat8_b, (32, 16)), cb(KC, M.C_S, ttnn.float32, (4, 16)), sig(KC, M.KR, M.RINGP), sig(KC, M.SB, M.ADRP), sig(KC, M.SA, 2), sig(KC, M.SC, 4), cb(KC, M.C_L, ttnn.bfloat16, (32, 32)), cb(KC, M.C_O32, ttnn.float32, (32, 32)), cb(KC, M.C_B16, ttnn.bfloat16, (16, 16)),
               cb(KC, M.C_H32, ttnn.float32, (16, 32)), cb(KC, M.C_F16, ttnn.float32, (16, 16)),
               cb(UC, M.C_INT, ttnn.uint32, (32, 32)), cb(UC, M.C_INTO, ttnn.uint32, (16, 16)), sig(UC, 26, 2)]  # fmt: skip
        dm = lambda n, risc: ttnn.DataMovementConfigDescriptor(processor=[NP.RISCV_0, NP.RISCV_1][risc], noc=[NO.NOC_0, NO.NOC_1][n])

        def cc(to_dest, full):
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[to_dest] = ttnn.UnpackToDestMode.UnpackToDestFp32
            c = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=full)
            c.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            return c

        nid = lambda i: m.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
        prog = ttnn.MeshProgramDescriptor()
        for chip in range(4):
            common = [kb.buffer_address(), ub.buffer_address(), lb.buffer_address(), chip, dk.buffer_address(), lay // 8 * M.KEYPAGE, dt.buffer_address()] + [xy(c) for c in KC + UC + LC] + [dp.buffer_address(), xb.buffer_address() if keys else 0, tb.buffer_address(), N, sub, before, *slow]
            ks = []

            def add(src, cs, args, cfg, ct=()):
                ra = ttnn.RuntimeArgs()
                for i, (x, y) in enumerate(cs):
                    ra[x][y] = args(i)
                ks.append(ttnn.KernelDescriptor(kernel_source=src, source_type=FP, core_ranges=crs(cs), compile_time_args=list(ct), defines=[], runtime_args=ra, common_runtime_args=common, config=cfg))

            add(KD + "v_lane.cpp", LC, lambda i: [i], dm(1, 0))
            add(KD + "v_a.cpp", KC, lambda i: [i], dm(0, 1))
            add(KD + "v_b.cpp", KC, lambda i: [i], dm(1, 0), ct=[int(keys)])
            add(KD + "v_c.cpp", KC, lambda i: [i], cc(M.C_F32, False), ct=[int(keys)])
            add(KD + "v_u.cpp", UC, lambda i: [i], dm(0, 1))
            add(KD + "v_uc.cpp", UC, lambda i: [i], cc(M.C_INT, True))
            add(HERE + "/v_standin.cpp", UC, lambda i: [i, qb.buffer_address(), rb.buffer_address()], dm(1, 0), ct=[GAP, int(keys)])
            p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
            for h, c in enumerate(LC):
                for d in (1, 3):
                    p.kernels[0].runtime_args[c[0]][c[1]].extend(ttnn.setup_fabric_connection(m, nid(chip), nid(chip + d), h, p, ttnn.CoreCoord(*c)))
            k = ttnn.MeshCoordinate(0, chip)
            prog[ttnn.MeshCoordinateRange(k, k)] = p

        def stalled():  # where every core is
            rd = lambda chip, c, a, n: np.array(read_core_l1(m, ttnn.CoreCoord(*c), a, n * 4, ttnn.MeshCoordinate(0, chip)), np.uint32)
            t = lambda x: f"{x >> 6}.{x & 63}"
            try:
                for chip in range(4):
                    for j, c in enumerate(KC):
                        h = rd(chip, c, kb.buffer_address(), M.STAMPS // 4)
                        s = rd(chip, c, kb.buffer_address() + M.STAMPS, 256).reshape(8, 4, 8) != 0
                        print("RES stall K", chip, j, "table", h[M.SEGH // 4 : M.SEGH // 4 + 2].tolist(), t(h[M.SEGH // 4 + 3]), "busy", h[M.BUSY // 4], "users", h[M.SEG // 4 :][:128].reshape(16, 8)[: h[M.SEGH // 4], 0].tolist(), "cuts", *[t(x) for x in h[7:128:8]], "stamps", s.sum((0, 2)).tolist())
                    for u, c in enumerate(UC):
                        h = rd(chip, c, ub.buffer_address(), 128)
                        q = rd(chip, c, ub.buffer_address() + M.HIN, 6144)[255::256]
                        x = rd(chip, c, ub.buffer_address() + M.HX, 2048)[255::256]
                        print("RES stall U", chip, u, "in", h[0], "L1", h[4], "L2", h[8], "cmd", h[56:60].tolist(), h[60:64].tolist(), "hin", *[t(v) for v in q[:8]], "hx", *[t(v) for v in x], "stamps", (h[64:128].reshape(4, 16) != 0).sum(1).tolist())
                    for c in LC:
                        print("RES stall lane", chip, c, *[t(v) for v in rd(chip, c, lb.buffer_address(), 64)[3::4]])
            except Exception as e:
                print("RES dump failed", repr(e)[:300])
            faulthandler.dump_traceback()
            os._exit(125)

        tm = threading.Timer(25, stalled)
        tm.daemon = True
        tm.start()
        ttnn.generic_op([kb, ub, lb, qb, rb, tb, dk, dt, dp] + [xb] * keys, prog)
        print("RES launched")
        ttnn.synchronize_device(m)
        tm.cancel()
        kg, rg, ug = back(kb, M.K), back(rb, U), back(ub, U)
        if keys:
            host = lambda t: np.stack([ttnn.to_torch(x).numpy().astype(np.int64).astype(np.uint32).reshape(-1, t.shape[-1]) for x in ttnn.get_device_tensors(t)])
            good = check_keys(P, seats[0], sub, lay, layers(P.pages), part, host(dk), host(dp))
    if keys:
        print("RES keys", "PASS" if good else "FAIL")
    check(P, seats, pos, kg, rg, ug, before)


def check_keys(P, row, sub, lay, pages, part, pages1, part1):
    good, errs, errk = True, [], []
    for s in row:
        p, c = int(P.pos[s]), int(P.pos[s]) // 4 % 4
        r, own = p % 4, p // 4
        v = f32(part1[c, sub * 16 + s].copy().view(np.uint16).reshape(4, 128)[r])
        errs.append(np.linalg.norm(v - P.want_t[s]) / np.linalg.norm(P.want_t[s]))
        part[c, sub * 16 + s].view(np.uint16).reshape(4, 128)[r] = part1[c, sub * 16 + s].view(np.uint16).reshape(4, 128)[r]
        if r == 3:
            q, k = sub * lay + int(P.pt[s][p // 256]), own // 4 % 16
            a, b = pages1[c, q].copy().view(np.uint8).reshape(4, 544), pages[c, q].view(np.uint8).reshape(4, 544)
            m, ex = a[:, 32:].reshape(4, 2, 16, 16)[:, :, k], a[:, :32].reshape(4, 2, 16)[:, :, k]
            v = (np.where(m >> 7, -1.0, 1.0) * (m & 127) * np.exp2(ex.astype(np.float64) - 133)[..., None]).reshape(-1)
            errk.append(np.linalg.norm(v - P.want_k[s]) / np.linalg.norm(P.want_k[s]))
            good &= not (m == 0x80).any()
            b[:, 32:].reshape(4, 2, 16, 16)[:, :, k], b[:, :32].reshape(4, 2, 16)[:, :, k] = m, ex
    other = int((pages != pages1).sum() + (part != part1).sum())
    print(f"RES token keys of {len(errs)} users: error max {max(errs):.1e}; pooled keys of {len(errk)}: max {max(errk):.1e}; other words changed: {other}")
    return good and max(errs) < 2e-2 and max(errk) < 2e-2 and other == 0


def check(P, seats, pos, kg, rg, ug, before=0):
    fail, N = [], len(seats)
    # the device's scores of the last item (of its last pass)
    last = max(x[0] for x in split(pos[-1], 0))
    dev = {u: np.zeros(pos[-1][u] >> 2, np.uint32) for p, _, u, *_ in split(pos[-1], 0) if p == last}
    w = np.arange(64)
    local = (((w & 1) << 1) + (w >> 5)) * 16 + (w & 14) + (w >> 4 & 1)
    for c in range(4):
        at = {}
        for p, j, u, b0, nb in split(pos[-1], c):
            if p != last:
                continue
            o = at.get(j, 0)
            at[j] = o + nb
            y = kg[c, j, (M.SCORES + o * 256) // 4 :][: nb * 64].reshape(nb, 64)
            g = ((b0 + np.arange(nb))[:, None] * 64 + local) * 4 + c
            k = g < len(dev[u])
            dev[u][g[k]] = y[k]
    err = [np.abs(y.view(np.float32).astype(np.float64) - 96 - P.ref[seats[-1][u]]).max() for u, y in dev.items()]
    print(f"RES scores of {len(dev)} users in the last pass, {sum(len(y) for y in dev.values())} groups: error max {max(err):.1e}, range {min(P.ref[seats[-1][u]].min() for u in dev):.2f}..{max(P.ref[seats[-1][u]].max() for u in dev):.2f}")
    lim = 2.5 * max(max(err), 1e-6)
    fail += ["scores"] * bool(not max(err) < 0.05 * max(1, np.abs(P.hw).max() * 4))
    seen, near, n1s = {}, 0, []
    res = rg[:, :, 16 : 16 + N * 544].reshape(4, U, N, 544)
    for i, row in enumerate(seats):
        for u, s in enumerate(row):
            l, got = [], []
            for c in range(4):
                h = res[c, u, i, 4:]
                m, tok, n1 = int(h[0]), int(h[1]), int(h[4])
                ids = h[8 : 8 + m]
                l.append((m, tok, n1, ids.tobytes()))
                if s < 0:
                    fail += ["unused row"] * bool(m or tok or n1)
                    continue
                own = P.pos[s] >> 2
                inv = np.full(P.pool, -1)
                inv[P.pt[s]] = np.arange(P.pt.shape[1])
                gs = (inv[ids >> 4] * 16 + (ids & 15)) * 4 + c
                got += gs.tolist()
                mine = own % 4 == c
                fail += [f"header item {i} row {u} chip {c}"] * bool(tok != 4 * (m - mine) + mine * (P.pos[s] % 4 + 1) or n1 > m or (mine and gs[-1] != own))
            if s < 0:
                continue
            n1s.append(sum(x[2] for x in l))
            own = P.pos[s] >> 2
            if seen.setdefault(s, l) != l:
                fail.append(f"user {s}: item {i} row {u} differs from its first item")
            r = P.ref[s]
            want = set(range(own)) if own <= PRIOR else set(np.argsort(-r, kind="stable")[:PRIOR].tolist())
            want.add(int(own))
            fail += [f"twice item {i} row {u}"] * (len(set(got)) != len(got)) + [f"number item {i} row {u}: {len(got)}"] * (len(got) != len(want))
            if own > PRIOR:
                cut = np.sort(r)[-PRIOR]
                off = [g for g in set(got) ^ want if not (g < own and abs(r[g] - cut) < lim)]
                near += len(set(got) ^ want)
                fail += [f"choice item {i} row {u}: {len(off)} wrong"] * bool(off)
                if i == N - 1 and u in dev:
                    y = dev[u]
                    exact = set(np.lexsort((np.arange(own), -y.astype(np.int64)))[:PRIOR].tolist()) | {int(own)}
                    fail += [f"exact choice row {u}: {len(set(got) ^ exact)}"] * (set(got) != exact)
            elif set(got) != want:
                fail.append(f"everything item {i} row {u}")
    cuts = kg[:, :, : 16 * 8].reshape(4, M.K, 16, 8)
    rounds = max(int(cuts[c, j, u, 5]) + 1 for c in range(4) for p, j, u, *_ in split(pos[-1], c) if p == last)
    print(f"RES {len(seen)} users in {N} items, {near} choices within the error of the cut against fp64; in the certain list {np.mean(n1s):.0f} of 512 on average; histogram rounds (last item) up to {rounds}")
    st = rg[:, :, 16 + 544 * 16 :].reshape(4, U, -1)[:, :, : 12 * N].reshape(4, U, N, 12).astype(np.int64)
    t0 = res[:, :, :, 0].astype(np.int64)
    us = lambda v: np.round(v / 1350, 2)
    names = {1: "query here", 2: "histograms in", 3: "chips' histograms in", 4: "cut sent", 5: "list 1", 6: "chips' candidates in", 7: "list 2"}
    for i in range(N):
        k = pos[i] >= 2048
        if k.any():
            print(f"RES item {i}: {k.sum()} users, {pos[i][k].max()} tokens at most: list 1 after {us((res[:, k, i, 1] - t0[:, k, i]).max(1))} us, list 2 {us((res[:, k, i, 2] - t0[:, k, i]).max(1))} us per chip, slowest user")
    i = N - 1
    k = pos[i] >= 2048
    for b, n in names.items():
        v = us(st[0][k, i, b] - t0[0, k, i])
        print(f"RES   user {n:22s} {v.min():7.2f} {np.median(v):7.2f} {v.max():7.2f}")
    s = kg[0, :, M.STAMPS // 4 :][:, : 256].reshape(M.K, 8, 32)[:, N + before & 7].astype(np.int64)
    for b, n in {0: "a begins", 1: "a keys read", 8: "b begins", 9: "b counted", 10: "b histograms sent", 11: "b last cut here", 12: "b lists sent", 16: "t query here", 17: "t scored"}.items():
        v = us(s[:, b] - t0[0, 0, i])
        print(f"RES   K {n:25s} {v.min():7.2f} {np.median(v):7.2f} {v.max():7.2f}")
    full = s[:, 15]
    b = s[:, 24:28].astype(float).sum(0)
    print(f"RES   K b cycles to count a batch: {b[0] / max(b[2], 1):.0f} without notes ({b[2]:.0f} batches), {b[1] / max(b[3], 1):.0f} with ({b[3]:.0f})")
    print(f"RES   K noted scores per core {s[:, 14].min()}..{s[:, 14].max()}; looks at all scores of one of the {sum(p == last for p, *_ in split(pos[-1], 0))} (user, core) pairs: no notes {(full & 255).sum()}, cut below the threshold {(full >> 8).sum()}")
    # ties does not take these ways of the K cores (0 at 32K and 256K, 2026-12-27); each of these modes is there for one of them
    if mode := {"same": "no notes", "clump": "cut below the threshold"}.get(a[2] if len(a) > 2 else ""):
        fail += [f"no core took the way: {mode}"] * (not ((full & 255) if mode == "no notes" else (full >> 8)).sum())
    print("RES", "FAIL " + "; ".join(sorted(set(fail))[:12]) if fail else "PASS")
    sys.exit(bool(fail))


if __name__ == "__main__":
    main()
