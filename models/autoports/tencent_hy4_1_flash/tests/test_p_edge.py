"""Prefill, one edge between two halves of a layer: its two exchanges and the boundary as three programs and as one, on the same inputs.

  python tests/test_p_edge.py [sizes] [rounds]     (tools/djob.sh)     default 2048,128,512 and 8 rounds of timing

Both edges of a layer with experts, at the places they have in the chain: from o_proj to the experts, from the experts to the next
attention. Inputs: random partial sums and residual, a real layer's norms and mix; everything else in L1 is garbage, another one in every
run. The three programs' result is the reference. Fails if of the one program's
  - the residual, the post weights, the next inputs on every chip or the images differ in one bit. Next inputs: every byte that the next
    matmul reads, by its own numbers (reads()); they have to be all the tiles that the exchange delivers. The rest of their region is read by
    nobody: the last grid column has fewer token rows, some grid rows fewer steps. The three programs have buffers there before the inputs come,
  - it, or the three programs, write anywhere but in their own regions; the part of the inputs' region that is not read is none of them,
  - tile by tile, on the same dumps, a source's output differs between the forms or a copy differs from its source; or if one byte changed in
    a dump is not found by both comparisons,
  - a path of its kernels was never taken (counts of p_s.hpp, S_CNT): rows that were ready when their turn came and that were waited for,
    rows that left while the first exchange was under way, packets of the second exchange on a core whose first was not complete, a chip
    that came late (chip 2 is held back 300 us in one run), a full ring; over all cases of this run,
  - a core's flags at a lane are not as many as the programs the lane has seen. The control words live on from one size to the next, as
    in the chain, and fewer cores have a boundary at 128 than at 512: the order of the sizes matters (512 behind 128).
Times: traces of 20 edges, three programs and one in turns, on the host's clock; "moved lanes": the three programs with the lane cores of
the one, to tell what their place costs."""
import contextlib, sys, time
import numpy as np, ttnn

from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_mm import tiles
from models.autoports.tencent_hy4_1_flash.tools.probes import common
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode.program import Hc
from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F, shuffle as S, swa
from models.autoports.tencent_hy4_1_flash.tt.prefill.constants import planes
from models.autoports.tencent_hy4_1_flash.tt.prefill.device import dram, per_chip
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

LAYER, N = 5, 20
COUNTS = ["row ready at its turn", "row waited for", "row left during the first exchange", "second exchange before the first was complete", "a chip came late", "ring full"]


@contextlib.contextmanager
def lanes(at):
    was = S.LANES, S.tables.__defaults__
    S.LANES, S.tables.__defaults__ = at, (at, *was[1][1:])
    yield
    S.LANES, S.tables.__defaults__ = was


def bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


WAIT = """#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0), t = get_timestamp_32b();
    while (get_timestamp_32b() - t < n) {}
}
"""


def wait_on(l1, chip, us):
    """a program that keeps one chip busy, the others not"""
    ttnn.generic_op([l1, l1], per_chip(lambda c: ttnn.ProgramDescriptor(kernels=[common.kernel(WAIT, [(0, 0)], rt={(0, 0): [us * 1350 if c == chip else 0]})], semaphores=[], cbs=[])))


def reads(mm):
    """bool [110, bytes of L1 to the end of its inputs]: what a matmul reads of them (p_m_h.cpp: the core of grid row s % 10 its next block, rows x M_KB tiles)"""
    out = np.zeros((110, mm.home + -(-mm.steps // S.ROWS) * mm.per * mm.kb * S.T16), bool)
    for i, (x, y) in enumerate(F.GRID):
        block = mm.rows[x] * mm.kb * S.T16
        for own in range(sum(s % S.ROWS == y for s in range(mm.steps))):
            out[i, mm.home + own * block : mm.home + (own + 1) * block] = True
    return out


def trace_back(R, e3, e1, home, size, a0, x0, a1, x1):
    """which next inputs are wrong and what stands there instead: made wrong (the source's output differs between the forms) or delivered wrong
    (a chip's copy differs from the source's output, which stays in L1), for both forms; the first few with their place and bytes
    -> how many are made differently, delivered wrong by three programs, by one"""
    found = []
    tiles, q = [(r, k) for r in range(R) for k in range(96)], lambda r: r // (R // 4)
    to = S.mm_home(R, 6, home, size)
    get = lambda x, c, i, o: x[c, i, o : o + size]
    s3, s1 = S.boundary(R, e3.d["B_OUT"], size), S.boundary(R, e1.d["B_OUT"], size)
    made = [(r, k) for r, k in tiles if (get(x0, q(r), *s3(r, k)) != get(x1, q(r), *s1(r, k))).any()]
    found.append(len(made))
    print(f"RES   made differently: {len(made)} of {len(tiles)} tiles", flush=True)
    if made:
        n = sum((get(x0, q(r), *s3(r, k)) != get(x1, q(r), *s1(r, k))).reshape(-1, 64).any(1).astype(int) for r, k in made)
        print(f"RES     rows {sorted({r for r, _ in made})}; tile columns {sorted({k for _, k in made})}; tiles that differ in each 64 bytes of a tile {n.tolist()}")
    for r, k in made[:8]:
        a, b = get(x0, q(r), *s3(r, k)), get(x1, q(r), *s1(r, k))
        at = np.flatnonzero(a != b)
        print(f"RES     row {r} tile {k} chip {q(r)} core {s1(r, k)[0]}: {at.size} bytes, {at[0]} to {at[-1]}, as before the program {(b == get(a1, q(r), *s1(r, k)))[at].mean():.2f}; three {a[at[:6]].tolist()} one {b[at[:6]].tolist()}")
    for name, src, a, x in (("three programs", s3, a0, x0), ("one program", s1, a1, x1)):
        bad = [(c, r, k) for r, k in tiles for c in range(4) if (get(x, c, *to(r, k)) != get(x, q(r), *src(r, k))).any()]
        found.append(len(bad))
        hop = np.bincount([(c - q(r)) % 4 for c, r, _ in bad], minlength=4).tolist()
        print(f"RES   {name}: {len(bad)} of {4 * len(tiles)} copies differ from their source; by chips to the right of it {hop}; rows {sorted({r for _, r, _ in bad})}; tile columns {sorted({k for *_, k in bad})}", flush=True)
        for c, r, k in bad[:12]:
            v, w = get(x, c, *to(r, k)), get(x, q(r), *src(r, k))
            at = np.flatnonzero(v != w)
            print(f"RES     row {r} tile {k} chip {q(r)} core {src(r, k)[0]} -> chip {c} core {to(r, k)[0]} at {to(r, k)[1]:#x}: {at.size} bytes, {at[0]} to {at[-1]}; "
                  f"as the source before the program {(v == get(a, q(r), *src(r, k)))[at].mean():.2f}, as the place before {(v == get(a, c, *to(r, k)))[at].mean():.2f}")
    return found


def main(sizes, rounds):
    ck, taken, bad, control = Checkpoint(), np.zeros(6, np.int64), [], np.zeros((4, 110, F.IMG // 4), np.uint32)
    lane = [F.GRID.index(c) for c in S.FREE_LANES]
    others = [i for i in range(110) if i not in lane]
    off = I.load(LAYER)[1]
    with mesh("FABRIC_1D_RING", trace=60_000_000) as m:
        two = np.stack([F.boundary_constants(*Hc(ck).after(LAYER, a)) for a in (True, False)])
        consts = dram(m, np.repeat(two[None], 4, 0), F.PAGE)
        for T in sizes:
            R, rng = T // 32, np.random.default_rng(T)
            f = F.Frame(m, T)
            f.st.write(np.concatenate([control, np.zeros((4, 110, f.st.size // 4 - F.IMG // 4), np.uint32)], 2))
            fr = lambda parked=False: F.Frame(m, T, l1=f.st.l1, parked=parked)
            M = F.Mlp(fr(True), LAYER, off)
            d, end = swa.l1_map(R, 18, F.IMG)
            a = fr()
            A, top = F.AttnIn(a, LAYER, off, np.zeros((110, 1024), np.uint32), 2), a.pp // 4096 * 4096
            tables = top - F.MIMG if top - F.MIMG >= a.top else a.top - 4 * F.PAGE - 65536 - F.MIMG
            O = F.Oproj(a, LAYER, off, 5, home=F.IMG + d["P_HOME"], tables=tables, t0=1)
            kinds = [("attention to experts", O.out_at, O.end, M.m1, [(F.IMG, F.MIMG), (M.bias, F.PAGE)]),
                     ("experts to attention", M.out_at, M.end, A.m, [(A.BASE, F.PAGE), (A.tables, F.MIMG), (O.m.base, F.MIMG)])]  # fmt: skip
            for index, (name, out_at, end, mm, loads) in enumerate(kinds):
                home, at = mm.home, S.mm_home(R, 6, mm.home)
                read, sent = reads(mm), np.zeros((110, f.st.size), bool)
                for i, o in (at(r, k) for r in range(R) for k in range(96)):
                    sent[i, o : o + S.T16] = True
                read = np.pad(read, ((0, 0), (0, f.st.size - read.shape[1])))
                assert np.array_equal(read, sent), "the matmul reads other places than the exchange fills"
                images = [(dram(m, rng.integers(0, 1 << 32, (4, 110, b // 4), np.uint32), F.PAGE), b // F.PAGE, o) for o, b in loads]
                edge = lambda fuse: F.Edge(fr(), out_at, end, home, 60, loads, fuse=fuse)
                e3, e1 = edge(False), edge(True)
                assert e1.fuse and not e3.fuse
                with lanes(S.FREE_LANES):
                    em = edge(False)
                    pm = em.programs(consts, index, images)
                p3, p1 = e3.programs(consts, index, images), e1.programs(consts, index, images)
                g, n = S.groups(R)
                src = [out_at(r, k) for r in range(R) for k in range(96)]
                if F.OUTB == S.T8:  # 64 exponents, then 1024 signs and mantissas: values up to 0.03
                    part = rng.integers(0, 256, (4, len(src), S.T8), np.uint8)
                    part[:, :, :64] = 114 + part[:, :, :64] % 8
                else:
                    part = bf16(rng.standard_normal((4, len(src), 1024)) * 0.01)
                keep = np.zeros((4, 110, 4 * n * 4096 + 8192), np.uint8)  # post weights and residual
                for q in range(4):
                    for i in [i for cores in g for i in cores]:
                        keep[q, i, 4096:8192] = planes(rng.uniform(0.2, 1.5, (4, 32)).astype(np.float32)).view(np.uint8).reshape(-1)
                        keep[q, i, 8192:] = np.ascontiguousarray(rng.standard_normal((4 * n, 1024)), np.float32).view(np.uint8).reshape(-1)

                def run(progs, turn, late=False):
                    """from new garbage -> L1 before and behind"""
                    mem = np.random.default_rng(turn).integers(0, 1 << 32, (4, 110, f.st.size // 4), np.uint32)
                    mem[:] = (mem & 0x00FF00FF) | (0x42004200 if turn % 2 else 0xC100C100)  # large finite numbers in both formats
                    mem[:, :, : F.IMG // 4] = f.st.read()[:, :, : F.IMG // 4]
                    by = mem.view(np.uint8).reshape(4, 110, -1)
                    for j, (i, o) in enumerate(src):
                        by[:, i, o : o + F.OUTB] = part[:, j].view(np.uint8)
                    holds = sorted(i for cores in g for i in cores)
                    by[:, holds, f.pp : f.pp + keep.shape[2]] = keep[:, holds]
                    f.st.fill(mem)
                    ttnn.synchronize_device(m)
                    if late:
                        wait_on(f.st.l1, 2, 300)
                    for _, p, io in progs:
                        ttnn.generic_op(io, p)
                    ttnn.synchronize_device(m)
                    return by, f.st.read().view(np.uint8).reshape(4, 110, -1)

                look = [(f"image {i}", o, b) for i, (o, b) in enumerate(loads)]
                holds = sorted(i for cores in g for i in cores)
                part_of = lambda x: {"next inputs": x[:, read], **{k: x[:, :, o : o + b] for k, o, b in look}, "post weights and residual": x[:, holds, f.pp : f.pp + keep.shape[2]]}

                def own(e):
                    """bool [110, bytes]: where an edge may write"""
                    v = read.copy()
                    v[:, : F.IMG] = True
                    for k, o, b, *_ in e.f.regions:
                        if not k.startswith(("source", "next home")):
                            v[:, o : o + b] = True
                    return v

                own3, own1 = own(e3), own(e1)
                idle = ~read
                idle[:, :home] = idle[:, home + -(-16 // S.ROWS) * S.per(R) * 6 * S.T16 :] = False  # in the inputs' region, read by nobody
                wrote = lambda a, x: sum(int(((a[c] != x[c]) & idle).sum()) for c in range(4))
                S.RING = 1
                pr = e1.programs(consts, index, images)
                S.RING = 0
                turn, count = 0, lambda: np.array(f.st.read()[:, :, 0x190 // 4 : 0x190 // 4 + 6]).astype(np.int64)
                c0 = count()
                for late, prog, how in ((False, p1, ""), (True, p1, ""), (False, p1, ""), (False, pr, ", ring of one packet")):
                    a0 = x0 = a1 = x1 = None
                    a0, x0 = run(p3, turn)
                    a1, x1 = run(prog, turn, late)
                    turn += 1
                    # places that nobody writes hold the same garbage in both
                    diff = {k: int((v != part_of(x1)[k]).sum()) for k, v in part_of(x0).items()}
                    stray, stray3 = (sum(int(((a[c] != x[c]) & ~v).sum()) for c in range(4)) for a, x, v in ((a1, x1, own1), (a0, x0, own3)))  # chip by chip: these are copies of the whole L1
                    moved = int((part_of(a1)["next inputs"] != part_of(x1)["next inputs"]).sum())
                    print(f"RES {name} T {T}, chip 2 {'late' if late else 'in time'}{how}: bytes that differ from three programs {diff}; written outside its regions {stray}, by three programs {stray3}; next inputs written {moved}; not read and different {wrote(x0, x1)}, of these bytes written by three programs {wrote(a0, x0)}, by one {wrote(a1, x1)}", flush=True)
                    if any(diff.values()) or stray or stray3 or not moved:
                        bad.append((T, name, late, how))
                    if any(trace_back(R, e3, e1, home, S.T16, a0, x0, a1, x1)):  # the same bytes of the same dumps, tile by tile
                        bad.append((T, name, late, how, "tiles"))
                    if turn == 1:  # both checks have to find one wrong byte in one delivered tile
                        i, o = at(R - 1, 50)
                        x1[2, i, o + 777] ^= 1
                        n, found = int((part_of(x0)["next inputs"] != part_of(x1)["next inputs"]).sum()), trace_back(R, e3, e1, home, S.T16, a0, x0, a1, x1)
                        print(f"RES {name} T {T}, one byte of a tile changed in the dump: bytes that differ {n}, tiles {found}", flush=True)
                        if n != 1 or found != [0, 0, 1]:
                            bad.append((T, name, "a planted error is not found"))
                c = count() - c0
                taken += c.sum((0, 1))
                print(f"RES {name} T {T} paths taken in 4 runs: " + "; ".join(f"{k} {v}" for k, v in zip(COUNTS, c.sum((0, 1)))), flush=True)
                run(pm, turn)  # every program once before the traces
                tids = {}
                for k, ps in (("three programs", p3), ("one program", p1), ("three, moved lanes", pm)):
                    t = ttnn.begin_trace_capture(m, cq_id=0)
                    for _ in range(N):
                        for _, p, io in ps:
                            ttnn.generic_op(io, p)
                    ttnn.end_trace_capture(m, t, cq_id=0)
                    tids[k] = t
                us = {k: [] for k in tids}
                for r in range(rounds):
                    for k in list(tids)[:: 1 if r % 2 else -1]:
                        ttnn.synchronize_device(m)
                        t0 = time.perf_counter()
                        ttnn.execute_trace(m, tids[k], cq_id=0, blocking=False)
                        ttnn.synchronize_device(m)
                        us[k].append((time.perf_counter() - t0) * 1e6 / N)
                control = np.array(f.st.read()[:, :, : F.IMG // 4])
                seq, flag = control[:, lane, 0x180 // 4], control[:, lane][:, :, 0x200 // 4 + np.array(others)]
                wrong = int((flag != seq[..., None]).sum())
                print(f"RES {name} T {T}: programs seen by the lanes {sorted(set(seq.reshape(-1).tolist()))}, flags that differ from it {wrong}", flush=True)
                if wrong or not seq.all():
                    bad.append((T, name, "flags"))
                for t in tids.values():
                    ttnn.release_trace(m, t)
                v = {k: np.array(x) for k, x in us.items()}
                gain = v["three programs"] - v["one program"]
                print(f"RES SUMMARY {name} T {T}, us an edge: " + ", ".join(f"{k} {x.mean():.1f} ({x.min():.1f}-{x.max():.1f}, sd {x.std(ddof=1):.1f})" for k, x in v.items()) + f"; one program saves {gain.mean():.1f} +- {gain.std(ddof=1) / len(gain) ** 0.5:.1f}, round by round {[round(float(x), 1) for x in gain]}", flush=True)
            f.st.free()
    print("RES paths over all cases: " + "; ".join(f"{k} {v}" for k, v in zip(COUNTS, taken)))
    bad += [f"never taken: {k}" for k, v in zip(COUNTS, taken) if not v]
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main([int(x) for x in a[0].split(",")] if a else [2048, 128, 512], int(a[1]) if len(a) > 1 else 8)
