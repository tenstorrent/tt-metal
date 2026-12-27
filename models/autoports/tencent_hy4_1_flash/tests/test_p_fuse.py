"""Prefill: a run of layers with the edges around the experts as one program and as three, on the same inputs, in one process.

  python -m ...tests.test_p_fuse [last] [text] [sizes] [rounds]     (tools/djob.sh)     default 5 mixed4k 2048,128,512 6

Layers 0 .. last from the token ids. Both chains share weights, attentions and L1; only the edges differ. Fails if
  - the residual, the post weights or what the attentions keep (rings, sparse pool) differ in one bit, first program by program, then as
    traces: every size behind every other one, on L1 full of garbage (but the control words), and with chip 2 held back 2 ms,
  - a fused chain has no fused edge, or a core's flags at a lane are not as many as the programs the lane has seen (p_be_rd.cpp),
  - one of the compared areas is all zero after every run of a size: then it was not compared at all. A chunk whose length is a multiple of 4
    leaves no open group, so both chains also run with T - 2 tokens,
  - a path of the fused edge was never taken (S_CNT of p_s.hpp), over all sizes. The smallest one also runs with a ring of one packet, for the
    path of a full ring.
Times: both traces in turns on the host's clock; none with rounds 0."""
import itertools, sys, time
from types import SimpleNamespace
import numpy as np, ttnn

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_chain import SIZE
from models.autoports.tencent_hy4_1_flash.tests.test_p_edge import COUNTS, wait_on
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.engram.engram import Tables
from models.autoports.tencent_hy4_1_flash.tt.prefill import chain as C, dsa as X, frame as F, shuffle as S
from models.autoports.tencent_hy4_1_flash.tt.prefill.device import Stage, dram
from models.autoports.tencent_hy4_1_flash.tt.prefill.swa import Swa
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

KINDS = ("three programs", "one program")
AREAS = ("residual", "post weights", "latents", "pooled keys", "open groups", "rings")


def main(last, text, sizes, rounds):
    g, ck, ls = Golden(text), Checkpoint(), list(range(last + 1))
    assert len(g.tokens) >= max(sizes), f"{text} has only {len(g.tokens)} tokens"
    bad, chains, want, taken = [], {}, {}, np.zeros(6, np.int64)
    lane = [F.GRID.index(c) for c in S.FREE_LANES]
    others = np.array([i for i in range(110) if i not in lane])
    with mesh("FABRIC_1D_RING", trace=400_000_000) as m:
        st = Stage(m, SIZE)
        st.write(np.zeros((4, 110, SIZE // 4), np.uint32))
        W, page = Weights(m, ck).layers(ls), dram(m, np.zeros((4, 16384), np.uint8), 16384)
        swa, dsa = [l for l in ls if l not in L.DSA], [l for l in ls if l in L.DSA]
        z, blocks = (lambda n, p: dram(m, np.zeros((4, n * p), np.uint8), p)), 16
        rings = z(len(swa) * 32, 40960)
        table = np.zeros((16, X.PTPAGE // 2), np.uint16)
        table[:, : blocks - 1] = np.arange(1, blocks)
        kept = [z(len(dsa) * blocks * 16, X.GROUP), z(len(dsa) * blocks, X.KEYPAGE), z(len(dsa) * 16, X.PARTPAGE)]
        pool = SimpleNamespace(pool=[*kept, X.same(m, table, X.PTPAGE)], pool_stride=(blocks * 2 * X.GROUP, blocks // 8 * X.KEYPAGE), dsa=dsa)
        kept.append(rings)
        fixed, xfix = C.Fixed(m, ck, W, ls), X.Fixed(m, ck, dsa, stop=None)
        for T in sizes:
            att = {"swa": Swa(m, ck, T, st.l1, 0x1000, swa, (rings, 1, swa), page), "dsa": X.Dsa(m, ck, T, st.l1, 0x1000, dsa, pool, page, fixed=xfix)}
            for fuse, k in enumerate(KINDS):
                F.FUSE = (T,) * fuse
                chains[T, k] = C.Chain(m, fixed, W, T, st.l1, SIZE, att, page)
            if T == min(sizes):  # with a ring that is always full: no chunk fills one of 15 packets
                S.RING = 1
                ring = C.Chain(m, fixed, W, T, st.l1, SIZE, att, page)
                S.RING = 0
            names = [[p[1] for p in chains[T, k].progs] for k in KINDS]
            print(f"RES T {T}: {len(names[0])} programs with {names[0].count('boundary')} boundaries, {len(names[1])} with {names[1].count('edge')} fused edges", flush=True)
            if "edge" in names[0] or "edge" not in names[1]:
                bad.append((T, "edges"))
        chains[min(sizes), "ring of one packet"] = ring
        host = Tables(ram=False)
        clear = [(t, ttnn.from_torch(ttnn.to_torch(ttnn.get_device_tensors(t)[0]) * 0, dtype=t.dtype, layout=t.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(m))) for t in kept]
        rng, mem = np.random.default_rng(1), np.zeros((4, 110, SIZE // 4), np.uint32)

        written = {T: np.zeros(len(AREAS), bool) for T in sizes}

        def ready(T, k, n=None):
            """inputs, empty state, garbage in L1 but for the control words"""
            for t, x in clear:
                ttnn.copy_host_to_device_tensor(x, t)
            ids = np.asarray(g.tokens[: n or T]).astype(np.int32)
            chains[T, k].inputs(np.r_[[120002, 120002], ids].astype(np.int32), 0, n or T, 0, host)
            mem[:] = np.resize(rng.integers(0, 1 << 32, 1_000_003, np.uint32), mem.shape)
            mem[:, :, : 0x1000 // 4] = st.read()[:, :, : 0x1000 // 4]
            st.fill(mem)
            ttnn.synchronize_device(m)

        def result(T, k):
            ttnn.synchronize_device(m)
            gr, n = S.groups(T // 32)
            f = chains[T, k].start.f
            x = st.read()[:, sorted(i for q in gr for i in q)]
            return [x[:, :, f.res // 4 : f.res // 4 + 4 * n * 1024], x[:, :, f.pp // 4 + 1024 : f.pp // 4 + 2048], *(np.stack([ttnn.to_torch(a).numpy() for a in ttnn.get_device_tensors(t)]) for t in kept)]

        def check(what, T, k, n=None):
            got = result(T, k)
            ref = want.setdefault((T, n), got)
            zero = [not a.any() for a in got]
            written[T] |= ~np.array(zero)
            if ref is got:
                print(f"RES T {T}, {n or T} tokens: all zero: {[a for a, z in zip(AREAS, zero) if z] or 'none'}", flush=True)
            diff = [int((a != b).sum()) for a, b in zip(got, ref)]
            print(f"RES T {T}, {k}, {what}: words that differ from three programs: residual {diff[0]}, post weights {diff[1]}, pool {diff[2:5]}, rings {diff[5]}", flush=True)
            if any(diff):
                bad.append((T, k, what))

        for T, k in chains:
            ready(T, k)
            chains[T, k].run(None, lambda l, name: print(f"T {T} {k}: layer {l} {name}", flush=True))
            check("program by program", T, k)
        del chains[min(sizes), "ring of one packet"]
        for c in chains.values():
            c.trace()
        # every size behind every other: behind 128 fewer cores have had a boundary than behind the others
        order = [s for a, b in itertools.combinations(sizes, 2) for s in (a, b, a)] or sizes
        for i, T in enumerate(order):
            ready(T, KINDS[1])
            late = i % 3 == 1
            if late:
                wait_on(st.l1, 2, 2000)
            chains[T, KINDS[1]].go()
            check(f"trace {i}" + ", chip 2 late" * late, T, KINDS[1])
        for T in sizes:  # two tokens in the last group: it stays open
            for k in KINDS:
                ready(T, k, T - 2)
                chains[T, k].go()
                check(f"{T - 2} tokens", T, k, T - 2)
            bad += [(T, "never written: " + a) for a, w in zip(AREAS, written[T]) if not w]
        for T in sizes if rounds else []:
            ms = {k: [] for k in KINDS}
            for r in range(rounds):
                for k in KINDS[:: 1 if r % 2 else -1]:
                    ready(T, k)
                    t0 = time.perf_counter()
                    chains[T, k].go()
                    ttnn.synchronize_device(m)
                    ms[k].append((time.perf_counter() - t0) * 1e3)
            check("last timed", T, k)
            a, b = (np.array(ms[k]) for k in KINDS)
            n = sum(p[1] == "edge" for p in chains[T, KINDS[1]].progs)
            print(f"RES SUMMARY layers 0-{last} {text} T {T}, ms: " + ", ".join(f"{k} {v.mean():.3f} ({v.min():.3f}-{v.max():.3f})" for k, v in ms.items() for v in [np.array(v)])
                  + f"; one program saves {(a - b).mean():.3f} +- {(a - b).std(ddof=1) / len(a) ** 0.5:.3f}, {(a - b).mean() * 1e3 / n:.1f} us for each of {n} fused edges; round by round {(a - b).round(3).tolist()}", flush=True)  # fmt: skip
        c = np.array(st.read()[:, :, : 0x1000 // 4]).astype(np.int64)
        taken += c[:, :, 0x190 // 4 : 0x190 // 4 + 6].sum((0, 1))
        wrong = int((c[:, lane][:, :, 0x200 // 4 + others] != c[:, lane, 0x180 // 4][..., None]).sum())
        print(f"RES programs seen by the lanes {sorted(set(c[:, lane, 0x180 // 4].reshape(-1).tolist()))}, flags that differ from it {wrong}")
        bad += [("flags", wrong)] if wrong else []
    print("RES paths: " + "; ".join(f"{k} {v}" for k, v in zip(COUNTS, taken)))
    bad += [f"never taken: {k}" for k, v in zip(COUNTS, taken) if not v]
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 5, a[1] if len(a) > 1 else "mixed4k", [int(x) for x in (a[2] if len(a) > 2 else "2048,128,512").split(",")], int(a[3]) if len(a) > 3 else 6)
