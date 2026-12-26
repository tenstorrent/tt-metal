"""Prefill, shuffle: random L1 contents, the real layouts, against the same copies on the host.
  python -m ...tests.test_p_shuffle host | run [tokens ...] [bf8]     (run: tools/djob.sh)
bf8: each shuffle also with tiles of 1088 bytes (bfp8), four in a packet of 4352"""
import sys, time
import numpy as np

from models.autoports.tencent_hy4_1_flash.tt.prefill import shuffle as S
from models.autoports.tencent_hy4_1_flash.tt.prefill.plan import plan
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L

CTL, A, SCR = 0x3000, 0x4000, 0xC0000  # control words, data, the shuffle's scratch
SIZE = SCR + 4 * S.PAGE + 16 * 4352
BF16, BF8 = (2048, 4096), (1088, 4352)  # bytes of a tile, of a packet


def kinds(R, B=2048):
    """name -> (runs per chip, first and last byte written)"""
    _, off = I.load(2)
    ins = np.unique(np.concatenate([s.ins for b in range(L.BANKS) for r in range(L.READERS) for s in L.static(2, 0, b, r) if s.name == "o_proj"]))
    at = {int(v): i for i, v in enumerate(ins)}
    P, _ = plan(2, ["o_proj"], 8, off, lambda n, i: at[int(i)])
    cols = max(len(c) for _, c, _ in P)
    p, n = S.per(R), S.groups(R)[1]
    parts = A + p * cols * B
    out = S.to_owner(R, 96, S.mm_out(R, P, cols, "o_proj", A, B), S.boundary(R, parts, B, part=True), B)
    home = A + n * B
    into = S.to_all(R, 96, S.boundary(R, A, B), S.mm_home(R, 6, home, B), B)
    ends = parts + 4 * n * B, home + 2 * p * 6 * B
    assert max(ends) <= SCR, ends
    # as the MLP's first shuffle: neighbours at the destination come from different cores, so two of them share a packet
    rows = A + p * 5 * B
    mix = S.to_all(R, 48, S.mm_home(R, 1, A, B), lambda r, k: (r, rows + k * B), B)
    assert any(len(a) > 1 for a in S.packets([r for r in mix[0] if r[4]]))
    return {"out": out, "in": into, "mix": mix}


def host(mem, runs):
    """mem uint8 [4, 110, SIZE]; what the shuffle leaves"""
    new = mem.copy()
    for c in range(4):
        for s, so, d, do, hop, n in runs[c]:
            for q in range(4) if hop == S.ALL else ((c + hop) % 4,):
                if hop == S.ALL and q == c:
                    continue
                new[q, d, do : do + n] = mem[c, s, so : so + n]
    return new


def main(Ts, tiles=(BF16,)):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh, noc
    from models.autoports.tencent_hy4_1_flash.tt.prefill.device import Stage, dram, shuffle_program

    bad = []
    with mesh("FABRIC_1D_RING", payload=S.PKT if S.PKT > 4352 else None) as m:
        home = [(x, y) for y in range(10) for x in range(11)]
        xy = [noc(m, c) for c in home]
        for T, B, name in [(T, B, name) for T in Ts for name in ("out", "in", "mix") for B in tiles]:
                most = B[1]
                runs = kinds(T // 32, B[0])[name]
                t = S.tables(runs, xy, most=most)
                mem = np.random.default_rng(T).integers(0, 1 << 32, (4, 110, SIZE // 4), np.uint32)
                mem[:, :, :A // 4] = 0
                st = Stage(m, SIZE)
                st.write(mem)
                tab = dram(m, t, S.PAGE)
                prog = shuffle_program(st, tab, t.shape[2] * 4 // S.PAGE, CTL, SCR, most=most)
                us = []
                want = mem.view(np.uint8).reshape(4, 110, -1)
                for _ in range(3):
                    ttnn.generic_op([tab, st.l1], prog)
                    ttnn.synchronize_device(m)
                    want = host(want, runs)
                    got = st.read()
                    w = got[:, :, (CTL + 0xC0) // 4 :][:, :, :6].astype(np.int64)
                    t0 = w[:, :, 0].min(1)
                    us.append(((w[:, :, 2].max(1) - t0) / 1350).max())
                lane = [y * 11 + x for x, y in S.LANES]
                ok = (got.view(np.uint8).reshape(4, 110, -1)[:, :, A:SCR] == want[:, :, A:SCR]).all()
                bad += [] if ok else [(T, name, B)]
                f = lambda v: " ".join(f"{u:.1f}" for u in v)
                nf = sum(1 for r in runs[0] if r[4])
                print(f"RES {name:3s} T {T} tiles of {B[0]}: {'equal' if ok else 'DIFFERENT'}; us {f(us)}; last run, chip 0 lanes: ready {f((w[0, lane, 4] - t0[0]) / 1350)}, sent {f((w[0, lane, 5] - t0[0]) / 1350)};"
                      f" own copies done, mean over cores {((w[0, :, 1] - t0[0]) / 1350).mean():.1f}; {nf} fabric runs per chip, table {t.shape[2] * 4 // 1024} KB", flush=True)  # fmt: skip
                st.free()
                ttnn.deallocate(tab)
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    if sys.argv[1] == "host":
        xy = [(x + 1, y + 2) for y in range(10) for x in range(11)]
        for T, B in [(T, B) for T in (128, 512, 2048) for B in (BF16, BF8)]:
            t0 = time.time()
            for name, runs in kinds(T // 32, B[0]).items():
                t = S.tables(runs, xy, most=B[1])
                n = [sum(r[5] for r in runs[0] if r[4] == h) for h in (0, 1, 2, 3, -1)]
                dst = {(q, r[2], r[3] + i) for c in range(4) for r in runs[c] for i in range(0, r[5], B[0]) for q in (range(4) if r[4] == -1 else [(c + r[4]) % 4]) if not (r[4] == -1 and q == c)}
                tot = sum(r[5] // B[0] * (3 if r[4] == -1 else 1) for c in range(4) for r in runs[c])
                print(T, name, "runs", len(runs[0]), "bytes by hops 0 1 2 3 all", n, "table", t.shape, "each destination once", len(dst) == tot, "max arrivals", t[:, :, 2].max(), f"{time.time() - t0:.1f}s")
    else:
        main([int(a) for a in sys.argv[2:] if a != "bf8"] or [128, 512, 2048], (BF16, BF8) if "bf8" in sys.argv else (BF16,))
