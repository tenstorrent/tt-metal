"""Prefill's sparse attention, stage 2, alone on all chips: the chosen groups of every token, from golden queries and keys.

  python -m models.autoports.tencent_hy4_1_flash.tests.test_p_dsa2 layer T start end text [clocks] [every=N]         (tools/djob.sh)
clocks: where every processor's time goes (P_CNT in p_d2.hpp). every=N: behind far contexts only each N-th token's choice is held
against the host's (a probe of the time, whose host side would take minutes; the result says so).
Checks: the chosen set against an exact choice from the device's own scores (equal scores: lower group), which must be the same;
the scores against fp64 on the golden inputs; how many groups differ from the golden's choice.
A text like mixed4k+32768 moves the tokens that far on: the groups in front are the golden's keys again and again with noise, and
the choice is held against fp32 math on the host. Scores differ by up to 0.1 (the check below), so only groups that near to the cut
may be chosen differently."""
import sys, threading
import numpy as np

from models.autoports.tencent_hy4_1_flash.tests.test_p_dsa import print, stalled


def bfp8(x):
    """fp64 values of x in bfp8, 16 neighbours of the last axis share an exponent"""
    v = x.astype(np.float64).reshape(*x.shape[:-1], -1, 16)
    e = np.floor(np.log2(np.maximum(np.abs(v).max(-1, keepdims=True), 1e-30)))
    return (np.sign(v) * np.clip(np.rint(np.abs(v) * 2.0 ** (6 - e)), 0, 127) * 2.0 ** (e - 6)).reshape(x.shape)


# What lies between a score computed in the device's formats without other error, and the device's: roundings, whose sizes are known.
# (tt-isa-documentation, MatrixUnitArithmetic.md) A matmul adds 8 products at a time, each rounded to nearest to 2^-10 of the lane's
# largest one's exponent; that one is exact, the other 7 are off by at most half a step, in the square by at most 1/8 step^2 (one bit
# dropped: 0 or 1/2). Phases after the first are smaller by 2^-5 and more. DEST and the sums in L1 are fp32.
STEP2 = 7 / 8 * 2.0**-20 * 1.001
SIGMAS = 6  # 2e-9 per score, 1e-3 for the 4e5 scores of a run: a limit from the arithmetic, set before the first run that printed it


def lanes(a, b):
    """variance of the sum over the last axis of a * b (broadcast) as the matmul makes it"""
    import torch

    ex = lambda x: torch.where(x == 0, -500, torch.frexp(x)[1] - 1).float()
    e = (ex(a) + ex(b)).unflatten(-1, (-1, 8)).amax(-1)
    return STEP2 * torch.exp2(2 * e).sum(-1)


def queries(layer, qn, start):
    """[n, 16, 128]: index queries as the device's formats have them (bf16 inputs, bfp8 weights, bf16 result), and the variance of what
    the device's own may be off by"""
    import torch
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16

    near = lambda x: torch.from_numpy((bf16(x.float().numpy()).astype(np.uint32) << 16).view(np.float32).astype(np.float64))
    w = Checkpoint().raw(f"model.layers.{layer}.self_attn.compressed_indexer.query_projection.weight").float().numpy()
    x, w = near(torch.from_numpy(qn)), torch.from_numpy(bfp8(w.T))
    q = (x @ w).reshape(-1, 16, 128)
    v = torch.cat([lanes(y[:, None].float(), w.T[None].float()) for y in x.split(8)]).double().reshape(q.shape)
    a = (start + torch.arange(len(q), dtype=torch.float64))[:, None, None] * 1e7 ** (-torch.arange(0, 64, 2, dtype=torch.float64) / 64)
    C, S = a.cos(), a.sin()
    for t, f in ((q, lambda e, o: (e * C - o * S, o * C + e * S)), (v, lambda e, o: (e * C**2 + o * S**2, o * C**2 + e * S**2))):
        t[..., 64::2], t[..., 65::2] = f(t[..., 64::2].clone(), t[..., 65::2].clone())
    # both are rounded to bf16 after that: an error d turns into a whole step u with probability d / u; never more than d^2 + u^2 / 4
    u = torch.exp2(torch.frexp(q)[1].double() - 8)
    return near(q), v + torch.minimum(0.8 * v.sqrt() * u, u**2 / 4)


def limit(q, vq, k, w):
    """scores [g] of one query [16, 128] and keys [g, 128] in bfp8 in the device's formats, and how far the device's may be off"""
    import torch

    dot = q @ k.T
    v = lanes(q[:, None].float(), k[None].float()).double() + vq @ (k**2).T
    on = dot > -5 * v.sqrt()
    y = dot.clamp(min=0) * w[:, None]
    # the head's weight enters a matmul with 10 mantissa bits, + 96 costs half a step of 2^-17
    return y.sum(0), SIGMAS * ((w[:, None] ** 2 * v * on).sum(0)).sqrt() + 2.0**-10 * y.abs().sum(0) + 2.0**-18


def spent(w, cores, perq, team):
    """w [4 chips, 110, 4 x 32 words]: the processors' clocks: us of the mean and of the slowest core, and the cycles per score"""
    names = (("NCRISC", {0: "inputs and weights", 1: "keys", 2: "nothing to do", 5: "waiting for scores", 6: "looking", 7: "cuts", 8: "telling"}),
             ("BRISC", {0: "start and queries", 1: "portion before not taken", 2: "waiting for own scores", 3: "sending them", 5: "waiting for the portion", 6: "looking", 7: "cuts", 8: "telling"}),
             ("unpack", {0: "queries", 1: "waiting for keys", 2: "scoring with the wait for room"}), ("pack", {3: "waiting for room"}))  # fmt: skip
    w = w.reshape(4, 110, 4, 32)[:, :cores].reshape(-1, 4, 32)
    for r, (name, what) in enumerate(names):
        v, all_ = w[:, r], (w[:, r, 31] - w[:, r, 30]) % 2**32
        last = int(all_.argmax())
        print(f"RES {name}: {all_.mean() / 1350:.0f} mean, {all_[last] / 1350:.0f} slowest; " + ", ".join(f"{k} {v[:, i].mean() / 1350:.0f} | {v[last, i] / 1350:.0f}" for i, k in what.items()))
        if r < 2:
            on = v[:, 20] > 0
            a, c = v[on, 6].sum() / v[on, 20].sum(), v[on, 7].sum() / max(v[on, 21].sum(), 1)
            print(f"RES   per processor {v[on, 20].mean():.0f} scores looked at ({a:.1f} cycles each), {v[on, 23].mean():.0f} entered, {v[on, 21].mean():.0f} in {v[on, 22].mean():.1f} cuts ({c:.1f} cycles each)")


def main(layer, T, start, end, text, clocks=False, every=1):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh, noc
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16, key_pages
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, dsa, dsa2
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

    torch.set_num_threads(8)
    text, _, shift = text.partition("+")
    src, shift = (start, end), int(shift or 0)
    start, end = start + shift, end + shift
    assert start % 256 == 0 and 0 < end - start <= T
    g, n, R, rng = Golden(text), end - start, T // 32, np.random.default_rng(0)
    gold = lambda k, a=src[0], b=src[1]: g.stage(layer, k)[a:b].float().numpy()
    team, perq = dsa2.shape(R)
    defs, size = dsa2.l1_map(R)
    size += 4096
    frame = size - 4096  # the shuffle's counters
    if clocks:
        defs["P_CNT"], size = size, size + 4096
    scored, nb, layers, sub, slot = (end - 1) // 4 > 511, -(-end // 256), 2, 1, 3
    blocks = max(24, (nb + 8) // 8 * 8)
    table = np.zeros((16, 4096), np.uint16)
    table[slot, :nb] = 1 + rng.permutation(blocks - 1)[:nb]
    k = np.zeros((nb * 64, 128), np.float32)
    if shift:
        full = gold("index_group_keys", 0, 1024)
        full = np.tile(full, (-(-end // 4096), 1))[: end // 4]
        full = full + rng.standard_normal(full.shape, np.float32) * full.std() * 0.3
    else:
        full = gold("index_group_keys", 0, end // 4)
    k[: len(full)] = full
    keys = np.full((4, layers * blocks, 544), 0x7F7F7F7F, np.uint32)  # places that are not the slot's: large values
    for c in range(4):
        keys[c, sub * blocks + table[slot, :nb].astype(int)] = np.ascontiguousarray(key_pages(k.reshape(nb, 16, 4, 128)[:, :, c])).view(np.uint32)
    pad = lambda a, w: np.concatenate([np.concatenate([a, np.zeros((T - n, a.shape[1]), np.float32)]), np.zeros((T, w - a.shape[1]), np.float32)], 1)
    qn, hw = gold("q_a_norm"), gold("index_head_w")
    with mesh("FABRIC_1D_RING") as m:
        xy = {q: noc(m, q) for q in D.GRID}
        tab = dsa2.exchange(R, defs, [xy[q] for q in D.GRID])
        pages = tab.shape[2] // 4096
        assert pages == 1
        mem = np.zeros((4, 110, size // 4), np.uint32)
        mem[:, :, 0x200 // 4 :][:, :, :110] = [xy[c][0] | xy[c][1] << 16 for c in D.GRID]
        st = D.Stage(m, size)
        same = lambda a, page: D.dram(m, np.repeat(np.ascontiguousarray(a).reshape(1, -1, page // a.itemsize), 4, 0), page)
        t = dict(qa=same(bf16(dsa.tiles(pad(qn, 1024))), 2048), hw=same(dsa.tiles(pad(hw, 32)), 4096), wq=same(dsa2.weights(I.Source(), layer), dsa2.WPAGE), rope=same(dsa.ropes(start, T)[0], 8192),
                 sel=same(np.zeros((T, dsa2.LISTPAGE // 4), np.uint32), dsa2.LISTPAGE), chunk=same(dsa.chunk_page(start, end, slot), 4096))  # fmt: skip
        pool = [None, D.dram(m, keys, dsa2.KEYPAGE), None, same(table, dsa.PTPAGE)]
        st.write(mem)
        tt = D.dram(m, tab, 16384)
        a, b = dsa2.programs(st, 0, defs, t, pool, (0, blocks // 8 * dsa2.KEYPAGE), sub)
        ts = [*t.values(), pool[1], pool[3]]
        ttnn.generic_op([*ts, st.l1], a)
        mid = st.read()  # the scores: the shuffle's scratch lies over them
        ttnn.generic_op([tt, st.l1], D.shuffle_program(st, tt, pages, frame, defs["P_SHUF"]))
        ttnn.generic_op([*ts, st.l1], b)
        ttnn.synchronize_device(m)
        got = st.read()
        sel = np.stack([ttnn.to_torch(x).numpy().reshape(T, -1) for x in ttnn.get_device_tensors(t["sel"])]).astype(np.int64).astype(np.uint32)
    own = np.arange(start, end) // 4
    G = (end + 3) // 4
    pick = np.zeros((n, G + 4), bool)
    fails = []
    for c in range(4):
        for q in range(n):
            m_, ids = int(sel[c, q, 0]), np.ascontiguousarray(sel[c, q, 1:]).view(np.uint16)
            if m_ > 511 or (np.diff(ids[:m_].astype(int)) <= 0).any() or (m_ and ids[m_ - 1] * 4 + c >= own[q]):
                fails.append(f"list of chip {c} token {q}")
                continue
            pick[q, ids[:m_].astype(int) * 4 + c] = True
    pick = pick[:, :G]
    print("RES groups chosen per token: min", pick.sum(1).min(), "max", pick.sum(1).max(), "as many as there are or 511:", bool((pick.sum(1) == np.minimum(own, 511)).all()))
    fails += ["count"] * bool((pick.sum(1) != np.minimum(own, 511)).any())
    if shift:  # only the last portion of the scores is left in L1: the choice against the host's
        iq, a = torch.from_numpy(gold("index_q").reshape(n, 16, 128).copy()), shift * 1e7 ** (-torch.arange(0, 64, 2).double() / 64)
        C, Sn, e, o = a.cos().float(), a.sin().float(), iq[..., 64::2].clone(), iq[..., 65::2].clone()
        iq[..., 64::2], iq[..., 65::2] = e * C - o * Sn, o * C + e * Sn
        kt, near, wrong, diff, far = torch.from_numpy(k[:G]), 0, 0, [], 0.0
        (fq, vq), fk, fdiff, ffar, odd = queries(layer, qn, start), torch.from_numpy(bfp8(k[:G])), [], (0.0, 0.0), 0
        fq32, fk32 = fq.float(), fk.float()
        for q in range(0, n, every):
            own_ = int(own[q])
            y = torch.einsum("h,hg->g", torch.from_numpy(hw[q].copy()), (iq[q] @ kt[:own_].T).relu())
            top = y.topk(min(511, own_))
            mine, cut = torch.from_numpy(pick[q, :own_].copy()), float(top.values[-1])
            best = torch.zeros(own_, dtype=torch.bool)
            best[top.indices] = True
            d = (y[mine != best] - cut).abs()
            diff.append(int((best & ~mine).sum()))
            far = max(far, float(d.max()) if len(d) else 0.0)
            wrong += int((d > 0.1).sum())
            near += int(((y - cut).abs() < 0.1).sum())
            # the same in the device's formats: another choice only as near to the cut as the roundings reach
            z = torch.einsum("h,hg->g", torch.from_numpy(hw[q].copy()), (fq32[q] @ fk32[:own_].T).relu())
            zt = z.topk(min(511, own_))
            fb = torch.zeros(own_, dtype=torch.bool)
            fb[zt.indices] = True
            fdiff.append(int((fb & ~mine).sum()))
            close = torch.nonzero(((z - zt.values[-1]).abs() < 0.05) | (mine != fb)).flatten()
            zs, lim = limit(fq[q], vq[q], fk[close], torch.from_numpy(hw[q].astype(np.float64)))
            off = (zs - float(zt.values[-1])).abs()[(mine != fb)[close]] / (lim[(mine != fb)[close]] + lim.max())
            odd += int((off > 1).sum())
            if len(off) and float(off.max()) > ffar[0]:
                ffar = float(off.max()), float((zs - float(zt.values[-1])).abs()[(mine != fb)[close]].max())
        print(f"RES {start} tokens before: {np.mean(diff):.2f} of 511 groups differ from the host's choice, at most {max(diff)}; the farthest of them is {far:.3f} from the cut (limit 0.1); groups within 0.1 of the cut: {near / len(diff):.0f} per token")
        print(f"RES against the host's choice in the device's formats: {np.mean(fdiff):.2f} of 511 groups differ, at most {max(fdiff)}; distance from the cut at most {ffar[0]:.2f} of the limit ({ffar[1]:.4f}); beyond the limit: {odd}")
        fails += ["choice in the same formats"] * bool(odd)
        fails += ["choice"] * bool(wrong)
    s = np.full((n, G), -1, np.int64)
    rows = [] if shift else [r for r in range(R) if start + r * 32 < end and (start + r * 32 + 31) // 4 > 511]
    for r in rows:
        for c in range(4):
            tl = (((start + r * 32 + 31) // 4 + 3 - c >> 2) + 31) >> 5
            for q in range(32):
                if r * 32 + q < n:
                    o = defs["P_SCIN"] // 4 + q % perq * defs["PD_PI"] * team * 32
                    v = mid[c, r * team + q // perq, o : o + tl * 32]
                    ids = np.arange(tl * 32) * 4 + c
                    s[r * 32 + q, ids[ids < own[r * 32 + q]]] = v[ids < own[r * 32 + q]]
    if rows:
        q0 = rows[0] * 32
        iq, ik, iw = gold("index_q").reshape(n, 16, 128).astype(np.float64), gold("index_group_keys", 0, G * 4)[:G].astype(np.float64), hw.astype(np.float64)
        ref = np.einsum("qh,qhg->qg", iw, np.maximum(np.einsum("qhd,gd->qhg", iq, ik), 0))
        dev = np.where(s >= 0, np.maximum(s, 0).astype(np.uint32).view(np.float32), 0) - 96.0
        ok = s >= 0
        e = np.abs(dev - ref)[ok]
        print(f"RES scores: error mean {e.mean():.1e} max {e.max():.1e}, spread of the scores {ref[ok].std():.2f}; equal neighbours in rank: {sum(int((np.diff(np.sort(v[v >= 0])) == 0).sum()) for v in s[q0:])}")
        (fq, vq), fk = queries(layer, qn, start), torch.from_numpy(bfp8(ik))
        two = [limit(fq[q], vq[q], fk, torch.from_numpy(iw[q])) for q in range(n)]
        fmt, lim = (torch.stack(x).numpy() for x in zip(*two))
        d = np.abs(dev - fmt)
        print(f"RES the formats alone (host): score error max {np.abs(fmt - ref)[ok].max():.3f}, over 0.1: {int((np.abs(fmt - ref)[ok] > 0.1).sum())} (device {int((e > 0.1).sum())}) of {ok.sum()}")
        print(f"RES device against the same formats: mean {d[ok].mean():.1e} max {d[ok].max():.1e}; limit from the arithmetic {np.median(lim[ok]):.1e} median, {lim[ok].max():.1e} max; error / limit at most {(d / lim)[ok].max():.2f}")
        fails += ["scores in the same formats"] * bool((d / lim)[ok].max() > 1)
        # the choice by these scores: another group only as near to the cut as the roundings reach
        odd, fdiff = 0, []
        for q in range(q0, n):
            k_ = int(own[q])
            if k_ <= 511:
                continue
            o = np.lexsort((np.arange(k_), -fmt[q, :k_]))
            w, c_ = np.zeros(k_, bool), fmt[q, o[510]]
            w[o[:511]] = True
            x = np.flatnonzero(w != pick[q, :k_])
            fdiff.append(len(x) // 2)
            odd += int((np.abs(fmt[q, x] - c_) > lim[q, x] + lim[q, :k_][np.abs(fmt[q, :k_] - c_) < 0.05].max()).sum())
        print(f"RES choice against the host's in the same formats: {np.mean(fdiff):.2f} of 511 groups differ, at most {max(fdiff)}; farther from the cut than the limit: {odd}")
        fails += ["choice in the same formats"] * bool(odd)
        wrong, off = 0, []
        for q in range(q0, n):
            k_ = int(own[q])
            o = np.lexsort((np.arange(k_), -s[q, :k_]))[:511]
            w = np.zeros(G, bool)
            w[o] = True
            wrong += int((w != pick[q]).sum())
            if k_ > 511:
                gs = g.stage(layer, "index_selected")[start + q].numpy()
                off.append(511 - int(pick[q, gs[gs >= 0]].sum()))
        print(f"RES chosen sets that are not the exact choice from the device's scores: {wrong} groups; against the golden's choice {np.mean(off):.2f} of 511 differ, at most {max(off)} ({len(off)} tokens)")
        fails += ["choice"] * bool(wrong) + ["scores"] * bool(e.max() > 0.1)  # known miss: the formats alone give up to 0.16 (PREFILL.md), see the line above
    if clocks:
        spent(got[:, :, defs["P_CNT"] // 4 :][:, :, :128].astype(np.int64), len(range(0, n, 32)) * team, perq, team)
    st_ = got[:, :, 0x140 // 4 : 0x200 // 4].astype(np.int64)
    on = np.zeros(110, bool)
    on[: len(range(0, n, 32)) * team] = True
    t0 = st_[:, on, 0].min(1)[:, None]
    us = lambda i: np.round((st_[:, on, i].max(1) - t0[:, 0]) / 1350, 1).tolist()
    if scored:
        print(f"RES us, last core of each chip: inputs here {us(2)}, first weights {us(32)}, all weights {us(3)}, queries made {us(33)}, all queries here {us(34)}, scores {us(35)}, scores at the selecting cores {us(16)}, best 511 of the chip {us(17)}, cut over the chips begins {us(18)}, lists in DRAM {us(19)}; L1 {size} bytes")
    if shift and every > 1:
        print(f"RES the choice was checked for each {every}th token only")
    print("RES", "FAIL" if fails else "PASS", fails[:8])
    sys.exit(bool(fails))


if __name__ == "__main__":
    a = sys.argv[1:]
    guard = threading.Timer(110, stalled)
    guard.daemon = True
    guard.start()
    main(int(a[0]), int(a[1]), int(a[2]), int(a[3]), a[4], "clocks" in a, next((int(x[6:]) for x in a if x.startswith("every=")), 1))
