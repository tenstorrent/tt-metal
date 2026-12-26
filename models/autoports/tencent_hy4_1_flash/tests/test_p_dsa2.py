"""Prefill's sparse attention, stage 2, alone on all chips: the chosen groups of every token, from golden queries and keys.

  python -m models.autoports.tencent_hy4_1_flash.tests.test_p_dsa2 layer T start end text          (tools/djob.sh)
Checks: the chosen set against an exact choice from the device's own scores (equal scores: lower group), which must be the same;
the scores against fp64 on the golden inputs; how many groups differ from the golden's choice.
A text like mixed4k+32768 moves the tokens that far on: the groups in front are the golden's keys again and again with noise, and
the choice is held against fp32 math on the host. Scores differ by up to 0.1 (the check below), so only groups that near to the cut
may be chosen differently."""
import sys, threading
import numpy as np

from models.autoports.tencent_hy4_1_flash.tests.test_p_dsa import print, stalled


def main(layer, T, start, end, text):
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
        ttnn.generic_op([tt, st.l1], D.shuffle_program(st, tt, pages, size - 4096, defs["P_SHUF"]))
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
        for q in range(n):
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
        print(f"RES {start} tokens before: {np.mean(diff):.2f} of 511 groups differ from the host's choice, at most {max(diff)}; the farthest of them is {far:.3f} from the cut (limit 0.1); groups within 0.1 of the cut: {near / n:.0f} per token")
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
        fails += ["choice"] * bool(wrong) + ["scores"] * bool(e.max() > 0.1)  # bfp8 weights and keys alone give up to 0.098 on layer 1 (host)
    st_ = got[:, :, 0x140 // 4 : 0x200 // 4].astype(np.int64)
    on = np.zeros(110, bool)
    on[: len(range(0, n, 32)) * team] = True
    t0 = st_[:, on, 0].min(1)[:, None]
    us = lambda i: np.round((st_[:, on, i].max(1) - t0[:, 0]) / 1350, 1).tolist()
    if scored:
        print(f"RES us, last core of each chip: inputs here {us(2)}, first weights {us(32)}, all weights {us(3)}, queries made {us(33)}, all queries here {us(34)}, scores {us(35)}, scores at the selecting cores {us(16)}, best 511 of the chip {us(17)}, cut over the chips begins {us(18)}, lists in DRAM {us(19)}; L1 {size} bytes")
    print("RES", "FAIL" if fails else "PASS", fails[:8])
    sys.exit(bool(fails))


if __name__ == "__main__":
    a = sys.argv[1:]
    guard = threading.Timer(110, stalled)
    guard.daemon = True
    guard.start()
    main(int(a[0]), int(a[1]), int(a[2]), int(a[3]), a[4])
