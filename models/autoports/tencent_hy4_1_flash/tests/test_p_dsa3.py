"""Prefill's sparse attention, stage 3, alone on all chips: gate x head values from golden queries, latents, choices and gates.

  python -m models.autoports.tencent_hy4_1_flash.tests.test_p_dsa3 layer T start end text          (tools/djob.sh)
Everything that must not be read is large garbage: pool places of other blocks, lists of tokens behind the end, the L1 block.
Checks the output against the same math in fp64 with fp32 weights on the same choice, and against the golden."""
import sys, threading
import numpy as np

from models.autoports.tencent_hy4_1_flash.tests.test_p_dsa import print, stalled


def main(layer, T, start, end, text):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh, noc
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, dsa, dsa3
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

    torch.set_num_threads(8)
    assert start % 256 == 0 and 0 < end - start <= T
    ck, g, n, R, rng = Checkpoint(), Golden(text), end - start, T // 32, np.random.default_rng(0)
    w = lambda k: ck.raw(f"model.layers.{layer}.self_attn.{k}").double()
    gold = lambda k, a=start, b=end: g.stage(layer, k)[a:b].float().numpy()
    blocks, layers, sub, slot, nb = 24, 2, 1, 3, -(-end // 256)
    table = np.zeros((16, 4096), np.uint16)
    table[slot, :nb] = 1 + rng.permutation(blocks - 1)[:nb]
    big = 0x7E007E00  # 4e37 in bf16
    pool = np.full((4, layers * blocks * 16, dsa.GROUP // 4), big, np.uint32)
    rows = np.zeros((nb * 256, 576), np.uint16)
    rows[:end] = np.concatenate([bf16(gold("latent", 0)), bf16(gold("k_rot", 0))], 1)
    rows = rows.reshape(nb, 16, 4, 4, 36, 16)
    for c in range(4):
        for b in range(nb):
            pool[c, (sub * blocks + int(table[slot, b])) * 16 :][:16] = np.ascontiguousarray(rows[b, :, c].transpose(0, 2, 1, 3)).reshape(16, -1).view(np.uint32)
    own, G = np.arange(start, end) // 4, (end + 3) // 4
    pick = np.zeros((n, G), bool)
    chosen = gold("index_selected").astype(np.int64)
    for q in range(n):
        pick[q, chosen[q][chosen[q] >= 0]] = True
        if own[q] <= 511:
            pick[q] = np.arange(G) < own[q]
    lists = np.full((4, T, dsa3.LISTPAGE // 2), 0x7FFF, np.uint16)
    for c in range(4):
        for q in range(n):
            ids = np.flatnonzero(pick[q, c::4])
            lists[c, q, :2] = len(ids), 0
            lists[c, q, 2 : 2 + len(ids)] = ids
    pick[np.arange(n), own] = True
    # the same math in fp64
    qa = torch.from_numpy(gold("q_a_norm")).double()
    q = (qa @ w("q_b_proj.weight").T).view(n, 32, 256)
    a = torch.arange(start, end).double()[:, None] * 1e7 ** (-torch.arange(0, 64, 2).double() / 64)
    e, o = q[..., 192::2], q[..., 193::2]
    C, Sn = a.cos()[:, None], a.sin()[:, None]
    qr = torch.stack([e * C - o * Sn, o * C + e * Sn], -1).flatten(2)
    kv = (torch.from_numpy(gold("latent", 0)).double() @ w("kv_b_proj.weight").T).view(end, 32, 448)
    s = torch.einsum("qhd,thd->hqt", q[..., :192], kv[..., :192]) + torch.einsum("qhd,td->hqt", qr, torch.from_numpy(gold("k_rot", 0)).double())
    m = torch.from_numpy(np.repeat(pick, 4, 1)[:, :end]) & (torch.arange(end)[None] <= torch.arange(start, end)[:, None])
    E = torch.exp(s / 16) * m[None]
    sink = w("learnable_sink_param").reshape(32)
    V = torch.einsum("hqt,thd->qhd", E, kv[..., 192:]) / (torch.exp(sink)[:, None] + E.sum(-1)).T[..., None]
    gate = gold("attn_gate").reshape(n, 32, 256)
    want = (V.numpy() * gate).astype(np.float32)
    golden = gold("attn_heads").reshape(n, 32, 256) * gate
    defs, size = dsa3.l1_map(R, 4096)
    per = defs["PD_PER"]
    OUT, CTL = size, size + per * 8 * 2048
    size = CTL + 4096
    pad = lambda v: np.concatenate([v, np.zeros((T - n, v.shape[1]), np.float32)])
    with mesh("FABRIC_1D_RING") as m_:
        xy = {q_: noc(m_, q_) for q_ in D.GRID}
        tab = dsa3.exchange(R, defs, [xy[q_] for q_ in D.GRID])
        assert tab.shape[2] == 4096
        mem = np.full((4, 110, size // 4), big, np.uint32)
        mem[:, :, :1024] = 0
        mem[:, :, CTL // 4 :] = 0
        mem[:, :, 0x200 // 4 :][:, :, :110] = [xy[c][0] | xy[c][1] << 16 for c in D.GRID]
        st = D.Stage(m_, size)
        same = lambda v, page: D.dram(m_, np.repeat(np.ascontiguousarray(v).reshape(1, -1, page // v.itemsize), 4, 0), page)
        gt = dsa.tiles(pad(gate.reshape(n, -1)))
        t = dict(chunk=same(dsa.chunk_page(start, end, slot), 4096), qa=same(bf16(dsa.tiles(pad(gold("q_a_norm")))), 2048), rope=same(dsa.ropes(start, T)[0], 8192), wa=same(dsa3.weights(I.Source(), layer), dsa3.WPAGE),
                 sel=D.dram(m_, lists, dsa3.LISTPAGE), gate=D.dram(m_, bf16(gt.reshape(R, 4, 64, 1024).transpose(1, 0, 2, 3)), 2048), sink=D.dram(m_, dsa3.sinks(sink.numpy()), 64))  # fmt: skip
        pl = [D.dram(m_, pool, dsa.GROUP), None, None, same(table, dsa.PTPAGE)]
        st.write(mem)
        tt = D.dram(m_, tab, 16384)
        a_, b_ = dsa3.programs(st, 0, defs, t, pl, (blocks * 2 * dsa.GROUP, 0), sub, OUT)
        ts = [*t.values(), pl[0], pl[3]]
        ttnn.generic_op([*ts, st.l1], a_)
        ttnn.generic_op([tt, st.l1], D.shuffle_program(st, tt, 1, CTL, defs["P_SHUF"]))
        ttnn.generic_op([*ts, st.l1], b_)
        ttnn.synchronize_device(m_)
        got = st.read()
    out = np.zeros((T, 32, 256), np.float32)
    for r in range(R):
        for h in range(32):
            i, at = h % 8 * 11 + r // per, (OUT + r % per * 8 * 2048) // 4
            v = np.ascontiguousarray(got[h // 8, i, at : at + 4096]).view(np.uint16)
            out[r * 32 : r * 32 + 32, h] = (v.astype(np.uint32) << 16).view(np.float32).reshape(8, 2, 2, 16, 16).transpose(1, 3, 0, 2, 4).reshape(32, 256)
    out = out[:n]
    rel = lambda x, y, ax: np.sqrt(((x - y).astype(np.float64) ** 2).sum(ax) / (y.astype(np.float64) ** 2).sum(ax))
    f = lambda v: f"median {np.median(v):.1e} max {v.max():.1e}"
    et, eg = rel(out, want, (1, 2)), rel(out, golden, (1, 2))
    print("RES values that are not finite:", int((~np.isfinite(out)).sum()))
    print(f"RES my fp64 reference against the golden, per token: {f(rel(want, golden, (1, 2)))}")
    print(f"RES per token against fp64 with fp32 weights: {f(et)}; per token and head {f(rel(out, want, 2))}; against the golden {f(eg)}")
    fails = [] if np.isfinite(out).all() and et.max() < 1.5e-2 else ["values"]
    s_ = got[:, :, 0x140 // 4 : 0x200 // 4].astype(np.int64)
    hc = sorted(dsa3.head_core(k, h) for k in range(3) for h in range(32))
    sc = [i for i in range(110) if i not in hc][:12]
    t0 = s_[:, hc, 0].min(1)
    us = lambda c, i: np.round((s_[:, c, i].max(1) - t0) / 1350, 1).tolist()
    oc = [y * 11 + x for y in range(8) for x in range(-(-R // per))]
    one, two = [i for i in hc if i // 11 < 4 and i % 11 < 8], [i for i in hc if not (i // 11 < 4 and i % 11 < 8)]
    md = lambda c, i: round(float(np.median(s_[:, c, i] - t0[:, None])) / 1350, 1)
    print("RES us, chip 0..3 median: set 0 has its weights' portions", [md(one, 18 + k) for k in range(4)], "all passed on", md(one, 16), "; the others their inputs", md(two, 18), "q_b", md(two, 19), "kv_b", md(two, 21))
    print(f"RES us, last core of each chip: weights here {us(hc, 32)}, first query made {us(hc, 33)}, first latents here {us(hc, 34)}, senders done {us(sc, 1)}, heads done {us(hc, 35)}, second program begins {us(oc, 2)}, ends {us(oc, 36)}; L1 {size} bytes")
    print("RES", "FAIL" if fails else "PASS", fails)
    sys.exit(bool(fails))


if __name__ == "__main__":
    a = sys.argv[1:]
    guard = threading.Timer(110, stalled)
    guard.daemon = True
    guard.start()
    main(int(a[0]), int(a[1]), int(a[2]), int(a[3]), a[4])
