"""Prefill's sparse attention, stage 1, alone on all chips, from raw products of golden inputs with the fp32 weights.

  python -m models.autoports.tencent_hy4_1_flash.tests.test_p_dsa layer T start end text          (tools/djob.sh)
Rows from `end` on are large garbage. The pool is filled with a pattern before: the test checks which bytes changed, that decode's
layout holds the golden latents, rotated keys, pooled keys and the unfinished group's token keys, and that no key byte is 0x80."""
import faulthandler, functools, os, sys, threading
import numpy as np

print = functools.partial(print, flush=True)


def stalled():  # exits so that djob.sh resets the boards (it does for codes >= 124)
    faulthandler.dump_traceback()
    os._exit(125)


def main(layer, T, start, end, text):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh, noc
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, dsa, plan as PL
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

    torch.set_num_threads(8)
    assert start % 256 == 0 and 0 < end - start <= T and T % 128 == 0
    ck, g, n, R, rng = Checkpoint(), Golden(text), end - start, T // 32, np.random.default_rng(0)
    w = lambda k: ck.raw(f"model.layers.{layer}.self_attn.{k}").float()
    gold = lambda k: g.stage(layer, k)[start:end].float().numpy()
    x, c = g.stage(layer, "attn_in")[start:end].float(), "compressed_indexer."
    junk = lambda *s: (rng.standard_normal(s) * 1e3).astype(np.float32)
    kv = torch.cat([x @ w(k).T for k in ("kv_a_proj_with_mqa.weight", c + "token_key_projection.weight", c + "head_weight_projection.weight")] + [torch.zeros(n, 16)], 1).numpy()
    raw = (x @ w("linear_gate.weight").T).numpy()
    ins = {"gate": np.concatenate([raw, junk(T - n, 8192)]), "q_a": np.concatenate([(x @ w("q_a_proj.weight").T).numpy(), junk(T - n, 1024)]), "kv_a": np.concatenate([kv, junk(T - n, 736)])}
    P, _ = PL.plan(layer, ["gate", "q_a", "kv_a"], 6, I.offsets(layer))
    cols = max(len(q) for _, q, _ in P)
    defs, size = dsa.l1_map(R, cols)
    per, blocks, layers, sub, slot = defs["PD_PER"], 24, 2, 1, 3
    nb = -(-end // 256)
    table = np.zeros((16, 4096), np.uint16)
    table[slot, :nb] = 1 + rng.permutation(blocks - 1)[:nb]
    mem = np.zeros((4, 110, size // 4), np.uint32)
    with mesh() as m:
        xy = {q: noc(m, q) for q in D.GRID}
        mem[:, :, :1024] = dsa.control(xy, P)
        tl = {k: dsa.tiles(v) for k, v in ins.items()}
        for i, (cx, y) in enumerate(D.GRID):
            for r in range(cx * per, min(R, cx * per + per)):
                for j, (seg, hf) in enumerate(P[y][1]):
                    at = (defs["P_IN"] + ((r - cx * per) * cols + j) * 4096) // 4
                    for ch in range(4):
                        mem[ch, i, at : at + 1024] = tl[seg][r, hf // 32 + (64 * ch if seg == "gate" else 0)].view(np.uint32)
        st = D.Stage(m, size)
        same = lambda a, page: D.dram(m, np.repeat(np.ascontiguousarray(a).reshape(1, -1, page // a.itemsize), 4, 0), page)
        ro, rk = dsa.ropes(start, T)
        z = lambda pages, page: same(np.zeros((pages, page // 4), np.uint32), page)
        t = dict(const=same(dsa.constants(lambda k: w(k).numpy()), 4096), rope=same(ro, 8192), ropek=same(rk, 8192), qa=z(R, dsa.QPAGE), hw=z(R, 4096), gate=z(R * 64, 2048), chunk=same(dsa.chunk_page(start, end, slot), 4096))
        FILL = 0x11223344
        fill = lambda pages, page: same(np.full((pages, page // 4), FILL, np.uint32), page)
        pool = [fill(layers * blocks * 16, dsa.GROUP), fill(layers * blocks, dsa.KEYPAGE), fill(16 * layers, dsa.PARTPAGE), same(table, dsa.PTPAGE)]
        st.write(mem)
        ttnn.generic_op([*t.values(), *pool, st.l1], dsa.program1(st.l1, 0, defs, t, pool, (blocks * 2 * dsa.GROUP, blocks // 8 * dsa.KEYPAGE), sub))
        ttnn.synchronize_device(m)
        got = st.read()
        back = lambda q: np.stack([ttnn.to_torch(a).numpy().reshape(q.shape[2], -1) for a in ttnn.get_device_tensors(q)]).astype(np.int64).astype(np.uint32)
        lat, key, part, qa, hw, gate = (back(q) for q in (*pool[:3], t["qa"], t["hw"], t["gate"]))
    f32 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
    rel = lambda a, b: np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)
    fails = []

    def rep(name, a, b, lim):
        e = rel(a, b) if len(a) else np.zeros(1)
        bad = not (np.isfinite(a).all() and e.max() < lim)
        print(f"RES {name:34s} median {np.median(e):.1e} max {e.max():.1e} limit {lim:.0e} {'BAD' if bad else 'ok'} ({len(a)} rows)")
        fails.extend([name] * bad)

    untile = lambda v, r, q: v.reshape(r, q, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(r * 32, q * 32)
    for name, a, b, lim in (("q_a normed", qa, "q_a_norm", 4e-3), ("head weights", hw, "index_head_w", 1e-5)):
        v = [untile(f32(np.ascontiguousarray(u).view(np.uint16)) if name[0] == "q" else np.ascontiguousarray(u).view(np.float32), R, 32 if name[0] == "q" else 1)[:n] for u in a]
        rep(name, v[0][:, : 1024 if name[0] == "q" else 16], gold(b), lim)
        if any((u != v[0]).any() for u in v):
            fails.append(name + " chips differ")
    v = np.concatenate([untile(f32(np.ascontiguousarray(u).view(np.uint16)), R, 64)[:n] for u in gate], 1)
    rep("gates", v, gold("attn_gate").reshape(n, -1), 4e-3)
    # the pool, read as decode does
    G = np.arange(start // 4, -(-end // 4))
    chip, pg = G % 4, table[slot, G // 64].astype(int) * 16 + (G // 4) % 16
    u = np.ascontiguousarray(lat[chip, sub * blocks * 16 + pg]).view(np.uint16).reshape(len(G), 36, 4, 16).transpose(0, 2, 1, 3).reshape(-1, 576)
    rep("latents in the pool", f32(u[:n, :512]), gold("latent"), 4e-3)
    rep("rotated keys in the pool", f32(u[:n, 512:]), gold("k_rot"), 4e-3)
    print("RES rows behind the end are 0:", bool((u[n:] == 0).all()))
    fails += ["rows behind the end"] * bool((u[n:] != 0).any())
    full = np.arange(start // 4, end // 4)
    kp = np.ascontiguousarray(key[:, sub * blocks :]).view(np.uint8).reshape(4, blocks, 4, 544)
    ex, ma = kp[..., :32].reshape(4, blocks, 4, 2, 16), kp[..., 32:].reshape(4, blocks, 4, 2, 16, 16)
    vals = np.where(ma & 128, -1.0, 1.0) * (ma & 127) * np.exp2(ex[..., None].astype(np.float32) - 127 - 6)
    vals = vals.transpose(0, 1, 4, 2, 3, 5).reshape(4, blocks, 16, 128)
    b = table[slot, full // 64].astype(int)
    want = g.stage(layer, "index_group_keys").float().numpy()[full]
    rep("pooled keys in the pool", vals[full % 4, b, full // 4 % 16], want, 2e-2)
    mine = np.unique(table[slot, start // 256 : nb].astype(int))
    print("RES bytes 0x80 in the written key pages:", int((ma[:, mine] == 0x80).sum()))
    fails += ["0x80"] * bool((ma[:, mine] == 0x80).any())
    if end % 4:
        a = f32(np.ascontiguousarray(part[end // 4 % 4, sub * 16 + slot]).view(np.uint16)).reshape(4, 128)[: end % 4]
        rep("token keys of the unfinished group", a, g.stage(layer, "index_token_keys")[end // 4 * 4 : end].float().numpy(), 4e-3)
    # nothing else changed
    la, ke, pa = (np.zeros(q.shape[:2], bool) for q in (lat, key, part))
    la[chip, sub * blocks * 16 + pg] = True
    ke[:, sub * blocks + mine] = True
    if end % 4:
        pa[end // 4 % 4, sub * 16 + slot] = True
    other = sum(int((q[~k] != FILL).sum()) for q, k in ((lat, la), (key, ke), (part, pa)))
    print("RES words changed in other pages:", other)
    fails += ["other pages"] * bool(other)
    s = got[:, :, 0x140 // 4 : 0x200 // 4].astype(np.int64)
    t0 = s[:, :, 0].min(1)[:, None]
    us = lambda i: np.round((s[:, :, i].max(1) - t0[:, 0]) / 1350, 1).tolist()
    print(f"RES us, last core of each chip: raw rows at their owners {us(1)}, latents normed {us(32 + 2)}, keys pooled {us(32 + 3)}, all in DRAM {us(16)}; L1 {size} bytes")
    print("RES", "FAIL" if fails else "PASS", fails)
    sys.exit(bool(fails))


if __name__ == "__main__":
    a = sys.argv[1:]
    guard = threading.Timer(100, stalled)
    guard.daemon = True
    guard.start()
    main(int(a[0]), int(a[1]), int(a[2]), int(a[3]), a[4])
