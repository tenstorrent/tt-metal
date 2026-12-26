"""Prefill's sparse attention as the chain uses it: class Dsa, all stages, the block's base at 0x1000.

  python -m models.autoports.tencent_hy4_1_flash.tests.test_p_dsa_all layer,T,start,end,text ..          (tools/djob.sh; several cases, one after the other)
In: fp32 outputs of the first matmul; golden state of the tokens before `start`, large garbage elsewhere in the pool. Checks gate x
values against the golden and against fp64 math on the device's own choice, the choice against the golden's, and that a second run
over used memory (only the control block and the inputs are new, as in the chain) gives the same bits, and so do runs as a trace,
which are timed."""
import os, sys, threading, time
from types import SimpleNamespace
import numpy as np

from models.autoports.tencent_hy4_1_flash.tests.test_p_dsa import print, stalled


def case(m, fixed, layer, T, start, end, text):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16, key_pages
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, dsa, plan as PL, shuffle as S
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

    torch.set_num_threads(8)
    assert start % 256 == 0 and 0 < end - start <= T
    ck, g, n, R, rng = Checkpoint(), Golden(text), end - start, T // 32, np.random.default_rng(0)
    w = lambda k: ck.raw(f"model.layers.{layer}.self_attn.{k}").float()
    gold = lambda k, a=start, b=end: g.stage(layer, k)[a:b].float().numpy()
    x, c_ = g.stage(layer, "attn_in")[start:end].float(), "compressed_indexer."
    junk = lambda *s: (rng.standard_normal(s) * 1e3).astype(np.float32)
    kv = torch.cat([x @ w(k).T for k in ("kv_a_proj_with_mqa.weight", c_ + "token_key_projection.weight", c_ + "head_weight_projection.weight")] + [torch.zeros(n, 16)], 1).numpy()
    ins = {"gate": np.concatenate([(x @ w("linear_gate.weight").T).numpy(), junk(T - n, 8192)]), "q_a": np.concatenate([(x @ w("q_a_proj.weight").T).numpy(), junk(T - n, 1024)]), "kv_a": np.concatenate([kv, junk(T - n, 736)])}
    P, _ = PL.plan(layer, ["gate", "q_a", "kv_a"], 6, I.offsets(layer))
    # decode's pool: two layers, the tested one second; blocks at random places
    blocks, layers, slot, nb = 24, 2, 3, -(-end // 256)
    table = np.zeros((16, 4096), np.uint16)
    table[slot, :nb] = 1 + rng.permutation(blocks - 1)[:nb]
    at = blocks + table[slot, : start // 256].astype(int)
    big = 0x7E007E00
    lat, key = np.full((4, layers * blocks, 16, dsa.GROUP // 4), big, np.uint32), np.full((4, layers * blocks, dsa.KEYPAGE // 4), 0x7F7F7F7F, np.uint32)
    if start:
        rows = np.concatenate([bf16(gold("latent", 0, start)), bf16(gold("k_rot", 0, start))], 1).reshape(-1, 16, 4, 4, 36, 16)
        gk = gold("index_group_keys", 0, start // 4).reshape(-1, 16, 4, 128)
        for c in range(4):
            lat[c, at] = np.ascontiguousarray(rows[:, :, c].transpose(0, 1, 3, 2, 4)).reshape(len(at), 16, -1).view(np.uint32)
            key[c, at] = np.ascontiguousarray(key_pages(gk[:, :, c])).view(np.uint32)
    st = D.Stage(m, 0x114000)
    st.write(np.full((4, 110, st.size // 4), big, np.uint32))
    same = lambda v, page: dsa.same(m, v, page)
    page = same(dsa.chunk_page(start, end, slot), 4096)
    pool = SimpleNamespace(pool=[D.dram(m, lat, dsa.GROUP), D.dram(m, key, dsa.KEYPAGE), same(np.full((layers * 16, dsa.PARTPAGE // 4), big, np.uint32), dsa.PARTPAGE), same(table, dsa.PTPAGE)],
                           pool_stride=(blocks * 2 * dsa.GROUP, blocks // 8 * dsa.KEYPAGE), dsa=[None, layer])  # fmt: skip
    A = dsa.Dsa(m, ck, T, st.l1, 0x1000, [layer], pool, page, fixed=fixed.setdefault(layer, None) or dsa.Fixed(m, ck, [layer], stop=None))
    fixed[layer] = A.fix
    assert A.end <= st.size
    per, cols, B = A.d1["PD_PER"], A.d1["PD_COLS"], 0x1000
    mem = np.full((4, 110, st.size // 4), big, np.uint32)
    mem[:, :, :1024] = 0
    mem[:, :, B // 4 :][:, :, :1024] = A.control(P)
    tl = {k: dsa.tiles(v) for k, v in ins.items()}
    for i, (cx, y) in enumerate(D.GRID):
        for r in range(cx * per, min(R, cx * per + per)):
            for j, (seg, hf) in enumerate(P[y][1]):
                o = (B + A.d1["P_IN"] + ((r - cx * per) * cols + j) * 4096) // 4
                for ch in range(4):
                    mem[ch, i, o : o + 1024] = tl[seg][r, hf // 32 + (64 * ch if seg == "gate" else 0)].view(np.uint32)
    A.inputs(start)
    progs, outs = A.programs(layer), []

    def output(got):
        v = np.zeros((T, 32, 256), np.float32)
        for r in range(R):
            for h in range(32):
                o = (A.home + r % per * 8 * 2048) // 4
                u = np.ascontiguousarray(got[h // 8, h % 8 * 11 + r // per, o : o + 4096]).view(np.uint16)
                v[r * 32 : r * 32 + 32, h] = (u.astype(np.uint32) << 16).view(np.float32).reshape(8, 2, 2, 16, 16).transpose(1, 3, 0, 2, 4).reshape(32, 256)
        return v[:n]

    for run in range(2):
        st.fill(mem)
        for name, p, io in progs:
            ttnn.generic_op(io, p)
            ttnn.synchronize_device(m)
            print("RES run", run, name)
        got = st.read()
        outs.append(output(got))
        # the next run finds everything as this one left it, but for what the chain brings: control block and inputs
        new = got.copy()
        new[:, :, B // 4 : (B + A.d1["P_QRAW"]) // 4] = mem[:, :, B // 4 : (B + A.d1["P_QRAW"]) // 4]
        mem = new
    # as a trace: control block and inputs from DRAM by the shuffle in front, as in the chain
    pages = -(-A.d1["P_QRAW"] // 16384)
    im, tab = D.dram(m, mem[:, :, B // 4 : B // 4 + pages * 4096], 16384), D.dram(m, S.tables([[], [], [], []], [A.xy[q] for q in D.GRID]), 16384)
    load = ("load", D.shuffle_program(st, tab, 1, 0, B + pages * 16384, [(im, pages, B)]), [tab, im, st.l1])
    ttnn.generic_op(load[2], load[1])  # a trace may only hold programs that are on the boards already
    def timed(ps):
        tid = ttnn.begin_trace_capture(m, cq_id=0)
        for _, p, io in ps:
            ttnn.generic_op(io, p)
        ttnn.end_trace_capture(m, tid, cq_id=0)
        for reps in (2, 50):  # the first ones warm up
            ttnn.synchronize_device(m)
            t0 = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(m, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(m)
        ttnn.release_trace(m, tid)
        return (time.perf_counter() - t0) / 50 * 1e6

    # the first k programs, for every k: what each adds; the last trace holds all of them
    at = [timed([load, *progs[:k]]) for k in range(len(progs) + 1)]
    took, by = dict(load=at[0], all=at[-1]), {}
    for (name, *_), a, b in zip(progs, at, at[1:]):
        by.setdefault(name, []).append(b - a)
    print("RES us per program, all passes:", ", ".join(f"{k} {sum(v):.0f}" + (f" ({' '.join(f'{x:.0f}' for x in v)})" if len(v) > 1 else "") for k, v in by.items()))
    outs.append(output(st.read()))
    print(f"RES as a trace: {took['all'] - took['load']:.0f} us per layer (50 runs, without the load of {took['load']:.0f} us)")
    sel = np.stack([ttnn.to_torch(q).numpy().reshape(T, -1) for q in ttnn.get_device_tensors(A.t["sel"])]).astype(np.int64).astype(np.uint32)
    out, own, G = outs[0], np.arange(start, end) // 4, (end + 3) // 4
    pick, gs = np.zeros((n, G), bool), gold("index_selected").astype(np.int64)
    for q in range(n):
        if own[q] <= 511:
            pick[q] = np.arange(G) < own[q]
            continue
        for c in range(4):
            ids = np.ascontiguousarray(sel[c, q, 1:]).view(np.uint16)[: int(sel[c, q, 0])].astype(int) * 4 + c
            pick[q, ids[ids < G]] = True
    count = pick.sum(1)
    if os.environ.get("DSA_PICKS"):  # against decode's choice, saved by test_dsa.py
        np.savez(f"{os.environ['DSA_PICKS']}/prefill_{layer}_{start}.npz", pick=pick, start=start)
    off = [511 - int(pick[q, gs[q][gs[q] >= 0]].sum()) for q in range(n) if own[q] > 511]
    pick[np.arange(n), own] = True
    # fp64 on the device's choice, from the golden's queries and latents
    dbl = lambda k: w(k).double()
    q = (torch.from_numpy(gold("q_a_norm")).double() @ dbl("q_b_proj.weight").T).view(n, 32, 256)
    a = torch.arange(start, end).double()[:, None] * 1e7 ** (-torch.arange(0, 64, 2).double() / 64)
    e, o, C, Sn = q[..., 192::2], q[..., 193::2], a.cos()[:, None], a.sin()[:, None]
    qr = torch.stack([e * C - o * Sn, o * C + e * Sn], -1).flatten(2)
    kv = (torch.from_numpy(gold("latent", 0)).double() @ dbl("kv_b_proj.weight").T).view(end, 32, 448)
    s = torch.einsum("qhd,thd->hqt", q[..., :192], kv[..., :192]) + torch.einsum("qhd,td->hqt", qr, torch.from_numpy(gold("k_rot", 0)).double())
    mask = torch.from_numpy(np.repeat(pick, 4, 1)[:, :end]) & (torch.arange(end)[None] <= torch.arange(start, end)[:, None])
    E = torch.exp(s / 16) * mask[None]
    V = torch.einsum("hqt,thd->qhd", E, kv[..., 192:]) / (torch.exp(dbl("learnable_sink_param").reshape(32))[:, None] + E.sum(-1)).T[..., None]
    gate = gold("attn_gate").reshape(n, 32, 256)
    want, golden = V.numpy() * gate, gold("attn_heads").reshape(n, 32, 256).astype(np.float64) * gate
    rel = lambda a, b, ax: np.sqrt(((a - b) ** 2).sum(ax) / (b**2).sum(ax))
    f = lambda v: f"median {np.median(v):.1e} max {v.max():.1e}"
    et, eg = rel(out, want, (1, 2)), rel(out, golden, (1, 2))
    print("RES values that are not finite:", int((~np.isfinite(out)).sum()))
    print(f"RES per token against fp64 on the device's choice: {f(et)}; per token and head {f(rel(out, want, 2))}; against the golden {f(eg)}")
    if off:
        print(f"RES choice against the golden's: {np.mean(off):.2f} of 511 groups differ, at most {max(off)} ({len(off)} tokens)")
    same_ = [bool((outs[0].view(np.uint32) == v.view(np.uint32)).all()) for v in outs[1:]]
    same_bits = all(same_)
    print("RES second run and the last of the traced runs give the same bits:", *same_)
    fails = ["values"] * (not (np.isfinite(out).all() and et.max() < 1.5e-2)) + ["count"] * bool((count != np.minimum(own, 511)).any()) + ["repeat"] * (not same_bits)
    print("RES", "FAIL" if fails else "PASS", fails)
    st.free()
    return bool(fails)


def main(cases):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

    bad, fixed = [], {}
    with mesh("FABRIC_1D_RING", trace=60_000_000) as m:
        for a in cases:
            guard = threading.Timer(110, stalled)
            guard.daemon = True
            guard.start()
            print("RES case", a)
            v = a.split(",")
            bad += [a] * case(m, fixed, *map(int, v[:4]), v[4])
            guard.cancel()
    print("RES ALL", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(sys.argv[1:])
