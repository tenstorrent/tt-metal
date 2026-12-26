"""Prefill, the MLP half of a layer with experts: golden normed input in, output before its norm out, every step on the boards.
  python -m ...tests.test_p_mlp layers T texts [cap]      (tools/djob.sh)   layers, T, texts: with commas; layers with stage files (2, 5, 11)"""
import sys, time
import numpy as np

from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_p_mm import tiles, untile
from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16
from models.autoports.tencent_hy4_1_flash.tt.prefill import shuffle as S
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

rel = lambda a, r: np.linalg.norm(a - r, axis=-1) / np.linalg.norm(r, axis=-1)
wide = lambda b: (np.ascontiguousarray(b).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def wide_out(v):
    """uint8 [.., bytes of tiles] in the format of a half layer's output (frame.OUT), bf16 or bfp8 -> fp32 [.., 1024 per tile]"""
    from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F

    v = np.ascontiguousarray(v)
    if F.OUTB == S.T16:
        return wide(v)
    v = v.reshape(*v.shape[:-1], -1, S.T8)
    e, m = v[..., :64].astype(np.int32), v[..., 64:].reshape(*v.shape[:-1], 64, 16)  # an exponent per 16 values; sign, 7 bits with the leading one
    x = np.ldexp((m & 127).astype(np.float32), (e - 127 - 6)[..., None]) * np.where(m >> 7, -1, 1)
    return x.reshape(*v.shape[:-2], -1).astype(np.float32)


def main(layers, sizes, texts, cap):
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

    bad = []
    with mesh("FABRIC_1D_RING") as m:
        for T in sizes:
            for l in layers:
                for t in texts:
                    bad += [(T, l, t, b) for b in one(m, l, T, t, cap)]
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


def one(m, layer, T, text, cap):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tt.prefill import frame as F

    g, ck = Golden(text), Checkpoint()
    w = lambda n: ck.raw(n).float().numpy()
    img, off = I.load(layer)
    # the MLP takes every token by itself, so a text of fewer than T tokens (reason: 2027) is used again from its start
    gold = {n: g.stage(layer, n).numpy()[np.arange(T) % len(g.stage(layer, n))] for n in ("ffn_in", "top_ids", "top_w", "moe_in", "moe_sum", "moe_up", "shared_out", "router_logits")}
    R, bad = T // 32, []
    print(f"RES --- layer {layer}, {text}, {T} tokens", flush=True)
    wt = F.dram(m, np.array(img).reshape(4, -1), 16384)
    down = F.dram(m, F.shared_down(layer), 16384)
    f = F.Frame(m, T, cap=cap, parked=True)  # as in the chain
    f.st.write(np.zeros((4, 110, f.st.size // 4), np.uint32))
    M = F.Mlp(f, layer, off)  # programs name the block they run on, so it is filled in place below
    mem = np.zeros((4, 110, f.st.size // 4), np.uint32)
    by = mem.view(np.uint8)
    by[:, :, F.IMG : F.IMG + F.MIMG] = M.m1.image
    by[:, :, M.bias : M.bias + 16384] = np.repeat(F.bias_image(M.P1, layer, w), 11, 1)
    at, h = S.mm_home(R, 6, M.m1.home), bf16(tiles(gold["ffn_in"]))
    for r in range(R):
        for k in range(96):
            c, o = at(r, k)
            by[:, c, o : o + 2048] = h[r, k].view(np.uint8)
    f.st.fill(mem)
    us = []
    for name, p, io in M.programs(wt, down, off["expert_base"]):
        t0 = time.perf_counter()
        ttnn.generic_op(io, p)
        ttnn.synchronize_device(m)
        us.append((name, (time.perf_counter() - t0) * 1e3))
        if name in ("matmul 1", "glue 1", "shuffle 1", "glue 2", "add parts"):
            look(name, f, M, gold, T)
    got = f.st.read().view(np.uint8).reshape(4, 110, -1)
    out = np.zeros((4, R, 96, 1024), np.float32)
    for r in range(R):
        for k in range(96):
            c, o = M.out_at(r, k)
            out[:, r, k] = wide_out(got[:, c, o : o + F.OUTB])
    e = rel(untile(out.sum(0)), gold["moe_up"] + gold["shared_out"])
    print(f"RES SUMMARY MLP half, layer {layer} {text} T {T}: output against the golden sum, relative error per token mean {e.mean():.3e} max {e.max():.3e}")
    print("RES host time per program with its first compile, ms: " + ", ".join(f"{n} {u:.0f}" for n, u in us), flush=True)
    if not (np.isfinite(e).all() and e.mean() < 0.15):
        bad.append("output")
    if M.off:
        bad.append("choice of experts")
    for x in (wt, down, f.st.l1):
        ttnn.deallocate(x)
    return bad


def wrong_weights(ids, wts, scores):
    """tokens whose weights are not 3.998 * score / sum of the chosen scores (p_g_topk.cpp); NaN counts as wrong"""
    s = np.take_along_axis(scores, ids.astype(np.int64) % 512, 1)
    want = 3.998 * s / s.sum(1, keepdims=True)
    return np.flatnonzero(~(np.abs(wts - want) <= 1e-5 * np.abs(want).max(1, keepdims=True)).all(1)).tolist()


def look(name, f, M, gold, T):
    """intermediate results against the goldens"""
    x = f.st.read().view(np.uint8).reshape(4, 110, -1)
    worst = lambda a, r: f"mean {rel(a, r).mean():.2e} max {rel(a, r).max():.2e} largest value {np.abs(a).max():.3g}"
    f32 = lambda c, i, o: np.ascontiguousarray(x[c, i, o : o + 4096]).view(np.float32)
    if name in ("matmul 1", "glue 1"):
        R, m, b = f.R, M.m1, max(sum(s != "router" for s, _ in c) for _, c, _ in M.P1)
        pre, rt, rb = np.zeros((R, 48, 1024), np.float32), np.zeros((R, 16, 1024), np.float32), np.zeros((R, 16, 1024), np.float32)
        for c in range(4):
            for r in range(R):
                a, q = r // m.per, r % m.per
                for y in range(10):
                    nb = nr = 0
                    for j, (seg, hf) in enumerate(M.P1[y][1]):
                        i = y * 11 + a
                        if seg == "router":
                            at = M.g1 + m.per * (b * 2048 + nr * 8192) + q * 4096
                            rt[r, 4 * c + hf // 32] = f32(c, i, m.out + (q * m.cols + j) * 4096) if name == "matmul 1" else f32(c, i, at)
                            rb[r, 4 * c + hf // 32] = f32(c, i, at + m.per * 4096)
                        else:
                            if seg == "pre":
                                pre[r, 12 * c + hf // 32] = f32(c, i, m.out + (q * m.cols + j) * 4096) if name == "matmul 1" else wide(x[c, i, M.g1 + (m.per * nb + q) * 2048 :][:2048])
                            nb += 1
                        nr += seg == "router"
        lg = gold["router_logits"].astype(np.float32)
        print(f"RES {name}: pre {worst(untile(pre), gold['moe_in'])}; router {worst(untile(rt), lg if name == 'matmul 1' else 1 / (1 + np.exp(-lg)))}", flush=True)
        if name == "glue 1":
            print(f"RES   score + bias - score: {np.unique((untile(rb) - untile(rt)).round(5), axis=0)[:2, :6]}", flush=True)
    elif name == "shuffle 1":
        t = np.stack([np.stack([wide(x[0, r, M.u + k * 2048 :][:2048]) for k in range(48)]) for r in range(f.R)])
        s = np.stack([np.stack([f32(0, r, M.u + 48 * 2048 + 65536 + k * 4096) for k in range(16)]) for r in range(f.R)])
        print(f"RES shuffle 1: pre {worst(untile(t), gold['moe_in'])}; score {worst(untile(s), 1 / (1 + np.exp(-gold['router_logits'].astype(np.float32))))}", flush=True)
        k = np.stack([np.stack([[f32(h, r, M.u + 48 * 2048 + j * 4096) for j in range(16)] for r in range(f.R)]) for h in range(4)])
        z = np.stack([np.stack([[f32(h, r, M.u + 48 * 2048 + 65536 + j * 4096) for j in range(16)] for r in range(f.R)]) for h in range(4)])
        M.scores = [untile(v) for v in z]
        M.seen = [np.sort(np.argsort(-untile(v), 1, kind="stable")[:, :16], 1) for v in k]  # what glue 2 has to choose, from what it is given
    elif name == "glue 2":
        X, n = M.X, T // 32
        c = [y * 11 + a for a, y in M.workers[:32]]
        ids = np.stack([np.ascontiguousarray(x[:, i, X + 0xC000 : X + 0xC000 + n * 32]).view(np.uint16).reshape(4, n, 16) for i in c], 1).reshape(4, T, 16)
        wts = np.stack([np.ascontiguousarray(x[:, i, X + 0xE000 : X + 0xE000 + n * 64]).view(np.float32).reshape(4, n, 16) for i in c], 1).reshape(4, T, 16)
        a, b = np.zeros((T, 512), np.float32), np.zeros((T, 512), np.float32)
        np.put_along_axis(a, ids[0].astype(np.int64) % 512, wts[0], 1), np.put_along_axis(b, gold["top_ids"].astype(np.int64), gold["top_w"].astype(np.float32), 1)
        same = np.array([len(set(p) & set(q)) for p, q in zip(ids[0].tolist(), gold["top_ids"].tolist())])
        print(f"RES top 16: chips equal {(ids == ids[:1]).all() and (wts == wts[:1]).all()}, tokens with the golden set {(same == 16).mean():.3f}, experts in common {same.mean():.2f} of 16, weights' error where the sets agree {rel(a, b)[same == 16].max(initial=0):.1e}")
        v = np.stack([wide(x[:, t % 110, X + 0x12000 + t // 110 * 3072 :][:, :3072]) for t in range(T)], 1)
        off = [(h, t) for h in range(4) for t in range(T) if not np.array_equal(np.sort(ids[h, t]), M.seen[h][t])]
        print(f"RES top 16 against the keys that arrived: {len(off)} of {4 * T} tokens differ {'FAIL' if off else 'PASS'}; chip, token: {off[:12]}")
        w = [(h, t) for h in range(4) for t in wrong_weights(ids[h], wts[h], M.scores[h])]
        print(f"RES weights against the scores that arrived: {len(w)} of {4 * T} tokens differ {'FAIL' if w else 'PASS'}; chip, token: {w[:12]}")
        M.off = off + w
        print(f"RES routed input rows: chips equal {(v == v[:1]).all()}, error against the golden mean {rel(v[0], gold['moe_in']).mean():.2e} max {rel(v[0], gold['moe_in']).max():.2e}", flush=True)
    else:
        at = S.mm_home(f.R, 6, M.m2.home)
        s = np.zeros((f.R, 48, 1024), np.float32)
        for r in range(f.R):
            for k in range(48):
                c, o = at(r, k % 12)
                s[r, k] = wide(x[k // 12, c, o : o + 2048])
        e = rel(untile(s), gold["moe_sum"])
        print(f"RES experts' sum: error against the golden mean {e.mean():.3e} max {e.max():.3e}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main([int(x) for x in a[0].split(",")], [int(x) for x in a[1].split(",")], a[2].split(","), int(a[3]) if len(a) > 3 else None)
