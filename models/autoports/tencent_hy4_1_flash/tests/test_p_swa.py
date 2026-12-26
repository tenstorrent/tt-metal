"""Prefill's sliding-window attention alone, on all chips, from raw q_a, kv_a and gate of golden inputs.

  python -m models.autoports.tencent_hy4_1_flash.tests.test_p_swa layer T start end text [layer T start end text ...]   (tools/djob.sh; one mesh opening)
Everything the kernels must not use is filled with large garbage: rows from `end` on, the ring outside the 1024 positions before
`start`, and what the stage parks in DRAM. REPS=n in the environment: n runs of every case, all from the same state. Checks: values x gate per head and token against the same math in fp64 on the dequantised weights and against the golden,
place and count of the output tiles, and the ring in DRAM bit by bit where the kernels must not write."""
import faulthandler, functools, os, sys, threading, time
import numpy as np

print = functools.partial(print, flush=True)
WORK = "/home/ttuser/bringup-hy41-opus56/work/pk"


def stalled():  # shows where, and exits so that djob.sh resets the boards (it does for codes >= 124)
    faulthandler.dump_traceback()
    os._exit(125)


def param(src, layer, name):
    """a tensor of the layer's attention as fp32"""
    from safetensors import safe_open
    from models.autoports.tencent_hy4_1_flash.tt.weights.image import SNAP

    n = f"model.layers.{layer}.self_attn.{name}"
    with safe_open(SNAP + src.where[n], "pt") as f:
        return f.get_tensor(n).float().numpy()


def reference(layer, T, start, end, text):
    """inputs and results on the host, cached: raw q_a, kv_a, gate [T, ..], earlier latents and keys, wanted gate x values [T, 64, 256], golden"""
    f = f"{WORK}/ref_{layer}_{T}_{start}_{end}_{text}.npz"
    if os.path.exists(f):
        return dict(np.load(f))
    import torch
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.tests.test_image import decode
    from models.autoports.tencent_hy4_1_flash.tt.prefill import swa
    from models.autoports.tencent_hy4_1_flash.tt.weights.image import Source

    torch.set_num_threads(8)
    src, g = Source(), Golden(text)
    w = lambda n: torch.from_numpy(param(src, layer, n))
    n = end - start
    x = g.stage(layer, "attn_in")[start:end].float()
    raw = [(x @ w(k).T).numpy() for k in ("q_a_proj.weight", "kv_a_proj_with_mqa.weight", "linear_gate.weight")]
    lo = max(0, start - 1024)
    lat, kr = (g.stage(layer, k)[lo:end].double() for k in ("latent", "k_rot"))
    qa = g.stage(layer, "q_a_norm")[start:end].double()
    W = decode(swa.weights(src, layer).reshape(-1, swa.T8), "bfp8", 32)[0].reshape(64, 480, 32, 32)
    Q = torch.from_numpy(W[:, :256].reshape(64, 32, 8, 32, 32).transpose(0, 2, 4, 1, 3).reshape(64, 256, 1024)).double()
    KV = torch.from_numpy(W[:, 256:].reshape(64, 14, 16, 32, 32).transpose(0, 1, 3, 2, 4).reshape(64, 448, 512)).double()
    a = torch.arange(start, end).double()[:, None] * 1e4 ** (-torch.arange(0, 64, 2).double() / 64)
    t, u = torch.arange(start, end)[:, None], torch.arange(lo, end)[None]
    mask, sink = ((u <= t) & (u > t - 512)).double(), torch.exp(w("learnable_sink_param").double().reshape(64))
    out = torch.zeros(n, 64, 256)
    for h in range(64):
        q, kv = qa @ Q[h].T, lat @ KV[h].T
        e, o = q[:, 192::2], q[:, 193::2]
        r = torch.stack([e * a.cos() - o * a.sin(), o * a.cos() + e * a.sin()], -1).flatten(1)
        E = torch.exp((q[:, :192] @ kv[:, :192].T + r @ kr.T) / 16) * mask
        out[:, h] = (E @ kv[:, 192:] / (sink[h] + E.sum(1, keepdim=True))).float()
    gate = torch.sigmoid(torch.from_numpy(raw[2]).double().reshape(n, 64, 256)).float()
    gold = (g.stage(layer, "attn_heads")[start:end].float() * g.stage(layer, "attn_gate")[start:end].float()).reshape(n, 64, 256)
    d = dict(q_a=raw[0], kv_a=raw[1], gate=raw[2], lat=lat.float().numpy(), kr=kr.float().numpy(), want=(out * gate).numpy(), gold=gold.numpy())
    os.makedirs(WORK, exist_ok=True)
    np.savez(f, **d)
    return d


def l1_size(T):
    from models.autoports.tencent_hy4_1_flash.tt.prefill import swa

    return (swa.l1_map(T // 32, swa.Swa.COLS, 0)[1] + 4095) // 4096 * 4096


def main(cases):
    refs = [reference(*c) for c in cases]
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D

    size, fixed, bad = max(l1_size(c[1]) for c in cases), {}, []
    with mesh() as m:
        # the stage's block starts 4096 bytes into the shared one, as in the chain
        st = D.Stage(m, size + 4096)
        st.write(np.zeros((4, 110, size // 4 + 1024), np.uint32))  # makes the tensor
        for c, ref in zip(cases, refs):
            t = threading.Timer(60, stalled)
            t.daemon = True
            t.start()
            print("RES ==== layer", *c, flush=True)
            try:
                ok = case(m, st, size, fixed, ref, *c)
            finally:
                t.cancel()
            print("RES", "FAIL " + str(ok) if ok else "PASS", *c, flush=True)
            bad += [c] * bool(ok)
    print("RES ALL", f"FAIL {bad}" if bad else "PASS", f"{len(cases)} cases")
    sys.exit(bool(bad))


def case(m, st, size, fixed, ref, layer, T, start, end, text):
    """fixed: weights in DRAM by layer, kept from case to case. Returns the failed checks."""
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import hi_lo, bf16, ring_pages
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, plan as PL, swa
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

    R, n, rng = T // 32, end - start, np.random.default_rng(0)
    P, _ = PL.plan(layer, ["gate", "q_a", "kv_a"], 6, I.offsets(layer))
    cols = swa.Swa.COLS
    defs, used = swa.l1_map(R, cols, 0)
    print(f"RES L1 {used} bytes per core; {swa.shape(R)}")
    junk = lambda *s: (rng.standard_normal(s) * 1e3).astype(np.float32)
    ins = {k: np.concatenate([ref[k], junk(T - n, ref[k].shape[1])]) for k in ("q_a", "kv_a", "gate")}
    # the ring: slot 1 of 3 of layer index 1; what is older than 1024 positions or not there yet is garbage
    first = max(0, start - 1024)
    ring = bf16(junk(6, 1024, 640))
    rows = np.concatenate([bf16(ref["lat"]), hi_lo(ref["kr"])], 1)  # positions first .. end-1
    ring[4, np.arange(first, start) % 1024] = rows[: start - first]
    mem = np.zeros((4, 110, size // 4), np.uint32)
    per = defs["PK_PER"]
    before = np.repeat(np.stack([ring_pages(r) for r in ring]).reshape(1, -1, swa.LPAGE // 4), 4, 0)
    ringt = D.dram(m, before, swa.LPAGE)

    def again(t, a):  # new contents for a DRAM tensor
        x = torch.from_numpy(np.ascontiguousarray(a).view(np.uint32).view(np.int32).reshape(4, 1, *tuple(t.shape)[-2:]))
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0)), t)

    page = D.dram(m, np.tile(np.array([start, end, 7, 1] + [0] * 12, np.uint32), (4, 1)), 64)
    fixed[layer] = fixed.get(layer) or swa.Fixed(m, Checkpoint(), [layer])
    stage = swa.Swa(m, Checkpoint(), T, st.l1, 4096, [layer], (ringt, 3, [-1, layer]), page, fixed[layer])
    stage.inputs(start)
    stage.defs["ROUND_V"] = int(os.environ.get("ROUND_V", "1"))
    mem[:, :, :1024] = stage.control(P)
    tl = {k: swa.tiles(np.concatenate([v, np.zeros((T, -v.shape[1] % 32), np.float32)], 1)) for k, v in ins.items()}
    for i, (x, y) in enumerate(D.GRID):
        for r in range(x * per, min(R, x * per + per)):
            for j, (seg, hf) in enumerate(P[y][1]):
                at = (defs["P_IN"] + ((r - x * per) * cols + j) * 4096) // 4
                for c in range(4):
                    mem[c, i, at : at + 1024] = tl[seg][r, hf // 32 + (c * 128 if seg == "gate" else 0)].view(np.uint32)
    (_, program, tensors), = stage.programs(layer)
    times = []
    for k in range(int(os.environ.get("REPS", "1"))):
        # what a run changes in DRAM: the ring (from 1024 tokens on also the rows from before the chunk that it reads), and the parked rows,
        # where the last run's would hide that a kernel reads too early
        again(ringt, before)
        for name in swa.parked(R):
            again(stage.t[name], np.full((4, *tuple(stage.t[name].shape)[-2:]), 0x4B4B4B4B, np.uint32))
        st.fill(np.pad(mem, ((0, 0), (0, 0), (1024, 0))))
        ttnn.generic_op(tensors, program)
        ttnn.synchronize_device(m)
        got = st.read()[:, :, 1024:]
        sa, sb, sc = (got[:, :, a // 4 :][:, :, :16].astype(np.int64) for a in (0x140, 0x180, 0x1C0))
        t0 = np.minimum(sa[..., 0], sb[..., 0]).min(1)[:, None, None]
        times.append(((sb[..., 6].max(1) - t0[:, 0, 0]) / 1350).max())
    after = np.stack([ttnn.to_torch(a).numpy().reshape(6 * 32, -1) for a in ttnn.get_device_tensors(ringt)]).astype(np.int64).astype(np.uint32)
    if os.environ.get("DUMP"):  # chip 0's L1 and parked rows, for tests/p_swa_parts.py
        park = {k: ttnn.to_torch(ttnn.get_device_tensors(stage.t[k])[0]).numpy().reshape(stage.t[k].shape[-2], -1) for k in ("qa", "lat", "kr", "gate")}
        np.savez(f"{WORK}/dump_{layer}_{T}_{start}_{end}_{text}.npz", l1=got[0], defs=np.array(str(defs)), args=np.array([layer, T, start, end]), text=np.array(text), **park)
    ok = []
    # output
    home, out = defs["P_HOME"] // 4, np.zeros((4, T, 16, 256), np.float32)
    for r in range(R):
        x = r // per
        for h in range(16):
            at = home + (h // 10 * min(per, R - x * per) + r % per) * swa.OPAGE // 4
            v = np.ascontiguousarray(got[:, h % 10 * 11 + x, at : at + swa.OPAGE // 4]).view(np.uint16)
            v = (v.astype(np.uint32) << 16).view(np.float32).reshape(4, 8, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(4, 32, 256)
            out[:, r * 32 : r * 32 + 32, h] = v
    out = out[:, :n].transpose(1, 0, 2, 3).reshape(n, 64, 256)
    rel = lambda a, b, ax: np.sqrt(((a - b).astype(np.float64) ** 2).sum(ax) / (b.astype(np.float64) ** 2).sum(ax))
    q = lambda e: f"median {np.median(e):.1e} p99 {np.quantile(e, 0.99):.1e} max {e.max():.1e}"
    print("RES non-finite", int((~np.isfinite(out)).sum()))
    et = rel(out, ref["want"], (1, 2))
    print(f"RES per token, against fp64 on the dequantised weights: {q(et)}; per head: {q(rel(out, ref['want'], 2))}")
    print(f"RES per token, against the golden: {q(rel(out, ref['gold'], (1, 2)))}; the dequantised weights alone: {q(rel(ref['want'], ref['gold'], (1, 2)))}")
    ok += [] if np.isfinite(out).all() and et.max() < 6e-3 else ["values"]
    np.save(f"{WORK}/out_{layer}_{T}_{start}_{end}_{text}.npy", out)
    # ring: everything the kernels must not write is as before; the new rows within the error of the norm's arithmetic
    exp = ring.copy()
    new = np.arange(max(start, end - 1024), end)
    exp[4, new % 1024] = rows[new - first]
    g = after.reshape(4, 6 * 32, 20, 1024 // 2 * 2 // 2)
    g = np.ascontiguousarray(after).view(np.uint16).reshape(4, 6, 32, 20, 2, 2, 16, 16).transpose(0, 1, 2, 4, 6, 3, 5, 7).reshape(4, 6, 1024, 640)
    keep = np.ones((6, 1024), bool)
    keep[4, new % 1024] = False
    print("RES ring: values changed outside the chunk's positions:", int((g != exp)[:, keep].sum()), "; chips equal:", bool((g == g[:1]).all()))
    ok += ["ring kept"] * bool((g != exp)[:, keep].any()) + ["chips"] * bool((g != g[:1]).any())
    f32 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
    a, b = f32(g[0, 4, new % 1024]), f32(exp[4, new % 1024])
    el, ek = rel(a[:, :512], b[:, :512], 1), rel(a[:, 512:576] + a[:, 576:], b[:, 512:576] + b[:, 576:], 1)
    print(f"RES ring: new latents {q(el)}, {np.mean(g[0, 4, new % 1024][:, :512] == exp[4, new % 1024][:, :512]):.4f} bit-equal; rotated keys {q(ek)}")
    ok += ["ring"] * bool(el.max() > 2e-3 or ek.max() > 1e-4)
    us = lambda s, i: (s[..., i] - t0[..., 0]) / 1350
    act = sc[..., 7] > 0
    for name, s, i in (("constants here", sa, 1), ("rows normalised", sc, 1), ("rows in DRAM", sb, 1), ("weights of q here", sa, 3), ("all rows in DRAM", sa, 2), ("gates done", sc, 2), ("gates in DRAM", sb, 2), ("q done", sc, 4),
                       ("weights of K, V here", sa, 8), ("first row of K, V", sc, 9), ("K, V of my rows done", sc, 5), ("K, V sent", sb, 3), ("keys here", sa, 5), ("window here", sc, 6), ("attention done", sc, 7), ("values sent", sb, 4), ("all passes", sb, 5), ("end", sb, 6)):  # fmt: skip
        v = us(s, i)[s[..., i] > 0]
        if v.size:  # 110 cores of 4 chips; cores that do not take part have no time
            print(f"RES   {name:26s} first {v.min():7.1f}  median {np.median(v):7.1f}  last {v.max():7.1f}")
    for name, i in (("query inputs", 10), ("latents", 11), ("room for gates", 12), ("room for K, V", 13), ("unpack: matmuls", 14), ("unpack: copies", 15)):
        v = sc[..., i][sc[..., 7] > 0] / 1350
        print(f"RES   waits for {name:16s} first {v.min():7.1f}  median {np.median(v):7.1f}  last {v.max():7.1f}")
    print(f"RES SUMMARY layer {layer} T {T} start {start} end {end} {text}: {', '.join(f'{v:.1f}' for v in times)} us")
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "ref":
        reference(int(a[1]), int(a[2]), int(a[3]), int(a[4]), a[5])
        sys.exit()
    assert len(a) % 5 == 0
    main([(*map(int, a[i : i + 4]), a[i + 4]) for i in range(0, len(a), 5)])
