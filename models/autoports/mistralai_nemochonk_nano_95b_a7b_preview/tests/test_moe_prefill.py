"""Device test + timing of the MoE prefill stage (tt/moe/prefill.py) vs an fp32 torch implementation of ARCH.md §5.

python tests/test_moe_prefill.py [--block 3] [--T 128,1024] [--time]
"""
import argparse
import time

import os

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, heartbeat, open_mesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import layout as L
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import prefill as P


def relu2c(x):
    return torch.relu(16 * torch.tanh(x / 16)) ** 2


def rmsnorm(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class Golden:
    def __init__(self, block):
        self.pre = ckpt.sub(block, "ffn")
        p = self.pre
        self.gate = ckpt.linear(p + "gate")
        self.bias = ckpt.vec(p + "router_biases").float()
        self.down = ckpt.linear(p + "routed_expert_down_proj")
        self.up = ckpt.linear(p + "routed_expert_up_proj")
        self.norm = ckpt.vec(p + "routed_expert_norm.weight").float()
        self.s1 = ckpt.linear(p + "shared_experts.w1")
        self.s2 = ckpt.linear(p + "shared_experts.w2")
        self.ex = {}

    def expert(self, e):
        if e not in self.ex:
            self.ex[e] = (ckpt.mxfp4(f"{self.pre}experts.{e}.w1"), ckpt.mxfp4(f"{self.pre}experts.{e}.w2"))
        return self.ex[e]

    def route(self, u):
        r = u @ self.gate.T
        return r, P.route_host(r, self.bias)

    def routed(self, u, ids, wts):
        x = u @ self.down.T
        acc = torch.zeros(u.shape[0], L.LATENT)
        for e in torch.unique(ids).tolist():
            tok, slot = torch.nonzero(ids == e, as_tuple=True)
            w1, w2 = self.expert(e)
            y = relu2c(x[tok] @ w1.T) @ w2.T
            acc.index_add_(0, tok, y * wts[tok, slot, None])
        return acc, rmsnorm(acc, self.norm) @ self.up.T

    def shared(self, g):
        return relu2c(g @ self.s1.T) @ self.s2.T


def stats(t, g):
    t, g = t.double().flatten(), g.double().flatten()
    rel = ((t - g).norm() / g.norm()).item()
    gain = float((t * g).sum() / (g * g).sum())
    pcc = float(torch.corrcoef(torch.stack([t, g]))[0, 1])
    return f"PCC {pcc:.6f} rel {rel:.4e} gain {gain:.5f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--T", default="128,1024")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--fidelity", default="hifi2")
    ap.add_argument("--impl", default="v2", choices=["v1", "v2"])
    ap.add_argument("--no-reserve", action="store_true", help="skip the decode-resident L1 reservation")
    ap.add_argument("--ug", default="", help="dir of whole-model dumps (prefill.py NEMO_MOE_DUMP): real u, g of the "
                    "block at T (ug_b{block}_T{T}.pt) instead of random")
    ap.add_argument("--pad", type=int, default=0, help="also run with the last PAD rows as bucket padding "
                    "(NEMO_MOE_PAD_SKIP path, n_valid = T - PAD): valid rows must equal the unpadded run's, padded "
                    "routed rows 0")
    ap.add_argument("--mask", action="store_true", help="also run with a per-token valid mask (NEMO_MOE_VALID_MASK "
                    "path): inner pad rows [T/3, T/3+37), [2T/3+5, 2T/3+70) and the last 3 rows (n_valid = T-3 too) "
                    "masked; valid rows must equal the all-rows run's bit for bit, masked routed rows 0")
    ap.add_argument("--mask-frac", type=float, default=0.0, help="with --mask: the first inner pad block is "
                    "[T/3, T/3 + frac*T) instead of 37 rows (time a large pad share)")
    ap.add_argument("--mask-ablate", action="store_true", help="with --mask --time: also n_valid only, mask only and "
                    "an all-ones mask (PF_VALID variant with nothing masked)")
    ap.add_argument("--time-rounds", type=int, default=1, help="with --mask --time: interleaved A/B rounds")
    a = ap.parse_args()
    torch.manual_seed(0)
    blk = ckpt.blocks()[a.block]
    pre = ckpt.sub(blk, "ffn")
    with heartbeat("golden weights", every=30):
        G = Golden(blk)
    mesh = open_mesh()
    try:
        # L1 contract: the decode residents' top 320 KB per core are occupied, as in serving (ttnn ops included)
        from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1

        resident = reserve_decode_l1(mesh) if not a.no_reserve else None
        w = P.prepare_moe_weights(mesh, blk, fidelity=a.fidelity)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        ts = [int(t) for t in a.T.split(",")]
        for T in ts:
            c = torch.randn(T, ckpt.D)
            u = rmsnorm(c, ckpt.vec(pre + "shortcut_moe_pre_norm.weight")).bfloat16().float()
            g = rmsnorm(torch.randn(T, ckpt.D), 1.0).bfloat16().float()
            if a.ug:
                f = os.path.join(a.ug, f"ug_b{a.block}_T{T}.pt")
                if not os.path.exists(f):  # the first T tokens of a longer dump
                    f = os.path.join(a.ug, f"ug_b{a.block}_T8192.pt")
                d = torch.load(f)
                u, g = d["u"][:T].float(), d["g"][:T].float()
                print(f"RES T={T}: real u, g from the whole-model dump {os.path.basename(f)}", flush=True)
            u_t = ttnn.from_torch(u.reshape(1, 1, T, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                  mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            g_t = ttnn.from_torch(g.reshape(1, 1, T, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                  mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            fn = P.moe_prefill if a.impl == "v2" else P.moe_prefill_v1
            z, dbg = fn(w, g_t, u_t, return_debug=True)
            ttnn.synchronize_device(mesh)
            zs = sum(ttnn.to_torch(t).float().reshape(T, -1) for t in ttnn.get_device_tensors(z))
            routed_dev = sum(ttnn.to_torch(t).float().reshape(T, -1) for t in ttnn.get_device_tensors(dbg["routed"]))
            rn_dev = ttnn.to_torch(ttnn.get_device_tensors(dbg["rn"])[0]).float().reshape(T, -1)
            print(f"RES T={T} static CB bytes per core (used, L1-contract budget): {P.CB_BYTES}; decode L1 reserved: "
                  f"{resident is not None}", flush=True)
            print(f"RES T={T} {a.impl} experts touched {int(torch.unique(dbg['ids']).numel())}"
                  + (f" plan: npad {dbg['plan'].npad} entries {len(dbg['plan'].entries)}" if dbg.get("plan") else ""),
                  flush=True)
            with heartbeat("golden", every=30):
                r_ref, (ids_ref, wts_ref) = G.route(u)
                same = (torch.sort(dbg["ids"], 1).values == torch.sort(ids_ref, 1).values).all(1)
                print(f"RES T={T} router logits {stats(dbg['logits'], r_ref)}; token id sets equal "
                      f"{int(same.sum())}/{T}", flush=True)
                # implementation check: golden with the device's routing
                acc_d, routed_d = G.routed(u, dbg["ids"], dbg["wts"])
                print(f"RES T={T} rn (device routing) {stats(rn_dev, rmsnorm(acc_d, G.norm))}", flush=True)
                print(f"RES T={T} routed (device routing) {stats(routed_dev, routed_d)}", flush=True)
                # end to end vs fp32 golden routing
                _, routed_f = G.routed(u, ids_ref, wts_ref)
                z_ref = routed_f + G.shared(g)
                print(f"RES T={T} z (fp32 routing) {stats(zs, z_ref)}", flush=True)
                print(f"RES T={T} z tokens-with-same-ids {stats(zs[same], z_ref[same])}", flush=True)
            # shared expert alone: precision / speed variants of the matmul config (bfp8 weights)
            sh_ref = G.shared(g)
            for name, cfg in [("hifi4 fp32acc l1acc (default)", None),
                              ("hifi4 fp32acc, no l1acc", P.compute_cfg("hifi4"))]:
                sh = P.shared_expert(w, g_t, cfg=cfg)
                shs = sum(ttnn.to_torch(t).float().reshape(T, -1) for t in ttnn.get_device_tensors(sh))
                ttnn.deallocate(sh)
                ms = float("nan")
                if a.time:
                    ttnn.synchronize_device(mesh)
                    s0 = time.perf_counter()
                    for _ in range(3):
                        ttnn.deallocate(P.shared_expert(w, g_t, cfg=cfg))
                    ttnn.synchronize_device(mesh)
                    ms = (time.perf_counter() - s0) / 3 * 1e3
                print(f"RES T={T} shared expert {name}: {stats(shs, sh_ref)}; {ms:.3f} ms", flush=True)
            if a.pad and a.impl == "v2":
                nv = T - a.pad
                # padding off: the same rows run unpadded (T0 = nv rounded up to 32) vs inside the padded chunk T;
                # valid rows should not depend on the chunk length (whole-model KL 1.1e-2 at 1100 tokens, 1280 vs 1120)
                T0 = -(-nv // 32) * 32
                if T0 < T:
                    u0 = ttnn.from_torch(u[:T0].reshape(1, 1, T0, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                         device=mesh, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    g0 = ttnn.from_torch(g[:T0].reshape(1, 1, T0, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                         device=mesh, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    z0, d0 = P.moe_prefill(w, g0, u0, return_debug=True)
                    zs0 = sum(ttnn.to_torch(t).float().reshape(T0, -1) for t in ttnn.get_device_tensors(z0))
                    r0 = sum(ttnn.to_torch(t).float().reshape(T0, -1) for t in ttnn.get_device_tensors(d0["routed"]))
                    rn0 = ttnn.to_torch(ttnn.get_device_tensors(d0["rn"])[0]).float().reshape(T0, -1)

                    def rd(x, y):
                        d = (x[:nv] - y[:nv]).abs()
                        return (f"max|d| {d.max().item():.3e} (max rel to row max "
                                f"{(d.max(1).values / y[:nv].abs().max(1).values.clamp_min(1e-30)).max().item():.3e}), "
                                f"rows differing {int((d.max(1).values > 0).sum())}/{nv}")
                    same_ids = bool((d0["ids"][:nv] == dbg["ids"][:nv]).all())
                    same_w = bool((d0["wts"][:nv] == dbg["wts"][:nv]).all())
                    print(f"RES T={T} pad off, valid rows {nv}: chunk {T} vs {T0}: logits {rd(dbg['logits'], d0['logits'])}; "
                          f"ids equal {same_ids} wts equal {same_w}; rn {rd(rn_dev, rn0)}; routed {rd(routed_dev, r0)}; "
                          f"z {rd(zs, zs0)}", flush=True)
                    for t in (z0, d0["routed"], d0["rn"], u0, g0):
                        ttnn.deallocate(t)
                P.PAD_SKIP = True
                z2, dbg2 = P.moe_prefill(w, g_t, u_t, return_debug=True, n_valid=nv)
                P.PAD_SKIP = False
                zs2 = sum(ttnn.to_torch(t).float().reshape(T, -1) for t in ttnn.get_device_tensors(z2))
                r2 = sum(ttnn.to_torch(t).float().reshape(T, -1) for t in ttnn.get_device_tensors(dbg2["routed"]))
                dv = (r2[:nv] - routed_dev[:nv]).abs().max().item()
                dz = (zs2[:nv] - zs[:nv]).abs().max().item()
                pad_r = r2[nv:].abs().max().item()
                fin = bool(torch.isfinite(zs2).all())
                ok = dv == 0.0 and dz == 0.0 and pad_r == 0.0 and fin
                print(f"RES T={T} pad skip n_valid={nv}: valid rows max|routed - unpadded| {dv:.3e}, max|z - unpadded| "
                      f"{dz:.3e}; padded rows max|routed| {pad_r:.3e}; z finite {fin} {'PASS' if ok else 'FAIL'}",
                      flush=True)
                if a.time:
                    for name, kw, flag in (("all rows", {}, False), ("pad skip", {"n_valid": nv}, True)):
                        P.PAD_SKIP = flag
                        ttnn.deallocate(P.moe_prefill(w, g_t, u_t, **kw))
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        for _ in range(5):
                            ttnn.deallocate(P.moe_prefill(w, g_t, u_t, **kw))
                        ttnn.synchronize_device(mesh)
                        print(f"RES T={T} pad {a.pad} {name}: moe_prefill {(time.perf_counter() - t0) / 5 * 1e3:.2f} ms",
                              flush=True)
                    P.PAD_SKIP = False
                ttnn.deallocate(dbg2["routed"])
                ttnn.deallocate(dbg2["rn"])
                ttnn.deallocate(z2)
            if a.mask and a.impl == "v2":
                v = torch.ones(T, dtype=torch.bool)
                n1 = int(a.mask_frac * T) if a.mask_frac > 0 else 37
                for s0, s1 in ((T // 3, T // 3 + n1), (2 * T // 3 + 5, 2 * T // 3 + 70)):
                    v[s0: min(s1, T)] = False
                nvm = T - 3
                v[nvm:] = False
                vt = P.valid_mask(mesh, v)
                saved = (P.VALID_MASK, P.PAD_SKIP)
                P.VALID_MASK, P.PAD_SKIP = True, True
                z3, dbg3 = P.moe_prefill(w, g_t, u_t, return_debug=True, n_valid=nvm, valid=vt)
                zs3 = sum(ttnn.to_torch(t).float().reshape(T, -1) for t in ttnn.get_device_tensors(z3))
                r3 = sum(ttnn.to_torch(t).float().reshape(T, -1) for t in ttnn.get_device_tensors(dbg3["routed"]))
                dv = (r3[v] - routed_dev[v]).abs().max().item()
                dz = (zs3[v] - zs[v]).abs().max().item()
                ids_eq = bool((dbg3["ids"][v] == dbg["ids"][v]).all() and (dbg3["wts"][v] == dbg["wts"][v]).all())
                pad_r = r3[~v].abs().max().item()
                fin = bool(torch.isfinite(zs3).all())
                ok = dv == 0.0 and dz == 0.0 and pad_r == 0.0 and fin and ids_eq
                print(f"RES T={T} valid mask ({int(v.sum())}/{T} valid; inner pads {T // 3}+{n1}, {2 * T // 3 + 5}+65, "
                      f"n_valid {nvm}): valid rows max|routed - all rows| {dv:.3e}, max|z - all rows| {dz:.3e}, "
                      f"ids/wts equal {ids_eq}; masked rows max|routed| {pad_r:.3e}; z finite {fin} "
                      f"{'PASS' if ok else 'FAIL'}", flush=True)
                if a.time:
                    cfgs = [("all rows", {}, (False, False)), ("valid mask", {"n_valid": nvm, "valid": vt}, (True, True))]
                    ones = None
                    if a.mask_ablate:  # all-ones mask built directly (valid_mask() returns None for it)
                        ones = ttnn.from_torch(torch.ones(T // 32, 32, dtype=torch.int32), dtype=ttnn.uint32,
                                               layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                                               memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        cfgs += [("n_valid only", {"n_valid": nvm}, (True, False)),
                                 ("mask only", {"valid": vt}, (False, True)),
                                 ("all-ones mask", {"valid": ones}, (False, True))]
                    for name, kw, (pf, vf) in [c for _ in range(a.time_rounds) for c in cfgs]:
                        P.PAD_SKIP, P.VALID_MASK = pf, vf
                        ttnn.deallocate(P.moe_prefill(w, g_t, u_t, **kw))
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        for _ in range(5):
                            ttnn.deallocate(P.moe_prefill(w, g_t, u_t, **kw))
                        ttnn.synchronize_device(mesh)
                        print(f"RES T={T} {name} ({int(v.sum())} valid): moe_prefill "
                              f"{(time.perf_counter() - t0) / 5 * 1e3:.2f} ms", flush=True)
                    if ones is not None:
                        ttnn.deallocate(ones)
                P.VALID_MASK, P.PAD_SKIP = saved
                for t in (dbg3["routed"], dbg3["rn"], z3, vt):
                    ttnn.deallocate(t)
            ttnn.deallocate(dbg["routed"])
            ttnn.deallocate(dbg["rn"])
            ttnn.deallocate(z)
            if a.time:
                n = 5
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                for _ in range(n):
                    ttnn.deallocate(fn(w, g_t, u_t))
                ttnn.synchronize_device(mesh)
                tot = (time.perf_counter() - t0) / n * 1e3
                P.PROF = {}
                for _ in range(n):
                    ttnn.deallocate(fn(w, g_t, u_t))
                prof = {k: v / n * 1e3 for k, v in P.PROF.items() if not k.startswith("_") and k != "pre"}
                P.PROF = None
                P.EXPERT_TICKS = []
                ttnn.deallocate(fn(w, g_t, u_t))
                tk = P.EXPERT_TICKS[0].double() / 1350.0  # us at AICLK 1.35 GHz
                P.EXPERT_TICKS = None
                names = ["counts", "list", "x+wt", "w1 wait", "w1 read", "w2 wait", "w2 read", "total"]
                busy = tk[:, 10] > 0
                print(f"RES T={T} experts reader ticks (us; max / median over cores with work, {int(busy.sum())} cores): "
                      + ", ".join(f"{nm} {tk[busy, i].max():.0f}/{tk[busy, i].median():.0f}" for i, nm in enumerate(names))
                      + f"; chunks max {int(tk[:, 8].max() * 1350)}, experts/core max {int(tk[:, 10].max() * 1350)}"
                      f" median {float(tk[:, 10].median() * 1350):.0f}", flush=True)
                if P.ROUTER_TICKS:
                    rt = P.ROUTER_TICKS[-1].double() / 1350.0
                    rn = ["wait p/key", "own topk", "wait reader", "bucket+rec", "lists out", "total"]
                    print(f"RES T={T} router writer ticks (us; max / median over {rt.shape[0]} ranges): "
                          + ", ".join(f"{nm} {rt[:, i].max():.0f}/{rt[:, i].median():.0f}" for i, nm in enumerate(rn)),
                          flush=True)
                print(f"RES T={T} stages (ms, synced): " + ", ".join(f"{k} {v:.3f}" for k, v in prof.items())
                      + f"; sum {sum(prof.values()):.3f}", flush=True)
                touched = int(torch.unique(dbg["ids"]).numel())
                ebytes = L.expert_stride(w.fmt) * L.BANKS
                dram_floor = touched * ebytes / 512e9 * 1e3
                if a.impl == "v1":
                    plan = dbg["plan"]
                    x_g = ttnn.from_torch(torch.randn(1, 1, plan.npad, L.LATENT), dtype=ttnn.bfloat16,
                                          layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
                    op = lambda: P.run_experts(w, x_g, plan)
                    rows = plan.npad
                else:
                    x_g = ttnn.from_torch(torch.randn(T, L.LATENT), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                          device=mesh, mesh_mapper=rep)
                    op = lambda: P.routed_v2(w, u_t, x_g, T)
                    rows = T * L.TOPK
                ttnn.deallocate(op())
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                for _ in range(n):
                    ttnn.deallocate(op())
                ttnn.synchronize_device(mesh)
                te = (time.perf_counter() - t0) / n * 1e3
                ttnn.deallocate(x_g)
                flop = rows * L.LATENT * L.HID_CHIP * 2 * 2
                extra = (f" (v1 host: router+read {w.timings['router_dev_and_read'] * 1e3:.2f} ms, plan "
                         f"{w.timings['routing_host'] * 1e3:.2f} ms)" if a.impl == "v1" else "")
                # gate + down-proj: column split + all-gather (kept) vs replicated weights (test-only copy)
                def t_ms(f, k=5):
                    ttnn.deallocate(f())
                    ttnn.synchronize_device(mesh)
                    s0 = time.perf_counter()
                    for _ in range(k):
                        ttnn.deallocate(f())
                    ttnn.synchronize_device(mesh)
                    return (time.perf_counter() - s0) / k * 1e3
                t_split = t_ms(lambda: P.router_logits(w, u_t)) + t_ms(lambda: P.latent_x(w, u_t))
                if T == ts[0]:
                    gr = ttnn.from_torch(G.gate.T.contiguous().reshape(1, 1, ckpt.D, -1), dtype=ttnn.bfloat16,
                                         layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
                    dr = ttnn.from_torch(G.down.T.contiguous().reshape(1, 1, ckpt.D, -1), dtype=ttnn.bfloat16,
                                         layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
                hi4 = P.compute_cfg("hifi4")
                t_rep = (t_ms(lambda: ttnn.linear(u_t, gr, dtype=ttnn.float32, compute_kernel_config=hi4))
                         + t_ms(lambda: ttnn.linear(u_t, dr, dtype=ttnn.bfloat16, compute_kernel_config=hi4)))
                print(f"RES T={T} gate+down: split+all_gather {t_split:.3f} ms vs replicated {t_rep:.3f} ms "
                      f"(weight bytes per chip 1.97 MB vs 7.86 MB)", flush=True)
                print(f"RES T={T} {a.impl} time: moe_prefill {tot:.2f} ms{extra}; routed experts part {te:.2f} ms "
                      f"(v2: incl. router logits+topk); touched-expert DRAM floor {dram_floor:.2f} ms; "
                      f"{flop / te / 1e9:.1f} TFLOP/s per chip on {rows} expert rows", flush=True)
            ttnn.deallocate(u_t)
            ttnn.deallocate(g_t)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
