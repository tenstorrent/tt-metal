"""All layers of the fused prefill against the fp32 reference. Usage: TEXT TOKENS R[,R2,..] [LAYERS] [TIME_TOKENS]
The embedding and all layers run on the device; the final norm and LM head run on the host in fp32 here (from the device's
last hidden state), so the KL is that of the layers alone. Every bucket must give the same bits (resume == full)."""
import importlib
import os, sys, time
import torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK, kv_read, kv_tensor, rel, plan_of

P = importlib.import_module(os.environ.get("PF_MODULE", "models.autoports.meta_models_muse_glimmer_1_5_30b.tt.prefill"))


def host_logits(h, norm, head):
    h = h * (h.pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt() * norm
    return 20 * torch.tanh(h @ head.T * 0.19611613513818404 / 20)


def kl(ref, got):
    a, b = ref.double().log_softmax(-1), got.double().log_softmax(-1)
    return (a.exp() * (a - b)).sum(-1)


def main():
    text, n, Rs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
    nl = int(sys.argv[4]) if len(sys.argv) > 4 else L.LAYERS
    time_n = int(sys.argv[5]) if len(sys.argv) > 5 else 0  # also time a cold prompt of this many tokens (repeated text)
    ck = L.Checkpoint()
    g = safe_open(f"{WORK}/ref/goldens/{text}/common.safetensors", "pt")
    ids = g.get_tensor("ids")[:n]
    mesh = open_mesh()
    try:
        t0 = time.time()
        w = {}
        for l in range(nl):
            w[l] = {k: L.upload(mesh, lambda k=k: L.layer_tensors(ck, l)[k], "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"}
            print(f"layer {l} loaded {time.time() - t0:.1f} s", flush=True)
        emb = ttnn.from_torch(ck.get("embed_tokens.weight")[None, None], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        nb = -(-n // 128)
        blocks = max(nb + 8, time_n // 128 + 8)
        kv = {l: kv_tensor(mesh, blocks) for l in range(nl)}
        pf = P.Prefill(mesh, ck, w, kv, embed=emb, max_pos=max(8192, time_n + 512))
        perm = torch.randperm(blocks)
        table = perm[: nb + 1]
        print(f"loaded {time.time() - t0:.1f} s", flush=True)
        first = None
        for R in Rs:
            C = plan_of(R).tokens
            xo = ttnn.from_torch(torch.zeros(1, 1, C, L.H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=pf.rep)  # fmt: skip
            prog = pf.build(plan_of(R), x_out=xo)
            for rep in range(2):  # the first pass compiles
                out, ms = [], []
                for a in range(0, n, C):
                    c = ids[a : a + C].tolist()
                    t0 = time.time()
                    pf.run(prog, [(c, a, table)])
                    ttnn.synchronize_device(mesh)
                    ms.append((time.time() - t0) * 1e3)
                    out.append([ttnn.to_torch(t)[0, 0, : len(c)] for t in ttnn.get_device_tensors(xo)])
                print(f"R {R} pass {rep}: chunks ms {[round(m, 1) for m in ms]} total {sum(ms):.1f}", flush=True)
            x = torch.cat([o[0] for o in out])
            print(f"R {R}: finite {bool(x.isfinite().all())} chips equal {all(torch.equal(o[0], o[i]) for o in out for i in range(4))}")
            state = [x] + [t for l in (0, 3, nl - 1) for ch in (0, 2) for t in kv_read(kv[l], ch, table, n)]
            if first is None:
                first = state
            else:
                print(f"R {R} == R {Rs[0]} bit for bit (x, KV of 3 layers): {[torch.equal(p, q) for p, q in zip(first, state)]}", flush=True)
            if plan_of(R).tokens >= 256 and n >= 256:  # two users of different length and start in one call == the same positions alone
                a0, other = (n - 1) // 128 * 128, perm[nb + 1 :]
                last = pf.run(prog, [(ids[:100].tolist(), 0, other), (ids[a0:n].tolist(), a0, table)])
                y = ttnn.to_torch(ttnn.get_device_tensors(xo)[0])[0, 0]
                b = 128
                same = [torch.equal(y[:100], x[:100]), torch.equal(y[b : b + n - a0], x[a0:n])]
                print(f"R {R}: rows (100 tokens at 0, {n - a0} at {a0}) in one call == solo {same}; last rows {last}", flush=True)
            if int(os.environ.get("PF_STRESS", 0)):  # repeat full chunks at a late start: same bits, no hang
                N, a, t0 = int(os.environ["PF_STRESS"]), (n // C - 1) * C, time.time()
                bad = 0
                for i in range(N):
                    pf.run(prog, [(ids[a : a + C].tolist(), a, table)])
                    y = ttnn.to_torch(ttnn.get_device_tensors(xo)[0])[0, 0]
                    bad += not torch.equal(y, x[a : a + C])
                    if i % 20 == 19:
                        print(f"STRESS R {R}: {i + 1} chunks at {a}, {bad} differ, {time.time() - t0:.1f} s", flush=True)
            if time_n and R == Rs[-1]:
                tt, tab = (ids.tolist() * (time_n // n + 1))[:time_n], torch.arange(blocks)
                ttnn.synchronize_device(mesh)
                ms = []
                for a in range(0, time_n, C):
                    t0 = time.time()
                    pf.run(prog, [(tt[a : a + C], a, tab)])
                    ttnn.synchronize_device(mesh)
                    ms.append((time.time() - t0) * 1e3)
                cum = torch.tensor(ms).cumsum(0)
                pts = [c for c in (4096, 8192, 16384, 32768, 65536, 131072) if c <= time_n and c % C == 0]
                print("TIME seconds by prompt length", {c: round(cum[c // C - 1].item() / 1e3, 3) for c in pts})
                print("TIME chunk ms at start", {c: round(ms[c // C], 1) for c in range(0, time_n, max(C, time_n // 8))}, flush=True)
            ttnn.deallocate(xo)
        x = first[0]
        if nl == L.LAYERS:
            norm, head = ck.get("norm.weight"), ck.get("lm_head.weight")
            hid, ref = g.get_tensor("last_hidden")[:n], g.get_tensor("logits")
            m = g.get_tensor("ids").shape[0] - ref.shape[0]  # logits are kept for the last positions only
            print(f"last hidden {rel(x, hid)}; last token {rel(x[-1], hid[-1])}")
            sel = slice(m, n)
            assert n > m, "no reference logits in this range"
            ref = ref[: n - m]
            chk, got = host_logits(hid[sel], norm, head), host_logits(x[sel], norm, head)
            print(f"host head check on the reference's own hidden: KL {kl(ref, chk).max():.2e}")
            k = kl(ref, got)
            print(f"KL mean {k.mean():.3e} p95 {k.quantile(0.95):.3e} max {k.max():.3e} last {k[-1]:.3e}; "
                  f"top-1 {(ref.argmax(-1) == got.argmax(-1)).float().mean():.4f} over {len(k)} positions", flush=True)  # fmt: skip
            top2, e = ref.topk(2, -1).values, (x[sel] - hid[sel]).float().norm(dim=-1) / hid[sel].float().norm(dim=-1)
            for i in k.topk(min(8, len(k))).indices.tolist():
                print(f"POS {m + i}: KL {k[i]:.2e} top-1 {bool(ref[i].argmax() == got[i].argmax())} margin of the reference {top2[i, 0] - top2[i, 1]:.3f} hidden rel err {e[i]:.2e}")
            print(f"POS without the worst: KL mean {k.sort().values[:-1].mean():.3e}; median {k.median():.3e}; hidden rel err median {e.median():.2e} max {e.max():.2e}", flush=True)
            if os.environ.get("PF_SAVE"):  # hidden states, to compare variants
                torch.save({"x": x, "kl": k}, os.environ["PF_SAVE"])
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
