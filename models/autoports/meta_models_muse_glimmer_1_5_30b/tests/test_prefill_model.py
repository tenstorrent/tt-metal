"""All layers of the fused prefill against the fp32 reference. Usage: TEXT TOKENS R[,R2,..] [LAYERS]
The embedding and all layers run on the device; the final norm and LM head run on the host in fp32 here (from the device's
last hidden state), so the KL is that of the layers alone. Every bucket must give the same bits (resume == full)."""
import os, sys, time
import torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L, prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK, kv_read, kv_tensor, rel


def host_logits(h, norm, head):
    h = h * (h.pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt() * norm
    return 20 * torch.tanh(h @ head.T * 0.19611613513818404 / 20)


def kl(ref, got):
    a, b = ref.double().log_softmax(-1), got.double().log_softmax(-1)
    return (a.exp() * (a - b)).sum(-1)


def main():
    text, n, Rs = sys.argv[1], int(sys.argv[2]), [int(r) for r in sys.argv[3].split(",")]
    nl = int(sys.argv[4]) if len(sys.argv) > 4 else L.LAYERS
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
        kv = {l: kv_tensor(mesh, nb + 8) for l in range(nl)}
        pf = P.Prefill(mesh, ck, w, kv, embed=emb)
        table = torch.randperm(nb + 8)[: nb + 1]
        print(f"loaded {time.time() - t0:.1f} s", flush=True)
        first = None
        for R in Rs:
            C = 128 * R
            xo = ttnn.from_torch(torch.zeros(1, 1, C, L.H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=pf.rep)  # fmt: skip
            prog = pf.build(P.Plan(R), x_out=xo)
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
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
