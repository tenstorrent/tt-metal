"""Embedding, layers 0..n-1 in one program and the LM head against the goldens (K, V of earlier tokens from the goldens).
The head is checked against the host's fp32 product with the device's own final hidden state."""
import sys, torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_decode_ffn import ROOT, golden, check

if __name__ == "__main__":
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    ck = L.Checkpoint(); mesh = open_mesh(); ok = True
    P = [0, 1, 31, 32, 63, 100, 127, 128, 129, 160, 191, 200, 222, 240, 254, 255][-rows:]
    with safe_open(f"{ROOT}ref/goldens/short/common.safetensors", "pt") as f:
        ids = f.get_tensor("ids")
    try:
        up = lambda l, n: L.upload(mesh, lambda: L.layer_tensors(ck, l)[n], "bfp8", f"{ROOT}tt_cache/l{l:02d}.{n}")
        w = [{n: up(l, n) for n in "AM"} for l in range(4)]
        head = L.upload(mesh, lambda: L.head_tensor(ck), "bfp8", f"{ROOT}tt_cache/head")
        emb = D.embed_tensors(mesh, ck)
        nb, n = 2, 32
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(1)).reshape(16, nb)[:rows]
        kv = []
        for l in range(4):
            k, v = golden(l, "k", "v"); data = torch.zeros(2, n, 32, 32, 32)
            for u, p in enumerate(P):
                a, b = k.clone(), v.clone(); a[:, p:] = 0; b[:, p:] = 0
                for h in range(2):
                    data[h, perm[u]] = KV.pack(a[h].reshape(nb, 128, 128), b[h].reshape(nb, 128, 128))
            kv.append(KV.allocate(mesh, n, data))
        pw = lambda n: torch.stack([ck.layer(l, k) for l in range(n) for k in ("post_attention_layernorm", "post_feedforward_layernorm")])
        for nl, hd in ((1, None), (2, None), (4, None), (4, head)):
            dec = D.Decode(mesh, w[:nl], pw(nl), kv=kv[:nl], embed=emb, head=hd, rows=rows, valid=rows, max_blocks=1024, keep_x=True)
            dec.set_table(perm)
            for rep in range(2):
                dec.set_pos(P); dec.set_tokens(ids[P].tolist()); dec.run(); ttnn.synchronize_device(mesh)
                x, y = golden(0, "input")[0][P], golden(nl - 1, "output")[0][P]
                g = dec.get_x(); same = all(torch.equal(g[0], g[c]) for c in range(1, 4))
                ok &= check(f"rows {rows} layers {nl} head {hd is not None} run {rep} replicas equal {same}", g[0], y, x) < 0.03 and same
            if hd is not None:
                dec.export_logits(); got = dec.host_logits()
                h = g[0].double(); h = (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-5)).float() * ck.get("norm.weight")
                want = 20 * torch.tanh(h @ ck.get("lm_head.weight").T * (0.19611613513818404 / 20))
                ok &= check("logits", got, want) < 0.02
                e = ((got - want).norm(dim=0) / want.norm(dim=0))
                print("FFN logits err by 256-column block: worst", e.reshape(-1, 32).mean(1).topk(5), flush=True)
            for t in (dec.sync, dec.pos, dec.x, dec.sums, dec.state, dec.tok):
                ttnn.deallocate(t)
        # the head alone, fed one hidden row from DRAM (prefill's last token)
        h = golden(3, "output")[0][-1:]
        t = ttnn.from_torch(h[None, None], dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        dec = D.Decode(mesh, [], None, head=head, x_from=t, rows=1, valid=1)
        for rep in range(2):
            dec.run(); dec.export_logits(); got = dec.host_logits()
            n = (h.double() * torch.rsqrt(h.double().square().mean(-1, keepdim=True) + 1e-5)).float() * ck.get("norm.weight")
            ok &= check("head only", got, 20 * torch.tanh(n @ ck.get("lm_head.weight").T * (0.19611613513818404 / 20))) < 0.02
    finally:
        close_mesh(mesh)
    print("FFN", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
