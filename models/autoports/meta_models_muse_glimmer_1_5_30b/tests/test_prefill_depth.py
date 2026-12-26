"""Where does the prefill's error grow? The first N layers from token ids against the golden input of layer N, by
position. Usage: TEXT TOKENS R N[,N2,..]"""
import importlib, os
import sys
import torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK, golden, kv_read, kv_tensor, rel, plan_of

P = importlib.import_module(os.environ.get("PF_MODULE", "models.autoports.meta_models_muse_glimmer_1_5_30b.tt.prefill"))


def main():
    text, n, R, Ns = sys.argv[1], int(sys.argv[2]), sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
    ck = L.Checkpoint()
    g = safe_open(f"{WORK}/ref/goldens/{text}/common.safetensors", "pt")
    ids, mesh = g.get_tensor("ids")[:n], open_mesh()
    try:
        w = {l: {k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(max(Ns))}
        emb = ttnn.from_torch(ck.get("embed_tokens.weight")[None, None], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        nb = -(-n // 128)
        kv = {l: kv_tensor(mesh, nb + 8) for l in range(max(Ns))}
        pf, C, table = P.Prefill(mesh, ck, w, kv, embed=emb), plan_of(R).tokens, torch.arange(nb + 1)
        xo = ttnn.from_torch(torch.zeros(1, 1, C, L.H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=pf.rep)  # fmt: skip
        for N in Ns:
            pf.layers = list(range(N))
            prog, out = pf.build(plan_of(R), x_out=xo), []
            for a in range(0, n, C):
                c = ids[a : a + C].tolist()
                pf.run(prog, [(c, a, table)])
                out.append(ttnn.to_torch(ttnn.get_device_tensors(xo)[0])[0, 0, : len(c)])
            x = torch.cat(out)
            y = g.get_tensor("last_hidden")[:n] if N == L.LAYERS else golden(text, N, "input")[:n]
            e = (x - y).norm(dim=-1) / y.norm(dim=-1)
            top = e.topk(6)
            print(f"DEPTH {N}: {rel(x, y)}; per token median {e.median():.2e} p99 {e.quantile(0.99):.2e}; worst "
                  f"{[(int(i), round(v.item(), 3)) for v, i in zip(*top)]}", flush=True)  # fmt: skip
            print(f"DEPTH {N}: median by 256 positions {[f'{e[a : a + 256].median():.1e}' for a in range(0, n, 256)]}", flush=True)
            for l in (0, 1, 2, 3, 7, 27, 51):
                if l < N:
                    k, v = kv_read(kv[l], 0, table, n)
                    print(f"DEPTH {N}:   layer {l} K {rel(k, golden(text, l, 'k')[0, :n])}; V {rel(v, golden(text, l, 'v')[0, :n])}", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
