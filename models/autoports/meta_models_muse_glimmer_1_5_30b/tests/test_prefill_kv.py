"""K and V that the prefill leaves in DRAM after the first 32768 tokens of the long32k text, against the fp32 reference, per layer
(chips 0 and 2 hold the two KV heads). Usage: R|RxN OUT.json. PF_MODULE picks the module."""
import json, sys, time
import torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK, kv_read, kv_tensor, plan_of
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_model import P

REF, N = f"{WORK}/ref/long32k", 32768
ids = json.load(open(f"{REF}/texts.json"))[0]["ids"][:N]
ck = L.Checkpoint()
mesh = open_mesh()
try:
    w = {l: {k: L.upload(mesh, lambda: L.layer_tensors(ck, l)[k], "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(L.LAYERS)}
    emb = ttnn.from_torch(ck.get("embed_tokens.weight")[None, None], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    blocks = N // 128 + 8
    kv = {l: kv_tensor(mesh, blocks) for l in range(L.LAYERS)}
    pf = P.Prefill(mesh, ck, w, kv, embed=emb, max_pos=N + 512)
    plan = plan_of(sys.argv[1]); C = plan.tokens
    prog, table = pf.build(plan), torch.arange(blocks)
    print("KV loaded", flush=True)
    for a in range(0, N, C):
        pf.run(prog, [(ids[a : a + C], a, table)])
    ttnn.synchronize_device(mesh)
    print("KV prefilled", flush=True)
    out = []
    for l in range(L.LAYERS):
        with safe_open(f"{REF}/kv_{l:02d}.safetensors", "pt") as f:
            rk, rv, k0 = f.get_tensor("k").double(), f.get_tensor("v").double(), int(f.get_tensor("k0"))
        e = {}
        for chip in (0, 2):
            for name, got, ref in zip("KV", kv_read(kv[l], chip, table, N), (rk, rv)):
                g, r = got[k0:N].double(), ref[chip // 2]
                assert g.shape == r.shape, (g.shape, r.shape, k0)
                t = (g - r).norm(dim=-1) / r.norm(dim=-1)
                e[f"{name}{chip // 2}"] = dict(rel=((g - r).norm() / r.norm()).item(), median=t.median().item(), p99=t.quantile(0.99).item())
        out.append(e)
        print(f"KV layer {l:2d} from {k0}: " + " ".join(f"{k} {v['rel']:.3e}/{v['median']:.2e}/{v['p99']:.2e}" for k, v in e.items()), flush=True)
    json.dump(out, open(sys.argv[2], "w"))
    for c in ("K0", "K1", "V0", "V1"):
        print(f"KV mean over layers {c}: rel {sum(e[c]['rel'] for e in out) / len(out):.3e} median token {sum(e[c]['median'] for e in out) / len(out):.3e}")
finally:
    close_mesh(mesh)
