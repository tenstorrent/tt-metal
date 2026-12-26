"""All layers of the prefill on the 14 short reference texts: KL and top-1 against fp32 (final norm and head on the host in
fp32). Usage: R|RxN. PF_MODULE picks the module, as in test_prefill_model.py."""
import json, sys
import torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.reference import compare
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK, kv_tensor, plan_of
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_model import P, host_logits

REF = f"{WORK}/ref/short"
texts, xs = json.load(open(f"{REF}/texts.json")), {}
ck = L.Checkpoint()
mesh = open_mesh()
try:
    w = {l: {k: L.upload(mesh, lambda: L.layer_tensors(ck, l)[k], "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(L.LAYERS)}
    emb = ttnn.from_torch(ck.get("embed_tokens.weight")[None, None], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    blocks = max(len(t["ids"]) for t in texts) // 128 + 8
    kv = {l: kv_tensor(mesh, blocks) for l in range(L.LAYERS)}
    pf = P.Prefill(mesh, ck, w, kv, embed=emb, max_pos=8192)
    plan = plan_of(sys.argv[1]); C = plan.tokens
    xo = ttnn.from_torch(torch.zeros(1, 1, C, L.H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=pf.rep)  # fmt: skip
    prog = pf.build(plan, x_out=xo)
    for t in texts:
        ids, out = list(t["ids"]), []
        for a in range(0, len(ids), C):
            c = ids[a : a + C]
            pf.run(prog, [(c, a, torch.arange(blocks))])
            ttnn.synchronize_device(mesh)
            out.append(ttnn.to_torch(ttnn.get_device_tensors(xo)[0])[0, 0, : len(c)])
        xs[t["name"]] = torch.cat(out)
finally:
    close_mesh(mesh)
# the boards are free from here on
norm, head, res = ck.get("norm.weight"), ck.get("lm_head.weight"), {}
from safetensors import safe_open
for name, x in xs.items():
    with safe_open(f"{REF}/{name}.safetensors", "pt") as f:
        pos = f.get_tensor("pos").long()
    res[name] = compare.compare_text(REF, name, host_logits(x[pos].float(), norm, head))
compare.report(res)
