"""Device cycles per layer inside the full program against wall time (does the clock hold under load?). Usage: RxN [TOKENS]"""
import importlib, os, sys, time
import torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK, P, plan_of

mesh = open_mesh()
try:
    ck, n = L.Checkpoint(), int(sys.argv[2]) if len(sys.argv) > 2 else 8192
    w = [{k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(L.LAYERS)]
    kv = [KV.allocate(mesh, n // 128 + 8) for _ in range(L.LAYERS)]
    pf = P.Prefill(mesh, ck, w, kv, embed=D.embed_tensors(mesh, ck), max_pos=n)
    plan = plan_of(sys.argv[1])
    prog = pf.build(plan, prof=True)
    C, table = plan.tokens, torch.arange(n // 128 + 8).numpy()
    for a in [0] + list(range(0, n, C)):
        pf.write(prog, [(torch.arange(C).numpy() + 1000, a, table)])
        ttnn.synchronize_device(mesh); t0 = time.time()
        ttnn.generic_op(prog["io"], prog["mpd"]); ttnn.synchronize_device(mesh)
        wall = time.time() - t0
    d = ttnn.to_torch(ttnn.get_device_tensors(pf.sync)[0]).to(torch.int64).reshape(110, 512) & 0xFFFFFFFF
    d = d[d[:, 16] > 0]; k = int(d[0, 16]); t = d[:, 256 : 256 + 2 * k].reshape(-1, k, 2)
    c = (t[:, :, 1] - t[:, 0, 1].min()).float().median(0).values
    print(f"CLOCK {sys.argv[1]} chunk at {n - C}: {c[-1] / 1e6:.2f} M cycles in {wall * 1e3:.2f} ms wall: {c[-1] / wall / 1e9:.3f} GHz at least (dispatch included)")
    st = c[(t[0, :, 0] == 2)]
    print("CLOCK k cycles per layer:", [round(x / 1e3) for x in (st[1:] - st[:-1]).tolist()], "before layer 0", round(st[0].item() / 1e3), "ids", t[0, -3:, 0].tolist())
finally:
    close_mesh(mesh)
