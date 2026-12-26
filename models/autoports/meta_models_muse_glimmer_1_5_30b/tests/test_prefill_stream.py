"""The prefill's weight stream alone (PF_DBG=8): GB/s per chip over 4 layers. Usage: [RxN,..]; options: PF_TRIDS, PF_VC, PF_FWD=0
(the first core of each chain only; the others never start: a bound, run it last)"""
import itertools, os, sys

os.environ["PF_DBG"] = "8"
import torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L, prefill_ring as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK, kv_tensor

mesh = open_mesh()
try:
    ck, nl = L.Checkpoint(), 4
    w = {l: {k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(nl)}
    kv = {l: kv_tensor(mesh, 64) for l in range(nl)}
    for b, trids, vc in itertools.product((sys.argv[1] if len(sys.argv) > 1 else "2x2,1x1").split(","), (3, 4, 6), (0, 1)):
        os.environ["PF_TRIDS"], os.environ["PF_VC"] = str(trids), str(vc)
        pf = P.Prefill(mesh, ck, w, kv)
        plan = P.Plan(*map(int, b.split("x")))
        x = pf.rm(torch.zeros(1, 1, 1, 6656), ttnn.float32)
        prog = pf.build(plan, x_in=x, prof=True)
        for _ in range(2):
            pf.run(prog, []); ttnn.synchronize_device(mesh)
        d = ttnn.to_torch(ttnn.get_device_tensors(pf.sync)[0]).to(torch.int64).reshape(110, 512) & 0xFFFFFFFF
        t = d[d[:, 16] == 2][:, 256:260].reshape(-1, 2, 2)[..., 1]
        us = (t[:, 1] - t[:, 0].min()).float() / 1350
        n = nl * plan.NH * (24 * (156 + 37) + 2 * (156 + 11)) * 26112
        print(f"STREAM {b} slots {plan.w_slots} trids {trids} vc {vc}: last core {us.max():.0f} us, median {us.median():.0f}, first {us.min():.0f}; "
              f"{n / us.max() / 1e3:.0f} GB/s by the last core, {n / us.median() / 1e3:.0f} by the median", flush=True)
        ttnn.deallocate(pf.sync)
finally:
    close_mesh(mesh)
