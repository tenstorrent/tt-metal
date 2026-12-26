"""The prefill's weight stream alone (PF_DBG=8): GB/s per chip over 4 layers. Usage: [RxN,..] [trids,..] [vc,..]"""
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
    for b, trids, vc in itertools.product((sys.argv[1] if len(sys.argv) > 1 else "2x2,1x1").split(","), *[map(int, sys.argv[i].split(",")) if len(sys.argv) > i else (d,) for i, d in ((2, 4), (3, 1))]):
        os.environ["PF_TRIDS"], os.environ["PF_VC"] = str(trids), str(vc)
        pf = P.Prefill(mesh, ck, w, kv)
        plan = P.Plan(*map(int, b.split("x")))
        x = pf.rm(torch.zeros(1, 1, 1, 6656), ttnn.float32)
        prog = pf.build(plan, x_in=x, prof=True)
        for _ in range(2):
            pf.run(prog, []); ttnn.synchronize_device(mesh)
        order = [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(P.crs(P.ALL), None, True)]
        for chip in (0, 1):
            d = ttnn.to_torch(ttnn.get_device_tensors(pf.sync)[chip]).to(torch.int64).reshape(110, 512) & 0xFFFFFFFF
            at = {c: d[order.index(c)] for c in P.CORES.values()}
            assert all(int(v[16]) == 2 for v in at.values()), [c for c, v in at.items() if int(v[16]) != 2]
            t0 = min(int(v[257]) for v in at.values())
            end = {k: (int(at[c][259]) - t0) / 1350 for k, c in P.CORES.items()}
            by = {u: max(end[u, t] for t in range(4)) for u in range(26)}
            print(f"STREAM chip {chip} ends by stream (us): " + " ".join(f"{u}(b{u % 8 if u < 24 else '*'} {P.chain(P.GROUP_OF_STREAM[u])[0]}):{v:.0f}" for u, v in sorted(by.items(), key=lambda q: q[1])))
        us = torch.tensor(list(end.values()))
        n = nl * plan.NH * (24 * (156 + 37) + 2 * (156 + 11)) * 26112
        print(f"STREAM {b} slots {plan.w_slots} trids {trids} vc {vc}: last core {us.max():.0f} us, median {us.median():.0f}, first {us.min():.0f}; "
              f"{n / us.max() / 1e3:.0f} GB/s by the last core, {n / us.median() / 1e3:.0f} by the median", flush=True)
        ttnn.deallocate(pf.sync)
finally:
    close_mesh(mesh)
