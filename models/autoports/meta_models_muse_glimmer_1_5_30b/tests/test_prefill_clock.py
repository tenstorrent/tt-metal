"""Device cycles per layer inside the full program against wall time (does the clock hold under load?). Usage: RxN [TOKENS]"""
import glob, os, sys, time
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
    # clock: device timestamps against the host's clock over many traced chunks, and the driver's readings meanwhile
    def reading():
        out = []
        for h in sorted(glob.glob("/sys/class/tenstorrent/*/device/hwmon/hwmon*")):
            r = lambda f: int(open(f"{h}/{f}").read()) if os.path.exists(f"{h}/{f}") else -1  # noqa: E731
            out.append((r("power1_input") // 10**6, r("temp1_input") // 1000))
        return [open(f).read().strip() for f in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk"))], out

    tid = ttnn.begin_trace_capture(mesh, cq_id=0); ttnn.generic_op(prog["io"], prog["mpd"]); ttnn.end_trace_capture(mesh, tid, cq_id=0)

    def stamp():
        ttnn.synchronize_device(mesh); h = time.time()
        out = [ttnn.to_torch(x).to(torch.int64).reshape(110, 512) & 0xFFFFFFFF for x in ttnn.get_device_tensors(pf.sync)]
        return h, [int(x[x[:, 16] > 0][:, 255 + 2 * k].max()) for x in out]

    print("CLOCK idle readings", reading())
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False); h0, d0 = stamp()
    for i in range(6):
        for _ in range(8):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        time.sleep(0.2); rd = reading()
        h1, d1 = stamp()
        print(f"CLOCK {8 * i + 8} chunks: {(h1 - h0) / 8 * 1e3:.2f} ms each; GHz by chip {[round(((b - a) % 2**32) / (h1 - h0) / 1e9, 3) for a, b in zip(d0, d1)]}; readings {rd}")
        h0, d0 = h1, d1
finally:
    close_mesh(mesh)
