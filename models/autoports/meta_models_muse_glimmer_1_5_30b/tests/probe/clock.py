"""AICLK by two kernel timestamps against the host clock; tt-smi telemetry while loaded."""
import sys, time, subprocess, json, threading; sys.argv = ["x"]
exec(open("models/autoports/meta_models_muse_glimmer_1_5_30b/tests/probe/dram.py").read().split('if __name__')[0])
def stamp(n=64):
    t0 = time.time(); run(lambda c: near(c, 0, 1), n=n, label="stamp"); t1 = time.time()
    return (t0 + t1) / 2, [int(ttnn.to_torch(t).to(torch.int64).reshape(110, 16)[allc.index((int(opt[c][0].x), int(opt[c][0].y))), 1]) & 0xFFFFFFFF for c, t in enumerate(ttnn.get_device_tensors(res))]
stamp(); stamp()
for busy in (False, True):
    h0, a = stamp()
    if busy:
        while time.time() - h0 < 2.0: run(lambda c: near(c, 0, 1), n=1000, label="busy")
    else: time.sleep(2.0)
    h1, b = stamp()
    print("busy" if busy else "idle", "dt", round(h1 - h0, 3), "GHz", [round(((y - x) & 0xFFFFFFFF) / (h1 - h0) / 1e9, 4) for x, y in zip(a, b)], "(mod 2^32)")
ttnn.close_mesh_device(m)
