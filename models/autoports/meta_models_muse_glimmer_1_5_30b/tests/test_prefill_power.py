"""What sets the clock during prefill: 512-token chunks back to back, traced, all layers, start $START (0); the driver's readings of every chip every
10 ms next to their limits, and joules per chunk. Usage: SECONDS [NAME:RxN:DBG:FID:PAUSE_MS ..] (DBG as in compute.cpp; FID of all matmuls, KEY=FID for one, or -)
$SETTLE seconds (2) run before the measurement. A name with "zeros" reads a KV cache of zeros before START; all others read real keys and
values: those of the first 4096 positions, again and again (the power depends on them).
If the board power sits at its limit while current and temperature stay below theirs, the clock follows the energy of a chunk."""
import glob, os, sys, threading, time
import numpy as np, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L, prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK

VARIANTS = "full:2x2:0:-:0 paused:2x2:0:-:60 half:2x1:0:-:0 hifi2:2x2:0:HIFI2:0 no_products:2x2:1:-:0 no_weight_stream:2x2:2:-:0 weight_stream_alone:2x2:8:-:0"
READ = {"MHz": ("tt_aiclk", 1), "W": ("power1_input", 1e6), "A": ("curr1_input", 1e3), "mV": ("in0_input", 1), "C": ("temp1_input", 1e3)}
LIMIT = {"W": ("power1_max", 1e6), "A": ("curr1_max", 1e3), "mV": ("in0_max", 1), "C": ("temp1_max", 1e3)}
chips = sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk"))
root = [(c[: -len("tt_aiclk")], glob.glob(c.replace("tt_aiclk", "device/hwmon/hwmon*/"))[0]) for c in chips]


def read(what, chip):
    f, scale = what
    return float(open(root[chip][0 if f.startswith("tt_") else 1] + f).read()) / scale


rows, on, stop = [], threading.Event(), threading.Event()


def sampler():
    while not stop.is_set():
        if on.wait(0.05) and on.is_set():
            rows.append([[read(w, c) for w in READ.values()] for c in range(len(root))])
            time.sleep(0.01)


sec, start, settle = float(sys.argv[1]), int(os.environ.get("START", 0)), float(os.environ.get("SETTLE", 2))
blocks = start // 128 + 64
print("POWER limits", {k: read(w, 0) for k, w in LIMIT.items()}, "idle", {k: [round(read(w, c)) for c in range(len(root))] for k, w in READ.items()}, flush=True)
threading.Thread(target=sampler, daemon=True).start()
ck, mesh = L.Checkpoint(), open_mesh()
try:
    w = [{k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(L.LAYERS)]
    kv, emb, table = [KV.allocate(mesh, blocks) for _ in range(L.LAYERS)], D.embed_tensors(mesh, ck), np.random.default_rng(0).permutation(blocks)
    filled = np.r_[np.arange(start // 128) % 32 + 32, np.arange(64) + 64]  # position -> block: 32..63 hold real K, V; the chunk's own come behind
    if start:
        fill = P.Prefill(mesh, ck, w, kv, embed=emb, max_pos=8192); prog = fill.build(P.Plan(2, 2))
        ids = np.random.default_rng(1).integers(1000, 190000, 4096)
        for a in range(0, 4096, 512):
            fill.run(prog, [(ids[a : a + 512], a, np.arange(32) + 32)])
        ttnn.synchronize_device(mesh); del fill, prog
    for v in sys.argv[2:] or VARIANTS.split():
        name, rn, dbg, fid, pause = v.split(":")
        pf = P.Prefill(mesh, ck, w, kv, embed=emb, max_pos=max(8192, start + 8192), fid={"DBG": int(dbg)} | (
            {} if fid == "-" else dict([fid.split("=")]) if "=" in fid else {k: fid for k in ("QKVG", "O", "GU", "D", "ATT")}))
        plan = P.Plan(*map(int, rn.split("x")), **({"in_slots": 2, "kv_half": 2} if rn == "4x1" else {}))
        prog = pf.build(plan)
        pf.write(prog, [(np.arange(plan.tokens) + 1000, start, table if "zeros" in name or not start else filled)])
        pf.launch(prog); ttnn.synchronize_device(mesh)
        t = ttnn.begin_trace_capture(mesh, cq_id=0); pf.launch(prog); ttnn.end_trace_capture(mesh, t, cq_id=0)
        n, busy, group = 0, 0.0, 1 if float(pause) else 16
        for phase in ("settle", "measure"):  # not counted
            rows.clear(); n, busy, t0 = 0, 0.0, time.time()
            if phase == "measure":
                on.set()
            while time.time() - t0 < (settle if phase == "settle" else sec):
                a = time.time()
                for _ in range(group):
                    ttnn.execute_trace(mesh, t, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                busy, n = busy + time.time() - a, n + group
                time.sleep(float(pause) / 1e3)
            wall = time.time() - t0
        on.clear(); time.sleep(0.05)
        x = np.asarray(rows)  # [sample, chip, reading]
        mean = x.mean(0)
        print(f"POWER {name}: {busy / n * 1e3:.2f} ms per {plan.tokens} tokens while busy, {mean[:, 1].sum() * wall / n:.1f} J per chunk over the four chips; {len(x)} samples", flush=True)
        for c in range(len(root)):
            q = np.percentile(x[:, c], [5, 95], axis=0)
            print(f"POWER   chip {c}: " + ", ".join(f"{k} {mean[c, i]:.0f} ({q[0, i]:.0f}-{q[1, i]:.0f})" for i, k in enumerate(READ)), flush=True)
        ttnn.release_trace(mesh, t)
finally:
    stop.set()
    close_mesh(mesh)
