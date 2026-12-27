"""Prefill time of very long prompts, traced, with the clock measured in the same window. Usage:
full N          a cold prompt of N tokens from start to end, then the estimate from sampled chunks next to it
sample N        only the estimate: 512-token chunks at 17 starts (KV pool of N tokens), integrated over the starts. Without a full run before it the
                cache is zeros, which takes less power: 391 s for 513 at N = 1M
suffix N        one chunk of 256 and of 512 tokens behind cached prefixes of 4096 .. N tokens, next to its floor
stages N [RxNH] 4 layers (0-3) with stage stamps at several starts up to N: where the time goes; 1x1: the 128-token bucket
gaps N          all layers, 512-token chunks at three starts: cycles of a chunk by its own stamps next to its wall time, traced, back to back
The contents of the KV cache matter for the power and so for the clock (test_prefill_power.py); the token ids are made up."""
import os, subprocess, sys, time
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L, prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.prefill_floor import floor
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK

mode, N = sys.argv[1], int(sys.argv[2])
layers = range(4) if mode == "stages" else range(L.LAYERS)
tool = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "clocks.py")
log = open(f"{WORK}/prefill_long_clocks.txt", "w+")


def clock(a, b):
    """mean AICLK over the samples between two times, all chips"""
    rows = [l.split() for l in open(log.name) if l[:2] == "17" and "/" in l]
    v = [float(c.split("/")[0]) for r in rows if a <= float(r[0]) <= b for c in r[1:]]
    return sum(v) / len(v) if v else float("nan")


ck, mesh = L.Checkpoint(), open_mesh()
smp = subprocess.Popen([sys.executable, "-u", tool, "1500", "log"], stdout=log, stderr=subprocess.DEVNULL)  # after open_mesh: if that fails nothing is left behind
try:
    w = {l: {k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in layers}
    blocks = N // 128 + 8
    kv = {l: KV.allocate(mesh, blocks) for l in layers}
    last = ttnn.from_torch(torch.zeros(1, 1, 1, L.H), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    pf = P.Prefill(mesh, ck, w, kv, embed=D.embed_tensors(mesh, ck), max_pos=N, last=None if mode in ("stages", "gaps") else last)
    C, ids, table = pf.max_tokens, np.arange(pf.max_tokens) + 1000, np.random.default_rng(0).permutation(blocks)
    starts = sorted({min(N - 8 * C, round(N * i / 16 / C) * C) for i in range(17)})
    print("LONG loaded", flush=True)
    if mode == "stages":
        R, NH = map(int, (sys.argv[3] if len(sys.argv) > 3 else "2x2").split("x"))
        prog, ids = pf.build(P.Plan(R, NH), prof=True), ids[: 128 * R * NH]
        for s in (0, 32768, 131072 - C, N // 4, N // 2, N - C):
            if s <= N - C:
                for _ in range(2):
                    pf.run(prog, [(ids, s, table)]); ttnn.synchronize_device(mesh)
                print("LONG stages at", s, flush=True)
                P.print_profile(pf)
    elif mode == "gaps":  # equal to the sampled clock: no time is lost between chunks
        prog = pf.build(P.Plan(2, 2), prof=True)
        pf.run(prog, []); ttnn.synchronize_device(mesh)
        t = ttnn.begin_trace_capture(mesh, cq_id=0); pf.launch(prog); ttnn.end_trace_capture(mesh, t, cq_id=0)
        for s in (0, 32768, N - 20 * C):
            for _ in range(2):  # the second round is measured
                ttnn.synchronize_device(mesh); t0 = time.time()
                for i in range(20):
                    pf.write(prog, [(ids, s + i * C, table)]); ttnn.execute_trace(mesh, t, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh); t1 = time.time()
            d = ttnn.to_torch(ttnn.get_device_tensors(pf.sync)[0]).to(torch.int64).reshape(110, 512) & 0xFFFFFFFF
            d = d[d[:, 16] > 0]; n = int(d[0, 16]); d = d[:, 256 : 256 + 2 * n].reshape(len(d), n, 2)
            at = ((d[:, :, 1] - d[:1, :1, 1] + 2**31) & 0xFFFFFFFF) - 2**31  # the stamps are the low words of the cycle counter
            cyc, wall, steps = (at[:, -1].max() - at[:, 0].min()).item(), (t1 - t0) / 20, at.float().median(0).values.diff() / 1350
            print(f"LONG gaps at {s}: last chunk {cyc / 1350e3:.2f} ms at 1350 MHz by its stamps ({n} of them), wall {wall * 1e3:.2f} ms per chunk = {cyc / wall / 1e6:.0f} MHz if nothing is lost, "
                  f"sampled clock {clock(t0, t1):.0f} MHz; us per stamp step: {[round(x) for x in steps.tolist()]}", flush=True)
        ttnn.release_trace(mesh, t)
    else:
        for tr in (False, True):
            pf.warmup(tr)

        def run(chunks):
            ttnn.synchronize_device(mesh); t0 = time.time()
            for a in chunks:
                pf.submit([(ids, a, table)], None)
            ttnn.synchronize_device(mesh)
            return time.time() - t0, clock(t0, time.time())

        def report(what, sec, clk):
            f = floor(N, att_fid="HiFi3"); fpu = f["fpu_mm"] + f["fpu_att"]
            print(f"LONG {N} tokens, {what}: {sec:.2f} s, clock {clk:.0f} MHz; FPU floor {fpu:.2f} s at 1350 MHz: utilization {100 * fpu / sec:.1f} %, "
                  f"at the measured clock {100 * fpu * 1350 / clk / sec:.1f} %; weight reads {f['weights']:.2f} s, KV reads {f['kv']:.2f} s", flush=True)  # fmt: skip

        if mode == "suffix":
            for s in (0, 4096, 32768, 131072, N):
                for n in (256, 512):
                    a, ms = min(s, N - n), []
                    for _ in range(9):
                        ttnn.synchronize_device(mesh); t0 = time.time()
                        pf.submit([(ids[:n], a, table)], 0)
                        ttnn.synchronize_device(mesh); ms.append((time.time() - t0) * 1e3)
                    f = {k: v * 1e3 for k, v in floor(n, att_fid="HiFi3", start=a, chunk=n).items()}
                    fpu, dram = f["fpu_mm"] + f["fpu_att"], f["weights"] + f["kv"]
                    print(f"LONG {n} tokens at {a}: median {sorted(ms)[4]:.1f} min {min(ms):.1f} ms; floor {max(fpu, dram):.1f} (FPU {f['fpu_mm']:.1f} + {f['fpu_att']:.1f}, DRAM {f['weights']:.1f} + {f['kv']:.1f})", flush=True)
            starts = []
        run(range(0, 8 * C, C))
        if mode == "full":
            for _ in range(2):
                report("measured from start to end", *run(range(0, N, C)))
        ms, ck_ = [], []
        for s in starts:
            t, c = run(range(s, s + 8 * C, C))
            ms.append(t / 8); ck_.append(c)
            print(f"LONG chunk at {s}: {t / 8 * 1e3:.2f} ms, clock {c:.0f} MHz", flush=True)
        if starts:
            x = np.array(starts, float) + 4 * C
            sec = np.trapz(ms, x) / C + (x[0] * ms[0] + (N - x[-1]) * ms[-1]) / C
            report("ESTIMATE from sampled chunks", sec, float(np.average(ck_, weights=ms)))
finally:
    smp.kill()
    close_mesh(mesh)
