"""Does the order of a request's KV blocks over the DRAM banks set the decode speed? ms per traced step for tables a server can produce.
vLLM gives users that decode side by side their blocks in turns; recycled, a new prompt gets every 8th or 16th block: all on one bank of p % 8.
"placed": the same tables through generator_vllm.place, if it exists. args: [rows ...]"""
import sys, time
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_decode_model import load, free
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, generator_vllm as V, layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

BLOCKS, NB = 8192, 256
TABLES = {
    "in order": lambda u, i, n: u * NB + i,
    "random": lambda u, i, n: np.random.default_rng(1).permutation(BLOCKS)[u * NB + i],
    "every 8th": lambda u, i, n: (u % 8) + 8 * (i + NB * (u // 8)),
    "every 16th": lambda u, i, n: u + 16 * i,
    "every 7th": lambda u, i, n: (u * 1024 + 7 * i) % BLOCKS if n < 8 else (u + 15 * i) % BLOCKS,
}
place = getattr(V, "place", None)
if __name__ == "__main__":
    ck, mesh = L.Checkpoint(), open_mesh()
    try:
        m = load(mesh, ck, blocks=BLOCKS)
        for rows in [int(a) for a in sys.argv[1:]] or [1, 8, 16]:
            dec = D.Decode(mesh, **m, rows=rows, valid=rows, max_blocks=8192)
            u, i, tid = np.arange(rows)[:, None], np.arange(NB)[None], None
            for name, f in TABLES.items():
                for how in ("as given", "placed") if place else ("as given",):
                    t = np.zeros((rows, 8192), np.int64)
                    t[:, :NB] = f(u, i, rows)
                    t = t if how == "as given" else place(t)
                    dec.set_table(torch.from_numpy(t.astype(np.int32)))
                    ms = []
                    for ctx in (4096, 32768):
                        dec.set_pos([ctx - 40] * rows); dec.set_tokens([1000 + r for r in range(rows)])
                        if tid is None:
                            dec.run(); ttnn.synchronize_device(mesh)
                            tid = ttnn.begin_trace_capture(mesh, cq_id=0); dec.run(); ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True); t0 = time.time()
                        for _ in range(30):
                            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                        ttnn.synchronize_device(mesh); ms.append((time.time() - t0) / 30 * 1e3)
                    even = np.mean([np.bincount(t[r, a : a + 32] % 8, minlength=8).max() / 4 for r in range(rows) for a in range(0, NB, 32)])
                    print(f"BANKS rows {rows}, blocks {name}, {how}: {ms[0]:.2f} ms at 4K, {ms[1]:.2f} at 32K; fullest bank / mean over 32 blocks {even:.2f}", flush=True)
            ttnn.release_trace(mesh, tid); free(dec)
    finally:
        close_mesh(mesh)
