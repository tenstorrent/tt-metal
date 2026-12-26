"""Prefill through its serving interface (warmup, submit, `last`) with decode's head-only program behind it.
Usage: [TIME_TOKENS] [MAX_POS] [LAYERS]"""
import subprocess
import importlib, os
import sys, time
import numpy as np, torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK, golden, kv_read, rel
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_model import kl

P = importlib.import_module(os.environ.get("PF_MODULE", "models.autoports.meta_models_muse_glimmer_1_5_30b.tt.prefill"))


def rotate(k, pos, sign):
    a = pos[:, None].double() / 500000.0 ** (torch.arange(0, 128, 2).double() / 128)
    c, s, x, y = a.cos(), sign * a.sin(), k[:, :64].double(), k[:, 64:].double()
    return torch.cat([x * c - y * s, y * c + x * s], 1)


def main():
    arg = lambda i, d: int(sys.argv[i]) if len(sys.argv) > i else d  # noqa: E731
    time_n, max_pos, nl = arg(1, 32768), arg(2, 1 << 20), arg(3, L.LAYERS)
    ck, ok, mesh = L.Checkpoint(), True, open_mesh()
    try:
        w = [{k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(nl)]
        head = L.upload(mesh, lambda: L.head_tensor(ck), "bfp8", f"{WORK}/tt_cache/head")
        emb = D.embed_tensors(mesh, ck)
        blocks = -(-(time_n // 128 + 64) // 8) * 8
        kv = [KV.allocate(mesh, blocks) for _ in range(nl)]
        last = ttnn.from_torch(torch.zeros(1, 1, 1, L.H), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        t0 = time.time()
        pf = P.Prefill(mesh, ck, w, kv, embed=emb, last=last, max_pos=max_pos)
        print(f"SERVE constructor {time.time() - t0:.1f} s, buckets {pf.buckets}, rope {pf.rope.shape}", flush=True)
        dec = D.Decode(mesh, [], None, head=head, x_from=last, rows=1, valid=1)
        t0 = time.time(); pf.warmup(False); dec.run(); ttnn.synchronize_device(mesh)
        print(f"SERVE warmup(False) {time.time() - t0:.1f} s", flush=True)
        perm = np.random.default_rng(0).permutation(blocks)

        def prefill(ids, table, start=0, chunk=None):
            c = chunk or pf.max_tokens
            for a in range(start, len(ids), c):
                pf.submit([(ids[a : a + c], a, table)], 0 if a + c >= len(ids) else None)
            return [ttnn.to_torch(t)[0, 0, 0] for t in ttnn.get_device_tensors(last)]

        texts = {}
        for t in ("short", "long"):
            with safe_open(f"{WORK}/ref/goldens/{t}/common.safetensors", "pt") as f:
                texts[t] = {k: f.get_tensor(k) for k in ("ids", "last_hidden", "logits")}
        long, ref = texts["long"]["ids"].numpy(), {}
        for traced in (False, True):
            if traced:
                t0 = time.time(); pf.warmup(True)
                print(f"SERVE warmup(True) {time.time() - t0:.1f} s", flush=True)
            for t, n, chunk in (("short", 256, None), ("short", 100, None), ("long", 3008, None), ("long", 2777, None), ("long", 2777, 128)):
                h = prefill(texts[t]["ids"].numpy()[:n], perm, chunk=chunk)
                same = all(torch.equal(h[0], x) for x in h)
                again = torch.equal(ref.setdefault((t, n), h[0]), h[0])  # traced == not, any chunking
                ok &= same and again
                line = f"SERVE traced {traced} {t} {n} chunk {chunk}: chips equal {same}, same bits as first {again}"
                if nl == L.LAYERS:
                    dec.run(); dec.export_logits(); got = dec.host_logits()
                    r = texts[t]["logits"]; r = r[n - 1 - (len(texts[t]["ids"]) - len(r))][None]
                    line += f"; hidden {rel(h[0], texts[t]['last_hidden'][n - 1])}; device head KL {kl(r, got)[0]:.2e} top-1 {bool(r.argmax() == got.argmax())}"
                print(line, flush=True)
        # two rows in one call, either one asked for
        prefill(long[:2688], perm)
        for lr, key in ((0, ("short", 100)), (1, ("long", 2777))):
            pf.submit([(texts["short"]["ids"].numpy()[:100], 0, perm[::-1]), (long[2688:2777], 2688, perm)], lr)
            same = torch.equal(ttnn.to_torch(ttnn.get_device_tensors(last)[0])[0, 0, 0], ref[key]); ok &= same
            print(f"SERVE two rows, last_row {lr}: same bits as alone {same}", flush=True)
        # the end of the position range: K of layer 0 depends on the token and its position only
        a = max_pos - 512
        table = np.arange(max_pos // 128) % (blocks - 8); table[-4:] = np.arange(blocks - 4, blocks)
        t0 = time.time(); pf.submit([(long[:512], a, table)], 0); ttnn.synchronize_device(mesh)
        k, _ = kv_read(kv[0], 0, table[-4:], 512)
        want = rotate(rotate(golden("long", 0, "k")[0, :512], torch.arange(512), -1), torch.arange(a, a + 512), 1)
        e = ((k.double() - want).norm() / want.norm()).item(); ok &= e < 0.015
        print(f"SERVE K of layer 0 at positions {a}..: rel err {e:.2e}; chunk {(time.time() - t0) * 1e3:.0f} ms", flush=True)
        for n in (128, 256, 512, 4096, time_n):  # wall time from tokens to the hidden row on the device
            ids = np.resize(long, n); ts = []
            for _ in range(5 if n <= 512 else 1):
                ttnn.synchronize_device(mesh); t0 = time.time()
                for c in range(0, n, pf.max_tokens):
                    pf.submit([(ids[c : c + pf.max_tokens], c, np.arange(blocks))], 0 if c + pf.max_tokens >= n else None)
                q = time.time() - t0; ttnn.synchronize_device(mesh); ts.append(time.time() - t0)
            print(f"SERVE time {n} tokens: median {sorted(ts)[len(ts) // 2] * 1e3:.1f} min {min(ts) * 1e3:.1f} ms of {len(ts)} (host queued in {q * 1e3:.1f} ms)", flush=True)
        # clock and power while cold prompts of time_n tokens run back to back
        secs = float(os.environ.get("PF_CLOCK_S", 15))
        tool = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "clocks.py")
        smp, ids, m, t0 = subprocess.Popen([sys.executable, tool, str(secs)], stdout=subprocess.PIPE, text=True), np.resize(long, time_n), 0, time.time()
        while smp.poll() is None:
            for c in range(0, time_n, pf.max_tokens):
                pf.submit([(ids[c : c + pf.max_tokens], c, np.arange(blocks))], 0 if c + pf.max_tokens >= time_n else None)
            ttnn.synchronize_device(mesh); m += 1
        print(f"SERVE {m} prompts of {time_n} tokens back to back: {(time.time() - t0) / m * 1e3:.0f} ms each", flush=True)
        for line in smp.stdout.read().splitlines():
            print("SERVE", line, flush=True)
    finally:
        close_mesh(mesh)
    print("SERVE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
