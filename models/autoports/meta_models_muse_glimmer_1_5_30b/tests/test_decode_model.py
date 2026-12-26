"""The whole decode step (embedding .. raw logits). args: [fid=HiFi4] [ring=KB] [ctx=128,32768] acc [max steps] | time [rows...]
acc: the 14 short reference texts side by side in 16 rows, teacher-forced from position 0, against the fp32 log-probs.
time: ms per traced step at the decode contexts that fit the pool."""
import json, os, sys, time, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.reference import compare as C

WORK = os.path.expanduser("~/bringup-muse-opus56/work/")


def load(mesh, ck, layers=52, blocks=256):
    c = f"{WORK}tt_cache/"
    w = [{t: L.upload(mesh, lambda: L.layer_tensors(ck, l)[t], "bfp8", f"{c}l{l:02d}.{t}") for t in "AM"} for l in range(layers)]
    head = L.upload(mesh, lambda: L.head_tensor(ck), "bfp8", f"{c}head")
    kv = [KV.allocate(mesh, blocks) for _ in range(layers)]
    pw = torch.stack([ck.layer(l, n) for l in range(layers) for n in ("post_attention_layernorm", "post_feedforward_layernorm")])
    return dict(weights=w, post_w=pw, kv=kv, head=head, embed=D.embed_tensors(mesh, ck))


def free(dec):
    for t in (dec.sync, dec.pos, dec.x, dec.sums, dec.state, dec.tok):
        ttnn.deallocate(t)


def accuracy(mesh, m, steps, blocks, kw):
    ref = f"{WORK}ref/short"
    texts = json.load(open(ref + "/texts.json"))
    dec = D.Decode(mesh, **m, rows=16, valid=16, max_blocks=1024, **kw)
    nb = blocks // 16
    table = torch.randperm(blocks, generator=torch.Generator().manual_seed(1)).reshape(16, nb)
    dec.set_table(table)
    steps = min(steps, max(len(t["ids"]) for t in texts), nb * 128)
    from safetensors import safe_open
    want, got = {}, {}
    for t in texts:
        with safe_open(f"{ref}/{t['name']}.safetensors", "pt") as f:
            p = f.get_tensor("pos")
        want[t["name"]] = set(p[p < steps].tolist()); got[t["name"]] = ([], [])
    pos = [0] * len(texts); t0 = time.time()
    for i in range(steps):
        live = [i if i < len(t["ids"]) else -1 for t in texts]
        if live != [p + 1 for p in pos] or i == 0:
            dec.set_pos(live)
        pos = live
        dec.set_tokens([t["ids"][i] if i < len(t["ids"]) else 0 for t in texts])
        dec.run()
        need = [r for r, t in enumerate(texts) if i in want[t["name"]]]
        if need:
            dec.export_logits(); x = dec.host_logits()
            for r in need:
                g = got[texts[r]["name"]]; g[0].append(i); g[1].append(x[r].half())
        if i == 0:
            print("bad addresses", dec.words()[:, :, 46].unique().tolist(), flush=True)
    print(f"steps {steps} in {time.time() - t0:.0f} s", flush=True)
    for n, (p, x) in got.items():
        bad = [q for q, y in zip(p, x) if not y.isfinite().all()]
        if bad:
            print(f"NOT FINITE {n}: {len(bad)} of {len(p)} positions, first {bad[:8]}", flush=True)
    res = {n: C.compare_text(ref, n, torch.stack(x).float(), torch.tensor(p)) for n, (p, x) in got.items() if p}
    C.report(res)
    free(dec)


def timing(mesh, m, rows_list, blocks, ctxs, kw):
    for rows in rows_list:
        dec = D.Decode(mesh, **m, rows=rows, valid=rows, max_blocks=8192, **kw)
        dec.set_table(torch.arange(8192)[None].expand(rows, -1) % blocks)
        tid = None
        for ctx in ctxs:
            dec.set_pos([ctx - 1] * rows); dec.set_tokens([1000 + r for r in range(rows)])
            if tid is None:
                dec.run(); ttnn.synchronize_device(mesh)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0); dec.run(); ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            bins = lambda: dec.marks()[0, :24, 0, 8:26].double().mean(0) / 1350  # noqa: E731
            n = 30; was = bins(); t0 = time.time()
            for _ in range(n):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh); ms = (time.time() - t0) / n * 1e3
            wb = (len(m["weights"]) * 118976 + 208 * 1578.5) * 1088  # bytes a chip must read, without padding
            g = sum(L.is_global(l) for l in range(len(m["weights"]))); s = len(m["weights"]) - g
            kb = rows * 34816 * (g * -(-ctx // 128) + s * min(17, -(-ctx // 128)))
            fl = (wb + kb) / 512e9 * 1e3
            print(f"TIME rows {rows} ctx {ctx}: {ms:.3f} ms/step, floor {fl:.3f} ms (weights {wb/1e9:.3f} GB, kv {kb/1e9:.3f} GB), DRAM util {fl/ms:.3f}", flush=True)
            if os.environ.get("MUSE_STALL"):  # by the group being read; the consumer is a ring behind
                b = (bins() - was) / n; k = len(m["weights"])
                print("TIME DRAM idle us per layer: A " + " ".join(f"{v/k:.1f}" for v in b[:4]) + " | M " + " ".join(f"{v/k:.1f}" for v in b[4:17]) + f" | sum {b[:17].sum()/k:.1f}, head {b[17]:.1f}", flush=True)
        print(f"TIME ring {dec.ring // 1024} KB", flush=True)
        ttnn.release_trace(mesh, tid)
        free(dec)


if __name__ == "__main__":
    ck = L.Checkpoint(); mesh = open_mesh(); t0 = time.time(); blocks = 256
    try:
        m = load(mesh, ck, blocks=blocks); print(f"loaded in {time.time() - t0:.0f} s", flush=True)
        a, kw, ctxs = sys.argv[1:], {}, (128, 4096, 32768, 131072, 1048576 - 64)
        while a:
            k = a.pop(0); n = []
            if "=" in k:
                k, v = k.split("=")
                if k == "ctx":
                    ctxs = [int(c) for c in v.split(",")]
                else:
                    kw["fidelity" if k == "fid" else "ring_kb"] = v if k == "fid" else int(v)
                print("SET", k, v, flush=True)
                continue
            while a and a[0].isdigit():
                n.append(int(a.pop(0)))
            accuracy(mesh, m, (n or [4096])[0], blocks, kw) if k == "acc" else timing(mesh, m, n or [1, 16], blocks, ctxs, kw)
    finally:
        close_mesh(mesh)
