"""The verify program's taps (residual after layers 1, 13, 25, 37, 49, for the drafter) against fp32, and: with the taps the logits
keep their bits. Text and features: work/ref/draft/fp32/<name>.safetensors. args: [name]"""
import os, sys, time
import numpy as np, torch, ttnn
from safetensors.torch import load_file
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

if __name__ == "__main__":
    f = load_file(os.path.expanduser(f"~/bringup-muse-opus56/work/ref/draft/fp32/{sys.argv[1] if len(sys.argv) > 1 else 'code_lru'}.safetensors"))
    ids, feats = f["ids"].numpy(), f["feats"].float(); n = len(ids) // 16 * 16; mesh = open_mesh(); ok = True
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20)
        kv = [G.KV.allocate(mesh, 64) for _ in range(G.L.LAYERS)]; kw = dict(**g.w, kv=kv, max_blocks=8192, groups=True)
        a = G.Lane(mesh, 16, None, taps=True, **kw); b = G.Lane(mesh, 16, a.sampler, **kw)
        for l in (a, b): l.warmup()
        for l in (a, b): l.capture()
        table = np.zeros((16, 8192), np.int32); table[:, : n // 128 + 1] = 1 + np.arange(n // 128 + 1)
        got = []; same = True; a.set_table(table); b.set_table(table)
        for p in range(0, n, 16):
            tok, pos = ids[p : p + 16], list(range(p, p + 16)); x = []
            for lane in (b, a):
                lane.load(tok, pos, [0] * 16); o = lane.step(False); ttnn.event_synchronize(o.event)
                x.append(lane.dec.host_logits(o.host).numpy().copy())
            same &= np.array_equal(*x)
            t = D.read_sharded(a.dec.taps, a.dec.st)  # [chips, 26, 80, 256]
            ok &= all(torch.equal(t[0], t[c]) for c in range(1, 4))
            got.append(t[0].reshape(26, 5, 16, 256).permute(2, 1, 0, 3).reshape(16, -1).float())
        x, r = torch.cat(got), feats[:n]; ok &= same
        print(f"OUT {n} positions; logits with and without taps equal: {same}; chips equal: {ok}")
        for i in range(5):
            u, v = x[:, 6656 * i : 6656 * (i + 1)], r[:, 6656 * i : 6656 * (i + 1)]; e = (u - v).norm(dim=1) / v.norm(dim=1)
            print(f"OUT tap {i}: relative error mean {e.mean():.4f}, max {e.max():.4f}"); ok &= bool(e.median() < 0.05)
        for name, lane in (("taps", a), ("no taps", b)):
            lane.load(tok, pos, [0] * 16); t0 = time.time(); hs = [lane.step(True) for _ in range(60)]; ttnn.event_synchronize(hs[-1].event)
            print(f"OUT {name}: {(time.time() - t0) / 60 * 1e3:.2f} ms/step", flush=True)
        for l in (a, b): l.release()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
